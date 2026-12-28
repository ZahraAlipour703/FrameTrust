from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from sub_jhmdb_dataset import (
    FRAME_TRUST_JOINT_NAMES,
    JHMDB_KEYPOINT_NAMES,
    JHMDB_TO_FRAMETRUST,
    MEDIAPIPE_TO_FRAMETRUST,
    load_sub_jhmdb_split,
)


def _annotation_for_frame(image_id: int, frame_offset: int = 0) -> dict:
    keypoints = []
    for joint_index in range(15):
        # JHMDB stores 1-based x/y and a positive visibility value.
        keypoints.extend([
            101 + frame_offset + joint_index,
            201 + frame_offset + joint_index,
            2,
        ])
    return {
        "id": image_id + 1000,
        "image_id": image_id,
        "bbox": [11, 21, 50, 60],
        "keypoints": keypoints,
        "num_keypoints": 15,
        "category_id": 1,
    }


def _write_split(root: Path, frames: list[tuple[int, str, int]], split: int = 1) -> Path:
    images = []
    annotations = []
    image_dir = root / "Rename_Images"
    for image_id, relative_name, frame_offset in frames:
        relative = Path(relative_name)
        path = image_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test-image-placeholder")
        images.append({
            "id": image_id,
            "file_name": relative.as_posix(),
            "width": 320,
            "height": 240,
        })
        annotations.append(_annotation_for_frame(image_id, frame_offset))

    annotation_dir = root / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = annotation_dir / f"Sub{split}_test.json"
    annotation_path.write_text(
        json.dumps({"images": images, "annotations": annotations}),
        encoding="utf-8",
    )
    return annotation_path


def test_sub_jhmdb_channel_mapping_uses_named_anatomical_joints():
    expected_names = (
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    )
    assert FRAME_TRUST_JOINT_NAMES == expected_names
    assert [JHMDB_KEYPOINT_NAMES[index] for index in JHMDB_TO_FRAMETRUST] == list(expected_names)
    assert MEDIAPIPE_TO_FRAMETRUST.tolist() == [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def test_loads_frames_in_numeric_order_and_converts_matlab_coordinates(tmp_path):
    _write_split(tmp_path, [
        (2, "brush_hair/clip_a/00002.png", 10),
        (1, "brush_hair/clip_a/00001.png", 0),
    ])
    sequences = load_sub_jhmdb_split(tmp_path, split_id=1, subset="test")

    assert len(sequences) == 1
    sequence = sequences[0]
    assert sequence.sequence_id == "brush_hair/clip_a"
    assert sequence.action == "brush_hair"
    assert sequence.frame_ids.tolist() == [1, 2]
    assert len(sequence.frame_paths) == 2
    assert sequence.image_sizes.tolist() == [[320, 240], [320, 240]]
    assert sequence.gt_xy.shape == (2, 12, 2)
    assert sequence.gt_vis.shape == (2, 12)
    assert sequence.gt_vis.all()

    # Output channel 0 is left shoulder = JHMDB index 4, after 1-based conversion.
    assert sequence.gt_xy[0, 0].tolist() == [104.0, 204.0]
    # Output channel 1 is right shoulder = JHMDB index 3.
    assert sequence.gt_xy[0, 1].tolist() == [103.0, 203.0]
    # Output channel 6 is left hip = JHMDB index 6.
    assert sequence.gt_xy[0, 6].tolist() == [106.0, 206.0]
    assert sequence.bbox_xyxy[0].tolist() == [10.0, 20.0, 60.0, 80.0]


def test_visibility_zero_masks_coordinates_without_dropping_frame(tmp_path):
    annotation_path = _write_split(
        tmp_path, [(1, "catch/clip_b/00001.png", 0)]
    )
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    keypoints = payload["annotations"][0]["keypoints"]
    # JHMDB left wrist index 12 -> FrameTrust output channel 4.
    keypoints[12 * 3 + 2] = 0
    payload["annotations"][0]["keypoints"] = keypoints
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")

    sequence = load_sub_jhmdb_split(tmp_path)[0]
    assert len(sequence.frame_paths) == 1
    assert not sequence.gt_vis[0, 4]
    assert np.isnan(sequence.gt_xy[0, 4]).all()
    assert sequence.gt_vis[0, 5]


def test_rejects_non_contiguous_temporal_frames(tmp_path):
    _write_split(tmp_path, [
        (1, "wave/clip_c/00001.png", 0),
        (2, "wave/clip_c/00003.png", 10),
    ])
    with pytest.raises(ValueError, match="Non-contiguous"):
        load_sub_jhmdb_split(tmp_path)


def test_rejects_multiple_people_in_single_person_subset(tmp_path):
    annotation_path = _write_split(
        tmp_path, [(1, "golf/clip_d/00001.png", 0)]
    )
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    duplicate = dict(payload["annotations"][0])
    duplicate["id"] = 9999
    payload["annotations"].append(duplicate)
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one person annotation"):
        load_sub_jhmdb_split(tmp_path)


def test_smoke_limit_round_robins_across_actions(tmp_path):
    _write_split(tmp_path, [
        (1, "brush_hair/a/00001.png", 0),
        (2, "brush_hair/b/00001.png", 0),
        (3, "catch/c/00001.png", 0),
        (4, "wave/d/00001.png", 0),
    ])
    sequences = load_sub_jhmdb_split(tmp_path, max_sequences=3)
    assert len(sequences) == 3
    assert {sequence.action for sequence in sequences} == {"brush_hair", "catch", "wave"}


def test_rejects_invalid_split_and_subset(tmp_path):
    with pytest.raises(ValueError, match="split_id"):
        load_sub_jhmdb_split(tmp_path, split_id=4)
    with pytest.raises(ValueError, match="subset"):
        load_sub_jhmdb_split(tmp_path, subset="validation")


def test_reports_missing_images_with_actionable_error(tmp_path):
    annotation_path = _write_split(
        tmp_path, [(1, "run/clip_e/00001.png", 0)]
    )
    image_path = tmp_path / "Rename_Images" / "run" / "clip_e" / "00001.png"
    image_path.unlink()
    with pytest.raises(FileNotFoundError, match="--images-root"):
        load_sub_jhmdb_split(tmp_path)
