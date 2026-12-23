from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.io import savemat


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "final_official_evaluation.py"
SPEC = importlib.util.spec_from_file_location("frametrust_final_official_evaluation", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_final_evaluation_script_imports_and_exposes_three_stages():
    assert callable(MODULE.fit_final_models)
    assert callable(MODULE.infer_official_test)
    assert callable(MODULE.score_official_test)
    assert MODULE.build_parser().parse_args(["infer"]).command == "infer"


def test_cache_signature_uses_the_original_json_serialization():
    import hashlib
    import json

    config = {
        "format_version": 1,
        "selected_sequences": ["0102", "0137"],
        "threshold": 0.35,
    }
    expected = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert MODULE._cache_signature(config) == expected


def test_official_split_scan_loads_only_split_metadata(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    frames_root = tmp_path / "frames"
    for sequence in ("0001", "0002"):
        frame_dir = frames_root / sequence
        frame_dir.mkdir(parents=True)
        for frame_index in (1, 2):
            (frame_dir / f"{frame_index:06d}.jpg").touch()

    common = {
        "nframes": np.asarray([[2]], dtype=np.int32),
        "x": np.zeros((2, 13), dtype=np.float32),
        "y": np.zeros((2, 13), dtype=np.float32),
        "visibility": np.ones((2, 13), dtype=np.uint8),
        "bbox": np.ones((2, 4), dtype=np.float32),
        "action": np.asarray([list("walk")]),
    }
    savemat(labels / "0001.mat", {"train": np.asarray([[1]], dtype=np.uint8), **common})
    savemat(labels / "0002.mat", {"train": np.asarray([[-1]], dtype=np.int8), **common})

    train_ids, frame_counts, test_ids = MODULE._scan_official_split(tmp_path)

    assert train_ids == ["0001"]
    assert test_ids == ["0002"]
    assert frame_counts == {"0001": 2, "0002": 2}


def test_test_ground_truth_loader_normalizes_joint_major_annotations(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    x = np.arange(2 * 13, dtype=np.float32).reshape(2, 13)
    y = x + 100
    visibility = np.ones((2, 13), dtype=np.uint8)
    bbox = np.asarray([[0, 0, 100, 100], [1, 2, 101, 102]], dtype=np.float32)
    savemat(
        labels / "0003.mat",
        {
            "train": np.asarray([[-1]], dtype=np.int8),
            "nframes": np.asarray([[2]], dtype=np.int32),
            "x": x.T,
            "y": y.T,
            "visibility": visibility.T,
            "bbox": bbox.T,
            "action": "walking",
        },
    )

    result = MODULE._load_test_ground_truth(tmp_path, "0003", expected_frames=2)

    assert result["gt_xy"].shape == (2, 12, 2)
    assert result["gt_vis"].shape == (2, 12)
    assert result["bbox_xyxy"].shape == (2, 4)
    np.testing.assert_array_equal(result["bbox_xyxy"], bbox)
    np.testing.assert_array_equal(result["gt_xy"][:, :, 0], x[:, MODULE.PENN_JOINTS])
    np.testing.assert_array_equal(result["gt_xy"][:, :, 1], y[:, MODULE.PENN_JOINTS])


def test_test_ground_truth_loader_excludes_incomplete_bbox_without_dropping_joint_metrics(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    x = np.arange(3 * 13, dtype=np.float32).reshape(3, 13)
    y = x + 20
    visibility = np.ones((3, 13), dtype=np.uint8)
    incomplete_bbox = np.asarray(
        [[0, 0, 100, 100], [1, 1, 101, 101]], dtype=np.float32
    )
    savemat(
        labels / "0004.mat",
        {
            "train": np.asarray([[-1]], dtype=np.int8),
            "nframes": np.asarray([[3]], dtype=np.int32),
            "x": x,
            "y": y,
            "visibility": visibility,
            "bbox": incomplete_bbox,
            "action": "walking",
        },
    )

    result = MODULE._load_test_ground_truth(tmp_path, "0004", expected_frames=3)

    assert result["gt_xy"].shape == (3, 12, 2)
    assert result["gt_vis"].shape == (3, 12)
    assert result["bbox_xyxy"].shape == (3, 4)
    assert np.isnan(result["bbox_xyxy"]).all()
    assert result["bbox_annotation_info"]["status"] == (
        "incomplete_one_frame_box_missing_excluded"
    )
    np.testing.assert_array_equal(result["gt_xy"][:, :, 0], x[:, MODULE.PENN_JOINTS])
    np.testing.assert_array_equal(result["gt_xy"][:, :, 1], y[:, MODULE.PENN_JOINTS])


def test_test_ground_truth_loader_requires_official_minus_one_flag(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    savemat(
        labels / "0002.mat",
        {
            "train": np.asarray([[-1]], dtype=np.int8),
            "nframes": np.asarray([[2]], dtype=np.int32),
            "x": np.zeros((2, 13), dtype=np.float32),
            "y": np.zeros((2, 13), dtype=np.float32),
            "visibility": np.ones((2, 13), dtype=np.uint8),
            "bbox": np.tile(np.asarray([[0, 0, 100, 100]], dtype=np.float32), (2, 1)),
            "action": "walking",
        },
    )

    result = MODULE._load_test_ground_truth(tmp_path, "0002", expected_frames=2)

    assert result["gt_xy"].shape == (2, 12, 2)
    assert result["gt_vis"].shape == (2, 12)
    assert result["bbox_xyxy"].shape == (2, 4)
    assert result["action"] == "walking"
