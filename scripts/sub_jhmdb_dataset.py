"""Loader for the COCO-style Sub-JHMDB annotations used by MMPose.

The loader deliberately keeps the external dataset's joint order and MATLAB
coordinate convention explicit. It returns the 12 anatomical joints shared
with FrameTrust, in FrameTrust's channel order.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# MMPose/JHMDB keypoint order (zero based):
# neck, belly, head, right_shoulder, left_shoulder, right_hip, left_hip,
# right_elbow, left_elbow, right_knee, left_knee, right_wrist, left_wrist,
# right_ankle, left_ankle.
JHMDB_KEYPOINT_NAMES = (
    "neck", "belly", "head", "right_shoulder", "left_shoulder",
    "right_hip", "left_hip", "right_elbow", "left_elbow",
    "right_knee", "left_knee", "right_wrist", "left_wrist",
    "right_ankle", "left_ankle",
)

# FrameTrust/Penn channel order is left/right for each anatomical pair.
# This mapping is by the published JHMDB names, not Penn's empirical swap.
FRAME_TRUST_JOINT_NAMES = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
JHMDB_TO_FRAMETRUST = np.asarray(
    [JHMDB_KEYPOINT_NAMES.index(name) for name in FRAME_TRUST_JOINT_NAMES],
    dtype=np.int64,
)

# MediaPipe Pose anatomical left/right indices; unlike the Penn Action
# development mapping, no left/right pair reversal is applied here.
MEDIAPIPE_TO_FRAMETRUST = np.asarray(
    [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28],
    dtype=np.int64,
)

MEDIAPIPE_TO_FRAMETRUST_SWAPPED = np.asarray(
    [12, 11, 14, 13, 16, 15, 24, 23, 26, 25, 28, 27],
    dtype=np.int64,
)

_SUPPORTED_IMAGE_DIRS = ("Rename_Images", "Frames", "frames", "images", "Images")


@dataclass(frozen=True)
class SubJHMDBSequence:
    sequence_id: str
    action: str
    frame_paths: tuple[Path, ...]
    frame_ids: np.ndarray
    image_sizes: np.ndarray  # [frames, 2] as width, height
    gt_xy: np.ndarray  # [frames, 12, 2], zero-based image coordinates
    gt_vis: np.ndarray  # [frames, 12]
    bbox_xyxy: np.ndarray  # [frames, 4], zero-based x1,y1,x2,y2


def _safe_relative_path(file_name: str) -> Path:
    path = Path(str(file_name).replace(chr(92), "/"))
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise ValueError(f"Unsafe or absolute image file_name in annotation: {file_name!r}")
    return path


def _resolve_image_path(
    dataset_root: Path,
    relative_path: Path,
    images_root: Path | None,
) -> Path:
    roots: list[Path] = []
    if images_root is not None:
        roots.append(images_root)
    else:
        roots.extend(dataset_root / name for name in _SUPPORTED_IMAGE_DIRS)
        roots.append(dataset_root)

    candidates: list[Path] = []
    for base in roots:
        candidates.append(base / relative_path)
        # Some annotation exports include the image-directory name in file_name.
        if relative_path.parts and relative_path.parts[0].lower() in {
            name.lower() for name in _SUPPORTED_IMAGE_DIRS
        }:
            candidates.append(base / Path(*relative_path.parts[1:]))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = chr(10).join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not resolve Sub-JHMDB image {relative_path.as_posix()!r}. "
        f"Set --images-root to the directory containing the action folders. "
        f"Checked paths: {tried}"
    )


def _frame_number(image: dict[str, Any], relative_path: Path) -> int:
    stem = relative_path.stem
    match = re.search(r"([0-9]+)$", stem)
    if match:
        return int(match.group(1))
    for key in ("frame_id", "frame_index", "frame"):
        value = image.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    raise ValueError(
        f"Cannot determine numeric frame order for image {relative_path.as_posix()!r}."
    )


def load_sub_jhmdb_split(
    dataset_root: str | Path,
    split_id: int = 1,
    subset: str = "test",
    images_root: str | Path | None = None,
    annotation_file: str | Path | None = None,
    max_sequences: int | None = None,
) -> list[SubJHMDBSequence]:
    """Load one official Sub-JHMDB split from MMPose-style COCO JSON.

    Raw JHMDB coordinates are MATLAB 1-based. Following MMPose's JHMDB
    parser, one is subtracted from keypoint x/y and bbox x/y. Visibility is
    the third keypoint value and is considered labeled when it is > 0.

    The default annotation path is <root>/annotations/Sub{split}_{subset}.json.
    The expected image file_name is normally action/sequence/frame.png.
    """
    if split_id not in (1, 2, 3):
        raise ValueError("split_id must be one of 1, 2, or 3.")
    subset = str(subset).lower()
    if subset not in {"train", "test"}:
        raise ValueError("subset must be 'train' or 'test'.")
    if max_sequences is not None and max_sequences < 1:
        raise ValueError("max_sequences must be positive when supplied.")

    root = Path(dataset_root).expanduser().resolve()
    ann_path = (
        Path(annotation_file).expanduser().resolve()
        if annotation_file is not None
        else root / "annotations" / f"Sub{split_id}_{subset}.json"
    )
    if not ann_path.is_file():
        raise FileNotFoundError(
            f"Sub-JHMDB annotation JSON not found: {ann_path}. "
            f"Expected Sub{split_id}_{subset}.json under <dataset-root>/annotations."
        )
    image_base = (
        Path(images_root).expanduser().resolve() if images_root is not None else None
    )

    with ann_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    images = payload.get("images")
    annotations = payload.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ValueError("Annotation JSON must contain 'images' and 'annotations' lists.")

    annotations_by_image: dict[Any, list[dict[str, Any]]] = {}
    for ann in annotations:
        if not isinstance(ann, dict) or "image_id" not in ann:
            raise ValueError("Every annotation must be an object with image_id.")
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for image in images:
        if not isinstance(image, dict) or "id" not in image or "file_name" not in image:
            raise ValueError("Every image record must contain id and file_name.")
        relative_path = _safe_relative_path(str(image["file_name"]))
        parent = relative_path.parent
        if len(parent.parts) < 2:
            raise ValueError(
                "Expected image file_name in action/sequence/frame form; "
                f"got {relative_path.as_posix()!r}."
            )
        sequence_id = parent.as_posix()
        frame_id = _frame_number(image, relative_path)

        matches = annotations_by_image.get(image["id"], [])
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one person annotation for {relative_path.as_posix()}, "
                f"found {len(matches)}. This evaluator assumes the single-person "
                "Sub-JHMDB subset and will not select a person using ground truth."
            )
        ann = matches[0]
        keypoints = np.asarray(ann.get("keypoints", []), dtype=float).reshape(-1)
        bbox = np.asarray(ann.get("bbox", []), dtype=float).reshape(-1)
        if keypoints.size != 45:
            raise ValueError(
                f"Expected 15 keypoints x (x,y,visibility) in {relative_path}, "
                f"received {keypoints.size} values."
            )
        if bbox.size != 4 or not np.isfinite(bbox).all():
            raise ValueError(f"Invalid xywh bbox in {relative_path}: {bbox!r}")
        width, height = int(image.get("width", 0)), int(image.get("height", 0))
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions in annotation for {relative_path}.")

        keypoints = keypoints.reshape(15, 3)
        # Published JHMDB annotations are MATLAB 1-based. See MMPose's
        # JhmdbDataset.parse_data_info implementation.
        all_xy = keypoints[:, :2] - 1.0
        all_vis = np.isfinite(keypoints[:, 2]) & (keypoints[:, 2] > 0)
        all_vis &= np.isfinite(all_xy).all(axis=1)
        selected_xy = all_xy[JHMDB_TO_FRAMETRUST].copy()
        selected_vis = all_vis[JHMDB_TO_FRAMETRUST].copy()
        selected_xy[~selected_vis] = np.nan

        x1 = float(bbox[0] - 1.0)
        y1 = float(bbox[1] - 1.0)
        x2 = x1 + float(bbox[2])
        y2 = y1 + float(bbox[3])
        x1 = float(np.clip(x1, 0.0, width - 1.0))
        y1 = float(np.clip(y1, 0.0, height - 1.0))
        x2 = float(np.clip(x2, 0.0, width - 1.0))
        y2 = float(np.clip(y2, 0.0, height - 1.0))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate bbox after MATLAB-to-image conversion: {relative_path}")

        image_path = _resolve_image_path(root, relative_path, image_base)
        action = parent.parts[-2]
        grouped.setdefault(sequence_id, []).append({
            "frame_id": frame_id,
            "image_path": image_path,
            "width": width,
            "height": height,
            "gt_xy": selected_xy,
            "gt_vis": selected_vis,
            "bbox_xyxy": np.asarray([x1, y1, x2, y2], dtype=float),
            "action": action,
        })

    # Reject annotations that cannot be associated with an image record.
    missing_images = sorted(set(annotations_by_image) - {image["id"] for image in images}, key=str)
    if missing_images:
        raise ValueError(
            f"{len(missing_images)} annotation records refer to image IDs absent from images."
        )

    sequence_ids = sorted(grouped)
    if max_sequences is not None and len(sequence_ids) > max_sequences:
        # Round-robin across action categories so a small smoke run is not
        # accidentally concentrated in one activity.
        by_action: dict[str, list[str]] = {}
        for sequence_id in sequence_ids:
            action = grouped[sequence_id][0]["action"]
            by_action.setdefault(action, []).append(sequence_id)
        chosen: list[str] = []
        action_names = sorted(by_action)
        while len(chosen) < max_sequences:
            changed = False
            for action in action_names:
                if by_action[action]:
                    chosen.append(by_action[action].pop(0))
                    changed = True
                    if len(chosen) == max_sequences:
                        break
            if not changed:
                break
        sequence_ids = chosen

    output: list[SubJHMDBSequence] = []
    for sequence_id in sequence_ids:
        records = sorted(grouped[sequence_id], key=lambda item: item["frame_id"])
        frame_ids = np.asarray([item["frame_id"] for item in records], dtype=np.int64)
        if len(np.unique(frame_ids)) != len(frame_ids):
            raise ValueError(f"Duplicate frame IDs in Sub-JHMDB sequence {sequence_id}.")
        if len(frame_ids) > 1 and not np.all(np.diff(frame_ids) == 1):
            raise ValueError(
                f"Non-contiguous annotated frame indices in {sequence_id}: "
                f"{frame_ids[:8].tolist()}... FrameTrust's temporal features require "
                "the original contiguous frame sequence."
            )
        actions = {item["action"] for item in records}
        if len(actions) != 1:
            raise ValueError(f"Inconsistent action labels for {sequence_id}: {actions}")
        output.append(SubJHMDBSequence(
            sequence_id=sequence_id,
            action=records[0]["action"],
            frame_paths=tuple(item["image_path"] for item in records),
            frame_ids=frame_ids,
            image_sizes=np.asarray(
                [[item["width"], item["height"]] for item in records], dtype=np.int32
            ),
            gt_xy=np.stack([item["gt_xy"] for item in records]).astype(float),
            gt_vis=np.stack([item["gt_vis"] for item in records]).astype(bool),
            bbox_xyxy=np.stack([item["bbox_xyxy"] for item in records]).astype(float),
        ))
    if not output:
        raise ValueError(f"No Sub-JHMDB sequences were loaded from {ann_path}.")
    return output
