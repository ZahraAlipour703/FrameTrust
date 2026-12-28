#!/usr/bin/env python3
"""Audit MediaPipe/JHMDB anatomical left-right correspondence on train videos.

This is a label-convention quality check only. It does not fit or tune the
FrameTrust selector, does not read the Sub-JHMDB test split, and does not
change any Penn Action result. It compares the direct MediaPipe anatomical
mapping with a pairwise left/right-swapped alternative.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from sub_jhmdb_dataset import (  # noqa: E402
    FRAME_TRUST_JOINT_NAMES,
    MEDIAPIPE_TO_FRAMETRUST,
    MEDIAPIPE_TO_FRAMETRUST_SWAPPED,
    SubJHMDBSequence,
    load_sub_jhmdb_split,
)


def _extract_direct_mapping(
    sequence: SubJHMDBSequence,
    mp_pose_module: Any,
) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    n_frames = len(sequence.frame_paths)
    coords = np.full((n_frames, 12, 2), np.nan, dtype=float)
    confidence = np.zeros((n_frames, 12), dtype=float)
    with mp_pose_module.Pose(
        static_image_mode=False,
        model_complexity=0,
        enable_segmentation=False,
        smooth_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        for frame_index, path in enumerate(sequence.frame_paths):
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Cannot read Sub-JHMDB frame: {path}")
            height, width = image.shape[:2]
            expected_width, expected_height = sequence.image_sizes[frame_index]
            if (width, height) != (int(expected_width), int(expected_height)):
                raise ValueError(
                    f"Image/annotation dimension mismatch for {path}: "
                    f"{(width, height)} vs {(expected_width, expected_height)}"
                )
            result = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if not result.pose_landmarks:
                continue
            landmarks = result.pose_landmarks.landmark
            for output_index, mp_index in enumerate(MEDIAPIPE_TO_FRAMETRUST):
                point = landmarks[int(mp_index)]
                coords[frame_index, output_index] = (
                    float(point.x) * width,
                    float(point.y) * height,
                )
                confidence[frame_index, output_index] = float(point.visibility)
            if (frame_index + 1) % 100 == 0 or frame_index + 1 == n_frames:
                print(
                    f"  {sequence.sequence_id}: {frame_index + 1}/{n_frames} frames",
                    flush=True,
                )
    return coords, confidence


def compare_mapping_errors(
    sequence: SubJHMDBSequence,
    direct_predictions: np.ndarray,
    confidence: np.ndarray,
    frame_stride: int = 1,
    confidence_threshold: float = 0.35,
) -> dict[str, Any]:
    if frame_stride < 1:
        raise ValueError("frame_stride must be >=1")
    expected = (len(sequence.frame_paths), 12, 2)
    if direct_predictions.shape != expected:
        raise ValueError(
            f"Expected direct predictions {expected}, got {direct_predictions.shape}"
        )
    if confidence.shape != expected[:2] or not np.isfinite(confidence).all():
        raise ValueError("confidence must be finite and have shape [frames, 12]")
    if not 0.0 < confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be in (0, 1]")
    swap_channels = np.asarray([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])
    swapped_predictions = direct_predictions[:, swap_channels, :]
    swapped_confidence = confidence[:, swap_channels]
    sampled = np.arange(len(sequence.frame_paths)) % frame_stride == 0

    direct_error: list[float] = []
    swapped_error: list[float] = []
    joint_rows: list[dict[str, Any]] = []
    n_labeled = 0
    n_direct = 0
    n_swapped = 0
    for frame_index in np.flatnonzero(sampled):
        width, height = sequence.image_sizes[frame_index]
        bbox = sequence.bbox_xyxy[frame_index]
        bbox_scale = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        if not np.isfinite(bbox_scale) or bbox_scale <= 1e-6:
            continue
        gt = sequence.gt_xy[frame_index]
        visible = (
            sequence.gt_vis[frame_index]
            & np.isfinite(gt).all(axis=-1)
            & (gt[:, 0] >= 0) & (gt[:, 0] < width)
            & (gt[:, 1] >= 0) & (gt[:, 1] < height)
        )
        n_labeled += int(visible.sum())
        direct_finite = np.isfinite(direct_predictions[frame_index]).all(axis=-1)
        swapped_finite = np.isfinite(swapped_predictions[frame_index]).all(axis=-1)
        common_confident = (
            np.isfinite(confidence[frame_index])
            & np.isfinite(swapped_confidence[frame_index])
            & (confidence[frame_index] >= confidence_threshold)
            & (swapped_confidence[frame_index] >= confidence_threshold)
        )
        common_valid = visible & direct_finite & swapped_finite & common_confident
        direct_valid = common_valid
        swapped_valid = common_valid
        if direct_valid.any():
            values = np.linalg.norm(
                direct_predictions[frame_index, direct_valid] - gt[direct_valid], axis=-1
            ) / bbox_scale
            direct_error.extend(values.tolist())
            n_direct += int(len(values))
        if swapped_valid.any():
            values = np.linalg.norm(
                swapped_predictions[frame_index, swapped_valid] - gt[swapped_valid], axis=-1
            ) / bbox_scale
            swapped_error.extend(values.tolist())
            n_swapped += int(len(values))

        for joint_index, joint_name in enumerate(FRAME_TRUST_JOINT_NAMES):
            if not visible[joint_index]:
                continue
            row = {
                "sequence": sequence.sequence_id,
                "action": sequence.action,
                "frame_id": int(sequence.frame_ids[frame_index]),
                "joint": joint_name,
                "direct_error_bbox_norm": np.nan,
                "swapped_error_bbox_norm": np.nan,
            }
            if common_confident[joint_index] and direct_finite[joint_index]:
                row["direct_error_bbox_norm"] = float(
                    np.linalg.norm(direct_predictions[frame_index, joint_index] - gt[joint_index])
                    / bbox_scale
                )
            if common_confident[joint_index] and swapped_finite[joint_index]:
                row["swapped_error_bbox_norm"] = float(
                    np.linalg.norm(swapped_predictions[frame_index, joint_index] - gt[joint_index])
                    / bbox_scale
                )
            joint_rows.append(row)

    return {
        "sequence": sequence.sequence_id,
        "action": sequence.action,
        "n_frames": len(sequence.frame_paths),
        "frame_stride": frame_stride,
        "n_visible_labels_sampled": n_labeled,
        "n_direct_scored": n_direct,
        "n_swapped_scored": n_swapped,
        "direct_mean_error_bbox_norm": float(np.mean(direct_error)) if direct_error else float("nan"),
        "swapped_mean_error_bbox_norm": float(np.mean(swapped_error)) if swapped_error else float("nan"),
        "joint_rows": joint_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/external/Sub_JHMDB"))
    parser.add_argument("--images-root", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--split-id", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--subset", choices=("train",), default="train")
    parser.add_argument("--max-sequences", type=int, default=24)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--confidence-threshold", type=float, default=0.35)
    parser.add_argument("--out", type=Path, default=Path("outputs/sub_jhmdb_mapping_audit"))
    args = parser.parse_args()

    if args.max_sequences < 1 or args.frame_stride < 1:
        parser.error("--max-sequences and --frame-stride must be positive")
    if not 0.0 < args.confidence_threshold <= 1.0:
        parser.error("--confidence-threshold must be in (0, 1]")
    root = args.dataset_root.expanduser().resolve()
    sequences = load_sub_jhmdb_split(
        root,
        split_id=args.split_id,
        subset="train",
        images_root=args.images_root,
        annotation_file=args.annotations,
        max_sequences=args.max_sequences,
    )
    actions = sorted({sequence.action for sequence in sequences})
    print(
        f"Mapping audit: Sub-JHMDB split {args.split_id} train, "
        f"{len(sequences)} sequences across {len(actions)} actions.",
        flush=True,
    )

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe legacy Pose API required (install the FrameTrust-pinned version "
            ">=0.10.14,<0.10.31)."
        ) from exc

    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    sequence_rows: list[dict[str, Any]] = []
    joint_rows: list[dict[str, Any]] = []
    started = time.time()
    for index, sequence in enumerate(sequences, 1):
        print(
            f"\\n[{index}/{len(sequences)}] {sequence.sequence_id} "
            f"({len(sequence.frame_paths)} frames)",
            flush=True,
        )
        predictions, confidence = _extract_direct_mapping(sequence, mp.solutions.pose)
        result = compare_mapping_errors(
            sequence, predictions, confidence, args.frame_stride, args.confidence_threshold
        )
        sequence_rows.append({key: value for key, value in result.items() if key != "joint_rows"})
        joint_rows.extend(result["joint_rows"])
        print(
            f"  direct={result['direct_mean_error_bbox_norm']:.4f}; "
            f"swapped={result['swapped_mean_error_bbox_norm']:.4f}; "
            f"scored={result['n_direct_scored']}",
            flush=True,
        )

    detail = pd.DataFrame(sequence_rows)
    direct = detail["direct_mean_error_bbox_norm"].replace([np.inf, -np.inf], np.nan).dropna()
    swapped = detail["swapped_mean_error_bbox_norm"].replace([np.inf, -np.inf], np.nan).dropna()
    summary = {
        "dataset": "Sub-JHMDB",
        "split_id": args.split_id,
        "subset": "train",
        "n_sequences": len(sequences),
        "n_actions": len(actions),
        "frame_stride": args.frame_stride,
        "confidence_threshold": args.confidence_threshold,
        "direct_mediapipe_indices": MEDIAPIPE_TO_FRAMETRUST.tolist(),
        "swapped_mediapipe_indices": MEDIAPIPE_TO_FRAMETRUST_SWAPPED.tolist(),
        "direct_sequence_macro_error_bbox_norm": float(direct.mean()) if len(direct) else None,
        "swapped_sequence_macro_error_bbox_norm": float(swapped.mean()) if len(swapped) else None,
        "lower_error_mapping": (
            "direct" if len(direct) and len(swapped) and direct.mean() < swapped.mean()
            else "swapped" if len(direct) and len(swapped) and swapped.mean() < direct.mean()
            else "inconclusive"
        ),
        "n_sequences_with_both_mappings_scoreable": int(
            detail[["direct_mean_error_bbox_norm", "swapped_mean_error_bbox_norm"]].dropna().shape[0]
        ),
        "interpretation": (
            "This is a train-split annotation-convention audit, not selector evaluation or "
            "threshold tuning. If the two mappings are close, inspect the per-sequence and per-joint error CSVs; this audit does not generate image overlays. "
            "before choosing one. Do not use Sub-JHMDB test labels to choose the mapping."
        ),
        "runtime_seconds": round(time.time() - started, 2),
    }
    detail.to_csv(out_dir / "mapping_by_sequence.csv", index=False)
    pd.DataFrame(joint_rows).to_csv(out_dir / "mapping_by_joint.csv", index=False)
    (out_dir / "mapping_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\\n=== Mapping audit summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved mapping audit to {out_dir}")
    print("No Sub-JHMDB test annotations were opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
