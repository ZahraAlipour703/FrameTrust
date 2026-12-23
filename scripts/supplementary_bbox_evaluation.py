#!/usr/bin/env python3
"""Supplementary bbox-diagonal evaluation of frozen official Penn Action predictions.

This is a secondary metric already implemented in the development evaluator.
It does not fit models, choose parameters, alter predictions, or overwrite the
primary official test scoring outputs.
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

from evaluate_pattern_prior_second_order_routing import _paired_ci  # noqa: E402
from final_official_evaluation import (  # noqa: E402
    _load_prediction_file,
    _load_test_ground_truth,
)


FIXED_METHOD_PREFIX = "fixed_"
SPATIAL_METHOD = "spatial_only_fixed_margin_0.01"
FIRST_ORDER_METHOD = "nested_first_order_constant"
ROUTING_METHODS = (SPATIAL_METHOD, FIRST_ORDER_METHOD)
BBOX_METRICS = (
    "pck_bbox_diag_0.10",
    "pck_bbox_diag_0.20",
    "pck_bbox_diag_0.30",
    "mean_error_bbox_diag_norm",
    "coverage_bbox",
)


def _pose_from_choices(
    prediction: dict[str, np.ndarray],
    names: list[str],
    choice_key: str,
) -> np.ndarray:
    """Apply saved candidate indices without rerunning inference."""
    choices = np.asarray(prediction[choice_key], dtype=np.int64)
    stack = np.stack(
        [np.asarray(prediction[f"candidate__{name}"], dtype=float) for name in names],
        axis=2,
    )
    if choices.shape != stack.shape[:2]:
        raise ValueError(f"{choice_key} shape does not match candidate poses.")
    if (choices < 0).any() or (choices >= len(names)).any():
        raise ValueError(f"{choice_key} contains an invalid candidate index.")
    indices = np.broadcast_to(
        choices[:, :, None, None],
        (choices.shape[0], choices.shape[1], 1, 2),
    )
    return np.take_along_axis(stack, indices, axis=2)[:, :, 0, :]


def _bbox_sequence_metrics(
    prediction_pose: np.ndarray,
    gt_xy: np.ndarray,
    gt_vis: np.ndarray,
    bbox_xyxy: np.ndarray,
    sizes: np.ndarray,
) -> dict[str, float | int]:
    """Score one pose sequence using visible joints / GT-box diagonal.

    Missing predictions count as incorrect in PCK denominators. Mean error is
    calculated over detected valid joints and is reported with coverage.
    """
    pose = np.asarray(prediction_pose, dtype=float)
    gt = np.asarray(gt_xy, dtype=float)
    visible = np.asarray(gt_vis, dtype=bool)
    boxes = np.asarray(bbox_xyxy, dtype=float)
    frame_sizes = np.asarray(sizes, dtype=float)

    if gt.ndim != 3 or gt.shape[-1] != 2 or pose.shape != gt.shape:
        raise ValueError("Prediction and GT pose arrays must have matching [T,J,2] shapes.")
    n_frames, n_joints, _ = gt.shape
    if visible.shape != (n_frames, n_joints):
        raise ValueError("GT visibility shape does not match GT pose.")
    if boxes.shape != (n_frames, 4):
        raise ValueError("Bounding-box array must have shape [T,4].")
    if frame_sizes.shape != (n_frames, 2):
        raise ValueError("Frame sizes must have shape [T,2].")
    if not np.isfinite(frame_sizes).all() or (frame_sizes <= 0).any():
        raise ValueError("Frame sizes must be finite and positive.")

    x1, y1, x2, y2 = boxes.T
    bbox_frame_valid = (
        np.isfinite(boxes).all(axis=1)
        & (x2 > x1)
        & (y2 > y1)
    )
    bbox_diagonal = np.full(n_frames, np.nan, dtype=float)
    bbox_diagonal[bbox_frame_valid] = np.hypot(
        x2[bbox_frame_valid] - x1[bbox_frame_valid],
        y2[bbox_frame_valid] - y1[bbox_frame_valid],
    )
    bbox_frame_valid &= np.isfinite(bbox_diagonal) & (bbox_diagonal > 1e-6)

    width = frame_sizes[:, 0, None]
    height = frame_sizes[:, 1, None]
    gt_inside = (
        np.isfinite(gt).all(axis=-1)
        & (gt[..., 0] >= 0)
        & (gt[..., 0] < width)
        & (gt[..., 1] >= 0)
        & (gt[..., 1] < height)
    )
    valid_gt = visible & gt_inside & bbox_frame_valid[:, None]
    n_gt = int(valid_gt.sum())

    pred_finite = np.isfinite(pose).all(axis=-1)
    detected = valid_gt & pred_finite
    n_detected = int(detected.sum())
    coverage = float(n_detected / n_gt) if n_gt else float("nan")

    normalized_error = np.full((n_frames, n_joints), np.nan, dtype=float)
    distances = np.linalg.norm(pose - gt, axis=-1)
    scale = np.broadcast_to(bbox_diagonal[:, None], (n_frames, n_joints))
    normalized_error[detected] = distances[detected] / scale[detected]

    out: dict[str, float | int] = {
        "n_bbox_valid_frames": int(bbox_frame_valid.sum()),
        "n_bbox_gt_points": n_gt,
        "n_bbox_detected_points": n_detected,
        "coverage_bbox": coverage,
        "mean_error_bbox_diag_norm": (
            float(np.mean(normalized_error[detected])) if n_detected else float("nan")
        ),
    }
    for threshold in (0.10, 0.20, 0.30):
        correct = (
            valid_gt
            & pred_finite
            & np.isfinite(normalized_error)
            & (normalized_error <= threshold)
        )
        out[f"pck_bbox_diag_{threshold:.2f}"] = (
            float(correct.sum() / n_gt) if n_gt else float("nan")
        )
    return out


def _build_method_poses(
    prediction: dict[str, np.ndarray],
    names: list[str],
) -> dict[str, np.ndarray]:
    poses = {
        f"{FIXED_METHOD_PREFIX}{name}": np.asarray(
            prediction[f"candidate__{name}"], dtype=float
        )
        for name in names
    }
    poses[SPATIAL_METHOD] = _pose_from_choices(
        prediction, names, "spatial_choices"
    )
    poses[FIRST_ORDER_METHOD] = _pose_from_choices(
        prediction, names, "first_order_choices"
    )
    return poses


def run_supplementary_bbox_evaluation(args: argparse.Namespace) -> int:
    started = time.time()
    fit_dir = args.fit_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    fit_meta_path = fit_dir / "final_fit_metadata.json"
    inference_meta_path = fit_dir / "official_test_inference_metadata.json"
    if not fit_meta_path.is_file() or not inference_meta_path.is_file():
        raise FileNotFoundError("Frozen fit and complete inference metadata are required.")

    output_names = (
        "official_test_bbox_supplementary_sequence_metrics.csv",
        "official_test_bbox_supplementary_summary.csv",
        "official_test_bbox_supplementary_action_summary.csv",
        "official_test_bbox_supplementary_paired_by_sequence.csv",
        "official_test_bbox_supplementary_paired_summary.csv",
        "official_test_bbox_supplementary_metadata.json",
    )
    existing = [name for name in output_names if (fit_dir / name).exists()]
    if existing:
        raise FileExistsError(
            "Supplementary bbox evaluation outputs already exist; refusing to overwrite: "
            + ", ".join(existing)
        )

    fit_metadata = json.loads(fit_meta_path.read_text(encoding="utf-8"))
    inference_metadata = json.loads(inference_meta_path.read_text(encoding="utf-8"))
    if inference_metadata.get("fit_fingerprint") != fit_metadata.get("fit_fingerprint"):
        raise ValueError("Frozen inference and fitted model fingerprints do not match.")
    if not inference_metadata.get("complete", False):
        raise RuntimeError("Frozen official test inference is incomplete.")
    if inference_metadata.get("test_ground_truth_opened") is not False:
        raise ValueError("Inference metadata does not certify label-isolated inference.")
    if str(dataset_root) != fit_metadata["dataset_root"]:
        raise ValueError("Dataset root differs from the frozen fit metadata.")

    names = list(fit_metadata["candidate_order"])
    conditions = list(fit_metadata["conditions"])
    test_ids = list(inference_metadata["test_sequences"])
    frame_counts = {
        str(key): int(value)
        for key, value in inference_metadata[
            "test_frame_counts_from_frame_directories"
        ].items()
    }
    prediction_dir = fit_dir / "official_test_predictions"

    detail_rows: list[dict[str, Any]] = []
    bbox_issues: list[dict[str, Any]] = []
    print(
        f"Supplementary bbox-diagonal scoring: {len(test_ids)} frozen test sequences, "
        f"{len(conditions)} conditions. No fitting or inference will be run.",
        flush=True,
    )

    for seq_idx, sequence in enumerate(test_ids, start=1):
        print(f"[{seq_idx}/{len(test_ids)}] {sequence}", flush=True)
        gt_data = _load_test_ground_truth(
            dataset_root, sequence, frame_counts[sequence]
        )
        bbox_info = gt_data.get("bbox_annotation_info", {})
        if not str(bbox_info.get("status", "complete")).startswith("complete"):
            bbox_issues.append({"sequence": sequence, **bbox_info})

        for condition in conditions:
            model_fingerprint = fit_metadata["models"][condition]["model_fingerprint"]
            prediction = _load_prediction_file(
                prediction_dir / f"{sequence}_{condition}.npz",
                sequence,
                condition,
                model_fingerprint,
                names,
            )
            if len(prediction["sizes"]) != frame_counts[sequence]:
                raise ValueError(f"Prediction frame count mismatch for {sequence}/{condition}.")
            poses = _build_method_poses(prediction, names)
            for method, pose in poses.items():
                metrics = _bbox_sequence_metrics(
                    pose,
                    gt_data["gt_xy"],
                    gt_data["gt_vis"],
                    gt_data["bbox_xyxy"],
                    prediction["sizes"],
                )
                detail_rows.append({
                    "sequence": sequence,
                    "action": gt_data["action"],
                    "official_split": "test",
                    "condition": condition,
                    "method": method,
                    "n_frames": frame_counts[sequence],
                    **metrics,
                })

    detail = pd.DataFrame(detail_rows)
    summary = detail.groupby(["condition", "method"], as_index=False).agg(
        n_sequences=("sequence", "nunique"),
        n_scoreable_sequences=("pck_bbox_diag_0.20", "count"),
        n_bbox_valid_frames=("n_bbox_valid_frames", "sum"),
        n_bbox_gt_points=("n_bbox_gt_points", "sum"),
        pck_bbox_diag_0_10_mean=("pck_bbox_diag_0.10", "mean"),
        pck_bbox_diag_0_20_mean=("pck_bbox_diag_0.20", "mean"),
        pck_bbox_diag_0_30_mean=("pck_bbox_diag_0.30", "mean"),
        mean_error_bbox_diag_norm_mean=("mean_error_bbox_diag_norm", "mean"),
        coverage_bbox_mean=("coverage_bbox", "mean"),
    )
    action_summary = detail.groupby(
        ["action", "condition", "method"], as_index=False
    ).agg(
        n_sequences=("sequence", "nunique"),
        n_scoreable_sequences=("pck_bbox_diag_0.20", "count"),
        n_bbox_gt_points=("n_bbox_gt_points", "sum"),
        pck_bbox_diag_0_10_mean=("pck_bbox_diag_0.10", "mean"),
        pck_bbox_diag_0_20_mean=("pck_bbox_diag_0.20", "mean"),
        pck_bbox_diag_0_30_mean=("pck_bbox_diag_0.30", "mean"),
        mean_error_bbox_diag_norm_mean=("mean_error_bbox_diag_norm", "mean"),
        coverage_bbox_mean=("coverage_bbox", "mean"),
    )

    paired_rows: list[dict[str, Any]] = []
    for condition in conditions:
        condition_rows = detail[detail["condition"] == condition]
        wide_by_metric = {
            metric: condition_rows.pivot(
                index="sequence", columns="method", values=metric
            )
            for metric in BBOX_METRICS
        }
        for metric, wide in wide_by_metric.items():
            if SPATIAL_METHOD not in wide or FIRST_ORDER_METHOD not in wide:
                raise ValueError(f"Missing routing methods in bbox results for {condition}.")
            delta = (
                wide[FIRST_ORDER_METHOD] - wide[SPATIAL_METHOD]
            ).dropna()
            for sequence, value in delta.items():
                paired_rows.append({
                    "sequence": str(sequence),
                    "condition": condition,
                    "comparison": f"{FIRST_ORDER_METHOD}_minus_{SPATIAL_METHOD}",
                    "metric": metric,
                    "delta": float(value),
                })

    paired = pd.DataFrame(paired_rows)
    rng = np.random.default_rng(args.seed)
    paired_summary_rows: list[dict[str, Any]] = []
    for (condition, metric), group in paired.groupby(["condition", "metric"]):
        values = group["delta"].to_numpy(dtype=float)
        ci_low, ci_high = _paired_ci(values, rng, args.bootstrap_samples)
        paired_summary_rows.append({
            "condition": condition,
            "comparison": f"{FIRST_ORDER_METHOD}_minus_{SPATIAL_METHOD}",
            "metric": metric,
            "n_paired_sequences": int(len(values)),
            "delta_mean": float(values.mean()) if len(values) else float("nan"),
            "delta_ci95_low": ci_low,
            "delta_ci95_high": ci_high,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_unit": "sequence",
            "interpretation": (
                "negative favors first-order routing for error metrics; "
                "positive favors first-order routing for PCK/coverage"
            ),
        })
    paired_summary = pd.DataFrame(paired_summary_rows)

    for name, frame in (
        (output_names[0], detail),
        (output_names[1], summary),
        (output_names[2], action_summary),
        (output_names[3], paired),
        (output_names[4], paired_summary),
    ):
        frame.to_csv(fit_dir / name, index=False)

    scoreable_sequences = sorted(
        detail.loc[detail["n_bbox_gt_points"] > 0, "sequence"].astype(str).unique()
    )
    metadata = {
        "analysis": "supplementary bounding-box-diagonal spatial evaluation",
        "role": (
            "secondary metric already present in the Penn Action development evaluator; "
            "reported separately and not used for model fitting or parameter selection"
        ),
        "fit_fingerprint": fit_metadata["fit_fingerprint"],
        "test_sequences": test_ids,
        "n_test_sequences": len(test_ids),
        "n_sequences_with_any_bbox_scoreable_points": len(scoreable_sequences),
        "bbox_annotation_issues": bbox_issues,
        "conditions": conditions,
        "methods": list(detail["method"].drop_duplicates()),
        "metrics": list(BBOX_METRICS),
        "normalization": (
            "per-frame ground-truth bounding-box diagonal; denominator includes all "
            "visible, in-image annotated joints on frames with a valid box; missing "
            "predictions count as incorrect for PCK"
        ),
        "sequence_aggregation": "unweighted sequence-macro mean",
        "paired_comparison": (
            "nested_first_order_constant minus spatial_only_fixed_margin_0.01"
        ),
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "unit": "sequence",
            "interval": "two-sided percentile 95% CI",
            "seed": args.seed,
        },
        "no_model_changes": True,
        "no_new_inference": True,
        "runtime_seconds": round(time.time() - started, 2),
        "outputs": list(output_names),
    }
    (fit_dir / output_names[5]).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nSupplementary bbox evaluation complete: "
        f"{len(scoreable_sequences)}/{len(test_ids)} sequences have scoreable GT boxes.",
        flush=True,
    )
    print(f"Results: {fit_dir}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/external/Penn_Action"),
    )
    parser.add_argument(
        "--fit-dir",
        type=Path,
        default=Path("outputs/final_official_evaluation"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261223)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be >=100")
    return run_supplementary_bbox_evaluation(args)


if __name__ == "__main__":
    raise SystemExit(main())
