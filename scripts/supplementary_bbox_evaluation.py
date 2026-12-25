#!/usr/bin/env python3
"""Post-hoc bounding-box-diagonal analysis of frozen Penn Action test predictions.

This supplementary analysis reuses saved predictions and test annotations only.
It does not fit models, generate predictions, select parameters, or overwrite
the frozen torso-normalized official test evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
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
from frametrust.selective import DEFAULT_CANDIDATES  # noqa: E402


SPATIAL_METHOD = "spatial_only_fixed_margin_0.01"
FIRST_ORDER_METHOD = "nested_first_order_constant"
BBOX_METRICS = (
    "pck_bbox_diag_0.10",
    "pck_bbox_diag_0.20",
    "pck_bbox_diag_0.30",
    "mean_error_bbox_diag_norm",
    "coverage_bbox",
    "false_correction_rate_bbox_0.20",
    "non_raw_candidate_selection_fraction",
    "selected_output_changed_fraction",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _build_methods(
    prediction: dict[str, np.ndarray],
    names: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return frozen method poses and their candidate-index selections."""
    raw = np.asarray(prediction["candidate__raw"], dtype=float)
    shape = raw.shape[:2]
    poses: dict[str, np.ndarray] = {}
    choices: dict[str, np.ndarray] = {}
    for index, name in enumerate(names):
        method = f"fixed_{name}"
        poses[method] = np.asarray(
            prediction[f"candidate__{name}"], dtype=float
        )
        choices[method] = np.full(shape, index, dtype=np.int64)

    choices[SPATIAL_METHOD] = np.asarray(
        prediction["spatial_choices"], dtype=np.int64
    )
    poses[SPATIAL_METHOD] = _pose_from_choices(
        prediction, names, "spatial_choices"
    )
    choices[FIRST_ORDER_METHOD] = np.asarray(
        prediction["first_order_choices"], dtype=np.int64
    )
    poses[FIRST_ORDER_METHOD] = _pose_from_choices(
        prediction, names, "first_order_choices"
    )
    return poses, choices


def _bbox_sequence_metrics(
    prediction_pose: np.ndarray,
    gt_xy: np.ndarray,
    gt_vis: np.ndarray,
    bbox_xyxy: np.ndarray,
    sizes: np.ndarray,
    *,
    raw_pose: np.ndarray | None = None,
    choices: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Score one sequence using visible, in-frame joints / GT-box diagonal.

    PCK denominators include all eligible GT points, so missing predictions
    count as incorrect. Mean error is measured on detected eligible points
    and is accompanied by prediction coverage.
    """
    pose = np.asarray(prediction_pose, dtype=float)
    raw = np.asarray(raw_pose if raw_pose is not None else pose, dtype=float)
    choice = (
        np.zeros(pose.shape[:2], dtype=np.int64)
        if choices is None
        else np.asarray(choices, dtype=np.int64)
    )
    gt = np.asarray(gt_xy, dtype=float)
    visible = np.asarray(gt_vis, dtype=bool)
    boxes = np.asarray(bbox_xyxy, dtype=float)
    frame_sizes = np.asarray(sizes, dtype=float)

    if gt.ndim != 3 or gt.shape[-1] != 2 or pose.shape != gt.shape or raw.shape != gt.shape:
        raise ValueError("Prediction and GT arrays must have matching [T,J,2] shapes.")
    n_frames, n_joints, _ = gt.shape
    if visible.shape != (n_frames, n_joints):
        raise ValueError("GT visibility shape does not match GT pose.")
    if boxes.shape != (n_frames, 4):
        raise ValueError("Bounding-box array must have shape [T,4].")
    if frame_sizes.shape != (n_frames, 2):
        raise ValueError("Frame sizes must have shape [T,2].")
    if choice.shape != (n_frames, n_joints):
        raise ValueError("Candidate choice array must have shape [T,J].")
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
    n_valid_frames = int(bbox_frame_valid.sum())

    pred_finite = np.isfinite(pose).all(axis=-1)
    raw_finite = np.isfinite(raw).all(axis=-1)
    detected = valid_gt & pred_finite
    n_detected = int(detected.sum())
    coverage = float(n_detected / n_gt) if n_gt else float("nan")

    scale = np.broadcast_to(bbox_diagonal[:, None], (n_frames, n_joints))
    distances = np.linalg.norm(pose - gt, axis=-1)
    normalized_error = distances / np.maximum(scale, 1e-9)

    def pck(threshold: float) -> float:
        correct = (
            valid_gt
            & pred_finite
            & np.isfinite(normalized_error)
            & (normalized_error <= threshold)
        )
        # The denominator includes missing predictions by design.
        return float(correct.sum() / n_gt) if n_gt else float("nan")

    raw_distances = np.linalg.norm(raw - gt, axis=-1)
    raw_error = raw_distances / np.maximum(scale, 1e-9)
    raw_correct = (
        valid_gt
        & raw_finite
        & np.isfinite(raw_error)
        & (raw_error <= 0.20)
    )
    harmed = raw_correct & (
        ~pred_finite
        | ~np.isfinite(normalized_error)
        | (normalized_error > 0.20)
    )

    both_finite = raw_finite & pred_finite
    coordinate_changed = (
        both_finite
        & (np.linalg.norm(pose - raw, axis=-1) > 1e-9)
    )
    output_changed = valid_gt & (
        (raw_finite != pred_finite) | coordinate_changed
    )

    return {
        "n_bbox_valid_frames": n_valid_frames,
        "n_bbox_gt_points": n_gt,
        "n_bbox_detected_points": n_detected,
        "pck_bbox_diag_0.10": pck(0.10),
        "pck_bbox_diag_0.20": pck(0.20),
        "pck_bbox_diag_0.30": pck(0.30),
        "mean_error_bbox_diag_norm": (
            float(normalized_error[detected].mean()) if detected.any() else float("nan")
        ),
        "coverage_bbox": coverage,
        "false_correction_rate_bbox_0.20": (
            float(harmed.sum() / raw_correct.sum()) if raw_correct.any() else float("nan")
        ),
        "non_raw_candidate_selection_fraction": (
            float((choice[valid_gt] != 0).mean()) if n_gt else float("nan")
        ),
        "selected_output_changed_fraction": (
            float(output_changed.sum() / n_gt) if n_gt else float("nan")
        ),
    }


def run_supplementary_bbox_evaluation(args: argparse.Namespace) -> int:
    started = time.time()
    fit_dir = args.fit_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    out_dir = args.out.resolve()

    # Keep supplementary artifacts completely separate from the frozen primary outputs.
    if out_dir == fit_dir or fit_dir in out_dir.parents:
        raise ValueError(
            "Supplementary output must be outside outputs/final_official_evaluation."
        )
    if out_dir.exists():
        raise FileExistsError(
            f"Supplementary output directory already exists: {out_dir}. "
            "Choose a new --out path; this script will not overwrite results."
        )

    fit_meta_path = fit_dir / "final_fit_metadata.json"
    inference_meta_path = fit_dir / "official_test_inference_metadata.json"
    score_meta_path = fit_dir / "official_test_scoring_metadata.json"
    for path in (fit_meta_path, inference_meta_path, score_meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen metadata is missing: {path}")

    fit_metadata = json.loads(fit_meta_path.read_text(encoding="utf-8"))
    inference_metadata = json.loads(inference_meta_path.read_text(encoding="utf-8"))
    score_metadata = json.loads(score_meta_path.read_text(encoding="utf-8"))
    if not inference_metadata.get("complete", False):
        raise RuntimeError("Frozen official test inference is incomplete.")
    if inference_metadata.get("test_ground_truth_opened") is not False:
        raise ValueError("Inference metadata does not certify label-isolated inference.")
    fingerprint = fit_metadata.get("fit_fingerprint")
    if inference_metadata.get("fit_fingerprint") != fingerprint:
        raise ValueError("Frozen inference and fitted model fingerprints do not match.")
    if score_metadata.get("fit_fingerprint") != fingerprint:
        raise ValueError("Completed official scoring metadata does not match the frozen fit.")
    if score_metadata.get("protocol") != "single frozen official Penn Action test scoring pass":
        raise ValueError("An already-completed single official scoring pass is required.")
    if str(dataset_root) != fit_metadata["dataset_root"]:
        raise ValueError("Dataset root differs from the frozen fit metadata.")

    names = list(fit_metadata["candidate_order"])
    if names != list(DEFAULT_CANDIDATES):
        raise ValueError(f"Unexpected frozen candidate order: {names}")
    conditions = list(inference_metadata["conditions"])
    test_ids = list(inference_metadata["test_sequences"])
    frame_counts = {
        str(key): int(value)
        for key, value in inference_metadata[
            "test_frame_counts_from_frame_directories"
        ].items()
    }
    if len(test_ids) != 1068 or len(set(test_ids)) != len(test_ids):
        raise ValueError(f"Expected 1,068 unique official test sequences; found {len(test_ids)}")
    prediction_dir = fit_dir / "official_test_predictions"
    if not prediction_dir.is_dir():
        raise FileNotFoundError(f"Frozen predictions not found: {prediction_dir}")

    detail_rows: list[dict[str, Any]] = []
    bbox_issues: list[dict[str, Any]] = []
    action_by_sequence: dict[str, str] = {}
    prediction_files_validated = 0
    print(
        f"Supplementary bbox-diagonal evaluation: {len(test_ids)} frozen test sequences "
        f"x {len(conditions)} conditions. No fitting or inference will run.",
        flush=True,
    )

    for seq_idx, sequence in enumerate(test_ids, start=1):
        gt_data = _load_test_ground_truth(
            dataset_root, sequence, frame_counts[sequence]
        )
        action = str(gt_data["action"])
        action_by_sequence[sequence] = action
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
            prediction_files_validated += 1
            if len(prediction["sizes"]) != frame_counts[sequence]:
                raise ValueError(
                    f"Prediction frame count mismatch for {sequence}/{condition}."
                )

            poses, choices = _build_methods(prediction, names)
            raw_pose = np.asarray(prediction["candidate__raw"], dtype=float)
            for method, pose in poses.items():
                metrics = _bbox_sequence_metrics(
                    pose,
                    gt_data["gt_xy"],
                    gt_data["gt_vis"],
                    gt_data["bbox_xyxy"],
                    prediction["sizes"],
                    raw_pose=raw_pose,
                    choices=choices[method],
                )
                detail_rows.append({
                    "sequence": sequence,
                    "action": action,
                    "official_split": "test",
                    "condition": condition,
                    "method": method,
                    "n_frames": frame_counts[sequence],
                    "bbox_annotation_status": bbox_info.get("status", "complete"),
                    **metrics,
                })

        if seq_idx % 100 == 0 or seq_idx == len(test_ids):
            print(
                f"[{seq_idx}/{len(test_ids)}] sequences processed; "
                f"{prediction_files_validated} frozen prediction files validated.",
                flush=True,
            )

    expected_prediction_files = len(test_ids) * len(conditions)
    if prediction_files_validated != expected_prediction_files:
        raise RuntimeError(
            f"Validated {prediction_files_validated} prediction files; "
            f"expected {expected_prediction_files}."
        )

    detail = pd.DataFrame(detail_rows)
    summary = detail.groupby(["condition", "method"], as_index=False).agg(
        n_sequences=("sequence", "nunique"),
        n_scoreable_sequences=("pck_bbox_diag_0.20", "count"),
        n_bbox_valid_frames=("n_bbox_valid_frames", "sum"),
        n_bbox_gt_points=("n_bbox_gt_points", "sum"),
        n_bbox_detected_points=("n_bbox_detected_points", "sum"),
        pck_bbox_diag_010_mean=("pck_bbox_diag_0.10", "mean"),
        pck_bbox_diag_020_mean=("pck_bbox_diag_0.20", "mean"),
        pck_bbox_diag_030_mean=("pck_bbox_diag_0.30", "mean"),
        mean_error_bbox_diag_norm_mean=("mean_error_bbox_diag_norm", "mean"),
        coverage_bbox_mean=("coverage_bbox", "mean"),
        false_correction_rate_bbox_020_mean=("false_correction_rate_bbox_0.20", "mean"),
        non_raw_candidate_selection_fraction_mean=("non_raw_candidate_selection_fraction", "mean"),
        selected_output_changed_fraction_mean=("selected_output_changed_fraction", "mean"),
    )
    action_summary = detail.groupby(
        ["condition", "action", "method"], as_index=False
    ).agg(
        n_sequences=("sequence", "nunique"),
        n_scoreable_sequences=("pck_bbox_diag_0.20", "count"),
        n_bbox_gt_points=("n_bbox_gt_points", "sum"),
        pck_bbox_diag_020_mean=("pck_bbox_diag_0.20", "mean"),
        mean_error_bbox_diag_norm_mean=("mean_error_bbox_diag_norm", "mean"),
        coverage_bbox_mean=("coverage_bbox", "mean"),
        false_correction_rate_bbox_020_mean=("false_correction_rate_bbox_0.20", "mean"),
    )

    # Scoreability is method-independent; derive one action-level coverage table.
    action_coverage = (
        detail[detail["method"] == "fixed_raw"]
        .groupby(["condition", "action"], as_index=False)
        .agg(
            n_test_sequences=("sequence", "nunique"),
            n_bbox_scoreable_sequences=("pck_bbox_diag_0.20", "count"),
        )
    )
    action_coverage["bbox_scoreability_percent"] = (
        100.0 * action_coverage["n_bbox_scoreable_sequences"]
        / action_coverage["n_test_sequences"]
    )

    # Paired sequence comparisons: every fixed repair/selector against raw,
    # plus the first-order route against its spatial-only counterpart.
    comparisons = [
        ("spatial_only_fixed_margin_0.01", "fixed_raw"),
        ("nested_first_order_constant", SPATIAL_METHOD),
        ("fixed_linear_interpolation", "fixed_raw"),
        ("fixed_linear_missing_only", "fixed_raw"),
        ("fixed_confidence_aware", "fixed_raw"),
        ("fixed_one_euro", "fixed_raw"),
        ("fixed_savgol", "fixed_raw"),
    ]
    paired_rows: list[dict[str, Any]] = []
    indexed = detail.set_index(["condition", "sequence", "method"])
    for condition in conditions:
        for method, baseline in comparisons:
            for metric in BBOX_METRICS:
                for sequence in test_ids:
                    try:
                        candidate_value = float(
                            indexed.loc[(condition, sequence, method), metric]
                        )
                        baseline_value = float(
                            indexed.loc[(condition, sequence, baseline), metric]
                        )
                    except KeyError:
                        continue
                    if np.isfinite(candidate_value) and np.isfinite(baseline_value):
                        paired_rows.append({
                            "condition": condition,
                            "sequence": sequence,
                            "action": action_by_sequence[sequence],
                            "comparison": f"{method}_minus_{baseline}",
                            "metric": metric,
                            "delta": candidate_value - baseline_value,
                        })
    paired = pd.DataFrame(paired_rows)
    rng = np.random.default_rng(args.seed)
    paired_summary_rows: list[dict[str, Any]] = []
    for (condition, comparison, metric), group in paired.groupby(
        ["condition", "comparison", "metric"]
    ):
        values = group["delta"].to_numpy(dtype=float)
        ci_low, ci_high = _paired_ci(values, rng, args.bootstrap_samples)
        paired_summary_rows.append({
            "condition": condition,
            "comparison": comparison,
            "metric": metric,
            "n_paired_sequences": int(len(values)),
            "delta_mean": float(values.mean()) if len(values) else float("nan"),
            "delta_ci95_low": ci_low,
            "delta_ci95_high": ci_high,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_unit": "sequence",
            "interval": "two-sided percentile 95% CI; unadjusted for multiple comparisons",
        })
    paired_summary = pd.DataFrame(paired_summary_rows)

    out_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "sequence_metrics": "bbox_sequence_metrics.csv",
        "condition_summary": "bbox_condition_summary.csv",
        "action_summary": "bbox_action_summary.csv",
        "action_scoreability": "bbox_action_scoreability.csv",
        "paired_sequence_deltas": "bbox_paired_by_sequence.csv",
        "paired_bootstrap_summary": "bbox_paired_bootstrap_summary.csv",
    }
    detail.to_csv(out_dir / outputs["sequence_metrics"], index=False)
    summary.to_csv(out_dir / outputs["condition_summary"], index=False)
    action_summary.to_csv(out_dir / outputs["action_summary"], index=False)
    action_coverage.to_csv(out_dir / outputs["action_scoreability"], index=False)
    paired.to_csv(out_dir / outputs["paired_sequence_deltas"], index=False)
    paired_summary.to_csv(out_dir / outputs["paired_bootstrap_summary"], index=False)

    scoreable_sequences = sorted(
        detail.loc[
            (detail["method"] == "fixed_raw") & (detail["n_bbox_gt_points"] > 0),
            "sequence",
        ].astype(str).unique()
    )
    metadata = {
        "protocol": "post-hoc supplementary bounding-box-diagonal spatial evaluation",
        "protocol_version": 2,
        "fit_fingerprint": fingerprint,
        "official_scoring_metadata_sha256": _sha256_file(score_meta_path),
        "n_test_sequences": len(test_ids),
        "n_sequences_with_any_bbox_scoreable_points": len(scoreable_sequences),
        "conditions": conditions,
        "methods_scored": list(detail["method"].drop_duplicates()),
        "prediction_files_validated": prediction_files_validated,
        "expected_prediction_files": expected_prediction_files,
        "bbox_annotation_issues": bbox_issues,
        "normalization": "per-frame bounding-box diagonal sqrt((x2-x1)^2 + (y2-y1)^2)",
        "ground_truth_eligibility": (
            "selected Penn Action joints must be visible and in-image; the frame "
            "bounding box must be finite and have positive width and height"
        ),
        "pck_thresholds": [0.10, 0.20, 0.30],
        "pck_denominator": (
            "all valid visible/in-image GT points on frames with a valid box; "
            "missing predictions count as PCK failures"
        ),
        "mean_error_denominator": (
            "valid GT points with finite predictions; reported alongside coverage"
        ),
        "false_correction_definition": (
            "fraction of raw predictions correct at bbox PCK@0.20 that become "
            "incorrect or missing under the evaluated method"
        ),
        "selection_fraction_definition": (
            "fraction of valid GT points assigned a non-raw candidate index"
        ),
        "output_changed_fraction_definition": (
            "fraction of valid GT points where the selected output differs from "
            "raw by more than 1e-9 pixels or its finite/missing status changes"
        ),
        "aggregation": "unweighted sequence-macro means; action summaries also provided",
        "paired_comparisons": comparisons,
        "paired_bootstrap": {
            "samples": args.bootstrap_samples,
            "unit": "sequence",
            "interval": "two-sided percentile 95% CI",
            "multiple_comparison_adjustment": "none",
            "seed": args.seed,
        },
        "test_annotations_used_for": (
            "post-hoc metric computation only; no model fitting, candidate generation, "
            "parameter selection, or tuning"
        ),
        "official_test_outputs_modified": False,
        "limitations": [
            "This supplementary analysis does not replace the frozen torso-normalized evaluation.",
            "Bounding-box-diagonal PCK is a different metric and is not directly interchangeable with torso-normalized PCK.",
            "The analysis uses the same official test annotations and is not independent external validation.",
            "Bounding-box scale depends on annotation quality and box tightness.",
            "Paired bootstrap intervals are unadjusted for multiple comparisons.",
            "Penn Action annotations are evaluation labels, not biomechanical ground truth.",
        ],
        "outputs": outputs,
        "runtime_seconds": round(time.time() - started, 2),
    }
    (out_dir / "bbox_evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== Bounding-box condition summary (sequence macro) ===")
    print(summary.round(5).to_string(index=False))
    print("\n=== Action-wise bounding-box scoreability ===")
    print(action_coverage.to_string(index=False))
    print("\n=== Paired sequence-bootstrap comparisons ===")
    print(paired_summary.round(5).to_string(index=False))
    print(f"\nSupplementary results saved to: {out_dir}")
    print("Frozen official torso-normalized test outputs were not modified.")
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
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/supplementary_bbox_evaluation"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261225)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be >=100")
    return run_supplementary_bbox_evaluation(args)


if __name__ == "__main__":
    raise SystemExit(main())
