#!/usr/bin/env python3
"""External validation of the frozen FrameTrust pairwise selector on Sub-JHMDB.

The selector is fitted once per corruption condition using all scoreable
training sequences from the already completed Penn Action training-only cache.
No Sub-JHMDB labels are used for fitting, calibration, threshold selection, or
feature construction. Sub-JHMDB labels are read only for final scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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

import evaluate_pairwise_benefit as pairwise  # noqa: E402
import evaluate_pairwise_leave_one_action_out as loao  # noqa: E402
from frametrust.selective import (  # noqa: E402
    DEFAULT_CANDIDATES,
    build_selective_features,
    candidate_error_targets,
)
from penn_action_development import (  # noqa: E402
    CONDITIONS,
    corrupt_image,
    ground_truth_masks_and_scales,
)
from sub_jhmdb_dataset import (  # noqa: E402
    MEDIAPIPE_TO_FRAMETRUST,
    MEDIAPIPE_TO_FRAMETRUST_SWAPPED,
    SubJHMDBSequence,
    load_sub_jhmdb_split,
)

SELECTOR_NAME = "pairwise_benefit_selective"
METRIC_NAMES = (
    "pck_0.20",
    "mean_error_clipped",
    "coverage",
    "false_correction_rate",
    "repair_fraction",
    "beneficial_fraction_among_repairs",
    "harmful_fraction_among_repairs",
    "mean_actual_gain_vs_raw",
    "pck_bbox_0.20",
    "mean_error_bbox_norm",
    "coverage_bbox",
)


def _threshold_from_text(text: str, key: str) -> float:
    token = str(text).split(">=", 1)[1].strip().split()[0].rstrip(",.;)") if ">=" in str(text) else ""
    if not token:
        raise ValueError(f"Cannot recover frozen {key} threshold from source metadata: {text!r}")
    try:
        return float(token)
    except ValueError as exc:
        raise ValueError(f"Invalid frozen {key} threshold: {text!r}") from exc


def load_frozen_penn_models(
    run_dir: Path,
    source_metadata: Path | None,
    conditions_requested: list[str],
    seed: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fit Penn-only models from validated existing caches; never run Penn inference."""
    cache, sequences, source_conditions, candidate_names, _, source_meta = (
        loao.load_completed_pairwise_cache(run_dir, source_metadata)
    )
    if source_conditions != list(CONDITIONS):
        raise ValueError(f"Expected all five source conditions, found {source_conditions}.")
    if candidate_names != list(DEFAULT_CANDIDATES):
        raise ValueError(f"Unexpected candidate order in Penn cache: {candidate_names}")
    if source_meta.get("official_test_split_opened") is not False:
        raise ValueError("Penn source metadata does not certify that its official test split stayed closed.")

    model_cfg = source_meta.get("model", {})
    target_cfg = source_meta.get("target_definitions", {})
    decision_cfg = source_meta.get("primary_decision_rule", {})
    settings = source_meta.get("inference_settings_for_new_sequences", {})
    max_points = int(model_cfg.get("max_training_points_per_sequence", 0))
    l2 = float(model_cfg.get("l2", -1.0))
    if max_points < 100 or l2 < 0:
        raise ValueError("Invalid or missing frozen Penn training settings.")
    benefit_delta = _threshold_from_text(target_cfg.get("benefit", ""), "benefit")
    harm_delta = _threshold_from_text(target_cfg.get("harm", ""), "harm")
    benefit_threshold = float(decision_cfg.get("benefit_probability_threshold", -1.0))
    maximum_harm = float(decision_cfg.get("maximum_harm_probability", -1.0))
    harm_cost = float(decision_cfg.get("harm_cost", -1.0))
    if not (0 <= benefit_threshold <= 1 and 0 <= maximum_harm <= 1 and harm_cost >= 0):
        raise ValueError("Invalid frozen pairwise decision rule.")

    expected_settings = {
        "confidence_threshold", "gap_every", "fps", "one_euro_min_cutoff",
        "one_euro_beta", "one_euro_derivative_cutoff", "savgol_window",
        "savgol_polyorder",
    }
    missing_settings = expected_settings - set(settings)
    if missing_settings:
        raise ValueError(f"Penn source metadata lacks inference settings: {sorted(missing_settings)}")
    for key in expected_settings:
        if key not in settings:
            raise ValueError(f"Missing inference setting {key}.")

    models: dict[str, dict[str, Any]] = {}
    fit_rows: list[dict[str, Any]] = []
    training_sequence_counts: dict[str, int] = {}
    for condition_index, condition in enumerate(conditions_requested):
        x, y, weights = pairwise._sequence_balanced_training_data(
            cache,
            sequences,
            condition,
            benefit_delta,
            harm_delta,
            max_points,
            seed + 1009 * condition_index,
        )
        training_sequence_counts[condition] = sum(
            bool(cache[(sequence, condition)]["scoreable"].any())
            for sequence in sequences
        )
        model = pairwise.fit_multilabel_logistic(x, y, weights, l2=l2)
        if not model["converged"]:
            raise RuntimeError(
                f"Final Penn-only model did not converge for {condition}: {model['message']}"
            )
        models[condition] = model
        fit_rows.append({
            "condition": condition,
            "n_training_sequences": training_sequence_counts[condition],
            "n_training_rows": int(model["n_training_rows"]),
            "n_features": int(model["coefficients"].shape[0] - 1),
            "n_outputs": int(model["coefficients"].shape[1]),
            "l2": l2,
            "iterations": int(model["iterations"]),
            "converged": bool(model["converged"]),
            "objective": float(model["objective"]),
        })

    config = {
        "training_dataset": "Penn Action official training split only",
        "training_sequences": sequences,
        "source_run_dir": str(run_dir.resolve()),
        "source_metadata_path": str(source_meta.get("base_source_metadata", "")),
        "source_cache_signature": source_meta.get("base_source_cache_signature"),
        "source_pairwise_run_metadata": str((run_dir / "run_metadata.json").resolve()),
        "conditions": conditions_requested,
        "candidate_order": candidate_names,
        "benefit_delta": benefit_delta,
        "harm_delta": harm_delta,
        "pck_threshold_for_harm": 0.20,
        "benefit_probability_threshold": benefit_threshold,
        "maximum_harm_probability": maximum_harm,
        "harm_cost": harm_cost,
        "max_training_points_per_sequence": max_points,
        "l2": l2,
        "inference_settings": settings,
        "penn_official_test_split_opened": False,
    }
    config["fit_diagnostics"] = fit_rows
    config["n_training_sequences_by_condition"] = training_sequence_counts
    return models, config


def extract_sub_jhmdb_predictions(
    sequence: SubJHMDBSequence,
    condition: str,
    mp_pose_module: Any,
    gap_every: int,
    mediapipe_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the same CPU MediaPipe Pose configuration and condition transforms."""
    import cv2

    n_frames = len(sequence.frame_paths)
    n_joints = len(mediapipe_indices)
    raw = np.full((n_frames, n_joints, 2), np.nan, dtype=float)
    confidence = np.zeros((n_frames, n_joints), dtype=float)
    sizes = np.zeros((n_frames, 2), dtype=np.int32)

    with mp_pose_module.Pose(
        static_image_mode=False,
        model_complexity=0,
        enable_segmentation=False,
        smooth_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        for frame_index, frame_path in enumerate(sequence.frame_paths):
            image = cv2.imread(str(frame_path))
            if image is None:
                raise RuntimeError(f"Cannot read Sub-JHMDB frame: {frame_path}")
            height, width = image.shape[:2]
            expected_width, expected_height = sequence.image_sizes[frame_index]
            if (width, height) != (int(expected_width), int(expected_height)):
                raise ValueError(
                    f"Image/annotation dimensions differ for {frame_path}: "
                    f"image={(width, height)}, annotation={(expected_width, expected_height)}."
                )
            sizes[frame_index] = (width, height)

            if (
                condition == "missing_pose_observations"
                and frame_index > 0
                and frame_index % gap_every == 0
            ):
                continue

            input_image = corrupt_image(image, condition)
            result = pose.process(cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB))
            if not result.pose_landmarks:
                continue
            landmarks = result.pose_landmarks.landmark
            for joint_index, mp_index in enumerate(mediapipe_indices):
                point = landmarks[int(mp_index)]
                raw[frame_index, joint_index, 0] = float(point.x) * width
                raw[frame_index, joint_index, 1] = float(point.y) * height
                confidence[frame_index, joint_index] = float(point.visibility)

            if (frame_index + 1) % 100 == 0 or frame_index + 1 == n_frames:
                print(
                    f"    {sequence.sequence_id}/{condition}: "
                    f"{frame_index + 1}/{n_frames} frames",
                    flush=True,
                )
    return raw, confidence, sizes


def _cache_path(cache_dir: Path, sequence_id: str, condition: str) -> Path:
    digest = hashlib.sha1(sequence_id.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{digest}_{condition}.npz"


def load_or_extract_predictions(
    sequence: SubJHMDBSequence,
    condition: str,
    cache_dir: Path,
    mp_pose_module: Any,
    gap_every: int,
    mediapipe_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    path = _cache_path(cache_dir, sequence.sequence_id, condition)
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["sequence_id"].item()) != sequence.sequence_id:
                raise ValueError(f"Sequence ID mismatch in cached predictions: {path}")
            if str(saved["condition"].item()) != condition:
                raise ValueError(f"Condition mismatch in cached predictions: {path}")
            if not np.array_equal(saved["mediapipe_indices"], mediapipe_indices):
                raise ValueError(f"Landmark mapping mismatch in cached predictions: {path}")
            raw = saved["raw"].astype(float, copy=True)
            confidence = saved["confidence"].astype(float, copy=True)
            sizes = saved["sizes"].astype(np.int32, copy=True)
        expected = (len(sequence.frame_paths), 12)
        if raw.shape != (*expected, 2) or confidence.shape != expected or sizes.shape != (expected[0], 2):
            raise ValueError(f"Invalid prediction cache shapes in {path}.")
        if not np.isfinite(confidence).all() or not np.isfinite(sizes).all():
            raise ValueError(f"Non-finite confidence or image sizes in {path}.")
        return raw, confidence, sizes, "reused_cache"

    raw, confidence, sizes = extract_sub_jhmdb_predictions(
        sequence, condition, mp_pose_module, gap_every, mediapipe_indices
    )
    np.savez_compressed(
        path,
        sequence_id=np.asarray(sequence.sequence_id),
        condition=np.asarray(condition),
        mediapipe_indices=np.asarray(mediapipe_indices, dtype=np.int64),
        raw=raw.astype(np.float32),
        confidence=confidence.astype(np.float32),
        sizes=sizes.astype(np.int32),
    )
    return raw, confidence, sizes, "new_inference"


def _build_selector_metrics(
    sequence: SubJHMDBSequence,
    condition: str,
    raw: np.ndarray,
    confidence: np.ndarray,
    sizes: np.ndarray,
    model: dict[str, Any],
    settings: dict[str, Any],
    thresholds: dict[str, float],
    candidate_names: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = pairwise._build_candidate_outputs(
        raw,
        confidence,
        sizes,
        float(settings["confidence_threshold"]),
        float(settings["fps"]),
        int(settings["gap_every"]),
        float(settings["one_euro_min_cutoff"]),
        float(settings["one_euro_beta"]),
        float(settings["one_euro_derivative_cutoff"]),
        int(settings["savgol_window"]),
        int(settings["savgol_polyorder"]),
    )
    features = build_selective_features(
        raw, confidence, sizes, candidates, float(settings["confidence_threshold"])
    )
    probability = pairwise.predict_multilabel_logistic(model, features)
    expected_shape = (*raw.shape[:2], (len(candidate_names) - 1) * 2)
    if probability.shape != expected_shape:
        raise ValueError(
            f"Penn model output shape {probability.shape} != expected {expected_shape}."
        )
    probability = probability.reshape(*raw.shape[:2], len(candidate_names) - 1, 2)
    choices = pairwise.choose_pairwise_repairs(
        probability[..., 0],
        probability[..., 1],
        float(thresholds["benefit_probability_threshold"]),
        float(thresholds["maximum_harm_probability"]),
        float(thresholds["harm_cost"]),
    )

    masks = ground_truth_masks_and_scales(
        sequence.gt_xy, sequence.gt_vis, sequence.bbox_xyxy, sizes
    )
    errors, scoreable = candidate_error_targets(
        candidates,
        sequence.gt_xy,
        masks["valid_gt"],
        masks["torso_scale"],
        candidate_names,
    )
    candidate_finite = np.stack(
        [np.isfinite(candidates[name]).all(axis=-1) for name in candidate_names],
        axis=-1,
    )

    # Secondary Sub-JHMDB-style normalization: max side of the annotated
    # person bounding box. The score remains restricted to FrameTrust's
    # 12 shared joints, so it is not the official 15-joint benchmark score.
    bbox_width = sequence.bbox_xyxy[:, 2] - sequence.bbox_xyxy[:, 0]
    bbox_height = sequence.bbox_xyxy[:, 3] - sequence.bbox_xyxy[:, 1]
    bbox_scale = np.maximum(bbox_width, bbox_height)
    bbox_scoreable_seed = masks["valid_gt_any_scale"] & (
        np.isfinite(bbox_scale[:, None]) & (bbox_scale[:, None] > 1e-6)
    )
    bbox_errors, bbox_scoreable = candidate_error_targets(
        candidates,
        sequence.gt_xy,
        bbox_scoreable_seed,
        bbox_scale,
        candidate_names,
    )

    visible_count = int((sequence.gt_vis & masks["valid_gt_any_scale"]).sum())
    rows: list[dict[str, Any]] = []
    for method_index, method in enumerate(candidate_names):
        fixed_choices = np.full(scoreable.shape, method_index, dtype=np.int64)
        metrics = pairwise.score_choices(
            errors,
            candidate_finite,
            scoreable,
            fixed_choices,
            float(thresholds["benefit_delta"]),
            float(thresholds["harm_delta"]),
        )
        bbox_metrics = pairwise.score_choices(
            bbox_errors,
            candidate_finite,
            bbox_scoreable,
            fixed_choices,
            float(thresholds["benefit_delta"]),
            float(thresholds["harm_delta"]),
        )
        rows.append({
            "sequence": sequence.sequence_id,
            "action": sequence.action,
            "condition": condition,
            "method": method,
            "n_frames": len(sequence.frame_paths),
            "n_scoreable_points": int(scoreable.sum()),
            "n_bbox_scoreable_points": int(bbox_scoreable.sum()),
            "n_visible_annotated_points": visible_count,
            "n_frames_with_torso_scale": int(np.isfinite(masks["torso_scale"]).sum()),
            "pck_bbox_0.20": bbox_metrics["pck_0.20"],
            "mean_error_bbox_norm": bbox_metrics["mean_error_clipped"],
            "coverage_bbox": bbox_metrics["coverage"],
            **metrics,
        })

    selected_metrics = pairwise.score_choices(
        errors,
        candidate_finite,
        scoreable,
        choices,
        float(thresholds["benefit_delta"]),
        float(thresholds["harm_delta"]),
    )
    selected_bbox_metrics = pairwise.score_choices(
        bbox_errors,
        candidate_finite,
        bbox_scoreable,
        choices,
        float(thresholds["benefit_delta"]),
        float(thresholds["harm_delta"]),
    )
    rows.append({
        "sequence": sequence.sequence_id,
        "action": sequence.action,
        "condition": condition,
        "method": SELECTOR_NAME,
        "n_frames": len(sequence.frame_paths),
        "n_scoreable_points": int(scoreable.sum()),
        "n_bbox_scoreable_points": int(bbox_scoreable.sum()),
        "n_visible_annotated_points": visible_count,
        "n_frames_with_torso_scale": int(np.isfinite(masks["torso_scale"]).sum()),
        "pck_bbox_0.20": selected_bbox_metrics["pck_0.20"],
        "mean_error_bbox_norm": selected_bbox_metrics["mean_error_clipped"],
        "coverage_bbox": selected_bbox_metrics["coverage"],
        **selected_metrics,
    })
    extras = {
        "scoreable_points": int(scoreable.sum()),
        "bbox_scoreable_points": int(bbox_scoreable.sum()),
        "scoreable_frames": int(np.isfinite(masks["torso_scale"]).sum()),
        "selector_repaired_points": int(((choices != 0) & scoreable).sum()),
    }
    return rows, extras

def _summarize_and_compare(
    detail: pd.DataFrame,
    bootstrap_samples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    condition_summary = detail.groupby(
        ["condition", "method"], as_index=False
    ).agg(
        n_sequences=("sequence", "nunique"),
        **{f"{metric}_sequence_macro": (metric, "mean") for metric in METRIC_NAMES},
    )
    paired_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for condition in sorted(detail["condition"].unique()):
        subset = detail[detail["condition"] == condition]
        for baseline in DEFAULT_CANDIDATES:
            for metric in METRIC_NAMES:
                wide = subset.pivot(index="sequence", columns="method", values=metric)
                if SELECTOR_NAME not in wide.columns or baseline not in wide.columns:
                    continue
                paired = wide[[SELECTOR_NAME, baseline]].dropna()
                if paired.empty:
                    continue
                delta = (paired[SELECTOR_NAME] - paired[baseline]).to_numpy(dtype=float)
                low, high = pairwise._bootstrap_mean_ci(delta, rng, bootstrap_samples)
                paired_rows.append({
                    "condition": condition,
                    "comparison": f"{SELECTOR_NAME}_minus_{baseline}",
                    "baseline": baseline,
                    "metric": metric,
                    "n_paired_sequences": len(delta),
                    "delta_sequence_macro": float(delta.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_samples": bootstrap_samples,
                    "bootstrap_unit": "sequence",
                    "multiplicity_adjustment": "none",
                })
    return condition_summary, pd.DataFrame(paired_rows)


def _save_models(models: dict[str, dict[str, Any]], model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for condition, model in models.items():
        np.savez_compressed(
            model_dir / f"{condition}.npz",
            mean=np.asarray(model["mean"]),
            std=np.asarray(model["std"]),
            coefficients=np.asarray(model["coefficients"]),
            prevalence=np.asarray(model["prevalence"]),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/external/Sub_JHMDB"))
    parser.add_argument("--images-root", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--split-id", type=int, default=1)
    parser.add_argument(
        "--mediapipe-mapping", choices=("direct", "swapped"), default=None,
        help="Set only after checking the Sub-JHMDB train-split mapping audit.",
    )
    parser.add_argument("--subset", choices=("train", "test"), default="test")
    parser.add_argument(
        "--source-run-dir",
        type=Path,
        default=Path("outputs/pairwise_benefit_crossfit"),
        help="Completed Penn Action training-only pairwise cache directory.",
    )
    parser.add_argument("--source-metadata", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/sub_jhmdb_external_validation"))
    parser.add_argument("--max-sequences", type=int, default=None, help="Round-robin smoke-test limit.")
    parser.add_argument("--conditions", type=str, default=",".join(CONDITIONS))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="Allow a limited debug scoring run on the Sub-JHMDB train split only.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    conditions = [value.strip() for value in args.conditions.split(",") if value.strip()]
    if not conditions or len(set(conditions)) != len(conditions):
        parser.error("--conditions must contain unique condition names.")
    if set(conditions) - set(CONDITIONS):
        parser.error(f"Unknown conditions: {sorted(set(conditions) - set(CONDITIONS))}")
    if args.split_id not in (1, 2, 3):
        parser.error("--split-id must be 1, 2, or 3.")
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be >=100.")
    if args.max_sequences is not None and args.max_sequences < 1:
        parser.error("--max-sequences must be positive.")

    dataset_root = args.dataset_root.expanduser().resolve()
    sequences = load_sub_jhmdb_split(
        dataset_root,
        split_id=args.split_id,
        subset=args.subset,
        images_root=args.images_root,
        annotation_file=args.annotations,
        max_sequences=args.max_sequences,
    )
    n_frames = sum(len(sequence.frame_paths) for sequence in sequences)
    action_counts: dict[str, int] = {}
    for sequence in sequences:
        action_counts[sequence.action] = action_counts.get(sequence.action, 0) + 1
    print(
        f"Sub-JHMDB split {args.split_id} {args.subset}: "
        f"{len(sequences)} sequences, {n_frames} annotated frames, "
        f"{len(action_counts)} actions.",
        flush=True,
    )
    print("Sequences per action:", json.dumps(action_counts, sort_keys=True), flush=True)

    if args.preflight_only:
        print("Preflight passed: every annotation frame resolves to an image; no inference was run.")
        return 0

    if args.smoke_only:
        if args.subset != "train" or args.max_sequences is None:
            raise ValueError("--smoke-only requires --subset train and --max-sequences.")
    else:
        if args.subset != "test":
            raise ValueError("Final external validation is locked to the Sub-JHMDB test split.")
        if args.max_sequences is not None:
            raise ValueError(
                "Partial test-split runs are not allowed. Use --subset train --smoke-only for debugging."
            )

    if args.mediapipe_mapping is None:
        raise ValueError("Run scripts/audit_sub_jhmdb_mapping.py on the Sub-JHMDB train split, then pass --mediapipe-mapping direct or swapped.")
    if args.mediapipe_mapping == "direct":
        mediapipe_indices = MEDIAPIPE_TO_FRAMETRUST
    else:
        mediapipe_indices = MEDIAPIPE_TO_FRAMETRUST_SWAPPED
    source_run_dir = args.source_run_dir.expanduser().resolve()
    source_metadata = args.source_metadata.expanduser().resolve() if args.source_metadata else None
    models, penn_config = load_frozen_penn_models(
        source_run_dir, source_metadata, conditions, args.seed
    )
    settings = penn_config["inference_settings"]
    thresholds = {
        "benefit_delta": penn_config["benefit_delta"],
        "harm_delta": penn_config["harm_delta"],
        "benefit_probability_threshold": penn_config["benefit_probability_threshold"],
        "maximum_harm_probability": penn_config["maximum_harm_probability"],
        "harm_cost": penn_config["harm_cost"],
    }

    config = {
        "dataset": "Sub-JHMDB",
        "split_id": args.split_id,
        "subset": args.subset,
        "annotation_file": str(
            Path(args.annotations).expanduser().resolve()
            if args.annotations else dataset_root / "annotations" / f"Sub{args.split_id}_{args.subset}.json"
        ),
        "images_root": str(args.images_root.expanduser().resolve()) if args.images_root else None,
        "sequence_limit": args.max_sequences,
        "conditions": conditions,
        "mediapipe_mapping": args.mediapipe_mapping,
        "mediapipe_indices": mediapipe_indices.tolist(),
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "penn_model": penn_config,
        "thresholds_frozen_from_penn": thresholds,
        "feature_policy": "image/model outputs only; Sub-JHMDB annotations are not used in features or selector decisions",
        "evaluation_policy": (
            "Sub-JHMDB train labels used only for smoke-check scoring" if args.smoke_only
            else "Sub-JHMDB test labels used only for final scoring"
        ),
    }
    out_dir = args.out.expanduser().resolve()
    metadata_path = out_dir / "run_metadata.json"
    if out_dir.exists():
        if not args.resume:
            raise FileExistsError(
                f"Output directory exists: {out_dir}. Use --resume only for the same frozen configuration."
            )
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Cannot resume without {metadata_path}.")
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("config") != config:
            raise ValueError("Resume configuration differs from the existing run metadata.")
    else:
        if args.resume:
            raise FileNotFoundError(f"--resume requested but output directory does not exist: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=False)

    cache_dir = out_dir / "prediction_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "penn_models"
    _save_models(models, model_dir)
    fit_diagnostics = pd.DataFrame(penn_config["fit_diagnostics"])
    fit_diagnostics.to_csv(out_dir / "penn_model_fit_diagnostics.csv", index=False)

    run_metadata = {
        "status": "running",
        "config": config,
        "n_sequences": len(sequences),
        "n_frames": n_frames,
        "n_actions": len(action_counts),
        "sequence_ids": [sequence.sequence_id for sequence in sequences],
        "actions": action_counts,
        "models_fit": len(models),
        "models_all_converged": all(row["converged"] for row in penn_config["fit_diagnostics"]),
        "run_mode": "smoke_only" if args.smoke_only else "full_external_validation",
        "sub_jhmdb_labels_used_for_smoke_scoring": bool(args.smoke_only),
        "thresholds_tuned_on_sub_jhmdb": False,
        "operating_point_sweep_run": False,
        "sub_jhmdb_used_for_training_or_calibration": False,
        "penn_official_test_split_opened": False,
        "offline_noncausal": True,
        "limitations": [
            "Sub-JHMDB is a different dataset but the same task family; this is cross-dataset transfer, not cross-domain clinical validation.",
            "The Sub-JHMDB subset contains full-body clips and its annotations focus on visible joints; it is not a natural severe-occlusion benchmark.",
            "Blur, low-resolution, rectangular occlusion, and missing observations are controlled synthetic perturbations.",
            "The pairwise selector uses two-sided temporal features and is offline/non-causal.",
            "The JHMDB-to-FrameTrust channel mapping follows published anatomical keypoint names; inspect the mapping overlay before treating numerical results as final.",
            "Bootstrap intervals resample videos and are exploratory; no multiplicity adjustment is applied.",
            "The dataset publisher's usage terms must be checked before redistribution or public hosting of images/annotations.",
        ],
    }
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is required. Use the FrameTrust-compatible version "
            ">=0.10.14,<0.10.31 (the legacy mp.solutions.pose API)."
        ) from exc

    started = time.time()
    rows: list[dict[str, Any]] = []
    inference_counts = {"new_inference": 0, "reused_cache": 0}
    candidate_names = list(DEFAULT_CANDIDATES)
    for sequence_index, sequence in enumerate(sequences, 1):
        print(
            f"\\n[{sequence_index}/{len(sequences)}] "
            f"{sequence.sequence_id} ({sequence.action}), {len(sequence.frame_paths)} frames",
            flush=True,
        )
        for condition in conditions:
            raw, confidence, sizes, cache_status = load_or_extract_predictions(
                sequence, condition, cache_dir, mp.solutions.pose, int(settings["gap_every"]),
                mediapipe_indices,
            )
            inference_counts[cache_status] += 1
            condition_rows, _ = _build_selector_metrics(
                sequence, condition, raw, confidence, sizes, models[condition],
                settings, thresholds, candidate_names,
            )
            for row in condition_rows:
                row["prediction_cache_status"] = cache_status
            rows.extend(condition_rows)
            print(f"  completed {condition} ({cache_status})", flush=True)

        # Persist partial sequence-level metrics so an interrupted run can be inspected.
        pd.DataFrame(rows).to_csv(out_dir / "sequence_condition_method_metrics.partial.csv", index=False)

    detail = pd.DataFrame(rows)
    summary, paired = _summarize_and_compare(detail, args.bootstrap_samples, args.seed + 991)
    detail.to_csv(out_dir / "sequence_condition_method_metrics.csv", index=False)
    summary.to_csv(out_dir / "condition_method_summary.csv", index=False)
    paired.to_csv(out_dir / "paired_sequence_bootstrap.csv", index=False)
    partial_path = out_dir / "sequence_condition_method_metrics.partial.csv"
    if partial_path.exists():
        partial_path.unlink()

    run_metadata.update({
        "status": "completed",
        "inference_counts": inference_counts,
        "runtime_seconds": round(time.time() - started, 2),
        "outputs": [
            "penn_model_fit_diagnostics.csv",
            "sequence_condition_method_metrics.csv",
            "condition_method_summary.csv",
            "paired_sequence_bootstrap.csv",
            "penn_models/",
            "prediction_cache/",
        ],
    })
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print("\\n=== Sub-JHMDB external validation: sequence-macro summary ===")
    print(summary.round(4).to_string(index=False))
    print()
    print("No Sub-JHMDB labels were used for model fitting, calibration, or threshold selection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
