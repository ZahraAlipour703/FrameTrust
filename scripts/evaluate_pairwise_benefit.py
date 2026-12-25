#!/usr/bin/env python3
"""Sequence-grouped out-of-fold pairwise correction-benefit experiment.

This experiment reuses the existing selective-repair feature cache, expands the
QC-approved official-training cohort, and learns two outcomes for each repair:
(1) probability of a meaningful improvement over raw pose, and
(2) probability of a harmful correction.

The official Penn Action test split is never opened. The experiment is offline
because its feature set uses neighbouring frames.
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
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from frametrust.selective import (  # noqa: E402
    DEFAULT_CANDIDATES,
    build_selective_features,
    candidate_error_targets,
)
from penn_action_development import (  # noqa: E402
    CONDITIONS,
    confidence_aware_repair,
    extract_predictions,
    ground_truth_masks_and_scales,
    interpolate_missing,
    interpolate_missing_only,
    load_sequence,
    one_euro_filter,
    savgol_filter_pose,
)

BENEFIT_TARGETS = ("benefit_probability", "harm_probability")


def _bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def select_expanded_cohort(
    manifest: pd.DataFrame,
    base_sequences: list[str],
    max_per_action: int,
    seed: int,
) -> tuple[list[str], pd.DataFrame]:
    """Retain every cached sequence and sample additional train sequences per action."""
    required = {"sequence", "split", "include_primary", "action"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"QC manifest is missing columns: {sorted(missing)}")
    work = manifest.copy()
    work["sequence"] = work["sequence"].astype(str).str.zfill(4)
    eligible = work[
        (work["split"].astype(str).str.lower() == "train")
        & _bool_series(work["include_primary"])
    ].copy()
    if "visible_points" in eligible:
        eligible = eligible[
            pd.to_numeric(eligible["visible_points"], errors="coerce").fillna(0) > 0
        ]
    if eligible["sequence"].duplicated().any():
        raise ValueError("QC manifest contains duplicate sequence IDs.")
    lookup = eligible.set_index("sequence")
    base = [str(x).zfill(4) for x in base_sequences]
    if len(set(base)) != len(base):
        raise ValueError("Source run metadata contains duplicate sequence IDs.")
    missing_base = sorted(set(base) - set(lookup.index.astype(str)))
    if missing_base:
        raise ValueError(
            "Previously cached sequences are absent from the QC-approved training manifest: "
            + ", ".join(missing_base)
        )
    if max_per_action < 1:
        raise ValueError("max_per_action must be positive.")

    rng = np.random.default_rng(seed)
    selected = list(base)
    rows: list[dict[str, Any]] = []
    for action in sorted(eligible["action"].astype(str).unique()):
        action_ids = sorted(
            eligible.loc[eligible["action"].astype(str) == action, "sequence"].astype(str).tolist()
        )
        base_action = sorted(set(base).intersection(action_ids))
        if len(base_action) > max_per_action:
            raise ValueError(
                f"{action} already has {len(base_action)} cached sequences, "
                f"exceeding --max-per-action={max_per_action}."
            )
        remaining = [seq for seq in action_ids if seq not in set(base_action)]
        take = min(max_per_action - len(base_action), len(remaining))
        additional: list[str] = []
        if take:
            additional = sorted(
                str(x) for x in rng.choice(np.asarray(remaining, dtype=object), size=take, replace=False)
            )
            selected.extend(additional)
        for seq in base_action:
            rows.append({"sequence": seq, "action": action, "cohort_role": "reused_cached"})
        for seq in additional:
            rows.append({"sequence": seq, "action": action, "cohort_role": "new_inference"})
    selected = sorted(set(selected))
    cohort = pd.DataFrame(rows).sort_values(["action", "sequence"]).reset_index(drop=True)
    if len(selected) < 3:
        raise ValueError("At least three distinct training sequences are required.")
    return selected, cohort


def validate_source_metadata(metadata: dict[str, Any]) -> tuple[list[str], list[str], Path, str]:
    protocol = str(metadata.get("protocol", ""))
    official_split = str(metadata.get("official_split", "")).lower()
    if "leave-one-sequence-out" not in protocol:
        raise ValueError("Source metadata is not from the expected sequence-cross-fitted run.")
    if "training only" not in official_split:
        raise ValueError("Source metadata does not certify official-training-only sequences.")
    if metadata.get("features_use_ground_truth") is not False:
        raise ValueError("Source metadata does not certify ground-truth-free inference features.")
    if metadata.get("ground_truth_used_only_for_training_labels_and_evaluation") is not True:
        raise ValueError("Source metadata does not certify the target/feature separation.")
    sequences = [str(x).zfill(4) for x in metadata.get("selected_sequences", [])]
    conditions = [str(x) for x in metadata.get("conditions", [])]
    candidates = [str(x) for x in metadata.get("candidate_order", [])]
    if not sequences or not conditions or candidates != list(DEFAULT_CANDIDATES):
        raise ValueError("Source metadata has missing sequences/conditions or an unexpected candidate order.")
    cache_meta = metadata.get("feature_cache", {})
    cache_dir_text = cache_meta.get("directory")
    signature = cache_meta.get("signature")
    if not cache_dir_text or not signature:
        raise ValueError("Source metadata does not identify the original feature-cache directory/signature.")
    cache_dir = Path(str(cache_dir_text))
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    if not cache_dir.is_dir():
        local_fallback = ROOT / "outputs" / "selective_repair_crossfit" / "feature_cache"
        metadata_fallback = Path(metadata.get("_metadata_path", "")).parent / "feature_cache"
        if local_fallback.is_dir():
            cache_dir = local_fallback
        elif metadata_fallback.is_dir():
            cache_dir = metadata_fallback
    return sequences, conditions, cache_dir, str(signature)


def _load_cached_item(
    path: Path,
    expected_signature: str,
    candidate_names: list[str],
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as saved:
        signature = str(saved["cache_signature"].item())
        if signature != expected_signature:
            raise ValueError(
                f"Cached feature signature mismatch in {path}. "
                "The source cache does not match its run metadata."
            )
        features = saved["features"].astype(np.float32, copy=True)
        errors = saved["errors"].astype(np.float32, copy=True)
        scoreable = saved["scoreable"].astype(bool, copy=True)
        action = str(saved["action"].item())
        candidate_finite = np.stack([
            np.isfinite(saved[f"candidate__{name}"]).all(axis=-1)
            for name in candidate_names
        ], axis=-1)
    if features.shape[:2] != scoreable.shape or errors.shape != (*scoreable.shape, len(candidate_names)):
        raise ValueError(f"Invalid cached array shapes in {path}.")
    if not np.isfinite(features).all() or not np.isfinite(errors).all():
        raise ValueError(f"Non-finite cached features or error targets in {path}.")
    return {
        "action": action,
        "features": features,
        "errors": errors,
        "scoreable": scoreable,
        "candidate_finite": candidate_finite,
    }


def _build_candidate_outputs(
    raw: np.ndarray,
    confidence: np.ndarray,
    sizes: np.ndarray,
    confidence_threshold: float,
    fps: float,
    gap_every: int,
    one_euro_min_cutoff: float,
    one_euro_beta: float,
    one_euro_derivative_cutoff: float,
    savgol_window: int,
    savgol_polyorder: int,
) -> dict[str, np.ndarray]:
    return {
        "raw": raw,
        "linear_interpolation": interpolate_missing(raw, confidence, confidence_threshold),
        "linear_missing_only": interpolate_missing_only(raw, confidence, confidence_threshold),
        "confidence_aware": confidence_aware_repair(raw, confidence, confidence_threshold),
        "one_euro": one_euro_filter(
            raw, confidence, sizes, confidence_threshold, fps,
            one_euro_min_cutoff, one_euro_beta, one_euro_derivative_cutoff,
        ),
        "savgol": savgol_filter_pose(
            raw, confidence, sizes, confidence_threshold, savgol_window, savgol_polyorder,
        ),
    }


def build_new_sequence_cache(
    sequence_id: str,
    dataset_root: Path,
    conditions: list[str],
    output_cache: Path,
    confidence_threshold: float,
    fps: float,
    gap_every: int,
    one_euro_min_cutoff: float,
    one_euro_beta: float,
    one_euro_derivative_cutoff: float,
    savgol_window: int,
    savgol_polyorder: int,
    mp_pose_module: Any,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Run inference only for added training sequences and persist compact cache files."""
    data = load_sequence(dataset_root, sequence_id)  # rejects official test split
    frames = data["frames"]
    gt_xy, gt_vis, bbox = data["gt_xy"], data["gt_vis"], data["bbox_xyxy"]
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for condition in conditions:
        print(f"  {sequence_id}/{condition}: extracting {len(frames)} frames", flush=True)
        raw, conf, sizes = extract_predictions(
            frames, condition, mp_pose_module, gap_every, sequence_id
        )
        candidates = _build_candidate_outputs(
            raw, conf, sizes, confidence_threshold, fps, gap_every,
            one_euro_min_cutoff, one_euro_beta, one_euro_derivative_cutoff,
            savgol_window, savgol_polyorder,
        )
        masks = ground_truth_masks_and_scales(gt_xy, gt_vis, bbox, sizes)
        features = build_selective_features(
            raw, conf, sizes, candidates, confidence_threshold
        )
        errors, scoreable = candidate_error_targets(
            candidates, gt_xy, masks["valid_gt"], masks["torso_scale"],
            list(DEFAULT_CANDIDATES),
        )
        candidate_finite = np.stack([
            np.isfinite(candidates[name]).all(axis=-1) for name in DEFAULT_CANDIDATES
        ], axis=-1)
        item = {
            "action": data["action"],
            "features": features.astype(np.float32),
            "errors": errors.astype(np.float32),
            "scoreable": scoreable.astype(bool),
            "candidate_finite": candidate_finite.astype(bool),
        }
        cache_path = output_cache / f"{sequence_id}_{condition}.npz"
        np.savez_compressed(
            cache_path,
            action=np.asarray(item["action"]),
            features=item["features"],
            errors=item["errors"],
            scoreable=item["scoreable"],
            candidate_finite=item["candidate_finite"],
        )
        result[(sequence_id, condition)] = item
    return result


def assign_sequence_folds(
    sequence_ids: list[str],
    action_by_sequence: dict[str, str],
    n_folds: int,
    seed: int,
) -> dict[str, int]:
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    if len(sequence_ids) < n_folds:
        raise ValueError("Number of sequences must be at least the number of folds.")
    rng = np.random.default_rng(seed)
    assignment: dict[str, int] = {}
    for action_index, action in enumerate(sorted(set(action_by_sequence.values()))):
        ids = [seq for seq in sequence_ids if action_by_sequence[seq] == action]
        rng.shuffle(ids)
        start = action_index % n_folds
        for index, seq in enumerate(ids):
            assignment[seq] = (start + index) % n_folds
    if set(assignment) != set(sequence_ids):
        raise RuntimeError("Fold assignment failed to include every sequence.")
    return assignment


def pairwise_targets(
    errors: np.ndarray,
    benefit_delta: float = 0.02,
    harm_delta: float = 0.05,
    pck_threshold: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Build paired benefit/harm labels relative to raw for each repair candidate.

    Benefit: candidate reduces clipped torso-normalized error by at least
    benefit_delta. Harm: it either worsens a previously PCK-correct raw point
    beyond pck_threshold, or increases localization error by at least harm_delta.
    """
    values = np.asarray(errors, dtype=float)
    if values.ndim < 2 or values.shape[-1] < 2:
        raise ValueError("errors must have a candidate axis with raw at index zero.")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("errors must be finite and clipped to [0, 1].")
    if benefit_delta < 0 or harm_delta < 0 or not 0 < pck_threshold <= 1:
        raise ValueError("Invalid benefit/harm thresholds.")
    raw = values[..., :1]
    gains = raw - values[..., 1:]
    benefit = gains >= benefit_delta
    harmful = ((raw <= pck_threshold) & (values[..., 1:] > pck_threshold)) | (gains <= -harm_delta)
    return benefit.astype(np.uint8), harmful.astype(np.uint8)


def _sequence_balanced_training_data(
    cache: dict[tuple[str, str], dict[str, Any]],
    training_sequences: list[str],
    condition: str,
    benefit_delta: float,
    harm_delta: float,
    max_points_per_sequence: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    usable_sequences = 0
    feature_count: int | None = None
    output_count: int | None = None
    for sequence in training_sequences:
        item = cache[(sequence, condition)]
        mask = item["scoreable"].reshape(-1)
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        if len(indices) > max_points_per_sequence:
            indices = np.sort(rng.choice(indices, size=max_points_per_sequence, replace=False))
        features = item["features"].reshape(-1, item["features"].shape[-1])[indices]
        errors = item["errors"].reshape(-1, item["errors"].shape[-1])[indices]
        benefit, harmful = pairwise_targets(errors, benefit_delta, harm_delta)
        targets = np.stack([benefit, harmful], axis=-1).reshape(len(indices), -1)
        if feature_count is None:
            feature_count, output_count = features.shape[1], targets.shape[1]
        elif features.shape[1] != feature_count or targets.shape[1] != output_count:
            raise ValueError("Inconsistent feature or target dimensionality across sequences.")
        x_parts.append(features.astype(np.float64, copy=False))
        y_parts.append(targets.astype(np.float64, copy=False))
        weight_parts.append(np.full(len(indices), 1.0 / len(indices), dtype=np.float64))
        usable_sequences += 1
    if usable_sequences < 2 or not x_parts:
        raise RuntimeError(
            f"Insufficient scoreable training sequences for condition={condition}: {usable_sequences}"
        )
    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    # Each sequence contributes equal total weight, irrespective of clip length.
    weights = np.concatenate(weight_parts) / usable_sequences
    return x, y, weights


def fit_multilabel_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray,
    l2: float = 0.05,
    max_iterations: int = 180,
) -> dict[str, Any]:
    """Fit multiple independent logistic outputs in one sequence-weighted L-BFGS solve."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    weights = np.asarray(sample_weights, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("features/labels must be 2D with matching rows.")
    if weights.shape != (len(x),) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weights must be a finite, non-negative vector.")
    if len(x) < 4 or x.shape[1] < 1 or y.shape[1] < 1 or weights.sum() <= 0:
        raise ValueError("Insufficient samples/features/outputs.")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError("Logistic features/labels must be finite and labels in [0, 1].")
    if l2 < 0:
        raise ValueError("l2 must be non-negative.")
    weights = weights / weights.sum()

    mean = np.sum(weights[:, None] * x, axis=0)
    variance = np.sum(weights[:, None] * (x - mean) ** 2, axis=0)
    std = np.sqrt(variance)
    std[std < 1e-7] = 1.0
    z = (x - mean) / std
    design = np.column_stack([np.ones(len(z)), z])
    prevalence = np.clip(np.sum(weights[:, None] * y, axis=0), 1e-5, 1.0 - 1e-5)
    initial = np.zeros((design.shape[1], y.shape[1]), dtype=np.float64)
    initial[0] = np.log(prevalence / (1.0 - prevalence))

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        coef = flat.reshape(initial.shape)
        logits = np.clip(design @ coef, -30.0, 30.0)
        probabilities = expit(logits)
        loss = -np.sum(
            weights[:, None] * (
                y * np.log(np.maximum(probabilities, 1e-12))
                + (1.0 - y) * np.log(np.maximum(1.0 - probabilities, 1e-12))
            )
        ) / y.shape[1]
        penalty = 0.5 * l2 * np.sum(coef[1:] ** 2) / y.shape[1]
        residual = (probabilities - y) * weights[:, None]
        gradient = design.T @ residual / y.shape[1]
        gradient[1:] += l2 * coef[1:] / y.shape[1]
        return float(loss + penalty), gradient.ravel()

    result = minimize(
        objective, initial.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": int(max_iterations), "ftol": 1e-8},
    )
    coef = result.x.reshape(initial.shape)
    return {
        "mean": mean,
        "std": std,
        "coefficients": coef,
        "prevalence": prevalence,
        "converged": bool(result.success),
        "iterations": int(result.nit),
        "objective": float(result.fun),
        "message": str(result.message),
        "n_training_rows": int(len(x)),
    }


def predict_multilabel_logistic(model: dict[str, Any], features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim < 2:
        raise ValueError("features must have at least two dimensions.")
    mean = np.asarray(model["mean"], dtype=float)
    std = np.asarray(model["std"], dtype=float)
    coef = np.asarray(model["coefficients"], dtype=float)
    if x.shape[-1] != len(mean) or coef.shape[0] != len(mean) + 1:
        raise ValueError("Feature dimensions do not match the fitted model.")
    flat = x.reshape(-1, x.shape[-1])
    design = np.column_stack([np.ones(len(flat)), (flat - mean) / std])
    probs = expit(np.clip(design @ coef, -30.0, 30.0))
    return probs.reshape(*x.shape[:-1], coef.shape[1]).astype(np.float32)


def choose_pairwise_repairs(
    benefit_probability: np.ndarray,
    harm_probability: np.ndarray,
    benefit_threshold: float = 0.60,
    maximum_harm_probability: float = 0.10,
    harm_cost: float = 2.0,
) -> np.ndarray:
    """Select the highest-utility eligible repair, otherwise retain raw (abstain)."""
    benefit = np.asarray(benefit_probability, dtype=float)
    harm = np.asarray(harm_probability, dtype=float)
    if benefit.shape != harm.shape or benefit.ndim < 2:
        raise ValueError("Benefit and harm probabilities must have matching candidate axes.")
    if benefit_threshold < 0 or benefit_threshold > 1:
        raise ValueError("benefit_threshold must be in [0, 1].")
    if not 0 <= maximum_harm_probability <= 1 or harm_cost < 0:
        raise ValueError("Invalid harm threshold or harm cost.")
    eligible = (benefit >= benefit_threshold) & (harm <= maximum_harm_probability)
    utility = benefit - harm_cost * harm
    utility = np.where(eligible, utility, -np.inf)
    best = np.argmax(utility, axis=-1)
    any_eligible = eligible.any(axis=-1)
    choices = np.where(any_eligible, best + 1, 0)
    return choices.astype(np.int64)


def _binary_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    y = np.asarray(labels, dtype=bool).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if y.shape != p.shape or not np.isfinite(p).all() or y.all() or (~y).all():
        return float("nan")
    ranks = rankdata(p, method="average")
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_prediction_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=bool).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if y.shape != p.shape or not len(y):
        raise ValueError("labels/probabilities must be non-empty vectors with matching shapes.")
    predicted = p >= threshold
    tp = int((predicted & y).sum())
    fp = int((predicted & ~y).sum())
    fn = int((~predicted & y).sum())
    return {
        "n_points": int(len(y)),
        "positive_prevalence": float(y.mean()),
        "brier": float(np.mean((p - y.astype(float)) ** 2)),
        "log_loss": float(-np.mean(
            y * np.log(np.maximum(p, 1e-12))
            + (~y) * np.log(np.maximum(1.0 - p, 1e-12))
        )),
        "auc": _binary_auc(y, p),
        "precision_at_threshold": float(tp / (tp + fp)) if tp + fp else float("nan"),
        "recall_at_threshold": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "predicted_positive_fraction": float(predicted.mean()),
    }


def score_choices(
    errors: np.ndarray,
    candidate_finite: np.ndarray,
    scoreable: np.ndarray,
    choices: np.ndarray,
    benefit_delta: float,
    harm_delta: float,
    pck_threshold: float = 0.20,
) -> dict[str, float | int]:
    e = np.asarray(errors, dtype=float)
    finite = np.asarray(candidate_finite, dtype=bool)
    valid = np.asarray(scoreable, dtype=bool)
    choice = np.asarray(choices, dtype=int)
    if (
        e.shape != finite.shape or e.ndim != 3
        or valid.shape != e.shape[:2] or choice.shape != e.shape[:2]
    ):
        raise ValueError("errors, candidate_finite, scoreable and choices have incompatible shapes.")
    n_frames, n_joints, n_candidates = e.shape
    if ((choice < 0) | (choice >= n_candidates)).any():
        raise ValueError("Invalid candidate index in choices.")
    if not valid.any():
        return {
            "n_scoreable_points": 0, "pck_0.20": float("nan"),
            "mean_error_clipped": float("nan"), "coverage": float("nan"),
            "false_correction_rate": float("nan"), "repair_fraction": float("nan"),
            "beneficial_fraction_among_repairs": float("nan"),
            "harmful_fraction_among_repairs": float("nan"),
            "mean_actual_gain_vs_raw": float("nan"),
        }
    rows = np.arange(n_frames)[:, None]
    joints = np.arange(n_joints)[None, :]
    selected_error = e[rows, joints, choice][valid]
    selected_finite = finite[rows, joints, choice][valid]
    raw_error = e[..., 0][valid]
    raw_finite = finite[..., 0][valid]
    raw_correct = raw_finite & (raw_error <= pck_threshold)
    false_correction = raw_correct & (selected_error > pck_threshold)
    harmful = false_correction | (raw_error - selected_error <= -harm_delta)
    repaired = choice[valid] != 0
    gains = raw_error - selected_error
    n_points = int(valid.sum())
    n_raw_correct = int(raw_correct.sum())
    n_repairs = int(repaired.sum())
    return {
        "n_scoreable_points": n_points,
        "pck_0.20": float(np.mean(selected_error <= pck_threshold)),
        "mean_error_clipped": float(np.mean(selected_error)),
        "coverage": float(np.mean(selected_finite)),
        "false_correction_rate": float(false_correction.sum() / n_raw_correct) if n_raw_correct else float("nan"),
        "repair_fraction": float(np.mean(repaired)),
        "beneficial_fraction_among_repairs": (
            float(np.mean(gains[repaired] >= benefit_delta)) if n_repairs else float("nan")
        ),
        "harmful_fraction_among_repairs": (
            float(np.mean(harmful[repaired])) if n_repairs else float("nan")
        ),
        "mean_actual_gain_vs_raw": float(np.mean(raw_error - selected_error)),
    }


def _bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    samples: int,
) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float(x[0])
    draws = rng.integers(0, len(x), size=(samples, len(x)))
    means = x[draws].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _fit_condition_model(
    cache: dict[tuple[str, str], dict[str, Any]],
    train_sequences: list[str],
    condition: str,
    benefit_delta: float,
    harm_delta: float,
    max_points_per_sequence: int,
    l2: float,
    seed: int,
) -> dict[str, Any]:
    x, y, weights = _sequence_balanced_training_data(
        cache, train_sequences, condition, benefit_delta, harm_delta,
        max_points_per_sequence, seed,
    )
    return fit_multilabel_logistic(x, y, weights, l2=l2)


def _classifier_rows_for_sequence(
    sequence: str,
    item: dict[str, Any],
    probabilities: np.ndarray,
    candidate_names: list[str],
    benefit_delta: float,
    harm_delta: float,
    pck_threshold: float,
) -> list[dict[str, Any]]:
    mask = item["scoreable"].reshape(-1)
    errors = item["errors"].reshape(-1, len(candidate_names))[mask]
    probs = probabilities.reshape(-1, len(candidate_names) - 1, 2)[mask]
    benefit_labels, harm_labels = pairwise_targets(errors, benefit_delta, harm_delta, pck_threshold)
    rows: list[dict[str, Any]] = []
    for candidate_index, candidate in enumerate(candidate_names[1:]):
        for target_index, target_name in enumerate(BENEFIT_TARGETS):
            label = benefit_labels[:, candidate_index] if target_index == 0 else harm_labels[:, candidate_index]
            probability = probs[:, candidate_index, target_index]
            threshold = 0.60 if target_index == 0 else 0.10
            rows.append({
                "sequence": sequence,
                "condition": item["condition"],
                "candidate": candidate,
                "target": target_name,
                **binary_prediction_metrics(label, probability, threshold),
            })
    return rows


def _operating_point_sweep(
    cache: dict[tuple[str, str], dict[str, Any]],
    predictions: dict[tuple[str, str], dict[str, np.ndarray]],
    conditions: list[str],
    sequences: list[str],
    benefit_delta: float,
    harm_delta: float,
    benefit_thresholds: list[float],
    harm_limits: list[float],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in conditions:
        for benefit_threshold in benefit_thresholds:
            for harm_limit in harm_limits:
                for sequence in sequences:
                    item = cache[(sequence, condition)]
                    pred = predictions[(sequence, condition)]
                    choices = choose_pairwise_repairs(
                        pred["benefit"], pred["harm"], benefit_threshold, harm_limit
                    )
                    metrics = score_choices(
                        item["errors"], item["candidate_finite"], item["scoreable"], choices,
                        benefit_delta, harm_delta,
                    )
                    rows.append({
                        "sequence": sequence,
                        "action": item["action"],
                        "condition": condition,
                        "benefit_probability_threshold": benefit_threshold,
                        "maximum_harm_probability": harm_limit,
                        **metrics,
                    })
    per_sequence = pd.DataFrame(rows)
    grouped = per_sequence.groupby(
        ["condition", "benefit_probability_threshold", "maximum_harm_probability"],
        as_index=False,
    ).agg(
        n_sequences=("sequence", "nunique"),
        pck_sequence_macro=("pck_0.20", "mean"),
        mean_error_sequence_macro=("mean_error_clipped", "mean"),
        coverage_sequence_macro=("coverage", "mean"),
        false_correction_sequence_macro=("false_correction_rate", "mean"),
        repair_fraction_sequence_macro=("repair_fraction", "mean"),
        beneficial_repair_fraction_sequence_macro=("beneficial_fraction_among_repairs", "mean"),
        harmful_repair_fraction_sequence_macro=("harmful_fraction_among_repairs", "mean"),
    )
    return grouped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/external/Penn_Action"))
    parser.add_argument("--manifest", type=Path, default=Path("data/external/penn_action_qc_manifest.csv"))
    parser.add_argument(
        "--source-metadata",
        type=Path,
        default=Path("outputs/selective_repair_crossfit/run_metadata.json"),
        help="Metadata for the existing 30-sequence cross-fit and compatible feature cache.",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/pairwise_benefit_crossfit"))
    parser.add_argument("--max-per-action", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--confidence-threshold", type=float, default=0.35)
    parser.add_argument("--gap-every", type=int, default=5)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--one-euro-min-cutoff", type=float, default=1.0)
    parser.add_argument("--one-euro-beta", type=float, default=0.007)
    parser.add_argument("--one-euro-derivative-cutoff", type=float, default=1.0)
    parser.add_argument("--savgol-window", type=int, default=5)
    parser.add_argument("--savgol-polyorder", type=int, default=2)
    parser.add_argument("--benefit-delta", type=float, default=0.02)
    parser.add_argument("--harm-delta", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=0.05)
    parser.add_argument("--max-training-points-per-sequence", type=int, default=1200)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--benefit-probability-threshold", type=float, default=0.60)
    parser.add_argument("--maximum-harm-probability", type=float, default=0.10)
    parser.add_argument("--harm-cost", type=float, default=2.0)
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {args.out.resolve()}")
    if args.folds < 2 or args.max_per_action < 1 or args.gap_every < 2:
        parser.error("--folds >=2, --max-per-action >=1, and --gap-every >=2 are required.")
    if args.max_training_points_per_sequence < 100 or args.bootstrap_samples < 100:
        parser.error("Training-point cap must be >=100 and bootstrap samples >=100.")
    if args.benefit_delta < 0 or args.harm_delta < 0 or args.l2 < 0:
        parser.error("Benefit/harm deltas and l2 must be non-negative.")
    if not 0 <= args.benefit_probability_threshold <= 1:
        parser.error("benefit probability threshold must be in [0, 1].")
    if not 0 <= args.maximum_harm_probability <= 1 or args.harm_cost < 0:
        parser.error("maximum harm probability must be in [0, 1] and harm cost non-negative.")
    if args.savgol_window < 3 or args.savgol_window % 2 == 0:
        parser.error("--savgol-window must be odd and >=3.")
    if not 1 <= args.savgol_polyorder < args.savgol_window:
        parser.error("--savgol-polyorder must be >=1 and less than --savgol-window.")

    dataset_root = args.dataset_root.resolve()
    manifest_path = args.manifest.resolve()
    source_metadata_path = args.source_metadata.resolve()
    if not source_metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing source metadata: {source_metadata_path}. "
            "Run metadata from the existing cross-fit is required to reuse its cache safely."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing QC manifest: {manifest_path}")
    source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
    source_metadata["_metadata_path"] = str(source_metadata_path)
    base_sequences, source_conditions, source_cache_dir, source_signature = validate_source_metadata(
        source_metadata
    )
    conditions = list(source_conditions)
    if set(conditions) != set(CONDITIONS):
        raise ValueError("Source cross-fit does not contain the complete five-condition experiment.")
    manifest = pd.read_csv(manifest_path, dtype={"sequence": str})
    sequences, cohort = select_expanded_cohort(
        manifest, base_sequences, args.max_per_action, args.seed
    )
    if len(sequences) < args.folds:
        raise ValueError(f"{len(sequences)} sequences are insufficient for {args.folds} folds.")
    args.out.mkdir(parents=True, exist_ok=False)
    new_cache_dir = args.out / "feature_cache_new_sequences"
    new_cache_dir.mkdir(parents=True, exist_ok=False)

    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for sequence in base_sequences:
        for condition in conditions:
            cache_path = source_cache_dir / f"{sequence}_{condition}.npz"
            if not cache_path.is_file():
                raise FileNotFoundError(f"Missing source feature cache: {cache_path}")
            item = _load_cached_item(cache_path, source_signature, list(DEFAULT_CANDIDATES))
            item["condition"] = condition
            cache[(sequence, condition)] = item

    additional = [seq for seq in sequences if seq not in set(base_sequences)]
    if additional:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("MediaPipe is required to extract the additional training sequences.") from exc
        for index, sequence in enumerate(additional, start=1):
            print(f"[new {index}/{len(additional)}] {sequence}", flush=True)
            generated = build_new_sequence_cache(
                sequence, dataset_root, conditions, new_cache_dir,
                args.confidence_threshold, args.fps, args.gap_every,
                args.one_euro_min_cutoff, args.one_euro_beta,
                args.one_euro_derivative_cutoff, args.savgol_window,
                args.savgol_polyorder, mp.solutions.pose,
            )
            for key, item in generated.items():
                item["condition"] = key[1]
                cache[key] = item

    for sequence in sequences:
        for condition in conditions:
            if (sequence, condition) not in cache:
                cache_path = new_cache_dir / f"{sequence}_{condition}.npz"
                with np.load(cache_path, allow_pickle=False) as saved:
                    item = {
                        "action": str(saved["action"].item()),
                        "features": saved["features"].copy(),
                        "errors": saved["errors"].copy(),
                        "scoreable": saved["scoreable"].copy(),
                        "candidate_finite": saved["candidate_finite"].copy(),
                        "condition": condition,
                    }
                cache[(sequence, condition)] = item

    action_by_sequence: dict[str, str] = {}
    manifest_action_by_sequence = cohort.set_index("sequence")["action"].astype(str).to_dict()
    for sequence in sequences:
        actions = {cache[(sequence, condition)]["action"] for condition in conditions}
        if len(actions) != 1:
            raise ValueError(f"Action label inconsistency across conditions for {sequence}: {actions}")
        action = actions.pop()
        if action != manifest_action_by_sequence[sequence]:
            raise ValueError(
                f"QC manifest action {manifest_action_by_sequence[sequence]!r} "
                f"does not match Penn Action label {action!r} for {sequence}."
            )
        action_by_sequence[sequence] = action
    evaluation_sequences = [
        sequence for sequence in sequences
        if any(cache[(sequence, condition)]["scoreable"].any() for condition in conditions)
    ]
    excluded_unscoreable_sequences = sorted(set(sequences) - set(evaluation_sequences))
    if len(evaluation_sequences) < args.folds:
        raise ValueError(
            f"Only {len(evaluation_sequences)} sequences have torso-scoreable points; "
            f"at least {args.folds} are required."
        )
    folds = assign_sequence_folds(
        evaluation_sequences,
        {sequence: action_by_sequence[sequence] for sequence in evaluation_sequences},
        args.folds, args.seed,
    )
    cohort["n_scoreable_points"] = cohort["sequence"].map({
        sequence: int(cache[(sequence, conditions[0])]["scoreable"].sum())
        for sequence in sequences
    })
    cohort["evaluation_included"] = cohort["sequence"].isin(evaluation_sequences)

    start = time.time()
    candidate_names = list(DEFAULT_CANDIDATES)
    oof_predictions: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    classifier_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(conditions):
        for fold in range(args.folds):
            validation = sorted([seq for seq in evaluation_sequences if folds[seq] == fold])
            training = sorted([seq for seq in evaluation_sequences if folds[seq] != fold])
            if not validation:
                continue
            model = _fit_condition_model(
                cache, training, condition, args.benefit_delta, args.harm_delta,
                args.max_training_points_per_sequence, args.l2,
                args.seed + 1009 * condition_index + fold,
            )
            model_rows.append({
                "condition": condition,
                "fold": fold,
                "n_training_sequences": len(training),
                "n_validation_sequences": len(validation),
                "n_training_rows": model["n_training_rows"],
                "converged": model["converged"],
                "iterations": model["iterations"],
                "objective": model["objective"],
                "optimizer_message": model["message"],
            })
            print(
                f"[{condition}] fold {fold + 1}/{args.folds}: "
                f"train={len(training)} sequences, validation={len(validation)}, "
                f"iterations={model['iterations']}, converged={model['converged']}",
                flush=True,
            )
            for sequence in validation:
                item = cache[(sequence, condition)]
                probs = predict_multilabel_logistic(model, item["features"])
                probs = probs.reshape(*item["scoreable"].shape, len(candidate_names) - 1, 2)
                benefit_probs = probs[..., 0]
                harm_probs = probs[..., 1]
                oof_predictions[(sequence, condition)] = {
                    "benefit": benefit_probs,
                    "harm": harm_probs,
                }
                flat_mask = item["scoreable"].reshape(-1)
                flat_probs = probs.reshape(-1, len(candidate_names) - 1, 2)[flat_mask]
                flat_errors = item["errors"].reshape(-1, len(candidate_names))[flat_mask]
                benefit_labels, harm_labels = pairwise_targets(
                    flat_errors, args.benefit_delta, args.harm_delta
                )
                for candidate_index, candidate in enumerate(candidate_names[1:]):
                    for target_index, target_name in enumerate(BENEFIT_TARGETS):
                        labels = benefit_labels[:, candidate_index] if target_index == 0 else harm_labels[:, candidate_index]
                        probabilities = flat_probs[:, candidate_index, target_index]
                        threshold = (
                            args.benefit_probability_threshold if target_index == 0
                            else args.maximum_harm_probability
                        )
                        classifier_rows.append({
                            "sequence": sequence,
                            "action": item["action"],
                            "condition": condition,
                            "candidate": candidate,
                            "target": target_name,
                            **binary_prediction_metrics(labels, probabilities, threshold),
                        })

                primary_choices = choose_pairwise_repairs(
                    benefit_probs, harm_probs, args.benefit_probability_threshold,
                    args.maximum_harm_probability, args.harm_cost,
                )
                for method_index, method in enumerate(candidate_names):
                    fixed_choices = np.full(item["scoreable"].shape, method_index, dtype=int)
                    metrics = score_choices(
                        item["errors"], item["candidate_finite"], item["scoreable"], fixed_choices,
                        args.benefit_delta, args.harm_delta,
                    )
                    metric_rows.append({
                        "sequence": sequence, "action": item["action"],
                        "condition": condition, "method": method, **metrics,
                    })
                selected_metrics = score_choices(
                    item["errors"], item["candidate_finite"], item["scoreable"], primary_choices,
                    args.benefit_delta, args.harm_delta,
                )
                metric_rows.append({
                    "sequence": sequence, "action": item["action"],
                    "condition": condition, "method": "pairwise_benefit_selective",
                    **selected_metrics,
                })

    classifier_detail = pd.DataFrame(classifier_rows)
    classifier_summary_rows: list[dict[str, Any]] = []
    classifier_metrics = [
        "brier", "log_loss", "auc", "precision_at_threshold", "recall_at_threshold",
        "predicted_positive_fraction", "positive_prevalence",
    ]
    classifier_rng = np.random.default_rng(args.seed + 811)
    for (condition, candidate, target), group in classifier_detail.groupby(
        ["condition", "candidate", "target"], sort=True
    ):
        row: dict[str, Any] = {
            "condition": condition,
            "candidate": candidate,
            "target": target,
            "n_sequences": int(group["sequence"].nunique()),
            "n_points": int(group["n_points"].sum()),
        }
        for metric in classifier_metrics:
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            row[f"sequence_macro_{metric}"] = float(values.mean()) if len(values) else float("nan")
            low, high = _bootstrap_mean_ci(values, classifier_rng, args.bootstrap_samples)
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        classifier_summary_rows.append(row)

    metrics_detail = pd.DataFrame(metric_rows)
    metric_names = [
        "pck_0.20", "mean_error_clipped", "coverage", "false_correction_rate",
        "repair_fraction", "beneficial_fraction_among_repairs",
        "harmful_fraction_among_repairs", "mean_actual_gain_vs_raw",
    ]
    condition_summary = metrics_detail.groupby(["condition", "method"], as_index=False).agg(
        n_sequences=("sequence", "nunique"),
        **{f"{name}_sequence_macro": (name, "mean") for name in metric_names},
    )
    action_summary = metrics_detail.groupby(
        ["condition", "action", "method"], as_index=False
    ).agg(
        n_sequences=("sequence", "nunique"),
        **{f"{name}_sequence_macro": (name, "mean") for name in metric_names},
    )
    classifier_action_summary = classifier_detail.groupby(
        ["condition", "action", "candidate", "target"], as_index=False
    ).agg(
        n_sequences=("sequence", "nunique"),
        n_points=("n_points", "sum"),
        brier_sequence_macro=("brier", "mean"),
        log_loss_sequence_macro=("log_loss", "mean"),
        auc_sequence_macro=("auc", "mean"),
        precision_sequence_macro=("precision_at_threshold", "mean"),
        recall_sequence_macro=("recall_at_threshold", "mean"),
        positive_prevalence_sequence_macro=("positive_prevalence", "mean"),
    )

    paired_rows: list[dict[str, Any]] = []
    paired_rng = np.random.default_rng(args.seed + 991)
    for condition in conditions:
        cond = metrics_detail[metrics_detail["condition"] == condition]
        wide_by_metric = {
            metric: cond.pivot(index="sequence", columns="method", values=metric)
            for metric in ("pck_0.20", "mean_error_clipped", "coverage", "false_correction_rate")
        }
        for baseline in candidate_names:
            for metric, wide in wide_by_metric.items():
                if "pairwise_benefit_selective" not in wide.columns or baseline not in wide.columns:
                    continue
                paired = wide[["pairwise_benefit_selective", baseline]].dropna()
                if paired.empty:
                    continue
                delta = (paired["pairwise_benefit_selective"] - paired[baseline]).to_numpy(dtype=float)
                low, high = _bootstrap_mean_ci(delta, paired_rng, args.bootstrap_samples)
                paired_rows.append({
                    "condition": condition,
                    "comparison": f"pairwise_benefit_selective_minus_{baseline}",
                    "baseline": baseline,
                    "metric": metric,
                    "n_paired_sequences": len(paired),
                    "delta_mean": float(delta.mean()),
                    "delta_ci95_low": low,
                    "delta_ci95_high": high,
                    "bootstrap_samples": args.bootstrap_samples,
                    "bootstrap_unit": "sequence",
                })

    sweep_summary = _operating_point_sweep(
        cache, oof_predictions, conditions, evaluation_sequences, args.benefit_delta,
        args.harm_delta, [0.40, 0.50, 0.60, 0.70, 0.80],
        [0.05, 0.10, 0.15, 0.20],
    )
    cohort.to_csv(args.out / "sequence_cohort.csv", index=False)
    classifier_detail.to_csv(args.out / "pairwise_classifier_by_sequence.csv", index=False)
    pd.DataFrame(classifier_summary_rows).to_csv(
        args.out / "pairwise_classifier_summary.csv", index=False
    )
    metrics_detail.to_csv(args.out / "pairwise_sequence_metrics.csv", index=False)
    condition_summary.to_csv(args.out / "pairwise_condition_summary.csv", index=False)
    action_summary.to_csv(args.out / "pairwise_action_summary.csv", index=False)
    classifier_action_summary.to_csv(
        args.out / "pairwise_classifier_by_action.csv", index=False
    )
    pd.DataFrame(paired_rows).to_csv(args.out / "pairwise_paired_comparison.csv", index=False)
    sweep_summary.to_csv(args.out / "pairwise_operating_point_sweep.csv", index=False)
    pd.DataFrame(model_rows).to_csv(args.out / "pairwise_fold_models.csv", index=False)

    metadata = {
        "purpose": "Training-only pairwise prediction of correction benefit and harmful-correction risk.",
        "dataset": "Penn Action",
        "official_split": "training only; all new sequences are validated by load_sequence and the source cache is from train-only cross-fitting",
        "protocol": "action-stratified grouped K-fold out-of-fold evaluation; every prediction is made by a model trained on different sequence IDs",
        "base_source_metadata": str(source_metadata_path),
        "base_source_cache": str(source_cache_dir),
        "base_source_cache_signature": source_signature,
        "base_sequences_reused": base_sequences,
        "selected_sequences": sequences,
        "evaluation_sequences": evaluation_sequences,
        "excluded_unscoreable_sequences": excluded_unscoreable_sequences,
        "n_sequences_selected": len(sequences),
        "n_sequences_evaluated": len(evaluation_sequences),
        "n_new_sequences_inferred": len(additional),
        "conditions": conditions,
        "candidate_order": candidate_names,
        "feature_policy": "existing inference-only per-joint features; no ground-truth coordinate, visibility, bbox, or action field is part of the feature vector; action is used only for sequence-fold stratification",
        "target_definitions": {
            "benefit": f"raw clipped torso-normalized error minus candidate error >= {args.benefit_delta}",
            "harm": f"raw was PCK-correct at 0.20 and candidate becomes incorrect, OR candidate worsens normalized error by >= {args.harm_delta}",
            "missing_prediction_error": 1.0,
        },
        "model": {
            "type": "multi-output L2-regularized logistic regression",
            "sequence_balanced_training": True,
            "max_training_points_per_sequence": args.max_training_points_per_sequence,
            "l2": args.l2,
            "folds": args.folds,
            "fold_assignment": "action-stratified; groups are complete sequences; each selected sequence is validation exactly once per condition",
        },
        "primary_decision_rule": {
            "benefit_probability_threshold": args.benefit_probability_threshold,
            "maximum_harm_probability": args.maximum_harm_probability,
            "utility": "benefit_probability - harm_cost * harm_probability",
            "harm_cost": args.harm_cost,
            "fallback": "retain raw when no candidate meets both probability constraints",
        },
        "threshold_sweep": {
            "values": {
                "benefit_probability": [0.40, 0.50, 0.60, 0.70, 0.80],
                "maximum_harm_probability": [0.05, 0.10, 0.15, 0.20],
            },
            "use": "descriptive sensitivity only; do not select an operating point from this same OOF sweep",
        },
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "unit": "sequence",
            "interval": "percentile 95%",
            "multiplicity_adjustment": "none; exploratory",
        },
        "features_use_ground_truth": False,
        "ground_truth_used_only_for_training_targets_and_evaluation": True,
        "official_test_split_opened": False,
        "offline_noncausal": True,
        "inference_settings_for_new_sequences": {
            "confidence_threshold": args.confidence_threshold,
            "gap_every": args.gap_every,
            "fps": args.fps,
            "one_euro_min_cutoff": args.one_euro_min_cutoff,
            "one_euro_beta": args.one_euro_beta,
            "one_euro_derivative_cutoff": args.one_euro_derivative_cutoff,
            "savgol_window": args.savgol_window,
            "savgol_polyorder": args.savgol_polyorder,
            "note": "Use the same defaults as the original 30-sequence source run; source cache signatures are validated before reuse.",
        },
        "limitations": [
            "Development-only results; not official test performance.",
            "The sequence cohort remains a QC-approved subset of Penn Action training data.",
            "Probability estimates are evaluated out of fold but are not guaranteed calibrated; inspect Brier, AUC, and reliability before interpreting thresholds.",
            "The probability thresholds are prespecified reference settings; the threshold sweep is descriptive and cannot be used to select final settings.",
            "Synthetic corruption conditions are not equivalent to real-world occlusion or blur.",
            "The feature set uses neighbouring frames and the procedure is offline, not a causal real-time tracker.",
            "The swapped left/right landmark mapping remains provisional and is fixed to match the source run.",
            "Bootstrap intervals are unadjusted for the many exploratory metrics and comparisons.",
        ],
        "runtime_seconds": round(time.time() - start, 2),
    }
    (args.out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n=== Pairwise benefit classifier: sequence-macro results ===")
    print(pd.DataFrame(classifier_summary_rows).round(4).to_string(index=False))
    print("\n=== Pairwise selective repair versus fixed baselines ===")
    print(condition_summary.round(4).to_string(index=False))
    print(f"\nSaved outputs to {args.out.resolve()}")
    print("Training-only exploratory evaluation. Official test predictions and annotations were not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
