#!/usr/bin/env python3
"""Nested evaluation of second-order candidate-switch-pattern routing.

Uses the cached inference features/candidate poses from an existing selective-
repair run. It does not rerun MediaPipe and loads only selected official Penn
Action training sequences. The official test split is never opened.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from frametrust.selective import (  # noqa: E402
    DEFAULT_CANDIDATES,
    apply_candidate_choices,
    predict_candidate_errors,
    select_candidates,
)
from frametrust.sequence_routing import route_candidate_sequence  # noqa: E402
from frametrust.second_order_routing import (  # noqa: E402
    route_candidate_sequence_second_order,
)
from evaluate_selective_repair import _fit_selector_for_sequences  # noqa: E402
from evaluate_sequence_routing import (  # noqa: E402
    _action_balanced_folds,
    _evaluate_choices,
    _load_cache_item,
)
from evaluate_matched_support import (  # noqa: E402
    spatial_common_support,
    temporal_common_support,
    _spatial_values_on_support,
)
from evaluate_temporal_fidelity import (  # noqa: E402
    TEMPORAL_METRICS,
    temporal_ground_truth_mask,
    temporal_metric_values,
)
from penn_action_development import load_sequence  # noqa: E402


SPATIAL_METRICS = ("pck_torso_0.20", "mean_error_norm", "false_correction_rate")


def _bootstrap_ci(
    values: np.ndarray, rng: np.random.Generator, n_bootstrap: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    draws = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _select_pattern_penalty(
    sweep: pd.DataFrame,
    pck_tolerance: float,
    min_coverage: float,
    max_false_correction: float,
    min_temporal_support: float,
) -> tuple[float, dict[str, Any]]:
    feasible = sweep[
        sweep["pck_torso_0.20_mean"].notna()
        & (sweep["coverage_mean"] >= min_coverage)
        & (sweep["false_correction_rate_mean"] <= max_false_correction)
        & (sweep["temporal_support_coverage_mean"] >= min_temporal_support)
        & sweep["acceleration_error_norm_s2_mean"].notna()
    ].copy()
    fallback = "none"
    if feasible.empty:
        fallback = "false_correction_guardrail_relaxed"
        feasible = sweep[
            sweep["pck_torso_0.20_mean"].notna()
            & (sweep["coverage_mean"] >= min_coverage)
            & (sweep["temporal_support_coverage_mean"] >= min_temporal_support)
            & sweep["acceleration_error_norm_s2_mean"].notna()
        ].copy()
    if feasible.empty:
        fallback = "temporal_support_guardrail_relaxed"
        feasible = sweep[
            sweep["pck_torso_0.20_mean"].notna()
            & (sweep["coverage_mean"] >= min_coverage)
            & sweep["acceleration_error_norm_s2_mean"].notna()
        ].copy()
    if feasible.empty:
        fallback = "coverage_guardrail_relaxed"
        feasible = sweep[
            sweep["pck_torso_0.20_mean"].notna()
            & sweep["acceleration_error_norm_s2_mean"].notna()
        ].copy()
    if feasible.empty:
        raise RuntimeError("No scoreable inner-fold settings for second-order routing")

    best_pck = float(feasible["pck_torso_0.20_mean"].max())
    near_best = feasible[
        feasible["pck_torso_0.20_mean"] >= best_pck - pck_tolerance
    ].copy()
    near_best = near_best.sort_values(
        ["acceleration_error_norm_s2_mean", "velocity_error_norm_s_mean", "pattern_penalty"],
        ascending=[True, True, True],
    )
    chosen = near_best.iloc[0]
    penalty = float(chosen["pattern_penalty"])
    return penalty, {
        "selected_pattern_penalty": penalty,
        "best_feasible_inner_pck": best_pck,
        "selected_inner_pck": float(chosen["pck_torso_0.20_mean"]),
        "selected_pck_gap": best_pck - float(chosen["pck_torso_0.20_mean"]),
        "selected_inner_coverage": float(chosen["coverage_mean"]),
        "selected_inner_false_correction_rate": float(chosen["false_correction_rate_mean"]),
        "selected_inner_temporal_support": float(chosen["temporal_support_coverage_mean"]),
        "selected_inner_velocity_error": float(chosen["velocity_error_norm_s_mean"]),
        "selected_inner_acceleration_error": float(chosen["acceleration_error_norm_s2_mean"]),
        "pck_tolerance": pck_tolerance,
        "minimum_coverage": min_coverage,
        "maximum_false_correction_rate": max_false_correction,
        "minimum_temporal_support": min_temporal_support,
        "guardrail_fallback": fallback,
        "selection_rule": (
            "among inner settings meeting guardrails, retain settings within PCK "
            "tolerance of best feasible PCK; minimize acceleration error, then "
            "velocity error, then pattern penalty"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-out", type=Path, required=True,
                        help="Existing selective-repair output with metadata, nested margin table and feature_cache/")
    parser.add_argument("--out", type=Path, required=True,
                        help="New output directory; must not overwrite --source-out")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/external/Penn_Action"))
    parser.add_argument("--first-order-results", type=Path,
                        default=Path("research_results/sequence_routing_grid11"),
                        help="Committed first-order sequence-routing results")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--pattern-penalties",
                        default="0,0.0025,0.005,0.01,0.02,0.04,0.08,0.12,0.16,0.24,0.32")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()

    if args.fps <= 0 or args.bootstrap_samples < 100:
        parser.error("--fps must be positive and --bootstrap-samples must be >=100")
    penalties = sorted(set(
        float(x.strip()) for x in args.pattern_penalties.split(",") if x.strip()
    ))
    if not penalties or any(not np.isfinite(x) or x < 0 for x in penalties):
        parser.error("--pattern-penalties must be finite and non-negative")
    source_out = args.source_out.resolve()
    out = args.out.resolve()
    if source_out == out:
        parser.error("--out must be a new directory; do not overwrite source results")

    metadata_path = source_out / "run_metadata.json"
    margin_path = source_out / "nested_threshold_selection.csv"
    cache_dir = source_out / "feature_cache"
    for path in (metadata_path, margin_path, cache_dir):
        if not path.exists():
            raise FileNotFoundError(f"Required source artifact does not exist: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    selected = [str(x).zfill(4) for x in metadata["selected_sequences"]]
    conditions = list(metadata["conditions"])
    names = list(metadata.get("candidate_order", DEFAULT_CANDIDATES))
    if not names or names[0] != "raw":
        raise ValueError("Source metadata must define raw as candidate zero")
    signature = str(metadata["feature_cache"]["signature"])
    ridge = float(metadata.get("ridge", 10.0))
    nested_meta = metadata.get("nested_threshold_selection", {})
    n_inner_folds = int(nested_meta.get("inner_folds", 3))
    pck_tolerance = float(nested_meta.get("pck_tolerance", 0.005))
    min_coverage = float(nested_meta.get("minimum_inner_coverage", 0.90))
    max_false_correction = float(nested_meta.get("maximum_inner_false_correction_rate", 0.01))
    min_temporal_support = 0.90

    margins = pd.read_csv(margin_path, dtype={"outer_heldout_sequence": str})
    margins["outer_heldout_sequence"] = margins["outer_heldout_sequence"].str.zfill(4)
    margin_map = {
        (str(row.condition), str(row.outer_heldout_sequence)): float(row.selected_margin)
        for row in margins.itertuples(index=False)
    }

    first_order_path = (
        args.first_order_results.resolve() / "sequence_routing_penalty_selection.csv"
    )
    if not first_order_path.is_file():
        raise FileNotFoundError(
            f"Missing first-order comparator file: {first_order_path}. "
            "Preserve the committed grid11 results at this path."
        )
    first_order = pd.read_csv(
        first_order_path, dtype={"outer_heldout_sequence": str}
    )
    first_order["outer_heldout_sequence"] = first_order[
        "outer_heldout_sequence"
    ].str.zfill(4)
    first_order_map = {
        (str(row.condition), str(row.outer_heldout_sequence), str(row.mode)):
        float(row.selected_switch_penalty)
        for row in first_order.itertuples(index=False)
    }

    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for sequence in selected:
        for condition in conditions:
            cache_path = cache_dir / f"{sequence}_{condition}.npz"
            if not cache_path.is_file():
                raise FileNotFoundError(f"Missing feature-cache item: {cache_path}")
            cache[(sequence, condition)] = _load_cache_item(
                cache_path, names, signature
            )

    dataset_root = args.dataset_root.resolve()
    sequence_info: dict[str, dict[str, Any]] = {}
    for sequence in selected:
        data = load_sequence(dataset_root, sequence)
        cached_gt = cache[(sequence, conditions[0])]["gt_xy"]
        if len(data["frames"]) != len(cached_gt):
            raise ValueError(f"Frame/cache length mismatch for sequence {sequence}")
        gt = np.asarray(data["gt_xy"], dtype=float)
        if gt.shape != cached_gt.shape or not np.allclose(
            gt, cached_gt, equal_nan=True
        ):
            raise ValueError(f"Ground-truth/cache mismatch for sequence {sequence}")
        frame = cv2.imread(str(data["frames"][0]))
        if frame is None:
            raise ValueError(f"Could not read first frame of sequence {sequence}")
        height, width = frame.shape[:2]
        sequence_info[sequence] = {
            "gt_xy": gt,
            "valid_gt": temporal_ground_truth_mask(
                gt, data["gt_vis"], width, height
            ),
            "diagonal": float(np.hypot(width, height)),
        }

    sweep_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for condition_idx, condition in enumerate(conditions):
        for outer_idx, heldout in enumerate(selected):
            outer_training = [seq for seq in selected if seq != heldout]
            margin_key = (condition, heldout)
            if margin_key not in margin_map:
                raise ValueError(f"Missing nested margin for {condition}/{heldout}")
            margin = margin_map[margin_key]
            folds = _action_balanced_folds(
                cache, condition, outer_training, n_inner_folds,
                args.seed + 1009 * outer_idx + 9176 * condition_idx,
            )
            fold_predictions: list[tuple[str, dict[str, Any], np.ndarray]] = []
            for fold_idx, validation in enumerate(folds):
                validation_set = set(validation)
                training = [
                    seq for seq in outer_training if seq not in validation_set
                ]
                model = _fit_selector_for_sequences(
                    cache, condition, training, ridge,
                    f"second-order inner fold {fold_idx + 1}; outer={heldout}; condition={condition}",
                )
                for val_seq in validation:
                    val_item = cache[(val_seq, condition)]
                    predicted = predict_candidate_errors(model, val_item["features"])
                    fold_predictions.append((val_seq, val_item, predicted))

            # Select the second-order penalty using inner sequences only.
            for pattern_penalty in penalties:
                validation_rows = []
                for val_seq, val_item, predicted in fold_predictions:
                    choices = route_candidate_sequence_second_order(
                        predicted, names, min_predicted_gain=margin,
                        pattern_penalty=pattern_penalty,
                    )
                    scores = _evaluate_choices(
                        val_item, choices, names, sequence_info[val_seq], args.fps
                    )
                    validation_rows.append({"sequence": val_seq, **scores})
                validation_df = pd.DataFrame(validation_rows)
                aggregate = validation_df.mean(numeric_only=True)
                sweep_rows.append({
                    "outer_heldout_sequence": heldout,
                    "condition": condition,
                    "pattern_penalty": pattern_penalty,
                    "n_inner_sequences": validation_df["sequence"].nunique(),
                    "pck_torso_0.20_mean": float(aggregate.get("pck_torso_0.20", np.nan)),
                    "mean_error_norm_mean": float(aggregate.get("mean_error_norm", np.nan)),
                    "coverage_mean": float(aggregate.get("coverage", np.nan)),
                    "false_correction_rate_mean": float(aggregate.get("false_correction_rate", np.nan)),
                    "repair_fraction_mean": float(aggregate.get("repair_fraction", np.nan)),
                    "temporal_support_coverage_mean": float(aggregate.get("temporal_support_coverage", np.nan)),
                    "velocity_error_norm_s_mean": float(aggregate.get("velocity_error_norm_s", np.nan)),
                    "acceleration_error_norm_s2_mean": float(aggregate.get("acceleration_error_norm_s2", np.nan)),
                })

            current_sweep = pd.DataFrame([
                row for row in sweep_rows
                if row["outer_heldout_sequence"] == heldout
                and row["condition"] == condition
            ])
            chosen_penalty, decision = _select_pattern_penalty(
                current_sweep, pck_tolerance, min_coverage,
                max_false_correction, min_temporal_support,
            )
            selection_rows.append({
                "outer_heldout_sequence": heldout,
                "condition": condition,
                **decision,
            })

            # Refit on all outer-training sequences; heldout sequence remains unseen.
            model = _fit_selector_for_sequences(
                cache, condition, outer_training, ridge,
                f"second-order outer evaluation; heldout={heldout}; condition={condition}",
            )
            item = cache[(heldout, condition)]
            predicted = predict_candidate_errors(model, item["features"])
            choices_by_method: dict[str, np.ndarray] = {
                "nested_pattern_second_order": route_candidate_sequence_second_order(
                    predicted, names, min_predicted_gain=margin,
                    pattern_penalty=chosen_penalty,
                ),
                "nested_selective": select_candidates(predicted, margin),
                "spatial_only_fixed_margin_0.01": select_candidates(predicted, 0.01),
            }
            for mode, label in (
                ("constant", "nested_constant_switch_cost"),
                ("disagreement", "nested_disagreement_cost"),
            ):
                key = (condition, heldout, mode)
                if key not in first_order_map:
                    raise ValueError(f"Missing first-order penalty selection for {key}")
                choices_by_method[label] = route_candidate_sequence(
                    predicted, item["candidates"], names,
                    min_predicted_gain=margin,
                    switch_penalty=first_order_map[key],
                    mode=mode,
                    torso_scale=item["torso_scale"],
                )
            for index, name in enumerate(names):
                choices_by_method[name] = np.full(
                    item["scoreable"].shape, index, dtype=np.int64
                )

            poses: dict[str, np.ndarray] = {}
            errors: dict[str, np.ndarray] = {}
            for method, choices in choices_by_method.items():
                pose = apply_candidate_choices(item["candidates"], choices, names)
                poses[method] = pose
                scores = _evaluate_choices(
                    item, choices, names, sequence_info[heldout], args.fps
                )
                metric_rows.append({
                    "sequence": heldout,
                    "action": item["action"],
                    "condition": condition,
                    "method": method,
                    "selected_margin": margin if method in {
                        "nested_pattern_second_order", "nested_selective",
                        "spatial_only_fixed_margin_0.01",
                        "nested_constant_switch_cost", "nested_disagreement_cost",
                    } else np.nan,
                    "pattern_penalty": (
                        chosen_penalty if method == "nested_pattern_second_order"
                        else np.nan
                    ),
                    **scores,
                })
                errors[method] = np.take_along_axis(
                    np.asarray(item["errors"], dtype=float),
                    choices[..., None], axis=-1,
                )[..., 0]

            # Same-support spatial and temporal comparisons isolate method quality
            # from differences in prediction availability.
            method = "nested_pattern_second_order"
            route_pose = poses[method]
            route_errors = errors[method]
            target = np.asarray(item["scoreable"], dtype=bool)
            raw_pose = poses["raw"]
            raw_errors = errors["raw"]
            valid_gt = sequence_info[heldout]["valid_gt"]
            baselines = (
                "spatial_only_fixed_margin_0.01", "nested_selective",
                "nested_constant_switch_cost", "nested_disagreement_cost",
                "linear_interpolation", "confidence_aware", "savgol",
            )
            for baseline in baselines:
                base_pose = poses[baseline]
                base_errors = errors[baseline]
                spatial_support = spatial_common_support(
                    target, route_pose, base_pose
                )
                route_spatial = _spatial_values_on_support(
                    route_errors, spatial_support, raw_errors,
                    np.isfinite(raw_pose).all(axis=-1),
                )
                base_spatial = _spatial_values_on_support(
                    base_errors, spatial_support, raw_errors,
                    np.isfinite(raw_pose).all(axis=-1),
                )
                temporal_support = temporal_common_support(
                    valid_gt, route_pose, base_pose
                )
                route_temporal, _, _ = temporal_metric_values(
                    route_pose, sequence_info[heldout]["gt_xy"], valid_gt,
                    sequence_info[heldout]["diagonal"], args.fps,
                    support=temporal_support,
                )
                base_temporal, _, _ = temporal_metric_values(
                    base_pose, sequence_info[heldout]["gt_xy"], valid_gt,
                    sequence_info[heldout]["diagonal"], args.fps,
                    support=temporal_support,
                )
                for metric in (*SPATIAL_METRICS, *TEMPORAL_METRICS):
                    if metric in route_spatial:
                        route_value = route_spatial[metric]
                        baseline_value = base_spatial[metric]
                    else:
                        route_value = route_temporal[metric]
                        baseline_value = base_temporal[metric]
                    pair_rows.append({
                        "sequence": heldout,
                        "action": item["action"],
                        "condition": condition,
                        "comparison": f"{method}_minus_{baseline}",
                        "method": method,
                        "baseline_method": baseline,
                        "metric": metric,
                        "delta_mean": (
                            float(route_value - baseline_value)
                            if np.isfinite(route_value) and np.isfinite(baseline_value)
                            else np.nan
                        ),
                        "n_common_spatial_points": int(spatial_support.sum()),
                        "n_target_spatial_points": int(target.sum()),
                        "common_spatial_coverage": (
                            float(spatial_support.sum() / target.sum())
                            if target.any() else np.nan
                        ),
                        "n_common_temporal_triples": int(temporal_support.sum()),
                    })

            print(
                f"[{condition}] outer={heldout}: "
                f"selected second-order penalty={chosen_penalty:g}",
                flush=True,
            )

    out.mkdir(parents=True, exist_ok=True)
    sweep_df = pd.DataFrame(sweep_rows)
    selection_df = pd.DataFrame(selection_rows)
    metric_df = pd.DataFrame(metric_rows)
    pair_df = pd.DataFrame(pair_rows)
    sweep_df.to_csv(out / "second_order_inner_sweep.csv", index=False)
    selection_df.to_csv(out / "second_order_penalty_selection.csv", index=False)
    metric_df.to_csv(out / "second_order_metrics.csv", index=False)
    pair_df.to_csv(out / "second_order_paired_per_sequence.csv", index=False)

    summary = metric_df.groupby(["condition", "method"], as_index=False).agg(
        n_sequences=("sequence", "nunique"),
        pck_mean=("pck_torso_0.20", "mean"),
        mean_error_norm_mean=("mean_error_norm", "mean"),
        coverage_mean=("coverage", "mean"),
        false_correction_rate_mean=("false_correction_rate", "mean"),
        repair_fraction_mean=("repair_fraction", "mean"),
        temporal_support_coverage_mean=("temporal_support_coverage", "mean"),
        velocity_error_norm_s_mean=("velocity_error_norm_s", "mean"),
        acceleration_error_norm_s2_mean=("acceleration_error_norm_s2", "mean"),
    )
    summary.to_csv(out / "second_order_condition_summary.csv", index=False)

    rng = np.random.default_rng(args.seed)
    pair_summary_rows = []
    for (condition, comparison, baseline, metric), group in pair_df.groupby(
        ["condition", "comparison", "baseline_method", "metric"], dropna=False
    ):
        values = group["delta_mean"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        low, high = _bootstrap_ci(values, rng, args.bootstrap_samples)
        pair_summary_rows.append({
            "condition": condition,
            "comparison": comparison,
            "baseline_method": baseline,
            "metric": metric,
            "n_paired_sequences": len(values),
            "delta_mean": float(values.mean()) if len(values) else np.nan,
            "delta_ci95_low": low,
            "delta_ci95_high": high,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_unit": "sequence",
        })
    pair_summary_df = pd.DataFrame(pair_summary_rows)
    pair_summary_df.to_csv(out / "second_order_paired_comparison.csv", index=False)

    protocol = {
        "dataset": "Penn Action",
        "official_split": "selected official training sequences only; load_sequence enforces official train membership",
        "selected_sequences": selected,
        "conditions": conditions,
        "candidate_order": names,
        "outer_protocol": "leave-one-sequence-out; outer heldout sequence excluded from predictor fitting and penalty selection",
        "inner_protocol": "action-balanced sequence folds inside each outer-training set; fold-specific ridge predictors score inner validation sequences",
        "method": "per-joint second-order dynamic programming over candidate identities",
        "second_order_pattern": "penalize two consecutive identity changes: c[t-2] != c[t-1] and c[t-1] != c[t]",
        "unary_cost": "inference-time ridge-predicted candidate localization error with the previously nested-selected repair margin",
        "pattern_penalties": penalties,
        "penalty_selection": "inner-only PCK tolerance and coverage/false-correction/temporal-support guardrails; minimize acceleration error then velocity error then penalty",
        "comparators": [
            "nested_selective", "spatial_only_fixed_margin_0.01",
            "nested_constant_switch_cost", "nested_disagreement_cost", *names,
        ],
        "matched_support": "identical finite GT-scoreable spatial points and GT-visible temporal triples where both methods are finite",
        "ground_truth_use": "only for training error-predictor targets on non-heldout sequences, inner penalty selection and scoring; never used by the routing function",
        "official_test_split_read": False,
        "limitations": [
            "Development-only analysis of selected Penn Action official-training sequences.",
            "The second-order pattern penalty is a heuristic; superiority must be demonstrated empirically.",
            "The optimizer is joint-wise and does not enforce skeletal consistency.",
            "The method is offline/non-causal because the feature set and full-sequence optimization use future frames.",
            "Temporal errors measure agreement with dataset annotations, not biomechanical ground truth.",
        ],
        "source_selective_repair_output": str(source_out),
        "source_first_order_results": str(args.first_order_results.resolve()),
        "fps_assumed": args.fps,
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_unit": "sequence",
    }
    (out / "second_order_metadata.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    print("\n=== Second-order condition summary ===")
    print(summary.round(5).to_string(index=False))
    print("\n=== Matched-support paired comparison ===")
    if not pair_summary_df.empty:
        print(pair_summary_df.round(6).to_string(index=False))
    print(f"\nSaved second-order results under {out}")
    print("Development-only. Official Penn Action test split was not accessed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
