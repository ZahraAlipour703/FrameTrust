#!/usr/bin/env python3
"""Attribute inner-validation false-correction failures to joints and frames.

This is a cache-only, post-hoc diagnostic for the nested pattern-prior
experiment. It selects recurrent validation sequences from the saved
inner-sweep argmax IDs, then reconstructs the exact outer/inner training split,
spatial Ridge model, and training-only pattern prior for representative
worst-case settings. It reports which raw-correct frame/joints become incorrect
under second-order routing relative to the fixed-margin spatial baseline.

No model parameters, guardrails, or selection rules are changed. The official
Penn Action test split is not read.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from frametrust.selective import (  # noqa: E402
    apply_candidate_choices,
    predict_candidate_errors,
    select_candidates,
)
from frametrust.sequence_routing import route_candidate_sequence  # noqa: E402
from evaluate_pattern_prior_second_order_routing import (  # noqa: E402
    SPATIAL_MARGIN,
    _make_pattern_prior,
    _sample_gt_valid_centers,
    _sequence_pattern_targets,
    second_order_route,
)
from evaluate_selective_repair import _fit_selector_for_sequences  # noqa: E402
from evaluate_sequence_routing import (  # noqa: E402
    _action_balanced_folds,
    _load_cache_item,
    _sequence_spatial_metrics,
)
from evaluate_temporal_risk_predictability import _load_sequence_info  # noqa: E402
from penn_action_development import JOINT_NAMES  # noqa: E402


def _parse_sequence_ids(value: Any) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return sorted({part.strip().zfill(4) for part in str(value).split(";") if part.strip()})


def select_diagnostic_cases(
    inner_sweep: pd.DataFrame,
    top_sequences_per_condition: int = 5,
    examples_per_sequence_condition: int = 3,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Choose recurrent positive-delta offenders and representative worst cases.

    Recurrence counts how many second-order (outer, condition, lambda, rho)
    configurations identify a sequence as the maximum false-correction
    offender. Zero/negative maxima are excluded because all-sequence ties at
    zero do not identify a failure.
    """
    required = {
        "outer_heldout_sequence",
        "condition",
        "selection_kind",
        "temporal_weight",
        "switch_penalty",
        "false_correction_delta_max",
        "false_correction_delta_max_sequence_ids",
    }
    missing = required - set(inner_sweep.columns)
    if missing:
        raise ValueError(f"Inner-sweep CSV is missing columns: {sorted(missing)}")
    if top_sequences_per_condition < 1 or examples_per_sequence_condition < 1:
        raise ValueError("Top sequence and example counts must be positive")

    second = inner_sweep[
        inner_sweep["selection_kind"].astype(str).eq("second_order")
    ].copy()
    second["false_correction_delta_max"] = pd.to_numeric(
        second["false_correction_delta_max"], errors="coerce"
    )
    second = second[
        np.isfinite(second["false_correction_delta_max"])
        & (second["false_correction_delta_max"] > 1e-12)
    ].copy()

    cases: list[dict[str, Any]] = []
    recurrence_summary: dict[str, dict[str, int]] = {}
    for condition in sorted(second["condition"].astype(str).unique()):
        condition_rows = second[second["condition"].astype(str).eq(condition)]
        counts: Counter[str] = Counter()
        row_ids: dict[int, list[str]] = {}
        for idx, row in condition_rows.iterrows():
            ids = _parse_sequence_ids(row["false_correction_delta_max_sequence_ids"])
            row_ids[idx] = ids
            counts.update(ids)

        ordered = sorted(counts, key=lambda seq: (-counts[seq], seq))
        top_ids = ordered[:top_sequences_per_condition]
        recurrence_summary[condition] = {seq: int(counts[seq]) for seq in top_ids}

        for rank, sequence in enumerate(top_ids, start=1):
            offenders = condition_rows[
                condition_rows.index.map(lambda idx: sequence in row_ids.get(idx, []))
            ].copy()
            offenders = offenders.sort_values(
                ["false_correction_delta_max", "outer_heldout_sequence"],
                ascending=[False, True],
            )
            selected_rows: list[pd.Series] = []
            seen_outer: set[str] = set()
            # First prefer distinct outer folds, avoiding repeated evidence from
            # one outer split. A second pass fills any remaining slots.
            for unique_outer_pass in (True, False):
                for _, row in offenders.iterrows():
                    outer = str(row["outer_heldout_sequence"]).zfill(4)
                    if unique_outer_pass and outer in seen_outer:
                        continue
                    if not unique_outer_pass and any(
                        str(existing["outer_heldout_sequence"]).zfill(4) == outer
                        for existing in selected_rows
                    ):
                        continue
                    selected_rows.append(row)
                    seen_outer.add(outer)
                    if len(selected_rows) >= examples_per_sequence_condition:
                        break
                if len(selected_rows) >= examples_per_sequence_condition:
                    break

            for example_rank, row in enumerate(selected_rows, start=1):
                cases.append({
                    "condition": condition,
                    "validation_sequence": sequence,
                    "recurrence_count": int(counts[sequence]),
                    "sequence_rank_within_condition": rank,
                    "example_rank": example_rank,
                    "outer_heldout_sequence": str(row["outer_heldout_sequence"]).zfill(4),
                    "temporal_weight": float(row["temporal_weight"]),
                    "switch_penalty": float(row["switch_penalty"]),
                    "saved_false_correction_delta_max": float(
                        row["false_correction_delta_max"]
                    ),
                    "saved_argmax_sequence_ids": str(
                        row["false_correction_delta_max_sequence_ids"]
                    ),
                })

    if not cases:
        raise RuntimeError(
            "No positive second-order false-correction argmax cases were found. "
            "Check that the supplied experiment directory is the micro-lambda full-validation run."
        )
    return pd.DataFrame(cases), recurrence_summary


def _false_correction_masks(
    item: dict[str, Any],
    choices: np.ndarray,
    names: list[str],
) -> dict[str, np.ndarray]:
    """Reproduce the evaluator's frame/joint false-correction definition."""
    target = np.asarray(item["scoreable"], dtype=bool)
    errors = np.asarray(item["errors"], dtype=float)
    raw_finite = np.isfinite(np.asarray(item["raw"], dtype=float)).all(axis=-1)
    raw_correct = target & raw_finite & np.isfinite(errors[..., 0]) & (errors[..., 0] <= 0.20)
    selected_error = np.take_along_axis(errors, choices[..., None], axis=-1)[..., 0]
    selected_pose = apply_candidate_choices(item["candidates"], choices, names)
    selected_finite = np.isfinite(selected_pose).all(axis=-1)
    harmed = raw_correct & (~selected_finite | (selected_error > 0.20))
    return {
        "raw_correct": raw_correct,
        "selected_error": selected_error,
        "selected_finite": selected_finite,
        "harmed": harmed,
    }


def _case_identifier(case: dict[str, Any]) -> str:
    return (
        f"{case['condition']}__val{case['validation_sequence']}"
        f"__outer{case['outer_heldout_sequence']}"
        f"__lam{case['temporal_weight']:g}__rho{case['switch_penalty']:g}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-out", type=Path,
        default=Path("outputs/selective_repair_crossfit"),
        help="Original selective-repair output containing run_metadata.json and feature_cache/.",
    )
    parser.add_argument(
        "--experiment-out", type=Path,
        default=Path("research_results/pattern_prior_micro_lambda_full_validation_v1"),
        help="Published pattern-prior experiment directory containing pattern_prior_second_order_inner_sweep.csv and metadata JSON.",
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("data/external/Penn_Action"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("research_results/pattern_prior_micro_lambda_full_validation_v1/sequence_false_correction_audit_v1"),
    )
    parser.add_argument("--top-sequences-per-condition", type=int, default=5)
    parser.add_argument("--examples-per-sequence-condition", type=int, default=3)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--inner-validation-sequences-per-fold", type=int, default=29)
    parser.add_argument("--max-pattern-centers-per-sequence", type=int, default=64)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    if args.fps <= 0 or args.inner_folds < 2:
        parser.error("FPS must be positive and inner-folds must be >=2")
    if args.inner_validation_sequences_per_fold < 1:
        parser.error("inner-validation-sequences-per-fold must be >=1")
    if args.max_pattern_centers_per_sequence < 8:
        parser.error("max-pattern-centers-per-sequence must be >=8")

    source_out = args.source_out.resolve()
    experiment_out = args.experiment_out.resolve()
    output_dir = args.out.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_metadata_path = source_out / "run_metadata.json"
    experiment_metadata_path = experiment_out / "pattern_prior_second_order_metadata.json"
    inner_sweep_path = experiment_out / "pattern_prior_second_order_inner_sweep.csv"
    cache_dir = source_out / "feature_cache"
    for path in (source_metadata_path, experiment_metadata_path, inner_sweep_path, cache_dir):
        if not path.exists():
            raise FileNotFoundError(f"Required source artifact not found: {path}")

    source_metadata = json.loads(source_metadata_path.read_text(encoding="utf-8"))
    experiment_metadata = json.loads(experiment_metadata_path.read_text(encoding="utf-8"))
    selected = [str(value).zfill(4) for value in source_metadata["selected_sequences"]]
    conditions = list(source_metadata["conditions"])
    names = list(source_metadata["candidate_order"])
    signature = str(source_metadata["feature_cache"]["signature"])
    ridge = float(source_metadata.get("ridge", 10.0))

    if selected != [str(value).zfill(4) for value in experiment_metadata["selected_sequences"]]:
        raise ValueError("Source cache and pattern-prior experiment use different selected sequence lists")
    if conditions != list(experiment_metadata["conditions"]):
        raise ValueError("Source cache and experiment condition lists do not match")
    if names != list(experiment_metadata["candidate_order"]):
        raise ValueError("Source cache and experiment candidate order do not match")
    if experiment_metadata.get("official_test_split_read") is not False:
        raise ValueError("Experiment metadata does not confirm official_test_split_read=false")
    if int(experiment_metadata.get("inner_validation_sequences_per_fold", -1)) != args.inner_validation_sequences_per_fold:
        raise ValueError(
            "Inner validation count does not match experiment metadata. "
            "Pass --inner-validation-sequences-per-fold with the recorded value."
        )
    if not names or names[0] != "raw":
        raise ValueError("Candidate order must begin with raw")

    inner_sweep = pd.read_csv(
        inner_sweep_path,
        dtype={
            "outer_heldout_sequence": str,
            "false_correction_delta_max_sequence_ids": str,
        },
    )
    cases_df, recurrence_summary = select_diagnostic_cases(
        inner_sweep,
        top_sequences_per_condition=args.top_sequences_per_condition,
        examples_per_sequence_condition=args.examples_per_sequence_condition,
    )
    cases_df.to_csv(output_dir / "inner_false_correction_case_selection.csv", index=False)

    print("Recurring positive-delta validation sequences:", flush=True)
    for condition, counts in recurrence_summary.items():
        print(f"  {condition}: " + ", ".join(
            f"{sequence} ({count})" for sequence, count in counts.items()
        ), flush=True)

    summary_rows: list[dict[str, Any]] = []
    joint_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    reconstruction_checks: list[dict[str, Any]] = []

    # The original evaluator numbers conditions from one and uses the same
    # condition-specific seed offsets for pattern-center sampling and folds.
    for condition_idx, condition in enumerate(conditions, start=1):
        condition_cases = cases_df[cases_df["condition"].eq(condition)]
        if condition_cases.empty:
            continue
        print(f"\nReconstructing inner folds for {condition}...", flush=True)

        cache: dict[tuple[str, str], dict[str, Any]] = {}
        infos: dict[str, dict[str, Any]] = {}
        for sequence in selected:
            cache_path = cache_dir / f"{sequence}_{condition}.npz"
            cache[(sequence, condition)] = _load_cache_item(
                cache_path, names, signature,
            )
            infos[sequence] = _load_sequence_info(
                args.dataset_root.resolve(),
                sequence,
                cache[(sequence, condition)]["gt_xy"],
            )

        pattern_targets: dict[str, np.ndarray] = {}
        for sequence_idx, sequence in enumerate(selected):
            centers = _sample_gt_valid_centers(
                infos[sequence]["valid_gt"],
                args.max_pattern_centers_per_sequence,
                args.seed + condition_idx * 100003 + sequence_idx * 1009,
            )
            pattern_targets[sequence] = _sequence_pattern_targets(
                cache[(sequence, condition)],
                infos[sequence],
                names,
                centers,
                args.fps,
            )

        # Refit each unique inner fold only once. Its model and prior are shared
        # by all validation sequences and all lambda/rho settings in that fold.
        fold_fits: dict[tuple[str, int], tuple[dict[str, Any], np.ndarray, list[str]]] = {}
        prediction_cache: dict[tuple[str, int, str], np.ndarray] = {}
        baseline_choice_cache: dict[tuple[str, int, str], np.ndarray] = {}

        for case in condition_cases.to_dict(orient="records"):
            outer = str(case["outer_heldout_sequence"]).zfill(4)
            validation_sequence = str(case["validation_sequence"]).zfill(4)
            outer_idx = selected.index(outer)
            outer_training = [sequence for sequence in selected if sequence != outer]
            folds = _action_balanced_folds(
                cache,
                condition,
                outer_training,
                args.inner_folds,
                args.seed + 1009 * outer_idx + 9176 * condition_idx,
            )
            fold_idx = next(
                (idx for idx, fold in enumerate(folds) if validation_sequence in fold),
                None,
            )
            if fold_idx is None:
                raise ValueError(
                    f"Validation sequence {validation_sequence} is not in an inner fold "
                    f"for outer={outer}, condition={condition}"
                )
            validation_fold = list(folds[fold_idx])
            if args.inner_validation_sequences_per_fold < len(validation_fold):
                raise ValueError(
                    "This diagnostic expects every member of each inner validation fold "
                    "to have been evaluated. The supplied experiment uses a full-fold "
                    "validation count, so check the CLI argument."
                )
            fit_key = (outer, fold_idx)
            if fit_key not in fold_fits:
                validation_set = set(validation_fold)
                inner_training = [
                    sequence for sequence in outer_training
                    if sequence not in validation_set
                ]
                spatial_model = _fit_selector_for_sequences(
                    cache,
                    condition,
                    inner_training,
                    ridge,
                    f"sequence false-correction audit outer={outer}, fold={fold_idx}, condition={condition}",
                )
                inner_prior, _, _ = _make_pattern_prior(
                    inner_training, pattern_targets,
                )
                fold_fits[fit_key] = (spatial_model, inner_prior, inner_training)

            spatial_model, inner_prior, inner_training = fold_fits[fit_key]
            pred_key = (outer, fold_idx, validation_sequence)
            if pred_key not in prediction_cache:
                prediction_cache[pred_key] = predict_candidate_errors(
                    spatial_model,
                    cache[(validation_sequence, condition)]["features"],
                )
                baseline_choice_cache[pred_key] = select_candidates(
                    prediction_cache[pred_key], SPATIAL_MARGIN,
                )

            item = cache[(validation_sequence, condition)]
            predicted = prediction_cache[pred_key]
            baseline_choices = baseline_choice_cache[pred_key]
            temporal_weight = float(case["temporal_weight"])
            switch_penalty = float(case["switch_penalty"])
            routed_choices = second_order_route(
                predicted,
                item["candidates"],
                names,
                inner_prior,
                temporal_weight=temporal_weight,
                switch_penalty=switch_penalty,
                min_predicted_gain=SPATIAL_MARGIN,
            )
            matched_first_order_choices = route_candidate_sequence(
                predicted,
                item["candidates"],
                names,
                min_predicted_gain=SPATIAL_MARGIN,
                switch_penalty=switch_penalty,
                mode="constant",
                torso_scale=item["torso_scale"],
            )

            baseline = _false_correction_masks(item, baseline_choices, names)
            routed = _false_correction_masks(item, routed_choices, names)
            first_order = _false_correction_masks(item, matched_first_order_choices, names)
            denominator = int(baseline["raw_correct"].sum())
            baseline_harms = int(baseline["harmed"].sum())
            routed_harms = int(routed["harmed"].sum())
            first_harms = int(first_order["harmed"].sum())
            baseline_rate = baseline_harms / denominator if denominator else float("nan")
            routed_rate = routed_harms / denominator if denominator else float("nan")
            first_rate = first_harms / denominator if denominator else float("nan")
            observed_delta = (
                routed_rate - baseline_rate
                if np.isfinite(routed_rate) and np.isfinite(baseline_rate)
                else float("nan")
            )
            saved_delta = float(case["saved_false_correction_delta_max"])
            delta_match = bool(
                np.isfinite(observed_delta)
                and np.isclose(observed_delta, saved_delta, rtol=0.0, atol=1e-9)
            )

            case_id = _case_identifier(case)
            summary_rows.append({
                **case,
                "case_id": case_id,
                "action": item["action"],
                "inner_fold": int(fold_idx),
                "n_inner_training_sequences": len(inner_training),
                "n_inner_validation_sequences_in_fold": len(validation_fold),
                "n_raw_correct_frame_joints": denominator,
                "spatial_baseline_false_corrections": baseline_harms,
                "spatial_baseline_false_correction_rate": baseline_rate,
                "matched_first_order_false_corrections": first_harms,
                "matched_first_order_false_correction_rate": first_rate,
                "second_order_false_corrections": routed_harms,
                "second_order_false_correction_rate": routed_rate,
                "reconstructed_false_correction_delta": observed_delta,
                "saved_delta_reconstruction_abs_error": (
                    abs(observed_delta - saved_delta) if np.isfinite(observed_delta) else float("nan")
                ),
                "saved_delta_reconstruction_match": delta_match,
                "new_harms_vs_spatial": int((routed["harmed"] & ~baseline["harmed"]).sum()),
                "rescues_vs_spatial": int((baseline["harmed"] & ~routed["harmed"]).sum()),
                "new_harms_vs_matched_first_order": int(
                    (routed["harmed"] & ~first_order["harmed"]).sum()
                ),
                "rescues_vs_matched_first_order": int(
                    (first_order["harmed"] & ~routed["harmed"]).sum()
                ),
                "n_choices_changed_vs_spatial": int(
                    (routed_choices != baseline_choices)[baseline["raw_correct"]].sum()
                ),
            })
            reconstruction_checks.append({
                "case_id": case_id,
                "condition": condition,
                "validation_sequence": validation_sequence,
                "outer_heldout_sequence": outer,
                "temporal_weight": temporal_weight,
                "switch_penalty": switch_penalty,
                "saved_delta": saved_delta,
                "reconstructed_delta": observed_delta,
                "absolute_error": (
                    abs(observed_delta - saved_delta) if np.isfinite(observed_delta) else float("nan")
                ),
                "match_at_1e-9": delta_match,
            })

            # Joint attribution is the primary diagnostic unit. It is calculated
            # only on frame/joints where raw was correct, matching the metric's
            # denominator exactly.
            raw_correct = baseline["raw_correct"]
            for joint_idx, joint_name in enumerate(JOINT_NAMES):
                mask = raw_correct[:, joint_idx]
                if not mask.any():
                    continue
                base_harm = baseline["harmed"][:, joint_idx] & mask
                first_harm = first_order["harmed"][:, joint_idx] & mask
                routed_harm = routed["harmed"][:, joint_idx] & mask
                joint_rows.append({
                    "case_id": case_id,
                    "condition": condition,
                    "validation_sequence": validation_sequence,
                    "outer_heldout_sequence": outer,
                    "action": item["action"],
                    "joint": joint_name,
                    "n_raw_correct_frame_joints": int(mask.sum()),
                    "spatial_baseline_false_corrections": int(base_harm.sum()),
                    "matched_first_order_false_corrections": int(first_harm.sum()),
                    "second_order_false_corrections": int(routed_harm.sum()),
                    "new_harms_vs_spatial": int((routed_harm & ~base_harm).sum()),
                    "rescues_vs_spatial": int((base_harm & ~routed_harm).sum()),
                })

            # Keep every raw-correct point at which the routed decision differs
            # from the spatial baseline or any comparator is harmful.
            changed = routed_choices != baseline_choices
            relevant = raw_correct & (
                changed | baseline["harmed"] | routed["harmed"] | first_order["harmed"]
            )
            for frame_idx, joint_idx in np.argwhere(relevant):
                t, j = int(frame_idx), int(joint_idx)
                prev_route = int(routed_choices[t - 1, j]) if t > 0 else -1
                next_route = int(routed_choices[t + 1, j]) if t + 1 < len(routed_choices) else -1
                point_rows.append({
                    "case_id": case_id,
                    "condition": condition,
                    "validation_sequence": validation_sequence,
                    "outer_heldout_sequence": outer,
                    "action": item["action"],
                    "frame_index_zero_based": t,
                    "time_seconds_at_30fps": t / args.fps,
                    "joint": JOINT_NAMES[j],
                    "raw_error_norm": float(item["errors"][t, j, 0]),
                    "spatial_candidate": names[int(baseline_choices[t, j])],
                    "matched_first_order_candidate": names[int(matched_first_order_choices[t, j])],
                    "second_order_candidate": names[int(routed_choices[t, j])],
                    "second_order_candidate_at_previous_frame": (
                        names[prev_route] if prev_route >= 0 else ""
                    ),
                    "second_order_candidate_at_next_frame": (
                        names[next_route] if next_route >= 0 else ""
                    ),
                    "spatial_selected_error_norm": float(baseline["selected_error"][t, j]),
                    "matched_first_order_selected_error_norm": float(first_order["selected_error"][t, j]),
                    "second_order_selected_error_norm": float(routed["selected_error"][t, j]),
                    "spatial_false_correction": bool(baseline["harmed"][t, j]),
                    "matched_first_order_false_correction": bool(first_order["harmed"][t, j]),
                    "second_order_false_correction": bool(routed["harmed"][t, j]),
                    "new_harm_vs_spatial": bool(routed["harmed"][t, j] and not baseline["harmed"][t, j]),
                    "rescued_vs_spatial": bool(baseline["harmed"][t, j] and not routed["harmed"][t, j]),
                    "new_harm_vs_matched_first_order": bool(
                        routed["harmed"][t, j] and not first_order["harmed"][t, j]
                    ),
                    "choice_changed_vs_spatial": bool(changed[t, j]),
                    "second_order_switch_at_previous_boundary": bool(
                        t > 0 and routed_choices[t, j] != routed_choices[t - 1, j]
                    ),
                    "second_order_switch_at_next_boundary": bool(
                        t + 1 < len(routed_choices) and routed_choices[t + 1, j] != routed_choices[t, j]
                    ),
                })

        del cache, infos, pattern_targets, fold_fits, prediction_cache, baseline_choice_cache

    summary_df = pd.DataFrame(summary_rows)
    joint_df = pd.DataFrame(joint_rows)
    points_df = pd.DataFrame(point_rows)
    checks_df = pd.DataFrame(reconstruction_checks)
    summary_df.to_csv(output_dir / "inner_false_correction_case_summary.csv", index=False)
    joint_df.to_csv(output_dir / "inner_false_correction_joint_summary.csv", index=False)
    points_df.to_csv(output_dir / "inner_false_correction_point_events.csv", index=False)
    checks_df.to_csv(output_dir / "inner_false_correction_reconstruction_checks.csv", index=False)

    n_checks = int(len(checks_df))
    n_matches = int(checks_df["match_at_1e-9"].sum()) if n_checks else 0
    audit_metadata = {
        "experiment": "pattern_prior_inner_sequence_false_correction_attribution",
        "input_experiment": str(experiment_out),
        "source_cache": str(source_out),
        "dataset": "Penn Action",
        "official_split": "selected official training sequences only; sequence loader validates train membership",
        "official_test_split_read": False,
        "selected_sequences": selected,
        "conditions": conditions,
        "candidate_order": names,
        "case_selection": {
            "source": "second-order inner-sweep false_correction_delta_max_sequence_ids",
            "only_positive_false_correction_deltas": True,
            "top_sequences_per_condition": args.top_sequences_per_condition,
            "examples_per_sequence_condition": args.examples_per_sequence_condition,
            "recurrence_counts": recurrence_summary,
            "representative_case_rule": (
                "For each recurrent validation sequence, choose up to the requested number "
                "of largest positive argmax deltas from distinct outer-heldout folds."
            ),
        },
        "reconstruction": {
            "spatial_predictor": "same inner-training sequence set and Ridge fitting helper as original evaluator",
            "pattern_prior": "same GT-valid center sampling offsets and sequence-balanced training-only prior helper as original evaluator",
            "inner_folds": args.inner_folds,
            "inner_validation_sequences_per_fold": args.inner_validation_sequences_per_fold,
            "max_pattern_centers_per_sequence": args.max_pattern_centers_per_sequence,
            "seed": args.seed,
            "fps_assumed": args.fps,
            "spatial_margin": SPATIAL_MARGIN,
            "positive_temporal_weight_and_switch_penalty": "taken directly from the saved inner-sweep row",
            "reconstructed_saved_delta_matches": n_matches,
            "reconstructed_saved_delta_cases": n_checks,
            "match_tolerance": 1e-9,
        },
        "false_correction_definition": (
            "Among scoreable GT-valid raw frame/joints whose raw torso-normalized error "
            "is <=0.20, fraction where the selected candidate is non-finite or has "
            "torso-normalized error >0.20."
        ),
        "ground_truth_usage": (
            "Validation-sequence GT is used only to score cached candidate errors after "
            "the spatial predictor and pattern prior have been fitted without that "
            "inner-validation fold. Training-sequence GT contributes to model/prior fitting "
            "as in the original nested evaluator."
        ),
        "guardrails_changed": False,
        "model_retraining_or_inference": (
            "No MediaPipe inference is rerun. The Ridge predictor and temporal prior are "
            "reconstructed for the selected inner folds from the existing feature cache."
        ),
        "limitations": [
            "This is a targeted diagnostic sample of recurrent worst-case validation sequences, not a new performance estimate.",
            "The selected top offenders are chosen from the same inner-validation outcomes being diagnosed; these outputs must not be used as an additional tuning set.",
            "Frame indices are zero-based; seconds use the assumed FPS recorded above.",
            "A false-correction attribution is spatial/localization-specific and does not by itself establish a temporal mechanism or causality.",
            "The official test split is not accessed.",
        ],
    }
    (output_dir / "inner_false_correction_audit_metadata.json").write_text(
        json.dumps(audit_metadata, indent=2), encoding="utf-8",
    )

    print("\nSequence-level reconstruction check:")
    print(f"  matched saved argmax deltas: {n_matches}/{n_checks}")
    print(f"  case summaries: {len(summary_df)}")
    print(f"  joint summary rows: {len(joint_df)}")
    print(f"  point-event rows: {len(points_df)}")
    if n_checks and n_matches != n_checks:
        print(
            "WARNING: some reconstructed deltas do not exactly match the saved "
            "inner-sweep maxima. Check --seed, --inner-folds, and "
            "--max-pattern-centers-per-sequence before interpreting attribution."
        )
    print(f"\nSaved diagnostic outputs under: {output_dir}")
    print("No guardrails were changed; official test split was not read.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
