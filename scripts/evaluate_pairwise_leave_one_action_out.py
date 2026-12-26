#!/usr/bin/env python3
"""Leave-one-action-out evaluation of the frozen FrameTrust pairwise selector.

Reuses completed pairwise-benefit caches. Does not run MediaPipe, inspect Penn
Action test data, tune thresholds, or change the prior cross-validation outputs.
"""
from __future__ import annotations

import argparse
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

METRICS = (
    "pck_0.20", "mean_error_clipped", "coverage", "false_correction_rate",
    "repair_fraction", "beneficial_fraction_among_repairs",
    "harmful_fraction_among_repairs", "mean_actual_gain_vs_raw",
)


def leave_one_action_out_splits(action_by_sequence: dict[str, str]):
    """Return held-out action, training sequence IDs, and validation sequence IDs."""
    if not action_by_sequence:
        raise ValueError("At least one sequence/action mapping is required.")
    actions = sorted(set(action_by_sequence.values()))
    if len(actions) < 3:
        raise ValueError("At least three distinct actions are required.")
    splits = []
    for held_out in actions:
        train = sorted(s for s, action in action_by_sequence.items() if action != held_out)
        validation = sorted(s for s, action in action_by_sequence.items() if action == held_out)
        if not train or not validation or set(train).intersection(validation):
            raise RuntimeError(f"Invalid sequence split for held-out action {held_out}.")
        if any(action_by_sequence[s] == held_out for s in train):
            raise RuntimeError(f"Held-out action {held_out} remains in training.")
        splits.append((held_out, train, validation))
    return splits


def _source_metadata_path(metadata: dict[str, Any], explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    stored = str(metadata.get("base_source_metadata", "")).strip()
    if stored:
        candidates.append(Path(stored))
    candidates.append(ROOT / "outputs" / "selective_repair_crossfit" / "run_metadata.json")
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            pass
    raise FileNotFoundError(
        "Original 30-sequence cross-fit metadata not found. Pass --source-metadata. "
        + "; ".join(str(p) for p in candidates)
    )


def _load_new_cache(path: Path, condition: str, candidate_count: int) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing cached features: {path}. This evaluator never reruns inference."
        )
    with np.load(path, allow_pickle=False) as saved:
        required = {"action", "features", "errors", "scoreable", "candidate_finite"}
        missing = required - set(saved.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        item = {
            "action": str(saved["action"].item()),
            "features": saved["features"].astype(np.float32, copy=True),
            "errors": saved["errors"].astype(np.float32, copy=True),
            "scoreable": saved["scoreable"].astype(bool, copy=True),
            "candidate_finite": saved["candidate_finite"].astype(bool, copy=True),
            "condition": condition,
        }
    if item["features"].ndim != 3:
        raise ValueError(f"Invalid feature dimensions in {path}: {item['features'].shape}")
    expected = (*item["scoreable"].shape, candidate_count)
    if item["scoreable"].shape != item["features"].shape[:2]:
        raise ValueError(f"Scoreable mask shape mismatch in {path}.")
    if item["errors"].shape != expected or item["candidate_finite"].shape != expected:
        raise ValueError(f"Candidate array shape mismatch in {path}.")
    if not np.isfinite(item["features"]).all() or not np.isfinite(item["errors"]).all():
        raise ValueError(f"Non-finite cache values in {path}.")
    return item


def load_completed_pairwise_cache(run_dir: Path, explicit_source: Path | None):
    """Load caches and verify provenance, split, action labels, and array shapes."""
    metadata_path = run_dir / "run_metadata.json"
    cohort_path = run_dir / "sequence_cohort.csv"
    if not metadata_path.is_file() or not cohort_path.is_file():
        raise FileNotFoundError(f"{run_dir} must contain run_metadata.json and sequence_cohort.csv.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    official_split = str(metadata.get("official_split", "")).lower()
    if "training only" not in official_split:
        raise ValueError("Source run is not certified as official-training-only.")
    if metadata.get("official_test_split_opened") is not False:
        raise ValueError("Source run does not certify that the official test split remained unopened.")
    if metadata.get("features_use_ground_truth") is not False:
        raise ValueError("Source run does not certify ground-truth-free inference features.")
    if metadata.get("ground_truth_used_only_for_training_targets_and_evaluation") is not True:
        raise ValueError("Source run lacks the expected target/feature separation.")

    conditions = [str(x) for x in metadata.get("conditions", [])]
    candidates = [str(x) for x in metadata.get("candidate_order", [])]
    if conditions != list(pairwise.CONDITIONS):
        raise ValueError(f"Unexpected condition list: {conditions}")
    if candidates != list(pairwise.DEFAULT_CANDIDATES):
        raise ValueError(f"Unexpected candidate order: {candidates}")
    evaluation = [str(x).zfill(4) for x in metadata.get("evaluation_sequences", [])]
    base = [str(x).zfill(4) for x in metadata.get("base_sequences_reused", [])]
    selected = [str(x).zfill(4) for x in metadata.get("selected_sequences", [])]
    if not evaluation or len(evaluation) != len(set(evaluation)):
        raise ValueError("Missing or duplicate evaluation sequence IDs.")
    if not set(evaluation).issubset(selected) or not set(base).issubset(selected):
        raise ValueError("Sequence metadata are internally inconsistent.")

    original_path = _source_metadata_path(metadata, explicit_source)
    original = json.loads(original_path.read_text(encoding="utf-8"))
    original["_metadata_path"] = str(original_path)
    original_ids, original_conditions, old_cache, signature = pairwise.validate_source_metadata(original)
    if set(original_ids) != set(base) or original_conditions != conditions:
        raise ValueError("Original source metadata do not match the completed pairwise run.")
    if not old_cache.is_dir():
        raise FileNotFoundError(f"Original 30-sequence cache not found: {old_cache}")
    if metadata.get("base_source_cache_signature") != signature:
        raise ValueError("Original feature-cache signature does not match the pairwise run.")

    cohort = pd.read_csv(cohort_path, dtype={"sequence": str})
    required = {"sequence", "action", "evaluation_included"}
    if required - set(cohort.columns):
        raise ValueError(f"sequence_cohort.csv is missing {sorted(required - set(cohort.columns))}")
    cohort["sequence"] = cohort["sequence"].astype(str).str.zfill(4)
    action_lookup = cohort.set_index("sequence")["action"].astype(str).to_dict()
    included = cohort.set_index("sequence")["evaluation_included"].astype(str).str.lower().isin(
        {"true", "1", "yes"}
    ).to_dict()
    if set(evaluation) - set(action_lookup) or any(not included.get(s, False) for s in evaluation):
        raise ValueError("Evaluation sequence membership does not match sequence_cohort.csv.")

    new_cache = run_dir / "feature_cache_new_sequences"
    cache = {}
    base_set = set(base)
    for sequence in evaluation:
        for condition in conditions:
            if sequence in base_set:
                path = old_cache / f"{sequence}_{condition}.npz"
                item = pairwise._load_cached_item(path, signature, candidates)
                item["condition"] = condition
            else:
                path = new_cache / f"{sequence}_{condition}.npz"
                item = _load_new_cache(path, condition, len(candidates))
            if item["action"] != action_lookup[sequence]:
                raise ValueError(
                    f"Action mismatch for {sequence}: cache={item['action']!r}, "
                    f"cohort={action_lookup[sequence]!r}."
                )
            cache[(sequence, condition)] = item

    action_by_sequence = {}
    for sequence in evaluation:
        labels = {cache[(sequence, c)]["action"] for c in conditions}
        if len(labels) != 1:
            raise ValueError(f"Action labels differ across conditions for {sequence}: {labels}")
        action_by_sequence[sequence] = labels.pop()
    return cache, evaluation, conditions, candidates, action_by_sequence, metadata


def _aggregate_sequence(metrics: pd.DataFrame) -> pd.DataFrame:
    aggregations = {"n_sequences": ("sequence", "nunique")}
    for metric in METRICS:
        aggregations[f"{metric}_sequence_macro"] = (metric, "mean")
    return metrics.groupby(["condition", "method"], as_index=False).agg(**aggregations)


def _aggregate_action(metrics: pd.DataFrame) -> pd.DataFrame:
    aggregations = {"n_sequences": ("sequence", "nunique")}
    for metric in METRICS:
        aggregations[f"{metric}_sequence_macro"] = (metric, "mean")
    return metrics.groupby(["condition", "action", "method"], as_index=False).agg(**aggregations)


def _action_macro(action_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (condition, method), group in action_summary.groupby(["condition", "method"], sort=True):
        row = {
            "condition": condition, "method": method,
            "n_actions": int(group["action"].nunique()),
            "n_sequences": int(group["n_sequences"].sum()),
        }
        for metric in METRICS:
            row[f"{metric}_action_macro"] = float(
                group[f"{metric}_sequence_macro"].mean()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_action_bootstrap(action_summary: pd.DataFrame, samples: int, seed: int) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for condition in sorted(action_summary["condition"].unique()):
        subset = action_summary[action_summary["condition"] == condition]
        for metric in METRICS:
            wide = subset.pivot(index="action", columns="method", values=f"{metric}_sequence_macro")
            if "pairwise_benefit_selective" not in wide.columns:
                continue
            for baseline in pairwise.DEFAULT_CANDIDATES:
                if baseline not in wide.columns:
                    continue
                paired = wide[["pairwise_benefit_selective", baseline]].dropna()
                if paired.empty:
                    continue
                delta = (paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy(float)
                low, high = pairwise._bootstrap_mean_ci(delta, rng, samples)
                rows.append({
                    "condition": condition,
                    "comparison": f"pairwise_benefit_selective_minus_{baseline}",
                    "baseline": baseline, "metric": metric,
                    "n_paired_actions": len(delta), "delta_action_macro": float(delta.mean()),
                    "delta_ci95_low": low, "delta_ci95_high": high,
                    "bootstrap_samples": samples, "bootstrap_unit": "action",
                })
    return pd.DataFrame(rows)


def _classifier_summaries(detail: pd.DataFrame, samples: int, seed: int):
    metric_names = [
        "brier", "log_loss", "auc", "precision_at_threshold",
        "recall_at_threshold", "predicted_positive_fraction", "positive_prevalence",
    ]
    keys = ["condition", "action", "candidate", "target"]
    aggregations = {"n_sequences": ("sequence", "nunique"), "n_points": ("n_points", "sum")}
    for metric in metric_names:
        aggregations[f"{metric}_action_macro"] = (metric, "mean")
    by_action = detail.groupby(keys, as_index=False).agg(**aggregations)
    rows = []
    rng = np.random.default_rng(seed)
    for (condition, candidate, target), group in by_action.groupby(
        ["condition", "candidate", "target"], sort=True
    ):
        row = {
            "condition": condition, "candidate": candidate, "target": target,
            "n_actions": int(group["action"].nunique()),
            "n_sequences": int(group["n_sequences"].sum()),
            "n_points": int(group["n_points"].sum()),
        }
        for metric in metric_names:
            values = group[f"{metric}_action_macro"].to_numpy(float)
            values = values[np.isfinite(values)]
            row[f"{metric}_action_macro"] = float(values.mean()) if len(values) else float("nan")
            low, high = pairwise._bootstrap_mean_ci(values, rng, samples)
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows), by_action


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/pairwise_benefit_crossfit"))
    parser.add_argument("--source-metadata", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/pairwise_leave_one_action_out"))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Output directory already exists: {args.out.resolve()}")
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be >=100.")

    run_dir = args.run_dir.resolve()
    cache, sequences, conditions, candidates, actions, source_meta = (
        load_completed_pairwise_cache(run_dir, args.source_metadata)
    )
    splits = leave_one_action_out_splits(actions)
    model_cfg = source_meta.get("model", {})
    decision = source_meta.get("primary_decision_rule", {})
    targets = source_meta.get("target_definitions", {})
    max_points = int(model_cfg.get("max_training_points_per_sequence", 1200))
    l2 = float(model_cfg.get("l2", 0.05))

    def threshold_from_text(key: str) -> float:
        match = re.search(r">=\s*([0-9]+(?:\.[0-9]+)?)", str(targets.get(key, "")))
        if not match:
            raise ValueError(f"Could not recover frozen {key} threshold from source metadata.")
        return float(match.group(1))

    benefit_delta, harm_delta = threshold_from_text("benefit"), threshold_from_text("harm")
    benefit_threshold = float(decision.get("benefit_probability_threshold", 0.60))
    maximum_harm = float(decision.get("maximum_harm_probability", 0.10))
    harm_cost = float(decision.get("harm_cost", 2.0))
    if not np.isfinite([benefit_delta, harm_delta, l2]).all():
        raise ValueError("Non-finite frozen model or label settings.")
    if not 0 <= benefit_threshold <= 1 or not 0 <= maximum_harm <= 1 or harm_cost < 0:
        raise ValueError("Invalid frozen decision rule.")

    args.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    metric_rows, classifier_rows, model_rows, cohort_rows = [], [], [], []
    for condition_index, condition in enumerate(conditions):
        for action_index, (held_action, training, validation) in enumerate(splits):
            usable = [s for s in training if cache[(s, condition)]["scoreable"].any()]
            if len(usable) < 2:
                raise RuntimeError(f"Insufficient training sequences for {condition}/{held_action}.")
            model = pairwise._fit_condition_model(
                cache, training, condition, benefit_delta, harm_delta,
                max_points, l2, args.seed + 1009 * condition_index + action_index,
            )
            model_rows.append({
                "condition": condition, "held_out_action": held_action,
                "n_training_actions": len({actions[s] for s in training}),
                "n_training_sequences": len(usable), "n_validation_sequences": len(validation),
                "n_training_rows": model["n_training_rows"],
                "converged": model["converged"], "iterations": model["iterations"],
                "objective": model["objective"], "optimizer_message": model["message"],
            })
            if not model["converged"]:
                raise RuntimeError(f"Model failed to converge for {condition}/{held_action}.")
            print(
                f"[{condition}] held-out action={held_action}: "
                f"train={len(usable)}, validation={len(validation)}, converged=True",
                flush=True,
            )

            for sequence in validation:
                item = cache[(sequence, condition)]
                cohort_rows.append({
                    "sequence": sequence, "held_out_action": held_action,
                    "n_scoreable_points": int(item["scoreable"].sum()),
                })
                probabilities = pairwise.predict_multilabel_logistic(model, item["features"])
                probabilities = probabilities.reshape(
                    *item["scoreable"].shape, len(candidates) - 1, 2
                )
                mask = item["scoreable"].reshape(-1)
                if mask.any():
                    flat_probabilities = probabilities.reshape(
                        -1, len(candidates) - 1, 2
                    )[mask]
                    flat_errors = item["errors"].reshape(-1, len(candidates))[mask]
                    benefit_labels, harm_labels = pairwise.pairwise_targets(
                        flat_errors, benefit_delta, harm_delta
                    )
                    for k, candidate in enumerate(candidates[1:]):
                        for target_index, target_name in enumerate(pairwise.BENEFIT_TARGETS):
                            labels = benefit_labels[:, k] if target_index == 0 else harm_labels[:, k]
                            threshold = benefit_threshold if target_index == 0 else maximum_harm
                            classifier_rows.append({
                                "sequence": sequence, "action": held_action,
                                "condition": condition, "candidate": candidate, "target": target_name,
                                **pairwise.binary_prediction_metrics(
                                    labels, flat_probabilities[:, k, target_index], threshold
                                ),
                            })

                choices = pairwise.choose_pairwise_repairs(
                    probabilities[..., 0], probabilities[..., 1],
                    benefit_threshold, maximum_harm, harm_cost,
                )
                for index, method in enumerate(candidates):
                    fixed = np.full(item["scoreable"].shape, index, dtype=int)
                    values = pairwise.score_choices(
                        item["errors"], item["candidate_finite"], item["scoreable"],
                        fixed, benefit_delta, harm_delta,
                    )
                    metric_rows.append({
                        "sequence": sequence, "action": held_action,
                        "held_out_action": held_action, "condition": condition,
                        "method": method, **values,
                    })
                values = pairwise.score_choices(
                    item["errors"], item["candidate_finite"], item["scoreable"],
                    choices, benefit_delta, harm_delta,
                )
                metric_rows.append({
                    "sequence": sequence, "action": held_action,
                    "held_out_action": held_action, "condition": condition,
                    "method": "pairwise_benefit_selective", **values,
                })

    detail = pd.DataFrame(metric_rows)
    by_action = _aggregate_action(detail)
    action_macro = _action_macro(by_action)
    sequence_macro = _aggregate_sequence(detail)
    paired = _paired_action_bootstrap(by_action, args.bootstrap_samples, args.seed + 991)
    classifier_detail = pd.DataFrame(classifier_rows)
    classifier_summary, classifier_by_action = _classifier_summaries(
        classifier_detail, args.bootstrap_samples, args.seed + 811
    )

    pd.DataFrame(cohort_rows).drop_duplicates("sequence").to_csv(
        args.out / "sequence_cohort.csv", index=False
    )
    detail.to_csv(args.out / "pairwise_sequence_metrics.csv", index=False)
    sequence_macro.to_csv(args.out / "pairwise_condition_sequence_macro.csv", index=False)
    by_action.to_csv(args.out / "pairwise_action_summary.csv", index=False)
    action_macro.to_csv(args.out / "pairwise_action_macro_summary.csv", index=False)
    paired.to_csv(args.out / "pairwise_paired_comparison.csv", index=False)
    classifier_detail.to_csv(args.out / "pairwise_classifier_by_sequence.csv", index=False)
    classifier_by_action.to_csv(args.out / "pairwise_classifier_by_action.csv", index=False)
    classifier_summary.to_csv(args.out / "pairwise_classifier_summary.csv", index=False)
    pd.DataFrame(model_rows).to_csv(args.out / "pairwise_fold_models.csv", index=False)

    metadata = {
        "purpose": "Cross-action generalisation test of the frozen pairwise correction-benefit selector.",
        "dataset": "Penn Action",
        "protocol": "leave-one-action-out cross-validation; each validation action is absent from that model's training sequences",
        "official_split": "official Penn Action training split only",
        "official_test_split_opened": False,
        "features_use_ground_truth": False,
        "ground_truth_used_only_for_training_targets_and_evaluation": True,
        "source_pairwise_run": str(run_dir),
        "source_pairwise_run_metadata": str(run_dir / "run_metadata.json"),
        "selected_sequences": sequences,
        "n_sequences_evaluated": len(sequences),
        "actions_held_out": sorted(set(actions.values())),
        "n_actions_held_out": len(set(actions.values())),
        "conditions": conditions,
        "candidate_order": candidates,
        "model": {
            "type": "multi-output L2-regularized logistic regression",
            "sequence_balanced_training": True,
            "max_training_points_per_sequence": max_points,
            "l2": l2,
            "fold_assignment": "one complete action held out per fold; action is not a feature",
        },
        "target_definitions": {
            "benefit_delta": benefit_delta, "harm_delta": harm_delta, "pck_threshold": 0.20,
        },
        "primary_decision_rule_frozen_from_source_run": {
            "benefit_probability_threshold": benefit_threshold,
            "maximum_harm_probability": maximum_harm,
            "harm_cost": harm_cost,
            "fallback": "retain raw when no repair meets both thresholds",
        },
        "bootstrap": {
            "samples": args.bootstrap_samples, "unit": "action",
            "interval": "percentile 95%", "multiplicity_adjustment": "none; exploratory",
        },
        "thresholds_tuned": False,
        "operating_point_sweep_run": False,
        "new_inference_run": False,
        "runtime_seconds": round(time.time() - started, 2),
        "limitations": [
            "All clips remain from the Penn Action training split; this is not an independent-dataset test.",
            "Only 15 action groups are available and each group contains few sequences.",
            "Action-bootstrap intervals are exploratory and not multiplicity-adjusted.",
            "Corruptions are synthetic; real-world camera and occlusion conditions remain untested.",
            "The feature representation uses neighbouring frames and is offline/non-causal.",
        ],
    }
    (args.out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n=== Leave-one-action-out action-macro selector results ===")
    print(action_macro.round(4).to_string(index=False))
    print(f"\nSaved outputs to {args.out.resolve()}")
    print("All held-out actions were excluded from their own training folds; official test data were not opened.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
