#!/usr/bin/env python3
"""Audit the published FrameTrust fc005 pattern-prior guardrail rerun.

This is an analysis-only step: it reads the published CSV/JSON artifacts and
writes guardrail attribution, near-miss configurations, and outer-LOSO
sequence-delta summaries. It does not rerun model fitting or inference.

Default input:
  research_results/pattern_prior_max_sequence_guardrail_rerun/fc005

Default output:
  research_results/pattern_prior_max_sequence_guardrail_rerun/fc005/feasibility_audit_v2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

INNER_FILE = "pattern_prior_second_order_inner_sweep.csv"
SELECTION_FILE = "pattern_prior_second_order_parameter_selection.csv"
PAIRED_FILE = "pattern_prior_second_order_paired_by_sequence.csv"
METADATA_FILE = "pattern_prior_second_order_metadata.json"

COMPARISON = "nested_pattern_second_order_minus_nested_first_order_matched_rho"
OUTER_METRICS = (
    "false_correction_rate",
    "pck_torso_0.20",
    "mean_error_norm",
    "repair_fraction",
    "temporal_jitter_norm_s2",
    "velocity_error_norm_s",
    "acceleration_error_norm_s2",
)

# Direction is explicit. Repair fraction is descriptive, not a quality metric.
METRIC_DIRECTIONS = {
    "false_correction_rate": "lower_is_better",
    "pck_torso_0.20": "higher_is_better",
    "mean_error_norm": "lower_is_better",
    "repair_fraction": "descriptive_only",
    "temporal_jitter_norm_s2": "lower_is_better",
    "velocity_error_norm_s": "lower_is_better",
    "acceleration_error_norm_s2": "lower_is_better",
}

# Ordered names make failure attribution comparable across conditions.
GUARDRAILS = (
    "macro_pck",
    "macro_coverage",
    "macro_false_correction",
    "macro_temporal_support",
    "sequence_tail_support",
    "pck_q10_tail",
    "false_correction_q90_tail",
    "false_correction_max_single_sequence",
    "finite_acceleration_objective",
)


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"Required CSV does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        fail(f"CSV has no data rows: {path}")
    return rows


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"Required JSON does not exist: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        fail(f"Expected JSON object: {path}")
    return value


def number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value is None or str(value).strip() == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def flag(row: dict[str, str], key: str) -> bool:
    value = str(row.get(key, "")).strip().lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    return False


def ge(row: dict[str, str], lhs: str, rhs: str) -> bool:
    a, b = number(row, lhs), number(row, rhs)
    return a is not None and b is not None and a >= b


def le(row: dict[str, str], lhs: str, rhs: str) -> bool:
    a, b = number(row, lhs), number(row, rhs)
    return a is not None and b is not None and a <= b


def evaluate_guardrails(row: dict[str, str]) -> dict[str, bool]:
    return {
        "macro_pck": ge(row, "pck_torso_0.20_mean", "pck_floor"),
        "macro_coverage": ge(row, "coverage_mean", "coverage_floor"),
        "macro_false_correction": le(
            row, "false_correction_rate_mean", "false_correction_ceiling"
        ),
        "macro_temporal_support": ge(
            row, "temporal_support_coverage_mean", "temporal_support_floor"
        ),
        "sequence_tail_support": flag(row, "sequence_tail_support_ok"),
        "pck_q10_tail": flag(row, "pck_tail_feasible"),
        "false_correction_q90_tail": flag(
            row, "false_correction_tail_feasible"
        ),
        "false_correction_max_single_sequence": flag(
            row, "false_correction_max_feasible"
        ),
        "finite_acceleration_objective": (
            number(row, "acceleration_error_norm_s2_mean") is not None
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rounded(value: float | None, digits: int = 8) -> float | None:
    return round(value, digits) if value is not None else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("research_results/pattern_prior_max_sequence_guardrail_rerun/fc005"),
        help="Directory containing the published fc005 rerun files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="New output directory. Defaults to INPUT/feasibility_audit_v2.",
    )
    args = parser.parse_args()
    input_dir = args.input.resolve()
    output_dir = (args.out or (input_dir / "feasibility_audit_v2")).resolve()
    if output_dir.exists():
        fail(f"Output already exists; refusing to overwrite: {output_dir}")

    metadata = read_json(input_dir / METADATA_FILE)
    inner_rows = read_csv(input_dir / INNER_FILE)
    selection_rows = read_csv(input_dir / SELECTION_FILE)
    paired_rows = read_csv(input_dir / PAIRED_FILE)

    required_inner = {
        "outer_heldout_sequence", "condition", "selection_kind", "temporal_weight",
        "switch_penalty", "pck_torso_0.20_mean", "pck_floor", "coverage_mean",
        "coverage_floor", "false_correction_rate_mean", "false_correction_ceiling",
        "temporal_support_coverage_mean", "temporal_support_floor",
        "pck_tail_feasible", "false_correction_tail_feasible",
        "false_correction_max_feasible", "sequence_tail_support_ok", "feasible",
        "false_correction_delta_q90", "false_correction_delta_max",
        "false_correction_max_ceiling", "pck_delta_q10",
        "acceleration_error_norm_s2_mean",
    }
    missing = required_inner.difference(inner_rows[0])
    if missing:
        fail(f"Inner sweep is missing required columns: {sorted(missing)}")
    if not {"first_order", "second_order"}.issubset(
        {row.get("selection_kind", "") for row in inner_rows}
    ):
        fail("Expected both first_order and second_order rows in inner sweep")

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in inner_rows:
        groups[(row["selection_kind"], row["condition"])].append(row)

    feasibility_rows: list[dict[str, Any]] = []
    reason_rows: list[dict[str, Any]] = []
    near_miss_rows: list[dict[str, Any]] = []
    all_condition_summaries: dict[str, Any] = {}
    for (kind, condition), rows in sorted(groups.items()):
        evaluations = [(row, evaluate_guardrails(row)) for row in rows]
        feasible_count = sum(flag(row, "feasible") for row in rows)
        per_guardrail = {
            name: sum(not checks[name] for _row, checks in evaluations)
            for name in GUARDRAILS
        }
        sole_blocker = Counter()
        failure_combinations = Counter()
        for row, checks in evaluations:
            failed = [name for name, passed in checks.items() if not passed]
            if len(failed) == 1:
                sole_blocker[failed[0]] += 1
            if failed:
                failure_combinations[" + ".join(failed)] += 1
        lambdas = sorted({number(row, "temporal_weight") for row in rows if number(row, "temporal_weight") is not None})
        rhos = sorted({number(row, "switch_penalty") for row in rows if number(row, "switch_penalty") is not None})
        fc_max_values = [number(row, "false_correction_delta_max") for row in rows]
        fc_max_values = [x for x in fc_max_values if x is not None]
        min_fc_max = min(fc_max_values) if fc_max_values else None
        threshold = number(rows[0], "false_correction_max_ceiling")
        summary = {
            "selection_kind": kind,
            "condition": condition,
            "candidate_pairs": len(rows),
            "feasible_pairs": feasible_count,
            "feasible_fraction": feasible_count / len(rows) if rows else None,
            "temporal_weights": lambdas,
            "switch_penalties": rhos,
            "max_single_sequence_allowance": threshold,
            "minimum_observed_validation_sequence_max_delta": min_fc_max,
            "minimum_max_delta_excess_over_allowance": (
                max(0.0, min_fc_max - threshold)
                if min_fc_max is not None and threshold is not None else None
            ),
            "failed_candidate_count_by_guardrail": per_guardrail,
            "sole_blocker_count": dict(sole_blocker),
            "most_common_failure_combinations": [
                {"failed_guardrails": k, "candidate_pairs": v}
                for k, v in failure_combinations.most_common(8)
            ],
        }
        all_condition_summaries.setdefault(condition, {})[kind] = summary
        feasibility_rows.append({
            k: v for k, v in summary.items()
            if k not in {"failed_candidate_count_by_guardrail", "sole_blocker_count", "most_common_failure_combinations"}
        })
        for guardrail in GUARDRAILS:
            reason_rows.append({
                "selection_kind": kind,
                "condition": condition,
                "guardrail": guardrail,
                "failed_candidate_pairs": per_guardrail[guardrail],
                "total_candidate_pairs": len(rows),
                "failure_fraction": per_guardrail[guardrail] / len(rows) if rows else None,
                "sole_blocker_pairs": sole_blocker.get(guardrail, 0),
            })

        # Best near misses, preferring fewer failed constraints, then lower
        # worst-sequence false-correction delta and lower q90 false-correction delta.
        candidates = []
        for row, checks in evaluations:
            if flag(row, "feasible"):
                continue
            failed = [name for name, passed in checks.items() if not passed]
            max_delta = number(row, "false_correction_delta_max")
            ceiling = number(row, "false_correction_max_ceiling")
            q90 = number(row, "false_correction_delta_q90")
            candidates.append((len(failed), max_delta if max_delta is not None else float("inf"), q90 if q90 is not None else float("inf"), row, failed))
        candidates.sort(key=lambda x: (x[0], x[1], x[2], number(x[3], "temporal_weight") or 0.0, number(x[3], "switch_penalty") or 0.0))
        for rank, (_nfail, _maxdelta, _q90, row, failed) in enumerate(candidates[:8], 1):
            near_miss_rows.append({
                "selection_kind": kind,
                "condition": condition,
                "rank": rank,
                "outer_heldout_sequence": row.get("outer_heldout_sequence"),
                "temporal_weight": number(row, "temporal_weight"),
                "switch_penalty": number(row, "switch_penalty"),
                "failed_guardrails": ";".join(failed),
                "n_failed_guardrails": len(failed),
                "false_correction_delta_max": number(row, "false_correction_delta_max"),
                "false_correction_delta_max_sequence_ids": row.get(
                    "false_correction_delta_max_sequence_ids", ""
                ),
                "false_correction_max_ceiling": ceiling,
                "false_correction_delta_q90": q90,
                "false_correction_tail_ceiling": number(row, "false_correction_tail_ceiling"),
                "pck_delta_q10": number(row, "pck_delta_q10"),
                "pck_tail_floor": number(row, "pck_tail_floor"),
                "sequence_tail_support_ok": flag(row, "sequence_tail_support_ok"),
                "acceleration_error_norm_s2_mean": number(row, "acceleration_error_norm_s2_mean"),
            })

    # Outer held-out sequence deltas are available, but they are not the same
    # as inner-validation sequence deltas used to select hyperparameters.
    outer_rows: list[dict[str, Any]] = []
    outer_summary: list[dict[str, Any]] = []
    paired_subset = [
        row for row in paired_rows
        if row.get("comparison") == COMPARISON and row.get("metric") in OUTER_METRICS
    ]
    if not paired_subset:
        fail(f"No paired rows found for comparison {COMPARISON!r}")
    grouped_outer: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in paired_subset:
        grouped_outer[(row["condition"], row["metric"])].append(row)
        delta = number(row, "delta")
        outer_rows.append({
            "condition": row.get("condition"),
            "sequence": row.get("sequence"),
            "action": row.get("action"),
            "metric": row.get("metric"),
            "delta_second_order_minus_matched_first_order": delta,
            "n_common_temporal_triples": row.get("n_common_temporal_triples"),
            "interpretation": "outer held-out sequence; not an inner-validation guardrail offender",
        })
    for (condition, metric), rows in sorted(grouped_outer.items()):
        vals = [(row.get("sequence", ""), number(row, "delta")) for row in rows]
        finite = [(seq, val) for seq, val in vals if val is not None]
        vals_only = [val for _seq, val in finite]
        if vals_only:
            outer_summary.append({
                "condition": condition,
                "metric": metric,
                "n_outer_sequences": len(vals_only),
                "mean_delta": statistics.mean(vals_only),
                "median_delta": statistics.median(vals_only),
                "metric_direction": METRIC_DIRECTIONS.get(
                    metric, "descriptive_only"
                ),
                "positive_delta_count": sum(v > 1e-12 for v in vals_only),
                "zero_delta_count": sum(abs(v) <= 1e-12 for v in vals_only),
                "negative_delta_count": sum(v < -1e-12 for v in vals_only),
                "max_delta_sequence": max(finite, key=lambda x: x[1])[0],
                "max_delta": max(vals_only),
                "min_delta_sequence": min(finite, key=lambda x: x[1])[0],
                "min_delta": min(vals_only),
            })

    # Summarize which conditions/LOSO outer folds accepted a positive lambda.
    selection_status = Counter()
    selected_weights = Counter()
    positive_selected_rows: list[dict[str, Any]] = []
    for row in selection_rows:
        status = row.get("second_selection_status") or "selected_or_legacy_blank"
        selection_status[status] += 1
        weight = number(row, "second_selected_temporal_weight")
        selected_weights[str(weight) if weight is not None else "blank"] += 1
        if weight is not None and weight > 0:
            positive_selected_rows.append({
                "outer_heldout_sequence": row.get("outer_heldout_sequence"),
                "condition": row.get("condition"),
                "selected_temporal_weight": weight,
                "selected_switch_penalty": number(row, "second_selected_switch_penalty"),
                "second_selection_status": status,
            })

    # Explicitly check whether this saved grid explored anything below lambda=.1.
    second_lambdas = sorted({
        number(row, "temporal_weight") for row in inner_rows
        if row.get("selection_kind") == "second_order" and number(row, "temporal_weight") is not None
    })
    smallest_positive = min((x for x in second_lambdas if x > 0), default=None)
    guardrail_max = metadata.get("guardrails", {}).get(
        "maximum_single_sequence_false_correction_increase"
    )
    inner_argmax_ids_available = (
        "false_correction_delta_max_sequence_ids" in inner_rows[0]
    )

    report = {
        "status": "PASS",
        "scope": "Post-hoc audit of the published fc005 result tables; no model retraining or inference.",
        "source_directory": str(input_dir),
        "row_counts": {
            "inner_sweep": len(inner_rows),
            "parameter_selection": len(selection_rows),
            "paired_outer_sequence_metrics": len(paired_rows),
        },
        "metadata_maximum_single_sequence_false_correction_increase": guardrail_max,
        "inner_sweep_second_order_temporal_weights": second_lambdas,
        "smallest_positive_temporal_weight_tested": smallest_positive,
        "smaller_positive_temporal_weight_tested": (
            any(0 < value < smallest_positive for value in second_lambdas)
            if smallest_positive is not None else False
        ),
        "condition_summaries": all_condition_summaries,
        "selection_status_counts": dict(selection_status),
        "selected_second_order_weight_counts": dict(selected_weights),
        "positive_second_order_selections": positive_selected_rows,
        "outer_sequence_delta_comparison": COMPARISON,
        "outer_metric_delta_directions": METRIC_DIRECTIONS,
        "outer_sequence_delta_warning": (
            "The paired_by_sequence file stores outer held-out sequence deltas for the final selected setting. "
            "It does not reveal which inner validation sequence attained false_correction_delta_max for each candidate."
        ),
        "inner_argmax_sequence_ids_available": inner_argmax_ids_available,
        "missing_diagnostic_warning": (
            "The inner sweep contains the maximum false-correction delta and its tied validation-sequence IDs."
            if inner_argmax_ids_available else
            "The input inner_sweep CSV stores false_correction_delta_max but not its argmax validation-sequence IDs. "
            "Exact inner offender attribution requires rerunning the instrumented evaluator."
        ),
        "next_experiment_recommendation": (
            "Add positive temporal weights below the current minimum (for example 0.025 and 0.05) to a predeclared grid, "
            "and emit an inner-validation per-sequence false-correction audit table including the argmax sequence ID. "
            "Retain the existing guardrails; do not loosen them based on this audit."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "guardrail_feasibility_by_condition.csv", feasibility_rows)
    write_csv(output_dir / "guardrail_failure_attribution.csv", reason_rows)
    write_csv(output_dir / "near_miss_parameter_pairs.csv", near_miss_rows)
    write_csv(output_dir / "outer_sequence_delta_audit.csv", outer_rows)
    write_csv(output_dir / "outer_sequence_delta_summary.csv", outer_summary)
    (output_dir / "guardrail_feasibility_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n=== PATTERN-PRIOR GUARDRAIL FEASIBILITY AUDIT COMPLETE ===")
    print("Input:", input_dir)
    print("Output:", output_dir)
    print("Second-order weights tested:", second_lambdas)
    print("Max single-sequence false-correction allowance:", guardrail_max)
    print("Positive second-order selections:", len(positive_selected_rows), "/", len(selection_rows))
    print(
        "Inner argmax validation sequence IDs:",
        "available in inner sweep" if inner_argmax_ids_available else "not present; rerun instrumented evaluator",
    )
    for condition in sorted(all_condition_summaries):
        second = all_condition_summaries[condition].get("second_order", {})
        print(
            f"{condition}: feasible={second.get('feasible_pairs', 0)}/"
            f"{second.get('candidate_pairs', 0)} | "
            f"min max-sequence FC delta={second.get('minimum_observed_validation_sequence_max_delta')}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"GUARDRAIL FEASIBILITY AUDIT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
