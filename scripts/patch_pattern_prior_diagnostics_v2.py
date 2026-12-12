#!/usr/bin/env python3
'''Apply the FrameTrust pattern-prior diagnostic v2 source patches.

Run from the repository checkout by executing this file from scripts/.
The patch:
1) records the inner-validation sequence(s) attaining the maximum
   paired false-correction increase for every candidate parameter pair;
2) makes outer-sequence delta summaries sign-neutral, so PCK and
   repair_fraction are not mislabeled as improved/worsened;
3) writes the feasibility audit to feasibility_audit_v2, preserving v1.
'''
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "scripts" / "evaluate_pattern_prior_second_order_routing.py"
AUDITOR = ROOT / "scripts" / "audit_pattern_prior_guardrail_feasibility.py"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count == 1:
        return source.replace(old, new, 1)
    if count == 0 and new in source:
        return source  # already patched
    raise RuntimeError(
        f"Cannot safely patch {label}: expected one old block, found {count}. "
        "No files have been written."
    )


def patch_evaluator(source: str) -> str:
    if "false_correction_delta_max_sequence_ids" in source:
        return source

    source = replace_once(
        source,
        '''    false_delta = (
        pd.to_numeric(paired["false_correction_rate_candidate"], errors="coerce")
        - pd.to_numeric(paired["false_correction_rate_baseline"], errors="coerce")
    )
    false_delta = false_delta[np.isfinite(false_delta.to_numpy(dtype=float))]

    return {
''',
        '''    false_delta = (
        pd.to_numeric(paired["false_correction_rate_candidate"], errors="coerce")
        - pd.to_numeric(paired["false_correction_rate_baseline"], errors="coerce")
    )
    false_delta = false_delta[np.isfinite(false_delta.to_numpy(dtype=float))]

    # Record every validation sequence tied for the largest paired increase.
    # This is diagnostic only; it does not alter feasibility or selection.
    if len(false_delta):
        false_delta_values = false_delta.to_numpy(dtype=float)
        false_delta_max = float(np.max(false_delta_values))
        max_sequence_mask = np.isclose(
            false_delta_values, false_delta_max, rtol=0.0, atol=1e-12
        )
        false_delta_max_sequences = sorted(
            paired.loc[
                false_delta.index[max_sequence_mask], "sequence"
            ].astype(str).unique().tolist()
        )
    else:
        false_delta_max = float("nan")
        false_delta_max_sequences = []

    return {
''',
        "inner false-correction argmax calculation",
    )

    source = replace_once(
        source,
        '''        "false_correction_delta_max": (
            float(false_delta.max()) if len(false_delta) else float("nan")
        ),
''',
        '''        "false_correction_delta_max": false_delta_max,
        "false_correction_delta_max_sequence_ids": ";".join(
            false_delta_max_sequences
        ),
        "false_correction_delta_max_sequence_count": len(
            false_delta_max_sequences
        ),
''',
        "inner false-correction argmax CSV fields",
    )

    source = replace_once(
        source,
        '''        "inner_metric_support_audit": (
            "inner sweep records per-metric valid and total sequence counts "
            "for each parameter pair, plus fixed-margin baseline counts; "
            "selection means retain the existing NaN-skipping sequence-macro behavior"
        ),
        "guardrails": {
''',
        '''        "inner_metric_support_audit": (
            "inner sweep records per-metric valid and total sequence counts "
            "for each parameter pair, plus fixed-margin baseline counts; "
            "selection means retain the existing NaN-skipping sequence-macro behavior"
        ),
        "inner_false_correction_argmax": (
            "For each outer-held-out sequence, condition, temporal weight and "
            "switch penalty, the inner sweep records all validation sequence IDs "
            "tied for the maximum paired false-correction-rate increase versus "
            "the fixed-margin spatial-only baseline; diagnostic only, not used "
            "to alter parameter selection."
        ),
        "guardrails": {
''',
        "evaluator metadata documentation",
    )
    return source


def patch_auditor(source: str) -> str:
    if "METRIC_DIRECTIONS" not in source:
        source = replace_once(
            source,
            '''OUTER_METRICS = (
    "false_correction_rate",
    "pck_torso_0.20",
    "mean_error_norm",
    "repair_fraction",
    "temporal_jitter_norm_s2",
    "velocity_error_norm_s",
    "acceleration_error_norm_s2",
)

# Ordered names make failure attribution comparable across conditions.
''',
            '''OUTER_METRICS = (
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
''',
            "metric direction map",
        )

    source = replace_once(
        source,
        '''                "improved_count": sum(v < -1e-12 for v in vals_only),
                "unchanged_count": sum(abs(v) <= 1e-12 for v in vals_only),
                "worsened_count": sum(v > 1e-12 for v in vals_only),
                "worst_sequence": max(finite, key=lambda x: x[1])[0],
                "worst_delta": max(vals_only),
                "best_sequence": min(finite, key=lambda x: x[1])[0],
                "best_delta": min(vals_only),
''',
        '''                "metric_direction": METRIC_DIRECTIONS.get(
                    metric, "descriptive_only"
                ),
                "positive_delta_count": sum(v > 1e-12 for v in vals_only),
                "zero_delta_count": sum(abs(v) <= 1e-12 for v in vals_only),
                "negative_delta_count": sum(v < -1e-12 for v in vals_only),
                "max_delta_sequence": max(finite, key=lambda x: x[1])[0],
                "max_delta": max(vals_only),
                "min_delta_sequence": min(finite, key=lambda x: x[1])[0],
                "min_delta": min(vals_only),
''',
        "direction-neutral outer summary counts",
    )

    source = replace_once(
        source,
        '''                "false_correction_delta_max": number(row, "false_correction_delta_max"),
                "false_correction_max_ceiling": ceiling,
''',
        '''                "false_correction_delta_max": number(row, "false_correction_delta_max"),
                "false_correction_delta_max_sequence_ids": row.get(
                    "false_correction_delta_max_sequence_ids", ""
                ),
                "false_correction_max_ceiling": ceiling,
''',
        "near-miss offender-ID field",
    )

    source = source.replace(
        "feasibility_audit_v1",
        "feasibility_audit_v2",
    )

    source = replace_once(
        source,
        '''        "outer_sequence_delta_comparison": COMPARISON,
        "outer_sequence_delta_warning": (
''',
        '''        "outer_sequence_delta_comparison": COMPARISON,
        "outer_metric_delta_directions": METRIC_DIRECTIONS,
        "outer_sequence_delta_warning": (
''',
        "metric directions in audit JSON",
    )

    source = replace_once(
        source,
        '''    guardrail_max = metadata.get("guardrails", {}).get(
        "maximum_single_sequence_false_correction_increase"
    )

    report = {
''',
        '''    guardrail_max = metadata.get("guardrails", {}).get(
        "maximum_single_sequence_false_correction_increase"
    )
    inner_argmax_ids_available = (
        "false_correction_delta_max_sequence_ids" in inner_rows[0]
    )

    report = {
''',
        "argmax availability detection",
    )

    source = replace_once(
        source,
        '''        "missing_diagnostic_warning": (
            "The current inner_sweep CSV stores false_correction_delta_max but not its argmax validation-sequence ID "
            "or per-validation-sequence false-correction deltas. Exact inner offender attribution therefore cannot "
            "be reconstructed from the published fc005 artifacts. The evaluator must be instrumented and rerun to obtain it."
        ),
''',
        '''        "inner_argmax_sequence_ids_available": inner_argmax_ids_available,
        "missing_diagnostic_warning": (
            "The inner sweep contains the maximum false-correction delta and its tied validation-sequence IDs."
            if inner_argmax_ids_available else
            "The input inner_sweep CSV stores false_correction_delta_max but not its argmax validation-sequence IDs. "
            "Exact inner offender attribution requires rerunning the instrumented evaluator."
        ),
''',
        "conditional missing-diagnostic warning",
    )

    source = replace_once(
        source,
        '''    print("Exact inner validation offender IDs: not present in source CSV; see JSON warning.")
''',
        '''    print(
        "Inner argmax validation sequence IDs:",
        "available in inner sweep" if inner_argmax_ids_available else "not present; rerun instrumented evaluator",
    )
''',
        "conditional audit status message",
    )
    return source


def main() -> int:
    for path in (EVALUATOR, AUDITOR):
        if not path.is_file():
            raise FileNotFoundError(f"Required project script not found: {path}")

    original_evaluator = EVALUATOR.read_text(encoding="utf-8")
    original_auditor = AUDITOR.read_text(encoding="utf-8")

    patched_evaluator = patch_evaluator(original_evaluator)
    patched_auditor = patch_auditor(original_auditor)

    # Compile both patched sources before changing either file.
    compile(patched_evaluator, str(EVALUATOR), "exec")
    compile(patched_auditor, str(AUDITOR), "exec")

    changes = []
    for path, original, patched in (
        (EVALUATOR, original_evaluator, patched_evaluator),
        (AUDITOR, original_auditor, patched_auditor),
    ):
        if original == patched:
            changes.append(f"unchanged (already patched): {path.relative_to(ROOT)}")
            continue
        backup = path.with_name(path.name + ".pre_diagnostics_v2.bak")
        if not backup.exists():
            backup.write_text(original, encoding="utf-8")
        path.write_text(patched, encoding="utf-8", newline="\n")
        changes.append(f"patched: {path.relative_to(ROOT)}")

    print("FrameTrust pattern-prior diagnostics v2 patch complete.")
    for item in changes:
        print(" -", item)
    print("Backups were retained with .pre_diagnostics_v2.bak suffixes.")
    print("The v1 audit output directory is preserved; v2 writes a separate folder.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PATCH FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
