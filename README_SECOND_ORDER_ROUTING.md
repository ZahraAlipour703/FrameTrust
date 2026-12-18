# FrameTrust: Second-Order Candidate-Pattern Routing

This branch adds an experimental temporal-routing method for the existing
sequence-cross-fitted selective pose-repair pipeline.

## Method

The existing router minimizes per-frame predicted candidate localization risk
with a first-order cost for changing candidate identity. The second-order
variant adds a cost when the candidate identity changes on two consecutive
frame intervals:

`c[t-2] != c[t-1]` and `c[t-1] != c[t]`.

This discourages rapid candidate switching patterns such as A→B→A and
A→B→C, while a single sustained switch A→A→B→B is not penalized. The
optimization is dynamic programming over ordered candidate pairs. It operates
independently per joint and does not use ground truth at inference time.

The method is offline/non-causal, like the existing sequence router. It should
not be described as a real-time filter.

## Unit tests

Run from the repository root:

```powershell
python -m pytest -q tests/test_second_order_routing.py
```

Tests cover zero-penalty equivalence with the independent selector,
suppression of consecutive switches, preservation of a sustained switch,
short sequences, invalid inputs, and agreement with exhaustive enumeration
of the global optimum on small random examples.

## Nested evaluation

The evaluator consumes an existing selective-repair output folder containing
`run_metadata.json`, `nested_threshold_selection.csv`, and
`feature_cache/`. It reuses candidate predictions; MediaPipe inference is not
repeated. It also consumes the committed first-order nested-routing penalty
selections from `research_results/sequence_routing_grid11/`.

Example on Windows PowerShell:

```powershell
python scripts/evaluate_second_order_routing.py `
  --source-out outputs/selective_repair_crossfit `
  --out outputs/second_order_pattern_routing
```

Optional parameters include `--pattern-penalties`, `--fps`,
`--bootstrap-samples`, `--dataset-root`, and `--first-order-results`.
The default penalty grid is
`0,0.0025,0.005,0.01,0.02,0.04,0.08,0.12,0.16,0.24,0.32`.

## Outputs

- `second_order_inner_sweep.csv`: inner-fold results for each outer fold and
  each candidate pattern penalty.
- `second_order_penalty_selection.csv`: penalty selected without using the
  corresponding outer-held-out sequence labels.
- `second_order_metrics.csv`: per-sequence outer-held-out results for the
  second-order method and fixed/first-order baselines.
- `second_order_condition_summary.csv`: sequence-macro metrics by degradation
  condition and method.
- `second_order_paired_per_sequence.csv` and
  `second_order_paired_comparison.csv`: paired matched-support deltas and
  sequence-bootstrap confidence intervals.
- `second_order_metadata.json`: data split, protocol, settings, and limitations.

The primary comparison reports torso-normalized PCK@0.20, normalized localization
error, coverage, false-correction rate, repair fraction, temporal support,
velocity error, and acceleration error. Matched-support comparisons restrict
each method pair to the same finite annotated spatial points and temporal
three-frame windows, while native coverage is reported separately.

## Interpretation and stopping rule

This is a development experiment on the selected Penn Action official-training
sequences only. The official test split must remain untouched until the method
and protocol are locked. Bootstrap units are sequences, not frames or joints.

Do not retain the second-order method merely because it reduces switching.
Retain it only if the outer-held-out results show a useful temporal benefit
without a material localization/PCK or coverage penalty relative to the
nested selective and first-order baselines. Otherwise document the negative
result and keep the simpler method.

The experiment is complete when:
1. the full nested evaluation runs and outputs all listed files;
2. the complete test suite passes;
3. all five degradation conditions are summarized with paired sequence-level
   uncertainty intervals;
4. a written decision records whether the second-order method merits retention;
5. the final protocol is locked before a single official test-split evaluation.

No official test-set result is produced by this branch.
