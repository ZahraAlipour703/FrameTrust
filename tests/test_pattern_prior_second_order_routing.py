import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evaluate_pattern_prior_second_order_routing import (
    _choose_parameters,
    _sequence_tail_metrics,
    second_order_route,
)
from frametrust.sequence_routing import route_candidate_sequence


@pytest.mark.parametrize("switch_penalty", [0.0, 0.005])
def test_zero_temporal_weight_matches_first_order_with_unavailable_candidates(
    switch_penalty,
):
    # The spatial predictor prefers candidate "a" at frame 1, joint 0, but
    # that candidate is unavailable there. At lambda=0, second_order_route
    # must use exactly the same established first-order behavior.
    predicted = np.array(
        [
            [[0.10, 0.04, 0.08], [0.10, 0.07, 0.06]],
            [[0.10, 0.01, 0.08], [0.10, 0.08, 0.03]],
            [[0.10, 0.06, 0.02], [0.10, 0.04, 0.08]],
            [[0.10, 0.03, 0.07], [0.10, 0.02, 0.06]],
        ],
        dtype=float,
    )
    candidates = {
        "raw": np.zeros((4, 2, 2), dtype=float),
        "a": np.ones((4, 2, 2), dtype=float),
        "b": np.full((4, 2, 2), 2.0, dtype=float),
    }
    candidates["a"][1, 0] = np.nan
    candidates["b"][2, 1] = np.nan

    names = ["raw", "a", "b"]
    prior = np.full((3, 3, 3), 0.75, dtype=float)

    expected = route_candidate_sequence(
        predicted,
        candidates,
        names,
        min_predicted_gain=0.01,
        switch_penalty=switch_penalty,
        mode="constant",
    )
    actual = second_order_route(
        predicted,
        candidates,
        names,
        prior,
        temporal_weight=0.0,
        switch_penalty=switch_penalty,
        min_predicted_gain=0.01,
    )

    assert np.array_equal(actual, expected)


def test_positive_temporal_weight_still_uses_second_order_dynamic_program():
    predicted = np.array(
        [
            [[0.10, 0.09]],
            [[0.10, 0.09]],
            [[0.10, 0.09]],
        ],
        dtype=float,
    )
    candidates = {
        "raw": np.zeros((3, 1, 2), dtype=float),
        "repair": np.ones((3, 1, 2), dtype=float),
    }
    names = ["raw", "repair"]
    prior = np.zeros((2, 2, 2), dtype=float)

    result = second_order_route(
        predicted,
        candidates,
        names,
        prior,
        temporal_weight=0.1,
        switch_penalty=0.0,
        min_predicted_gain=0.01,
    )

    assert result.shape == (3, 1)
    assert set(np.unique(result)).issubset({0, 1})


def test_sequence_tail_metrics_are_paired_to_baseline_by_sequence():
    sequences = [f"seq_{i}" for i in range(10)]
    baseline = [
        {
            "sequence": seq,
            "pck_torso_0.20": 0.90,
            "false_correction_rate": 0.05,
        }
        for seq in sequences
    ]
    candidate = [
        {
            "sequence": seq,
            "pck_torso_0.20": 0.84 if i < 2 else 0.90,
            "false_correction_rate": 0.07,
        }
        for i, seq in enumerate(sequences)
    ]

    tails = _sequence_tail_metrics(
        pd.DataFrame(candidate),
        pd.DataFrame(baseline),
    )

    assert tails["n_paired_sequences_pck_tail"] == 10
    assert tails["pck_tail_support_fraction"] == 1.0
    assert tails["pck_delta_q10"] == pytest.approx(-0.06)
    assert tails["n_paired_sequences_false_correction_tail"] == 10
    assert tails["false_correction_tail_support_fraction"] == 1.0
    assert tails["false_correction_delta_q90"] == pytest.approx(0.02)


def test_parameter_selection_rejects_macro_safe_but_tail_unsafe_setting():
    sequences = [f"seq_{i}" for i in range(10)]
    baseline_rows = []
    candidate_rows = []
    for i, seq in enumerate(sequences):
        baseline_rows.append(
            {
                "sequence": seq,
                "pck_torso_0.20": 0.90,
                "mean_error_norm": 0.10,
                "coverage": 0.95,
                "false_correction_rate": 0.05,
                "repair_fraction": 0.50,
                "temporal_jitter_norm_s2": 0.30,
                "velocity_error_norm_s": 0.20,
                "acceleration_error_norm_s2": 0.80,
                "temporal_support_coverage": 1.0,
                "switch_rate": 0.10,
            }
        )
        candidate_rows.append(
            {
                "sequence": seq,
                "temporal_weight": 0.1,
                "switch_penalty": 0.005,
                "pck_torso_0.20": 0.84 if i < 2 else 0.90,
                "mean_error_norm": 0.10,
                "coverage": 0.95,
                "false_correction_rate": 0.07,
                "repair_fraction": 0.50,
                "temporal_jitter_norm_s2": 0.25,
                "velocity_error_norm_s": 0.15,
                "acceleration_error_norm_s2": 0.70,
                "temporal_support_coverage": 1.0,
                "switch_rate": 0.10,
            }
        )

    lam, rho, sweep, decision = _choose_parameters(
        candidate_rows,
        baseline_rows,
        allowed_lambdas=[0.1],
        pck_tolerance=0.02,
        minimum_coverage=0.90,
        max_false_correction_increase=0.03,
        max_temporal_support_drop=0.01,
        max_sequence_pck_drop=0.02,
        max_sequence_false_correction_increase=0.01,
        max_single_sequence_false_correction_increase=0.01,
        minimum_sequence_guardrail_support=0.70,
    )

    assert np.isnan(lam)
    assert np.isnan(rho)
    assert decision["selection_status"] == "no_feasible_parameter_pair"
    assert len(sweep) == 1
    assert bool(sweep.iloc[0]["feasible"]) is False
    assert bool(sweep.iloc[0]["pck_tail_feasible"]) is False
    assert bool(sweep.iloc[0]["false_correction_tail_feasible"]) is False

def test_parameter_selection_rejects_single_sequence_tail_even_when_q90_passes():
    sequences = [f"seq_{i}" for i in range(10)]
    baseline_rows = []
    candidate_rows = []
    for i, seq in enumerate(sequences):
        baseline_rows.append(
            {
                "sequence": seq,
                "pck_torso_0.20": 0.90,
                "mean_error_norm": 0.10,
                "coverage": 0.95,
                "false_correction_rate": 0.05,
                "repair_fraction": 0.50,
                "temporal_jitter_norm_s2": 0.30,
                "velocity_error_norm_s": 0.20,
                "acceleration_error_norm_s2": 0.80,
                "temporal_support_coverage": 1.0,
                "switch_rate": 0.10,
            }
        )
        # Nine small increases keep q90 below 1 percentage point, while
        # one 2-point increase violates the maximum single-sequence cap.
        candidate_rows.append(
            {
                "sequence": seq,
                "temporal_weight": 0.1,
                "switch_penalty": 0.005,
                "pck_torso_0.20": 0.90,
                "mean_error_norm": 0.10,
                "coverage": 0.95,
                "false_correction_rate": 0.07 if i == 9 else 0.052,
                "repair_fraction": 0.50,
                "temporal_jitter_norm_s2": 0.25,
                "velocity_error_norm_s": 0.15,
                "acceleration_error_norm_s2": 0.70,
                "temporal_support_coverage": 1.0,
                "switch_rate": 0.10,
            }
        )

    lam, rho, sweep, decision = _choose_parameters(
        candidate_rows,
        baseline_rows,
        allowed_lambdas=[0.1],
        pck_tolerance=0.02,
        minimum_coverage=0.90,
        max_false_correction_increase=0.01,
        max_temporal_support_drop=0.01,
        max_sequence_pck_drop=0.02,
        max_sequence_false_correction_increase=0.01,
        max_single_sequence_false_correction_increase=0.01,
        minimum_sequence_guardrail_support=0.70,
    )

    assert np.isnan(lam)
    assert np.isnan(rho)
    assert decision["selection_status"] == "no_feasible_parameter_pair"
    assert len(sweep) == 1
    row = sweep.iloc[0]
    assert bool(row["pck_tail_feasible"]) is True
    assert bool(row["false_correction_tail_feasible"]) is True
    assert row["false_correction_delta_q90"] < 0.01
    assert row["false_correction_delta_max"] == pytest.approx(0.02)
    assert bool(row["false_correction_max_feasible"]) is False
    assert bool(row["feasible"]) is False

def test_parameter_selection_accepts_setting_within_single_sequence_cap():
    sequences = [f"seq_{i}" for i in range(10)]
    baseline_rows = []
    candidate_rows = []
    for seq in sequences:
        baseline_rows.append(
            {
                "sequence": seq,
                "pck_torso_0.20": 0.90,
                "mean_error_norm": 0.10,
                "coverage": 0.95,
                "false_correction_rate": 0.05,
                "repair_fraction": 0.50,
                "temporal_jitter_norm_s2": 0.30,
                "velocity_error_norm_s": 0.20,
                "acceleration_error_norm_s2": 0.80,
                "temporal_support_coverage": 1.0,
                "switch_rate": 0.10,
            }
        )
        candidate_rows.append(
            {
                "sequence": seq,
                "temporal_weight": 0.1,
                "switch_penalty": 0.005,
                "pck_torso_0.20": 0.90,
                "mean_error_norm": 0.10,
                "coverage": 0.95,
                "false_correction_rate": 0.058,
                "repair_fraction": 0.50,
                "temporal_jitter_norm_s2": 0.25,
                "velocity_error_norm_s": 0.15,
                "acceleration_error_norm_s2": 0.70,
                "temporal_support_coverage": 1.0,
                "switch_rate": 0.10,
            }
        )

    lam, rho, sweep, decision = _choose_parameters(
        candidate_rows,
        baseline_rows,
        allowed_lambdas=[0.1],
        pck_tolerance=0.005,
        minimum_coverage=0.90,
        max_false_correction_increase=0.01,
        max_temporal_support_drop=0.01,
        max_sequence_pck_drop=0.02,
        max_sequence_false_correction_increase=0.01,
        max_single_sequence_false_correction_increase=0.01,
        minimum_sequence_guardrail_support=0.70,
    )

    assert lam == pytest.approx(0.1)
    assert rho == pytest.approx(0.005)
    assert decision["false_correction_delta_max"] == pytest.approx(0.008)
    assert decision["false_correction_max_ceiling"] == pytest.approx(0.01)
    assert bool(sweep.iloc[0]["false_correction_max_feasible"]) is True
    assert bool(sweep.iloc[0]["feasible"]) is True

