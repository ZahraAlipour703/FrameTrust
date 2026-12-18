import numpy as np
import pandas as pd

from scripts.audit_pattern_prior_sequence_false_corrections import (
    _false_correction_masks,
    select_diagnostic_cases,
)


def _row(
    outer: str,
    condition: str,
    kind: str,
    delta: float,
    offenders: str,
    lam: float = 0.01,
    rho: float = 0.0,
):
    return {
        "outer_heldout_sequence": outer,
        "condition": condition,
        "selection_kind": kind,
        "temporal_weight": lam,
        "switch_penalty": rho,
        "false_correction_delta_max": delta,
        "false_correction_delta_max_sequence_ids": offenders,
    }


def test_case_selection_counts_only_positive_second_order_argmaxes():
    frame = pd.DataFrame([
        _row("0102", "blur", "second_order", 0.030, "0440"),
        _row("0137", "blur", "second_order", 0.020, "0440"),
        _row("0238", "blur", "second_order", 0.010, "1600"),
        _row("0273", "blur", "first_order", 0.090, "0440"),
        _row("0447", "blur", "second_order", 0.000, "0440;1600"),
    ])

    cases, recurrence = select_diagnostic_cases(
        frame,
        top_sequences_per_condition=1,
        examples_per_sequence_condition=2,
    )

    assert recurrence == {"blur": {"0440": 2}}
    assert cases["validation_sequence"].tolist() == ["0440", "0440"]
    assert cases["outer_heldout_sequence"].tolist() == ["0102", "0137"]
    assert cases["saved_false_correction_delta_max"].tolist() == [0.03, 0.02]


def test_case_selection_is_deterministic_when_deltas_tie():
    frame = pd.DataFrame([
        _row("0137", "occlusion", "second_order", 0.02, "0440"),
        _row("0102", "occlusion", "second_order", 0.02, "0440"),
    ])

    cases, recurrence = select_diagnostic_cases(
        frame,
        top_sequences_per_condition=1,
        examples_per_sequence_condition=2,
    )

    assert recurrence == {"occlusion": {"0440": 2}}
    assert cases["outer_heldout_sequence"].tolist() == ["0102", "0137"]


def test_false_correction_masks_match_raw_correct_denominator_and_harm_definition():
    item = {
        "scoreable": np.ones((2, 1), dtype=bool),
        "raw": np.array([[[0.0, 0.0]], [[0.0, 0.0]]]),
        "errors": np.array([[[0.10, 0.30]], [[0.10, 0.35]]]),
        "candidates": {
            "raw": np.array([[[0.0, 0.0]], [[0.0, 0.0]]]),
            "bad": np.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        },
    }
    choices = np.array([[0], [1]], dtype=int)

    masks = _false_correction_masks(item, choices, ["raw", "bad"])

    assert masks["raw_correct"].tolist() == [[True], [True]]
    assert masks["harmed"].tolist() == [[False], [True]]
    assert masks["selected_finite"].all()
    assert masks["selected_error"][1, 0] == 0.35
