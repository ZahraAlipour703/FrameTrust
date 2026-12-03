import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evaluate_pattern_prior_second_order_routing import second_order_route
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
