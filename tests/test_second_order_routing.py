import numpy as np
import pytest

from frametrust.second_order_routing import route_candidate_sequence_second_order
from frametrust.selective import select_candidates


def test_zero_pattern_penalty_exactly_matches_independent_selector():
    predicted = np.array([
        [[0.10, 0.08, 0.09]],
        [[0.10, 0.095, 0.07]],
        [[0.10, 0.06, 0.09]],
        [[0.10, 0.07, 0.09]],
    ])
    actual = route_candidate_sequence_second_order(
        predicted, ["raw", "a", "b"], min_predicted_gain=0.01,
        pattern_penalty=0.0,
    )
    expected = select_candidates(predicted, min_predicted_gain=0.01)
    assert np.array_equal(actual, expected)


def test_second_order_penalty_suppresses_consecutive_switches():
    predicted = np.array([
        [[0.10, 0.07]],
        [[0.07, 0.10]],
        [[0.10, 0.07]],
        [[0.07, 0.10]],
    ])
    independent = select_candidates(predicted, min_predicted_gain=0.0)
    routed = route_candidate_sequence_second_order(
        predicted, ["raw", "repair"], min_predicted_gain=0.0,
        pattern_penalty=0.20,
    )
    assert independent[:, 0].tolist() == [1, 0, 1, 0]
    switches = np.diff(routed[:, 0]) != 0
    assert not np.any(switches[:-1] & switches[1:])


def test_single_persistent_switch_is_not_penalized():
    predicted = np.array([
        [[0.10, 0.05]],
        [[0.10, 0.05]],
        [[0.05, 0.10]],
        [[0.05, 0.10]],
    ])
    routed = route_candidate_sequence_second_order(
        predicted, ["raw", "repair"], min_predicted_gain=0.0,
        pattern_penalty=0.50,
    )
    assert routed[:, 0].tolist() == [1, 1, 0, 0]


def test_short_sequences_fall_back_to_independent_selector():
    for n_frames in (1, 2):
        predicted = np.array([[[0.1, 0.05]]] * n_frames, dtype=float)
        actual = route_candidate_sequence_second_order(
            predicted, ["raw", "repair"], min_predicted_gain=0.0,
            pattern_penalty=1.0,
        )
        assert np.array_equal(actual, select_candidates(predicted, 0.0))


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        route_candidate_sequence_second_order(np.zeros((3, 2)), ["raw", "repair"])
    with pytest.raises(ValueError, match="raw"):
        route_candidate_sequence_second_order(np.zeros((3, 1, 2)), ["repair", "raw"])
    with pytest.raises(ValueError, match="non-negative"):
        route_candidate_sequence_second_order(
            np.zeros((3, 1, 2)), ["raw", "repair"], pattern_penalty=-0.1
        )
