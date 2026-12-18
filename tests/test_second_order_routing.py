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


def test_dynamic_program_matches_brute_force_global_optimum():
    from itertools import product

    rng = np.random.default_rng(42)
    for n_frames, n_candidates in ((3, 2), (4, 2), (3, 3), (5, 3)):
        predicted = rng.uniform(0.0, 0.4, size=(n_frames, 2, n_candidates))
        margin = 0.025
        penalty = 0.07
        routed = route_candidate_sequence_second_order(
            predicted,
            ["raw", *[f"c{i}" for i in range(1, n_candidates)]],
            min_predicted_gain=margin,
            pattern_penalty=penalty,
        )
        unary = predicted.copy()
        unary[..., 1:] += margin
        unary = np.nan_to_num(unary, nan=1.0, posinf=1.0, neginf=0.0)
        for joint in range(predicted.shape[1]):
            possible_costs = []
            for path in product(range(n_candidates), repeat=n_frames):
                cost = sum(unary[t, joint, path[t]] for t in range(n_frames))
                cost += penalty * sum(
                    path[t - 2] != path[t - 1] and path[t - 1] != path[t]
                    for t in range(2, n_frames)
                )
                possible_costs.append(float(cost))
            minimum = min(possible_costs)
            actual_cost = sum(
                unary[t, joint, routed[t, joint]] for t in range(n_frames)
            ) + penalty * sum(
                routed[t - 2, joint] != routed[t - 1, joint]
                and routed[t - 1, joint] != routed[t, joint]
                for t in range(2, n_frames)
            )
            assert np.isclose(actual_cost, minimum)
