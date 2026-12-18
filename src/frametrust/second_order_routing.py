"""Second-order candidate-pattern routing for pose-repair sequences.

The method keeps the existing per-frame predicted localization risk as its unary
cost, then adds a second-order categorical penalty when candidate identity changes
on two consecutive frame intervals (patterns such as A->B->A or A->B->C).
It is an offline sequence optimizer and uses no ground-truth labels at inference.
"""
from __future__ import annotations

import numpy as np

from .selective import select_candidates


def route_candidate_sequence_second_order(
    predicted_errors: np.ndarray,
    candidate_names: list[str] | tuple[str, ...],
    min_predicted_gain: float = 0.01,
    pattern_penalty: float = 0.0,
) -> np.ndarray:
    """Select candidate identities with a second-order switch-pattern prior.

    predicted_errors has shape [frames, joints, candidates]; candidate 0 is raw.
    The penalty is charged when both consecutive transitions change identity:
    c[t-2] != c[t-1] and c[t-1] != c[t]. A single sustained switch is free.
    """
    predicted = np.asarray(predicted_errors, dtype=float)
    names = list(candidate_names)
    if predicted.ndim != 3 or predicted.shape[-1] < 2:
        raise ValueError("predicted_errors must have shape [frames, joints, candidates]")
    if not names or names[0] != "raw" or len(names) != predicted.shape[-1]:
        raise ValueError("candidate_names must match the candidate axis and begin with 'raw'")
    if not np.isfinite(min_predicted_gain) or min_predicted_gain < 0:
        raise ValueError("min_predicted_gain must be finite and non-negative")
    if not np.isfinite(pattern_penalty) or pattern_penalty < 0:
        raise ValueError("pattern_penalty must be finite and non-negative")

    n_frames, n_joints, n_candidates = predicted.shape
    if n_frames == 0 or n_joints == 0:
        raise ValueError("predicted_errors must contain at least one frame and joint")
    if pattern_penalty == 0.0 or n_frames < 3:
        return select_candidates(predicted, min_predicted_gain)

    unary = predicted.copy()
    unary[..., 1:] += float(min_predicted_gain)
    unary = np.nan_to_num(unary, nan=1.0, posinf=1.0, neginf=0.0)

    # DP state at t is the ordered pair (candidate[t-1], candidate[t]).
    # dp shape: [joint, previous candidate, current candidate].
    k = n_candidates
    dp = unary[0, :, :, None] + unary[1, :, None, :]
    joint_ids = np.arange(n_joints)
    changes = ~np.eye(k, dtype=bool)
    back = np.full((n_frames, n_joints, k, k), -1, dtype=np.int16)

    for frame in range(2, n_frames):
        # Cost is added only when both adjacent identity transitions switch.
        consecutive_switch = changes[None, :, :, None] & changes[None, None, :, :]
        costs = dp[:, :, :, None] + float(pattern_penalty) * consecutive_switch
        predecessor = np.argmin(costs, axis=1)  # [joint, c[t-1], c[t]]
        best_cost = np.take_along_axis(
            costs, predecessor[:, None, :, :], axis=1
        )[:, 0, :, :]
        dp = best_cost + unary[frame, :, None, :]
        back[frame] = predecessor.astype(np.int16, copy=False)

    # Row-major argmin gives deterministic candidate-index tie breaking.
    flat_state = np.argmin(dp.reshape(n_joints, k * k), axis=1)
    previous = flat_state // k
    current = flat_state % k
    choices = np.empty((n_frames, n_joints), dtype=np.int64)
    choices[-2] = previous
    choices[-1] = current

    for frame in range(n_frames - 1, 1, -1):
        older = back[frame, joint_ids, previous, current].astype(np.int64)
        choices[frame - 2] = older
        current = previous
        previous = older

    return choices
