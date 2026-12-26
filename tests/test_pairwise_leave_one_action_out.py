from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_pairwise_leave_one_action_out.py"
SPEC = importlib.util.spec_from_file_location("frametrust_leave_one_action_out", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_leave_one_action_out_never_shares_held_out_action_with_training():
    mapping = {
        "0001": "squat", "0002": "squat",
        "0003": "pushup", "0004": "pushup",
        "0005": "golf_swing", "0006": "golf_swing",
    }
    splits = MODULE.leave_one_action_out_splits(mapping)
    assert len(splits) == 3
    for action, train, validation in splits:
        assert train and validation
        assert all(mapping[seq] == action for seq in validation)
        assert all(mapping[seq] != action for seq in train)
        assert set(train).isdisjoint(validation)


def test_leave_one_action_out_requires_at_least_three_actions():
    with pytest.raises(ValueError, match="three distinct actions"):
        MODULE.leave_one_action_out_splits({"0001": "squat", "0002": "squat"})


def test_every_sequence_is_held_out_once():
    mapping = {
        "0001": "squat", "0002": "squat",
        "0003": "pushup", "0004": "golf_swing", "0005": "golf_swing",
    }
    splits = MODULE.leave_one_action_out_splits(mapping)
    validation = [seq for _, _, held in splits for seq in held]
    assert sorted(validation) == sorted(mapping)
    assert len(validation) == len(set(validation))
