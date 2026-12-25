from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_risk_calibration.py"
SPEC = importlib.util.spec_from_file_location("frametrust_risk_calibration", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


CANDIDATES = ["raw", "linear_interpolation", "confidence_aware"]


def _fixture():
    rows = []
    for sequence in ("0001", "0002"):
        for condition in ("clean", "blur"):
            for frame in range(2):
                if condition == "clean":
                    predicted = [0.50, 0.10, 0.20]
                    actual = [0.40, 0.30, 0.20]
                else:
                    predicted = [0.30, 0.20, 0.10]
                    actual = [0.30, 0.40, 0.10]
                for candidate, pred, truth in zip(CANDIDATES, predicted, actual):
                    rows.append({
                        "sequence": sequence,
                        "action": "squat",
                        "condition": condition,
                        "frame": frame,
                        "joint": 0,
                        "candidate": candidate,
                        "predicted_error_norm": pred,
                        "actual_error_norm": truth,
                        "scoreable_gt": True,
                        "selected_by_default_margin": False,
                    })
    predictions = pd.DataFrame(rows)
    metadata = {
        "protocol": "leave-one-sequence-out cross-fitting, independently per condition",
        "official_split": "training only; each sequence is validated by load_sequence",
        "features_use_ground_truth": False,
        "ground_truth_used_only_for_training_labels_and_evaluation": True,
        "candidate_order": CANDIDATES,
    }
    return predictions, metadata


def test_validate_inputs_requires_training_only_oof_metadata():
    predictions, metadata = _fixture()
    scoreable, order = MODULE.validate_inputs(predictions, metadata)
    assert len(scoreable) == 24
    assert order == CANDIDATES

    invalid = dict(metadata)
    invalid["features_use_ground_truth"] = True
    with pytest.raises(ValueError, match="exclude ground truth"):
        MODULE.validate_inputs(predictions, invalid)


def test_calibration_tables_are_sequence_aware_and_binned():
    predictions, metadata = _fixture()
    scoreable, order = MODULE.validate_inputs(predictions, metadata)
    per_sequence, summary, bins = MODULE.calibration_tables(
        scoreable, order, bootstrap_samples=200, seed=7, n_bins=3
    )
    assert len(per_sequence) == 12
    assert len(summary) == 6
    assert not bins.empty
    assert set(summary["n_sequences"]) == {2}
    raw_clean = summary[
        (summary["condition"] == "clean") & (summary["candidate"] == "raw")
    ].iloc[0]
    assert raw_clean["sequence_macro_mae"] == pytest.approx(0.10)


def test_candidate_ranking_audit_reports_actual_regret():
    predictions, metadata = _fixture()
    scoreable, order = MODULE.validate_inputs(predictions, metadata)
    per_sequence, summary = MODULE.candidate_ranking_audit(scoreable, order)
    clean = summary[summary["condition"] == "clean"].iloc[0]
    blur = summary[summary["condition"] == "blur"].iloc[0]

    # In clean, the model predicts interpolation but confidence-aware is the oracle.
    assert clean["sequence_macro_actual_regret_vs_oracle"] == pytest.approx(0.10)
    # In blur, the predicted winner is also the true best candidate.
    assert blur["sequence_macro_actual_regret_vs_oracle"] == pytest.approx(0.0)
    assert len(per_sequence) == 4


def test_risk_margin_sweep_keeps_conditions_separate():
    predictions, metadata = _fixture()
    scoreable, order = MODULE.validate_inputs(predictions, metadata)
    per_sequence, summary = MODULE.risk_margin_sweep(
        scoreable, order, margins=[0.0, 0.25]
    )

    assert len(per_sequence) == 8
    assert len(summary) == 4
    clean = summary[
        (summary["condition"] == "clean") & (summary["margin"] == 0.25)
    ].iloc[0]
    blur = summary[
        (summary["condition"] == "blur") & (summary["margin"] == 0.25)
    ].iloc[0]
    assert clean["repair_fraction_sequence_macro"] == pytest.approx(1.0)
    assert blur["repair_fraction_sequence_macro"] == pytest.approx(0.0)
