from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_pairwise_benefit.py"
SPEC = importlib.util.spec_from_file_location("frametrust_pairwise_benefit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_pairwise_targets_distinguish_benefit_and_harm():
    errors = np.asarray([
        [0.10, 0.05, 0.20],
        [1.00, 0.30, 0.90],
        [0.20, 0.26, 0.12],
    ])
    benefit, harm = MODULE.pairwise_targets(
        errors, benefit_delta=0.02, harm_delta=0.05, pck_threshold=0.20
    )
    assert benefit.tolist() == [[1, 0], [1, 0], [0, 1]]
    assert harm.tolist() == [[0, 1], [0, 0], [1, 0]]


def test_logistic_model_fits_sequence_weighted_multilabel_probabilities():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 4))
    y = np.column_stack([
        (x[:, 0] + 0.5 * x[:, 1] > 0).astype(float),
        (x[:, 2] < 0).astype(float),
    ])
    weights = np.full(len(x), 1.0 / len(x))
    model = MODULE.fit_multilabel_logistic(x, y, weights, l2=0.02)
    probabilities = MODULE.predict_multilabel_logistic(model, x[:20])

    assert probabilities.shape == (20, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert MODULE._binary_auc(y[:, 0], MODULE.predict_multilabel_logistic(model, x)[:, 0]) > 0.85


def test_pairwise_selector_abstains_and_blocks_high_harm_probability():
    benefit = np.asarray([
        [[0.80, 0.95], [0.20, 0.10]],
    ])
    harm = np.asarray([
        [[0.05, 0.30], [0.01, 0.02]],
    ])
    choices = MODULE.choose_pairwise_repairs(
        benefit, harm, benefit_threshold=0.60, maximum_harm_probability=0.10
    )
    assert choices.tolist() == [[1, 0]]


def test_score_choices_uses_only_scoreable_points_and_separates_false_correction():
    errors = np.asarray([
        [[0.10, 0.16, 0.05], [0.0, 0.0, 0.0]],
        [[1.00, 0.10, 0.20], [0.10, 0.10, 0.10]],
    ])
    finite = np.asarray([
        [[True, True, True], [True, True, True]],
        [[False, True, True], [True, True, True]],
    ])
    scoreable = np.asarray([[True, False], [True, True]])
    choices = np.asarray([[1, 0], [1, 0]])

    metrics = MODULE.score_choices(
        errors, finite, scoreable, choices, benefit_delta=0.02, harm_delta=0.05
    )
    assert metrics["n_scoreable_points"] == 3
    assert metrics["pck_0.20"] == pytest.approx(1.0)
    assert metrics["coverage"] == pytest.approx(1.0)
    assert metrics["repair_fraction"] == pytest.approx(2 / 3)
    # The first correction is worse by 0.06 but remains PCK-correct.
    assert metrics["false_correction_rate"] == pytest.approx(0.0)
    assert metrics["harmful_fraction_among_repairs"] == pytest.approx(0.5)


def test_sequence_folds_keep_whole_sequences_and_balance_actions():
    sequence_ids = [f"{i:04d}" for i in range(10)]
    actions = {seq: ("squat" if int(seq) < 5 else "pushup") for seq in sequence_ids}
    folds = MODULE.assign_sequence_folds(sequence_ids, actions, n_folds=5, seed=19)

    assert set(folds) == set(sequence_ids)
    assert set(folds.values()) == set(range(5))
    for action in ("squat", "pushup"):
        counts = [
            sum(folds[seq] == fold for seq in sequence_ids if actions[seq] == action)
            for fold in range(5)
        ]
        assert counts == [1, 1, 1, 1, 1]


def test_expanded_cohort_retains_old_sequences_and_adds_only_train_qc_rows():
    rows = []
    for action, start in (("squat", 1), ("pushup", 7)):
        for number in range(start, start + 5):
            rows.append({
                "sequence": f"{number:04d}",
                "split": "train",
                "include_primary": True,
                "action": action,
                "visible_points": 100,
            })
    # A test-split sequence must never be sampled.
    rows.append({
        "sequence": "9999", "split": "test", "include_primary": True,
        "action": "squat", "visible_points": 100,
    })
    manifest = pd.DataFrame(rows)
    selected, cohort = MODULE.select_expanded_cohort(
        manifest, base_sequences=["0001", "0002", "0007"], max_per_action=3, seed=2
    )

    assert {"0001", "0002", "0007"}.issubset(set(selected))
    assert "9999" not in selected
    counts = cohort.groupby("action")["sequence"].nunique().to_dict()
    assert counts == {"pushup": 3, "squat": 3}
    assert cohort["cohort_role"].isin({"reused_cached", "new_inference"}).all()


def test_source_metadata_validation_rejects_test_split_and_ground_truth_features():
    metadata = {
        "protocol": "leave-one-sequence-out cross-fitting",
        "official_split": "training only",
        "features_use_ground_truth": False,
        "ground_truth_used_only_for_training_labels_and_evaluation": True,
        "selected_sequences": ["0001", "0002", "0003"],
        "conditions": list(MODULE.CONDITIONS),
        "candidate_order": list(MODULE.DEFAULT_CANDIDATES),
        "feature_cache": {"directory": "outputs/cache", "signature": "abc"},
    }
    sequences, conditions, cache_dir, signature = MODULE.validate_source_metadata(metadata)
    assert sequences == ["0001", "0002", "0003"]
    assert conditions == list(MODULE.CONDITIONS)
    assert signature == "abc"

    broken = dict(metadata)
    broken["official_split"] = "test split"
    with pytest.raises(ValueError, match="official-training-only"):
        MODULE.validate_source_metadata(broken)
