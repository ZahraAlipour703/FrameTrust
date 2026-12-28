from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import evaluate_sub_jhmdb_external as external


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("raw clipped torso-normalized error minus candidate error >= 0.02", 0.02),
        ("candidate harm if normalized error rises >= 0.05", 0.05),
    ],
)
def test_threshold_parser_recovers_frozen_source_thresholds(source, expected):
    assert external._threshold_from_text(source, "test") == expected


def test_threshold_parser_rejects_missing_threshold():
    with pytest.raises(ValueError, match="Cannot recover"):
        external._threshold_from_text("threshold unspecified", "benefit")


def test_summary_uses_video_level_paired_bootstrap():
    rows = []
    for sequence, offset in [("clip_a", 0.01), ("clip_b", -0.01), ("clip_c", 0.02)]:
        for method, value in [
            ("raw", 0.50),
            ("linear_interpolation", 0.54),
            ("pairwise_benefit_selective", 0.54 + offset),
        ]:
            rows.append({
                "sequence": sequence,
                "action": "walk",
                "condition": "blur",
                "method": method,
                "pck_0.20": value,
                "mean_error_clipped": 1.0 - value,
                "coverage": 1.0,
                "false_correction_rate": 0.0,
                "repair_fraction": 0.2,
                "beneficial_fraction_among_repairs": 0.8,
                "harmful_fraction_among_repairs": 0.1,
                "mean_actual_gain_vs_raw": offset,
                "pck_bbox_0.20": value,
                "mean_error_bbox_norm": 1.0 - value,
                "coverage_bbox": 1.0,
            })
    summary, paired = external._summarize_and_compare(
        pd.DataFrame(rows), bootstrap_samples=200, seed=7
    )
    assert set(summary["method"]) == {
        "raw", "linear_interpolation", "pairwise_benefit_selective"
    }
    comparison = paired[
        (paired["baseline"] == "raw") & (paired["metric"] == "pck_0.20")
    ].iloc[0]
    assert comparison["n_paired_sequences"] == 3
    assert comparison["bootstrap_unit"] == "sequence"
    assert np.isfinite(comparison["ci95_low"])
    assert np.isfinite(comparison["ci95_high"])
