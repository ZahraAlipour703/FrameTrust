#!/usr/bin/env python3
"""Audit out-of-fold candidate-error estimates without rerunning pose inference.

Inputs are produced by evaluate_selective_repair.py and must come from its
leave-one-sequence-out, official-training-only run. This script evaluates
regression calibration, candidate ranking, and an explicitly descriptive
risk-margin sweep. It never reads the Penn Action official test split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "sequence", "action", "condition", "frame", "joint", "candidate",
    "predicted_error_norm", "actual_error_norm", "scoreable_gt",
}
ROW_KEYS = ["sequence", "condition", "frame", "joint"]


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def validate_inputs(
    predictions: pd.DataFrame,
    metadata: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    missing = REQUIRED_COLUMNS - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {sorted(missing)}")

    protocol = str(metadata.get("protocol", ""))
    split = str(metadata.get("official_split", ""))
    if "leave-one-sequence-out" not in protocol:
        raise ValueError("Input metadata does not identify leave-one-sequence-out cross-fitting.")
    if "training only" not in split.lower():
        raise ValueError("Input metadata does not certify official-training-only sequences.")
    if metadata.get("features_use_ground_truth") is not False:
        raise ValueError("Input metadata does not confirm that inference features exclude ground truth.")
    if metadata.get("ground_truth_used_only_for_training_labels_and_evaluation") is not True:
        raise ValueError("Input metadata does not confirm the ground-truth isolation policy.")

    candidate_order = [str(x) for x in metadata.get("candidate_order", [])]
    observed = set(predictions["candidate"].astype(str).unique())
    if not candidate_order or set(candidate_order) != observed or candidate_order[0] != "raw":
        raise ValueError(
            "Candidate names do not match the recorded candidate_order, or raw is not first."
        )

    data = predictions.copy()
    data["sequence"] = data["sequence"].astype(str).str.zfill(4)
    data["condition"] = data["condition"].astype(str)
    data["candidate"] = data["candidate"].astype(str)
    data["scoreable_gt"] = data["scoreable_gt"].map(_as_bool)
    for column in ("predicted_error_norm", "actual_error_norm"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(data[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains non-finite values.")
        if ((data[column] < -1e-7) | (data[column] > 1.0 + 1e-7)).any():
            raise ValueError(f"{column} must be clipped to the documented [0, 1] range.")

    key = ROW_KEYS + ["candidate"]
    if data.duplicated(key).any():
        raise ValueError("Duplicate sequence/condition/frame/joint/candidate rows found.")
    candidate_counts = data.groupby(ROW_KEYS, dropna=False)["candidate"].nunique()
    if not (candidate_counts == len(candidate_order)).all():
        raise ValueError("Some frame/joint observations do not contain every candidate.")

    scoreable = data[data["scoreable_gt"]].copy()
    if scoreable.empty:
        raise ValueError("No ground-truth-scoreable out-of-fold observations were found.")
    return scoreable, candidate_order


def _mean_ci(values: np.ndarray, rng: np.random.Generator, samples: int) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), float(x[0])
    draws = rng.integers(0, x.size, size=(samples, x.size))
    means = x[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _regression_metrics(group: pd.DataFrame) -> dict[str, float | int]:
    predicted = group["predicted_error_norm"].to_numpy(dtype=float)
    actual = group["actual_error_norm"].to_numpy(dtype=float)
    residual = predicted - actual
    p_rank = pd.Series(predicted).rank(method="average")
    a_rank = pd.Series(actual).rank(method="average")
    spearman = float(p_rank.corr(a_rank)) if len(group) > 1 else float("nan")
    variance = float(np.var(predicted))
    slope = float(np.cov(predicted, actual, ddof=0)[0, 1] / variance) if variance > 1e-12 else float("nan")
    intercept = float(np.mean(actual) - slope * np.mean(predicted)) if np.isfinite(slope) else float("nan")
    return {
        "n_points": int(len(group)),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "bias_predicted_minus_actual": float(np.mean(residual)),
        "mean_predicted_error": float(np.mean(predicted)),
        "mean_actual_error": float(np.mean(actual)),
        "spearman_rank_correlation": spearman,
        "calibration_slope_actual_on_predicted": slope,
        "calibration_intercept_actual_on_predicted": intercept,
    }


def calibration_tables(
    scoreable: pd.DataFrame,
    candidate_order: list[str],
    bootstrap_samples: int,
    seed: int,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return sequence-level regression metrics, condition summaries, and bins."""
    per_sequence_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for (condition, candidate), group in scoreable.groupby(["condition", "candidate"], sort=True):
        for sequence, seq_group in group.groupby("sequence", sort=True):
            per_sequence_rows.append({
                "condition": condition,
                "candidate": candidate,
                "sequence": sequence,
                **_regression_metrics(seq_group),
            })

        predicted = group["predicted_error_norm"].to_numpy(dtype=float)
        actual = group["actual_error_norm"].to_numpy(dtype=float)
        unique_n = int(np.unique(predicted).size)
        q = min(n_bins, unique_n)
        if q <= 1:
            bin_ids = np.zeros(len(group), dtype=int)
        else:
            bin_ids = pd.qcut(
                pd.Series(predicted).rank(method="first"),
                q=q,
                labels=False,
                duplicates="drop",
            ).to_numpy(dtype=int)
        binned = group.assign(_risk_bin=bin_ids)
        for bin_id, bin_group in binned.groupby("_risk_bin", sort=True):
            p = bin_group["predicted_error_norm"].to_numpy(dtype=float)
            a = bin_group["actual_error_norm"].to_numpy(dtype=float)
            bin_rows.append({
                "condition": condition,
                "candidate": candidate,
                "risk_bin": int(bin_id) + 1,
                "n_points": int(len(bin_group)),
                "n_sequences": int(bin_group["sequence"].nunique()),
                "mean_predicted_error": float(np.mean(p)),
                "mean_actual_error": float(np.mean(a)),
                "absolute_calibration_gap": float(abs(np.mean(p) - np.mean(a))),
            })

    per_sequence = pd.DataFrame(per_sequence_rows)
    summary_rows: list[dict[str, Any]] = []
    metric_names = [
        "mae", "rmse", "bias_predicted_minus_actual",
        "spearman_rank_correlation", "calibration_slope_actual_on_predicted",
        "calibration_intercept_actual_on_predicted",
    ]
    for (condition, candidate), group in per_sequence.groupby(["condition", "candidate"], sort=True):
        row: dict[str, Any] = {
            "condition": condition,
            "candidate": candidate,
            "n_sequences": int(group["sequence"].nunique()),
            "n_points": int(group["n_points"].sum()),
        }
        for metric in metric_names:
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            row[f"sequence_macro_{metric}"] = float(np.mean(values)) if len(values) else float("nan")
            low, high = _mean_ci(values, rng, bootstrap_samples)
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        summary_rows.append(row)

    return per_sequence, pd.DataFrame(summary_rows), pd.DataFrame(bin_rows)


def _wide_errors(
    scoreable: pd.DataFrame,
    candidate_order: list[str],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    keys = ROW_KEYS
    predicted = scoreable.pivot(index=keys, columns="candidate", values="predicted_error_norm")
    actual = scoreable.pivot(index=keys, columns="candidate", values="actual_error_norm")
    predicted = predicted.reindex(columns=candidate_order)
    actual = actual.reindex(columns=candidate_order)
    if predicted.isna().any().any() or actual.isna().any().any():
        raise ValueError("Candidate pivot produced missing values; input candidate rows are incomplete.")
    return predicted.reset_index(), predicted.to_numpy(dtype=float), actual.to_numpy(dtype=float)


def candidate_ranking_audit(
    scoreable: pd.DataFrame,
    candidate_order: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test whether the lowest predicted-risk candidate is actually best."""
    wide, predicted, actual = _wide_errors(scoreable, candidate_order)
    predicted_winner = np.argmin(predicted, axis=1)
    oracle_winner = np.argmin(actual, axis=1)
    chosen_actual = actual[np.arange(len(actual)), predicted_winner]
    oracle_actual = np.min(actual, axis=1)
    raw_actual = actual[:, 0]
    rows = pd.DataFrame({
        "sequence": wide["sequence"].astype(str),
        "condition": wide["condition"].astype(str),
        "top1_oracle_match": (predicted_winner == oracle_winner).astype(float),
        "actual_regret_vs_oracle": chosen_actual - oracle_actual,
        "predicted_winner_actual_error": chosen_actual,
        "oracle_actual_error": oracle_actual,
        "actual_gain_vs_raw": raw_actual - chosen_actual,
        "predicted_winner_beats_raw": (chosen_actual < raw_actual).astype(float),
    })
    per_sequence = rows.groupby(["condition", "sequence"], as_index=False).agg(
        n_points=("top1_oracle_match", "size"),
        top1_oracle_agreement=("top1_oracle_match", "mean"),
        mean_actual_regret_vs_oracle=("actual_regret_vs_oracle", "mean"),
        mean_predicted_winner_actual_error=("predicted_winner_actual_error", "mean"),
        mean_oracle_actual_error=("oracle_actual_error", "mean"),
        mean_actual_gain_vs_raw=("actual_gain_vs_raw", "mean"),
        fraction_predicted_winner_beats_raw=("predicted_winner_beats_raw", "mean"),
    )
    summary = per_sequence.groupby("condition", as_index=False).agg(
        n_sequences=("sequence", "nunique"),
        n_points=("n_points", "sum"),
        sequence_macro_top1_oracle_agreement=("top1_oracle_agreement", "mean"),
        sequence_macro_actual_regret_vs_oracle=("mean_actual_regret_vs_oracle", "mean"),
        sequence_macro_predicted_winner_actual_error=("mean_predicted_winner_actual_error", "mean"),
        sequence_macro_oracle_actual_error=("mean_oracle_actual_error", "mean"),
        sequence_macro_actual_gain_vs_raw=("mean_actual_gain_vs_raw", "mean"),
        sequence_macro_fraction_predicted_winner_beats_raw=("fraction_predicted_winner_beats_raw", "mean"),
    )
    return per_sequence, summary


def risk_margin_sweep(
    scoreable: pd.DataFrame,
    candidate_order: list[str],
    margins: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive OOF sweep; this output must not be used to select a margin."""
    wide, predicted, actual = _wide_errors(scoreable, candidate_order)
    best_repair = 1 + np.argmin(predicted[:, 1:], axis=1)
    best_repair_risk = predicted[np.arange(len(predicted)), best_repair]
    predicted_gain = predicted[:, 0] - best_repair_risk
    raw_actual = actual[:, 0]
    raw_correct = raw_actual <= 0.20
    rows: list[dict[str, Any]] = []

    conditions = sorted(wide["condition"].astype(str).unique())
    for margin in margins:
        repair = predicted_gain >= margin
        chosen = np.where(repair, best_repair, 0)
        chosen_actual = actual[np.arange(len(actual)), chosen]
        for condition in conditions:
            condition_mask = wide["condition"].astype(str).to_numpy() == condition
            sequences = sorted(wide.loc[condition_mask, "sequence"].astype(str).unique())
            for sequence in sequences:
                mask = condition_mask & (wide["sequence"].astype(str).to_numpy() == sequence)
                repaired = repair[mask]
                seq_raw = raw_actual[mask]
                seq_selected = chosen_actual[mask]
                seq_correct = raw_correct[mask]
                rows.append({
                    "condition": condition,
                    "sequence": sequence,
                    "margin": float(margin),
                    "n_points": int(mask.sum()),
                    "pck_0.20": float(np.mean(seq_selected <= 0.20)),
                    "mean_actual_error_clipped": float(np.mean(seq_selected)),
                    "repair_fraction": float(np.mean(repaired)),
                    "false_correction_rate": (
                        float(np.mean(seq_selected[seq_correct] > 0.20))
                        if seq_correct.any() else float("nan")
                    ),
                    "beneficial_fraction_among_repairs": (
                        float(np.mean(seq_selected[repaired] < seq_raw[repaired]))
                        if repaired.any() else float("nan")
                    ),
                    "harmful_fraction_among_repairs": (
                        float(np.mean(seq_selected[repaired] > seq_raw[repaired]))
                        if repaired.any() else float("nan")
                    ),
                    "mean_actual_gain_vs_raw": float(np.mean(seq_raw - seq_selected)),
                })

    per_sequence = pd.DataFrame(rows)
    summary = per_sequence.groupby(["condition", "margin"], as_index=False).agg(
        n_sequences=("sequence", "nunique"),
        pck_sequence_macro=("pck_0.20", "mean"),
        mean_error_sequence_macro=("mean_actual_error_clipped", "mean"),
        repair_fraction_sequence_macro=("repair_fraction", "mean"),
        false_correction_sequence_macro=("false_correction_rate", "mean"),
        beneficial_fraction_sequence_macro=("beneficial_fraction_among_repairs", "mean"),
        harmful_fraction_sequence_macro=("harmful_fraction_among_repairs", "mean"),
        actual_gain_sequence_macro=("mean_actual_gain_vs_raw", "mean"),
    )
    return per_sequence, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("outputs/selective_repair_crossfit/out_of_fold_candidate_predictions.csv"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/selective_repair_crossfit/run_metadata.json"),
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/risk_calibration_audit"))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument(
        "--margins",
        default="0,0.005,0.01,0.02,0.05,0.075,0.10,0.15,0.20,0.30",
        help="Exploratory margins only; do not select a final operating point from this sweep.",
    )
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be at least 100.")
    try:
        margins = sorted(set(float(x.strip()) for x in args.margins.split(",") if x.strip()))
    except ValueError as exc:
        parser.error(f"Could not parse --margins: {exc}")
    if not margins or any(x < 0 or not np.isfinite(x) for x in margins):
        parser.error("Margins must be a non-empty list of finite non-negative values.")

    predictions_path = args.predictions.resolve()
    metadata_path = args.metadata.resolve()
    out = args.out.resolve()
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Missing out-of-fold predictions: {predictions_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing run metadata: {metadata_path}")
    if out.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {out}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    predictions = pd.read_csv(predictions_path)
    scoreable, candidate_order = validate_inputs(predictions, metadata)

    per_seq, calibration_summary, bins = calibration_tables(
        scoreable, candidate_order, args.bootstrap_samples, args.seed
    )
    ranking_per_seq, ranking_summary = candidate_ranking_audit(scoreable, candidate_order)
    margin_per_seq, margin_summary = risk_margin_sweep(scoreable, candidate_order, margins)

    out.mkdir(parents=True, exist_ok=False)
    per_seq.to_csv(out / "risk_calibration_by_sequence.csv", index=False)
    calibration_summary.to_csv(out / "risk_calibration_summary.csv", index=False)
    bins.to_csv(out / "risk_calibration_bins.csv", index=False)
    ranking_per_seq.to_csv(out / "candidate_ranking_by_sequence.csv", index=False)
    ranking_summary.to_csv(out / "candidate_ranking_summary.csv", index=False)
    margin_per_seq.to_csv(out / "risk_margin_sweep_by_sequence.csv", index=False)
    margin_summary.to_csv(out / "risk_margin_sweep_summary.csv", index=False)

    audit_metadata = {
        "purpose": "Out-of-fold regression calibration and candidate-ranking audit.",
        "dataset": metadata.get("dataset"),
        "official_split": metadata.get("official_split"),
        "source_protocol": metadata.get("protocol"),
        "source_predictions": str(predictions_path),
        "source_metadata": str(metadata_path),
        "candidate_order": candidate_order,
        "conditions": sorted(scoreable["condition"].unique().tolist()),
        "n_sequences": int(scoreable["sequence"].nunique()),
        "n_scoreable_points": int(len(scoreable) // len(candidate_order)),
        "bootstrap_unit": "sequence",
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "risk_targets": "Candidate localization error normalized by torso scale and clipped to [0,1]; missing outputs are assigned error 1 by the source evaluator.",
        "outputs": [
            "risk_calibration_by_sequence.csv",
            "risk_calibration_summary.csv",
            "risk_calibration_bins.csv",
            "candidate_ranking_by_sequence.csv",
            "candidate_ranking_summary.csv",
            "risk_margin_sweep_by_sequence.csv",
            "risk_margin_sweep_summary.csv",
        ],
        "limitations": [
            "This analysis reuses out-of-fold predictions from the selected 30-sequence development cohort; it does not increase the number of independent sequences.",
            "Calibration bins pool frame/joint points and are descriptive; confidence intervals are computed by resampling whole sequences for sequence-macro summaries.",
            "Regression calibration of clipped normalized error is not probability calibration.",
            "The unrestricted candidate-ranking audit is an oracle-ranking diagnostic, not the deployed raw-referenced selective rule.",
            "The margin sweep is descriptive only and must not be used to choose a final margin; use nested sequence-level selection for any operating-point choice.",
            "No official test annotations or official test predictions are opened.",
        ],
    }
    (out / "run_metadata.json").write_text(json.dumps(audit_metadata, indent=2), encoding="utf-8")

    print("=== Sequence-macro risk calibration ===")
    print(calibration_summary.round(4).to_string(index=False))
    print("\n=== Candidate ranking audit ===")
    print(ranking_summary.round(4).to_string(index=False))
    print("\n=== Descriptive margin sweep ===")
    print(margin_summary.round(4).to_string(index=False))
    print(f"\nSaved risk audit to {out}")
    print("Development-only; do not use the descriptive margin sweep to select a final threshold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
