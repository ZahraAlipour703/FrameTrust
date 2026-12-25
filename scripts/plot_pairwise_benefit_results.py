#!/usr/bin/env python3
"""Generate publication-style SVG figures from pairwise-benefit aggregate CSVs.

This is a plotting-only script. It does not rerun inference, train models,
load image data, or access the official test split.

Run from the repository root:
    python scripts/plot_pairwise_benefit_results.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_RESULTS = Path("outputs/pairwise_benefit_crossfit")
DEFAULT_FIGURES = Path("docs/figures/pairwise_benefit")

ORDER = [
    "clean", "blur", "low_resolution", "occlusion",
    "missing_pose_observations",
]
LABELS = {
    "clean": "Clean",
    "blur": "Blur",
    "low_resolution": "Low resolution",
    "occlusion": "Occlusion",
    "missing_pose_observations": "Missing observations",
}


def save_pck_comparison(results: Path, figures: Path) -> None:
    paired = pd.read_csv(results / "pairwise_paired_comparison.csv")
    rows = paired[
        (paired["comparison"] == "pairwise_benefit_selective_minus_raw")
        & (paired["metric"] == "pck_0.20")
    ].copy()
    rows["condition"] = pd.Categorical(rows["condition"], ORDER, ordered=True)
    rows = rows.sort_values("condition")
    if len(rows) != 5:
        raise ValueError("Expected five selector-versus-raw PCK comparisons.")

    mean = rows["delta_mean"].to_numpy() * 100
    low = rows["delta_ci95_low"].to_numpy() * 100
    high = rows["delta_ci95_high"].to_numpy() * 100
    y = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.errorbar(mean, y, xerr=[mean - low, high - mean],
                fmt="o", capsize=4, linewidth=1.8, markersize=7)
    ax.axvline(0, linewidth=1, linestyle="--")
    ax.set_yticks(y, [LABELS[str(v)] for v in rows["condition"]])
    ax.invert_yaxis()
    ax.set_xlabel("PCK@0.20 change over raw (percentage points)")
    ax.set_title("Selective correction versus raw pose")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "selector_vs_raw_pck.svg", format="svg")
    plt.close(fig)


def save_selectivity_profile(results: Path, figures: Path) -> None:
    data = pd.read_csv(results / "pairwise_condition_summary.csv")
    data = data[data["method"] == "pairwise_benefit_selective"].copy()
    data["condition"] = pd.Categorical(data["condition"], ORDER, ordered=True)
    data = data.sort_values("condition")
    if len(data) != 5:
        raise ValueError("Expected five selector condition summaries.")

    fields = [
        ("repair_fraction_sequence_macro", "Selected for repair"),
        ("beneficial_fraction_among_repairs_sequence_macro", "Beneficial among repairs"),
        ("harmful_fraction_among_repairs_sequence_macro", "Harmful among repairs"),
    ]
    y = np.arange(len(data))
    height = 0.22
    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    for index, (field, label) in enumerate(fields):
        values = data[field].to_numpy(dtype=float) * 100
        ax.barh(y + (index - 1) * height, values, height, label=label)
    ax.set_yticks(y, [LABELS[str(v)] for v in data["condition"]])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Sequence-macro rate (%)")
    ax.set_title("Selective correction profile")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "selective_correction_profile.svg", format="svg")
    plt.close(fig)


def save_action_level_gain(results: Path, figures: Path) -> None:
    data = pd.read_csv(results / "pairwise_action_summary.csv")
    methods = data.pivot_table(
        index=["condition", "action"],
        columns="method",
        values="pck_0.20_sequence_macro",
        aggfunc="first",
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 8.0), sharey=True)
    panel_specs = [
        ("occlusion", "Occlusion", 12),
        ("missing_pose_observations", "Missing observations", 20),
    ]
    for ax, (condition, title, limit) in zip(axes, panel_specs):
        subset = methods.xs(condition, level="condition").dropna(
            subset=["pairwise_benefit_selective", "raw"]
        )
        subset = subset.sort_index()
        gain = (
            subset["pairwise_benefit_selective"] - subset["raw"]
        ) * 100
        labels = [
            f"{action.replace('_', ' ')} (n={int(data[(data['condition'] == condition) & (data['action'] == action) & (data['method'] == 'raw')]['n_sequences'].iloc[0])})"
            for action in gain.index
        ]
        y = np.arange(len(gain))
        ax.barh(y, gain.to_numpy(), height=0.62)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.set_xlabel("PCK change over raw (pp)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Action-wise PCK change over raw pose", y=1.01)
    fig.tight_layout()
    fig.savefig(figures / "action_level_pck_gain.svg", format="svg",
                bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {args.results_dir}")
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    save_pck_comparison(args.results_dir, args.figures_dir)
    save_selectivity_profile(args.results_dir, args.figures_dir)
    save_action_level_gain(args.results_dir, args.figures_dir)
    print(f"Wrote three SVG figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
