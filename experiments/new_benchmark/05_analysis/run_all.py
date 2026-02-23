#!/usr/bin/env python3
"""Benchmark analysis — 3 focused figures, 2 tables, and a README.

Usage
-----
Run all analyses::

    uv run python experiments/new_benchmark/05_analysis/run_all.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add the 05_analysis directory to sys.path so common can be imported.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import typer  # noqa: E402
from loguru import logger  # noqa: E402

from common import (  # noqa: E402
    ALPHANOVO_COLOR,
    ANALYSIS_DIR,
    INSTANOVO_COLOR,
    MATCH_COLOR,
    NOMATCH_COLOR,
    PTCM_COLOR,
    WINNOW_COLOR,
    BenchmarkData,
    load_data,
    save_figure,
    save_table,
    setup_plot_style,
)

app = typer.Typer(help="Benchmark analysis — 3 figures, 2 tables, 1 README.")


# ---------------------------------------------------------------------------
# Figure 1: Matched vs Unmatched Score Distributions
# ---------------------------------------------------------------------------


def _plot_matched_unmatched_row(
    axes: np.ndarray,
    row: int,
    df: pd.DataFrame,
    model_name: str,
) -> None:
    """Plot matched/unmatched distributions for one model across 3 score types."""
    score_cols = [
        ("raw_score", "Raw Confidence"),
        ("ptcm_calibrated", "PTCM-Calibrated"),
        ("winnow_calibrated", "Winnow-Calibrated"),
    ]
    bins = np.linspace(0, 1, 51)
    matched = df[df["maps_to_fasta"]]
    unmatched = df[~df["maps_to_fasta"]]

    for col_idx, (col, col_label) in enumerate(score_cols):
        ax = axes[row, col_idx]
        ax.hist(
            matched[col].dropna(),
            bins=bins,
            alpha=0.7,
            density=True,
            color=MATCH_COLOR,
            edgecolor="white",
            linewidth=0.5,
            label=f"Matched ({len(matched):,})",
        )
        ax.hist(
            unmatched[col].dropna(),
            bins=bins,
            alpha=0.5,
            density=True,
            color=NOMATCH_COLOR,
            edgecolor="white",
            linewidth=0.5,
            label=f"Unmatched ({len(unmatched):,})",
        )
        ax.set_xlabel(col_label)
        if col_idx == 0:
            ax.set_ylabel("Density")
        ax.set_title(f"{model_name} — {col_label}")
        ax.legend(fontsize=7)


def plot_matched_unmatched(data: BenchmarkData) -> plt.Figure:
    """Score distributions split by FASTA match status.

    Layout: 1-2 rows (AlphaNovo, optionally InstaNovo) x 3 columns
    (Raw, PTCM, Winnow). Each subplot overlays matched vs unmatched densities.
    """
    has_instanovo = data.instanovo is not None
    n_rows = 2 if has_instanovo else 1
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 4.5 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    _plot_matched_unmatched_row(axes, 0, data.alphanovo, "AlphaNovo")
    if has_instanovo:
        _plot_matched_unmatched_row(axes, 1, data.instanovo, "InstaNovo")

    fig.suptitle(
        "Score Distributions: FASTA-Matched vs Unmatched Peptides",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# ---------------------------------------------------------------------------
# Figure 3: FASTA Enrichment by Rank (renumbered from 2)
# ---------------------------------------------------------------------------


def _match_rate_by_topk(df: pd.DataFrame, score_col: str, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Compute FASTA match rate of top-k predictions sorted by score_col.

    Returns
    -------
    ks : np.ndarray
        Array of k values (number of top predictions considered).
    match_rates : np.ndarray
        Cumulative match rate at each k.
    """
    sorted_matches = df.sort_values(score_col, ascending=False)["maps_to_fasta"].astype(int).values
    n = len(sorted_matches)
    cum_matches = np.cumsum(sorted_matches)
    ks = np.unique(
        np.concatenate(
            [
                np.linspace(1, n, n_points, dtype=int),
                [n],
            ]
        )
    )
    match_rates = cum_matches[ks - 1] / ks
    return ks, match_rates


def plot_fasta_enrichment(data: BenchmarkData) -> plt.Figure:
    """FASTA match enrichment by score rank.

    Layout: 1-2 panels (AlphaNovo, optionally InstaNovo). Each shows
    match rate of top-k predictions vs k, with lines for each score type.
    """
    has_instanovo = data.instanovo is not None
    n_cols = 2 if has_instanovo else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    # AlphaNovo
    ax = axes[0]
    score_lines = [
        ("raw_score", "Raw confidence", ALPHANOVO_COLOR, "-"),
        ("ptcm_calibrated", "PTCM-calibrated", PTCM_COLOR, "--"),
        ("winnow_calibrated", "Winnow-calibrated", WINNOW_COLOR, "-."),
    ]
    for col, label, color, ls in score_lines:
        ks, rates = _match_rate_by_topk(data.alphanovo, col)
        ax.plot(ks / 1000, rates * 100, color=color, linestyle=ls, linewidth=2, label=label)
    ax.set_xlabel("Top-k Predictions (thousands)")
    ax.set_ylabel("FASTA Match Rate (%)")
    ax.set_title("AlphaNovo")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 100)
    ax.axhline(
        y=100 * data.alphanovo["maps_to_fasta"].mean(),
        color="gray",
        linestyle=":",
        alpha=0.5,
        linewidth=1,
    )
    ax.grid(True, alpha=0.3)

    # InstaNovo (if available)
    if has_instanovo:
        inv = data.instanovo
        ax = axes[1]
        score_lines = [
            ("raw_score", "Raw confidence", INSTANOVO_COLOR, "-"),
            ("ptcm_calibrated", "PTCM-calibrated", PTCM_COLOR, "--"),
            ("winnow_calibrated", "Winnow-calibrated", WINNOW_COLOR, "-."),
        ]
        for col, label, color, ls in score_lines:
            ks, rates = _match_rate_by_topk(inv, col)
            ax.plot(ks / 1000, rates * 100, color=color, linestyle=ls, linewidth=2, label=label)
        ax.set_xlabel("Top-k Predictions (thousands)")
        ax.set_ylabel("FASTA Match Rate (%)")
        ax.set_title("InstaNovo")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 100)
        ax.axhline(
            y=100 * inv["maps_to_fasta"].mean(),
            color="gray",
            linestyle=":",
            alpha=0.5,
            linewidth=1,
        )
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "FASTA Match Enrichment by Score Rank",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 3: High-Confidence Identifications
# ---------------------------------------------------------------------------


def plot_high_confidence_ids(data: BenchmarkData) -> plt.Figure:
    """Usable identifications at confidence thresholds.

    Grouped bar chart. X-axis: thresholds (0.5, 0.7, 0.9). Groups:
    model x score type. Bars show count of predictions above threshold,
    with FASTA-matched fraction annotated.
    """
    thresholds = [0.5, 0.7, 0.9]

    # (label, df, score_col, color)
    groups: list[tuple[str, pd.DataFrame, str, str]] = [
        ("AN raw", data.alphanovo, "raw_score", ALPHANOVO_COLOR),
        ("AN PTCM", data.alphanovo, "ptcm_calibrated", PTCM_COLOR),
        ("AN Winnow", data.alphanovo, "winnow_calibrated", WINNOW_COLOR),
    ]
    if data.instanovo is not None:
        groups += [
            ("IN raw", data.instanovo, "raw_score", INSTANOVO_COLOR),
            ("IN PTCM", data.instanovo, "ptcm_calibrated", PTCM_COLOR),
            ("IN Winnow", data.instanovo, "winnow_calibrated", WINNOW_COLOR),
        ]

    n_groups = len(groups)
    n_thresholds = len(thresholds)
    x = np.arange(n_thresholds)
    width = 0.8 / n_groups

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (label, df, col, color) in enumerate(groups):
        counts = []
        match_fracs = []
        for t in thresholds:
            above = df[df[col] >= t]
            n_above = len(above)
            n_matched = int(above["maps_to_fasta"].sum())
            counts.append(n_above / 1000)
            match_fracs.append(100 * n_matched / n_above if n_above > 0 else 0)

        offset = (i - n_groups / 2 + 0.5) * width
        bars = ax.bar(x + offset, counts, width, label=label, color=color, alpha=0.85, edgecolor="white", linewidth=0.5)

        for bar, frac in zip(bars, match_fracs):
            height = bar.get_height()
            if height > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + max(counts) * 0.01,
                    f"{frac:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=45,
                )

    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Predictions (thousands)")
    ax.set_title("Identifications Above Confidence Thresholds\n(annotations = FASTA match rate)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"\u2265 {t}" for t in thresholds])
    ax.legend(fontsize=8, ncol=n_groups, loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Table 1: Summary
# ---------------------------------------------------------------------------


def summary_table(data: BenchmarkData) -> pd.DataFrame:
    """Dataset overview: predictions and FASTA match rates."""
    entries: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        entries.append(("InstaNovo", data.instanovo))

    rows = []
    for name, df in entries:
        n = len(df)
        n_matched = int(df["maps_to_fasta"].sum())
        rows.append(
            {
                "model": name,
                "n_predictions": n,
                "n_fasta_matched": n_matched,
                "match_rate_pct": round(100 * n_matched / n, 2) if n > 0 else 0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table 2: IDs at Thresholds
# ---------------------------------------------------------------------------


def ids_at_thresholds(data: BenchmarkData) -> pd.DataFrame:
    """Exact ID counts at confidence thresholds."""
    thresholds = [0.5, 0.7, 0.9]

    # (model, score_type, df, score_col)
    configs: list[tuple[str, str, pd.DataFrame, str]] = [
        ("AlphaNovo", "raw", data.alphanovo, "raw_score"),
        ("AlphaNovo", "ptcm_calibrated", data.alphanovo, "ptcm_calibrated"),
        ("AlphaNovo", "winnow_calibrated", data.alphanovo, "winnow_calibrated"),
    ]
    if data.instanovo is not None:
        configs += [
            ("InstaNovo", "raw", data.instanovo, "raw_score"),
            ("InstaNovo", "ptcm_calibrated", data.instanovo, "ptcm_calibrated"),
            ("InstaNovo", "winnow_calibrated", data.instanovo, "winnow_calibrated"),
        ]

    rows = []
    for model, score_type, df, col in configs:
        for t in thresholds:
            above = df[df[col] >= t]
            n_above = len(above)
            n_matched = int(above["maps_to_fasta"].sum())
            rows.append(
                {
                    "model": model,
                    "score_type": score_type,
                    "threshold": t,
                    "n_above": n_above,
                    "n_matched": n_matched,
                    "match_rate_pct": round(100 * n_matched / n_above, 2) if n_above > 0 else 0,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# README generation
# ---------------------------------------------------------------------------


def generate_readme(out: Path, data: BenchmarkData) -> None:
    """Write the analysis README."""
    lines = [
        "# Benchmark Analysis",
        "",
        "Auto-generated analysis outputs for the Monodelphis domestica benchmark.",
        "",
        "| Output | Type | Motivation |",
        "|--------|------|------------|",
        "| `matched_vs_unmatched.pdf` | Figure | How well do scores separate FASTA-matched vs unmatched peptides? |",
        "| `fasta_enrichment_by_rank.pdf` | Figure | Are top-ranked predictions enriched for correct IDs (FASTA matches)? |",
        "| `high_confidence_ids.pdf` | Figure | How many usable IDs at each confidence level, and what fraction map to the proteome? |",
        "| `summary.csv` | Table | Dataset overview: total predictions and FASTA match rates per model |",
        "| `ids_at_thresholds.csv` | Table | Exact ID counts at confidence thresholds (0.5, 0.7, 0.9) for each score type |",
        "",
        "## Data Sources",
        "",
        f"- **AlphaNovo:** {data.n_alphanovo:,} predictions (PTCM + Winnow calibrations)",
    ]
    if data.instanovo is not None:
        lines.append(f"- **InstaNovo:** {data.n_instanovo:,} predictions (PTCM + Winnow calibrations)")
    lines.append("- **Proteome:** Monodelphis domestica UniProtKB FASTA")
    lines.append("")

    readme_path = out / "README.md"
    readme_path.write_text("\n".join(lines))
    logger.info(f"Generated README: {readme_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@app.command()
def main() -> None:
    """Generate all benchmark analysis outputs."""
    setup_plot_style()

    logger.info("Loading data...")
    data = load_data()

    out = ANALYSIS_DIR
    out.mkdir(parents=True, exist_ok=True)

    # Figure 1
    fig = plot_matched_unmatched(data)
    save_figure(fig, out / "matched_vs_unmatched.pdf", "matched vs unmatched")

    # Figure 2
    fig = plot_fasta_enrichment(data)
    save_figure(fig, out / "fasta_enrichment_by_rank.pdf", "FASTA enrichment by rank")

    # Figure 3
    fig = plot_high_confidence_ids(data)
    save_figure(fig, out / "high_confidence_ids.pdf", "high-confidence IDs")

    # Table 1
    tbl = summary_table(data)
    save_table(tbl, out / "summary.csv", "Dataset overview")

    # Table 2
    tbl = ids_at_thresholds(data)
    save_table(tbl, out / "ids_at_thresholds.csv", "IDs at confidence thresholds")

    # README
    generate_readme(out, data)

    logger.info("Analysis complete!")


if __name__ == "__main__":
    app()
