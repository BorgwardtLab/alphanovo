#!/usr/bin/env python3
"""Benchmark analysis — publication-quality figures, tables, and README.

Produces 6 main figures, 4 supplementary figures, 2 tables, and a README.

Usage
-----
Run all analyses::

    uv run python experiments/new_benchmark/05_analysis/run_all.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

# Add the 05_analysis directory to sys.path so common can be imported.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import typer  # noqa: E402
from loguru import logger  # noqa: E402
from scipy import stats  # noqa: E402

from analysis_utils import (  # noqa: E402
    ALPHANOVO_COLOR,
    CATEGORY_COLORS,
    DOUBLE_COL_WIDTH,
    FEATURE_CATEGORIES,
    FEATURE_COLUMNS,
    INSTANOVO_COLOR,
    MATCH_COLOR,
    NOMATCH_COLOR,
    SINGLE_COL_WIDTH,
    STRATEGIES,
    STRATEGY_COLORS,
    STRATEGY_LABELS,
    STRATEGY_LINESTYLES,
    BenchmarkData,
    dataset_paths,
    load_data,
    save_figure,
    save_table,
    setup_plot_style,
)

app = typer.Typer(help="Benchmark analysis — figures, tables, README.")


# ---------------------------------------------------------------------------
# Figure 1: Score Distributions (KDE overlays with KS statistic)
# ---------------------------------------------------------------------------


def plot_score_distributions(data: BenchmarkData) -> plt.Figure:
    """Score distributions (KDE) split by FASTA match status.

    Layout: 2 rows (AlphaNovo, InstaNovo) x 2 columns (Raw, best calibration).
    Each panel overlays matched vs unmatched KDE densities with KS statistic.
    """
    models: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo))

    n_rows = len(models)
    # Show Raw + each available calibration strategy
    score_cols_template: list[tuple[str, str]] = [("raw_score", "Raw confidence")]
    for strat in data.strategies:
        cal_col = STRATEGIES[strat]
        score_cols_template.append((cal_col, STRATEGY_LABELS[strat]))

    n_cols = len(score_cols_template)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(DOUBLE_COL_WIDTH, 1.8 * n_rows),
        squeeze=False,
    )

    for row, (model_name, df) in enumerate(models):
        matched = df[df["maps_to_fasta"]]
        unmatched = df[~df["maps_to_fasta"]]

        for col_idx, (col, col_label) in enumerate(score_cols_template):
            ax = axes[row, col_idx]
            if col not in df.columns:
                ax.set_visible(False)
                continue

            m_vals = matched[col].dropna().values
            u_vals = unmatched[col].dropna().values

            if len(m_vals) > 0:
                sns.kdeplot(m_vals, ax=ax, color=MATCH_COLOR, fill=True, alpha=0.3, label=f"Matched ({len(m_vals):,})")
            if len(u_vals) > 0:
                sns.kdeplot(
                    u_vals, ax=ax, color=NOMATCH_COLOR, fill=True, alpha=0.3, label=f"Unmatched ({len(u_vals):,})"
                )

            # KS statistic annotation
            if len(m_vals) > 0 and len(u_vals) > 0:
                ks_stat, _ = stats.ks_2samp(m_vals, u_vals)
                ax.text(
                    0.97,
                    0.97,
                    f"KS = {ks_stat:.3f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
                )

            ax.set_xlabel(col_label if row == n_rows - 1 else "")
            ax.set_ylabel("Density" if col_idx == 0 else "")
            ax.set_title(f"{model_name} — {col_label}")
            if col_idx == 0 and row == 0:
                ax.legend()

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Precision-Coverage Curve
# ---------------------------------------------------------------------------


def _match_rate_by_topk(
    df: pd.DataFrame,
    score_col: str,
    n_points: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute FASTA match rate (precision) at each coverage level.

    Returns
    -------
    coverage : np.ndarray
        Coverage fraction [0, 1].
    precision : np.ndarray
        Match rate at each coverage level.
    """
    sorted_matches = df.sort_values(score_col, ascending=False)["maps_to_fasta"].astype(int).values
    n = len(sorted_matches)
    cum_matches = np.cumsum(sorted_matches)
    ks = np.unique(np.concatenate([np.linspace(1, n, n_points, dtype=int), [n]]))
    coverage = ks / n
    precision = cum_matches[ks - 1] / ks
    return coverage, precision


def _build_score_lines(
    df: pd.DataFrame,
    model_color: str,
    strategies: list[str],
) -> list[tuple[str, str, str, str | tuple]]:
    """Build (col, label, color, linestyle) entries for available scores."""
    lines: list[tuple[str, str, str, str | tuple]] = [
        ("raw_score", "Raw confidence", model_color, "-"),
    ]
    for strat in strategies:
        cal_col = STRATEGIES[strat]
        if cal_col in df.columns:
            lines.append(
                (
                    cal_col,
                    STRATEGY_LABELS[strat],
                    STRATEGY_COLORS[strat],
                    STRATEGY_LINESTYLES[strat],
                )
            )
    return lines


def plot_precision_coverage(data: BenchmarkData) -> plt.Figure:
    """Precision-coverage curve (field-standard figure).

    Both models overlaid on the same axes, one line per score/strategy.
    Coverage on x-axis [0,1], precision (FASTA match rate) on y-axis.
    """
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.8))

    model_entries: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.instanovo is not None:
        model_entries.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    for model_name, df, model_color in model_entries:
        for col, label, color, ls in _build_score_lines(df, model_color, data.strategies):
            coverage, precision = _match_rate_by_topk(df, col)
            full_label = f"{model_name} {label}"
            ax.plot(coverage, precision, color=color, linestyle=ls, label=full_label)

    # Random baseline
    overall_rate = data.alphanovo["maps_to_fasta"].mean()
    ax.axhline(y=overall_rate, color="gray", linestyle=":", alpha=0.5, label="Random baseline")

    # Reference lines at precision = 0.95 and 0.99
    for ref in (0.95, 0.99):
        ax.axhline(y=ref, color="gray", linestyle="--", alpha=0.3, linewidth=0.6)
        ax.text(0.02, ref + 0.005, f"{ref:.0%}", fontsize=5, color="gray", transform=ax.get_yaxis_transform())

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Precision (FASTA match rate)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=5, loc="lower left", ncol=1)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Precision-Yield Curve
# ---------------------------------------------------------------------------


def plot_precision_yield(data: BenchmarkData) -> plt.Figure:
    """Continuous precision-yield curve replacing discrete bar chart.

    x-axis = number of identifications retained (thousands),
    y-axis = FASTA match rate (precision).
    One line per strategy, both models on same panel.
    """
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.8))

    model_entries: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.instanovo is not None:
        model_entries.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    for model_name, df, model_color in model_entries:
        for col, label, color, ls in _build_score_lines(df, model_color, data.strategies):
            sorted_matches = df.sort_values(col, ascending=False)["maps_to_fasta"].astype(int).values
            n = len(sorted_matches)
            cum_matches = np.cumsum(sorted_matches)
            ks = np.unique(np.concatenate([np.linspace(1, n, 500, dtype=int), [n]]))
            precision = cum_matches[ks - 1] / ks
            ax.plot(ks / 1000, precision, color=color, linestyle=ls, label=f"{model_name} {label}")

    # Annotate operating points at precision = 0.8 and 0.9
    for ref in (0.8, 0.9):
        ax.axhline(y=ref, color="gray", linestyle="--", alpha=0.3, linewidth=0.6)
        ax.text(ax.get_xlim()[1] * 0.98, ref + 0.005, f"{ref:.0%}", fontsize=5, color="gray", ha="right")

    ax.set_xlabel("Identifications retained (thousands)")
    ax.set_ylabel("Precision (FASTA match rate)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=5, loc="lower left", ncol=1)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Calibration Reliability Diagram
# ---------------------------------------------------------------------------


def _sliding_window_calibration(
    scores: np.ndarray,
    labels: np.ndarray,
    window: int = 501,
    n_points: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window calibration curve (Casanovo-style).

    Parameters
    ----------
    scores : np.ndarray
        Predicted confidence scores.
    labels : np.ndarray
        Binary labels (1 = matched, 0 = unmatched).
    window : int
        Sliding window size.
    n_points : int
        Number of points to evaluate.

    Returns
    -------
    predicted : np.ndarray
        Mean predicted confidence in each window.
    observed : np.ndarray
        Observed accuracy (fraction matched) in each window.
    """
    order = np.argsort(scores)
    scores_sorted = scores[order]
    labels_sorted = labels[order]

    n = len(scores)
    half_w = window // 2
    indices = np.linspace(half_w, n - half_w - 1, n_points, dtype=int)

    predicted = np.empty(n_points)
    observed = np.empty(n_points)
    for i, center in enumerate(indices):
        start = max(0, center - half_w)
        end = min(n, center + half_w + 1)
        predicted[i] = scores_sorted[start:end].mean()
        observed[i] = labels_sorted[start:end].mean()

    return predicted, observed


def _expected_calibration_error(
    scores: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 20,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Parameters
    ----------
    scores : np.ndarray
        Predicted confidence scores.
    labels : np.ndarray
        Binary labels.
    n_bins : int
        Number of bins.

    Returns
    -------
    float
        ECE value.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (scores >= lo) & (scores < hi)
        if mask.sum() == 0:
            continue
        avg_confidence = scores[mask].mean()
        avg_accuracy = labels[mask].mean()
        ece += mask.sum() / len(scores) * abs(avg_accuracy - avg_confidence)
    return ece


def plot_calibration_reliability(data: BenchmarkData) -> plt.Figure:
    """Calibration reliability diagram with ECE annotation.

    Predicted confidence vs observed accuracy for each calibration strategy.
    Diagonal = perfect calibration.
    """
    models: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo))

    n_cols = len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 2.8), squeeze=False)

    for col_idx, (model_name, df) in enumerate(models):
        ax = axes[0, col_idx]
        labels = df["maps_to_fasta"].astype(int).values

        # Plot diagonal (perfect calibration)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.6, alpha=0.5, label="Perfect")

        for strat in data.strategies:
            cal_col = STRATEGIES[strat]
            if cal_col not in df.columns:
                continue
            scores = df[cal_col].dropna().values
            valid_mask = ~np.isnan(df[cal_col].values)
            s = scores
            l = labels[valid_mask]

            predicted, observed = _sliding_window_calibration(s, l)
            ece = _expected_calibration_error(s, l)

            ax.plot(
                predicted,
                observed,
                color=STRATEGY_COLORS[strat],
                linestyle=STRATEGY_LINESTYLES[strat],
                label=f"{STRATEGY_LABELS[strat]} (ECE={ece:.3f})",
            )

        ax.set_xlabel("Predicted confidence")
        ax.set_ylabel("Observed accuracy" if col_idx == 0 else "")
        ax.set_title(model_name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend(fontsize=5)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Feature Discrimination Power
# ---------------------------------------------------------------------------


def plot_feature_discrimination(data: BenchmarkData) -> plt.Figure:
    """Per-feature AUC-ROC bar chart for matched vs unmatched discrimination.

    Sorted by AUC, color-coded by feature category.
    """
    from sklearn.metrics import roc_auc_score

    models: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo))

    n_cols = len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 3.0), squeeze=False)

    for col_idx, (model_name, df) in enumerate(models):
        ax = axes[0, col_idx]
        labels = df["maps_to_fasta"].astype(int).values

        feature_aucs: list[tuple[str, float, str]] = []
        for feat in FEATURE_COLUMNS:
            # Map "confidence" to "raw_score" in the loaded data
            col_name = "raw_score" if feat == "confidence" else feat
            if col_name not in df.columns:
                continue
            vals = df[col_name].values.astype(float)
            valid = np.isfinite(vals)
            if valid.sum() < 100:
                continue
            try:
                auc = roc_auc_score(labels[valid], vals[valid])
                # Ensure AUC >= 0.5 (flip if needed)
                auc = max(auc, 1 - auc)
            except ValueError:
                continue
            category = FEATURE_CATEGORIES.get(feat, "model")
            feature_aucs.append((feat, auc, category))

        # Sort by AUC descending
        feature_aucs.sort(key=lambda x: x[1], reverse=True)

        names = [f[0] for f in feature_aucs]
        aucs = [f[1] for f in feature_aucs]
        colors = [CATEGORY_COLORS[f[2]] for f in feature_aucs]

        y_pos = np.arange(len(names))
        ax.barh(y_pos, aucs, color=colors, height=0.7, edgecolor="white", linewidth=0.3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=5)
        ax.set_xlabel("AUC-ROC")
        ax.set_title(model_name)
        ax.axvline(x=0.5, color="gray", linestyle=":", alpha=0.5, linewidth=0.6)
        ax.set_xlim(0.45, 1.0)
        ax.invert_yaxis()

        # Add value annotations
        for i, auc in enumerate(aucs):
            ax.text(auc + 0.005, i, f"{auc:.3f}", va="center", fontsize=4)

    # Legend for categories
    from matplotlib.patches import Patch

    legend_handles = [Patch(facecolor=c, label=cat.title()) for cat, c in CATEGORY_COLORS.items()]
    axes[0, -1].legend(handles=legend_handles, fontsize=5, loc="lower right")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 6: Head-to-Head Model Hexbin Scatter
# ---------------------------------------------------------------------------


def plot_model_agreement(data: BenchmarkData) -> plt.Figure | None:
    """Hexbin scatter of AlphaNovo vs InstaNovo calibrated scores.

    Requires both models loaded and spectrum-level alignment.
    Returns None if InstaNovo data is unavailable.
    """
    if data.instanovo is None:
        logger.warning("Skipping model agreement plot: InstaNovo data unavailable")
        return None

    # Find best calibration strategy (first available in both)
    best_strat = None
    for strat in data.strategies:
        cal_col = STRATEGIES[strat]
        if cal_col in data.alphanovo.columns and cal_col in data.instanovo.columns:
            best_strat = strat
            break

    if best_strat is None:
        logger.warning("Skipping model agreement: no shared calibration strategy")
        return None

    cal_col = STRATEGIES[best_strat]

    # Align on spectrum_id
    an_df = data.alphanovo[["spectrum_id", cal_col, "maps_to_fasta"]].copy()
    in_df = data.instanovo[["spectrum_id", cal_col]].copy()
    merged = an_df.merge(in_df, on="spectrum_id", suffixes=("_an", "_in"))

    an_scores = merged[f"{cal_col}_an"].values
    in_scores = merged[f"{cal_col}_in"].values
    fasta_match = merged["maps_to_fasta"].values

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH, 3.2))

    for ax_idx, (mask, title, cmap) in enumerate(
        [
            (fasta_match, "FASTA-matched", "Greens"),
            (~fasta_match, "Unmatched", "Oranges"),
        ]
    ):
        ax = axes[ax_idx]
        x = an_scores[mask]
        y = in_scores[mask]

        hb = ax.hexbin(x, y, gridsize=50, cmap=cmap, mincnt=1)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.6, alpha=0.5)
        ax.set_xlabel(f"AlphaNovo ({STRATEGY_LABELS[best_strat]})")
        ax.set_ylabel(f"InstaNovo ({STRATEGY_LABELS[best_strat]})" if ax_idx == 0 else "")
        ax.set_title(f"{title} (n={mask.sum():,})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        fig.colorbar(hb, ax=ax, shrink=0.8)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure S1: Mass Error Distributions
# ---------------------------------------------------------------------------


def plot_mass_error_distributions(data: BenchmarkData) -> plt.Figure | None:
    """Delta mass (ppm) distributions, matched vs unmatched, per model."""
    models: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo))

    # Check if delta_mass_ppm is available
    if "delta_mass_ppm" not in data.alphanovo.columns:
        logger.warning("Skipping mass error plot: delta_mass_ppm not available")
        return None

    n_cols = len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 2.5), squeeze=False)

    for col_idx, (model_name, df) in enumerate(models):
        ax = axes[0, col_idx]
        if "delta_mass_ppm" not in df.columns:
            ax.set_visible(False)
            continue

        matched = df[df["maps_to_fasta"]]["delta_mass_ppm"].dropna()
        unmatched = df[~df["maps_to_fasta"]]["delta_mass_ppm"].dropna()

        # Clip to reasonable range for visualization
        clip_range = (-30, 30)
        if len(matched) > 0:
            sns.kdeplot(
                matched.clip(*clip_range),
                ax=ax,
                color=MATCH_COLOR,
                fill=True,
                alpha=0.3,
                label=f"Matched ({len(matched):,})",
            )
        if len(unmatched) > 0:
            sns.kdeplot(
                unmatched.clip(*clip_range),
                ax=ax,
                color=NOMATCH_COLOR,
                fill=True,
                alpha=0.3,
                label=f"Unmatched ({len(unmatched):,})",
            )

        ax.axvline(x=0, color="gray", linestyle=":", alpha=0.5, linewidth=0.6)
        ax.set_xlabel("Delta mass (ppm)")
        ax.set_ylabel("Density" if col_idx == 0 else "")
        ax.set_title(model_name)
        ax.set_xlim(*clip_range)
        ax.legend(fontsize=5)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure S2: Performance by Peptide Length
# ---------------------------------------------------------------------------


def plot_performance_by_length(data: BenchmarkData) -> plt.Figure | None:
    """Precision at a fixed threshold stratified by peptide length."""
    if "preds" not in data.alphanovo.columns:
        logger.warning("Skipping peptide length plot: preds column not available")
        return None

    # Find best calibration strategy
    best_strat = None
    for strat in data.strategies:
        cal_col = STRATEGIES[strat]
        if cal_col in data.alphanovo.columns:
            best_strat = strat
            break
    if best_strat is None:
        return None

    cal_col = STRATEGIES[best_strat]

    models: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo))

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.5))

    for model_name, df in models:
        if cal_col not in df.columns or "preds" not in df.columns:
            continue
        df_work = df.copy()
        df_work["pep_length"] = df_work["preds"].apply(
            lambda s: len(str(s).replace("I", "").replace("[", "").split("]")[0]) if pd.notna(s) else 0
        )
        # Simple: count cleaned AA characters
        from common import clean_sequence  # noqa: E402

        df_work["pep_length"] = df_work["preds"].apply(lambda s: len(clean_sequence(s)) if pd.notna(s) else 0)

        # Filter to confident predictions (>= 0.5)
        confident = df_work[df_work[cal_col] >= 0.5]

        # Group by peptide length
        length_groups = confident.groupby("pep_length")["maps_to_fasta"]
        lengths = []
        precisions = []
        counts = []
        for length, group in length_groups:
            if len(group) < 50:  # minimum sample size
                continue
            lengths.append(length)
            precisions.append(group.mean())
            counts.append(len(group))

        color = ALPHANOVO_COLOR if model_name == "AlphaNovo" else INSTANOVO_COLOR
        ax.plot(lengths, precisions, "o-", color=color, markersize=3, label=model_name)

    ax.set_xlabel("Peptide length (amino acids)")
    ax.set_ylabel(f"Precision at {STRATEGY_LABELS[best_strat]} >= 0.5")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure S3: Per-Experiment Breakdown
# ---------------------------------------------------------------------------


def plot_per_experiment_breakdown(data: BenchmarkData) -> plt.Figure | None:
    """Bar chart of match rates by enzyme/experiment group and model."""
    if "group" not in data.alphanovo.columns:
        logger.warning("Skipping per-experiment plot: group column not available")
        return None

    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    # Collect groups
    all_groups = sorted(data.alphanovo["group"].dropna().unique())
    if len(all_groups) == 0:
        logger.warning("Skipping per-experiment plot: no groups found")
        return None

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.5))

    x = np.arange(len(all_groups))
    width = 0.35
    n_models = len(models)

    for i, (model_name, df, color) in enumerate(models):
        rates = []
        for grp in all_groups:
            mask = df["group"] == grp
            n_grp = mask.sum()
            if n_grp > 0:
                rates.append(df.loc[mask, "maps_to_fasta"].mean())
            else:
                rates.append(0)

        offset = (i - n_models / 2 + 0.5) * width
        ax.bar(x + offset, rates, width, label=model_name, color=color, edgecolor="white", linewidth=0.3)

    ax.set_xlabel("Experiment group")
    ax.set_ylabel("FASTA match rate")
    ax.set_xticks(x)
    ax.set_xticklabels(all_groups, fontsize=5, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure S4: Beam Search Analysis
# ---------------------------------------------------------------------------


def plot_beam_analysis(data: BenchmarkData) -> plt.Figure | None:
    """Beam margin vs confidence scatter + entropy distributions."""
    has_margin = "margin" in data.alphanovo.columns
    has_entropy = "entropy" in data.alphanovo.columns
    if not has_margin and not has_entropy:
        logger.warning("Skipping beam analysis: margin/entropy columns not available")
        return None

    models: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo))

    n_rows = len(models)
    n_cols = (1 if has_margin else 0) + (1 if has_entropy else 0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 2.5 * n_rows), squeeze=False)

    for row, (model_name, df) in enumerate(models):
        col_offset = 0

        if has_margin and "margin" in df.columns:
            ax = axes[row, col_offset]
            # Subsample for scatter (too many points)
            n_sample = min(10000, len(df))
            sample = df.sample(n=n_sample, random_state=42)

            matched = sample[sample["maps_to_fasta"]]
            unmatched = sample[~sample["maps_to_fasta"]]

            ax.scatter(
                unmatched["raw_score"],
                unmatched["margin"],
                s=0.5,
                alpha=0.3,
                c=NOMATCH_COLOR,
                label="Unmatched",
                rasterized=True,
            )
            ax.scatter(
                matched["raw_score"],
                matched["margin"],
                s=0.5,
                alpha=0.3,
                c=MATCH_COLOR,
                label="Matched",
                rasterized=True,
            )
            ax.set_xlabel("Raw confidence")
            ax.set_ylabel("Beam margin" if col_offset == 0 else "")
            ax.set_title(f"{model_name} — Margin vs Confidence")
            if row == 0:
                ax.legend(fontsize=5, markerscale=5)
            col_offset += 1

        if has_entropy and "entropy" in df.columns:
            ax = axes[row, col_offset]
            matched_e = df[df["maps_to_fasta"]]["entropy"].dropna()
            unmatched_e = df[~df["maps_to_fasta"]]["entropy"].dropna()

            if len(matched_e) > 0:
                sns.kdeplot(matched_e, ax=ax, color=MATCH_COLOR, fill=True, alpha=0.3, label="Matched")
            if len(unmatched_e) > 0:
                sns.kdeplot(unmatched_e, ax=ax, color=NOMATCH_COLOR, fill=True, alpha=0.3, label="Unmatched")

            ax.set_xlabel("Beam entropy")
            ax.set_ylabel("Density" if col_offset == 0 else "")
            ax.set_title(f"{model_name} — Entropy Distribution")
            if row == 0:
                ax.legend(fontsize=5)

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

    configs: list[tuple[str, str, pd.DataFrame, str]] = [
        ("AlphaNovo", "raw", data.alphanovo, "raw_score_pctile"),
    ]
    for strat in data.strategies:
        cal_col = STRATEGIES[strat]
        if cal_col in data.alphanovo.columns:
            configs.append(("AlphaNovo", STRATEGY_LABELS[strat], data.alphanovo, cal_col))
    if data.instanovo is not None:
        configs.append(("InstaNovo", "raw", data.instanovo, "raw_score_pctile"))
        for strat in data.strategies:
            cal_col = STRATEGIES[strat]
            if cal_col in data.instanovo.columns:
                configs.append(("InstaNovo", STRATEGY_LABELS[strat], data.instanovo, cal_col))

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


def generate_readme(out: Path, data: BenchmarkData, dataset: str = "monodelphis") -> None:
    """Write the analysis README."""
    organism = dataset.replace("_", " ").title()

    strat_list = ", ".join(STRATEGY_LABELS[s] for s in data.strategies) or "none"
    lines = [
        "# Benchmark Analysis",
        "",
        f"Auto-generated analysis outputs for the {organism} benchmark.",
        "",
        "## Main Figures",
        "",
        "| Output | Description |",
        "|--------|-------------|",
        "| `score_distributions.pdf` | KDE overlays of matched vs unmatched score distributions with KS statistics |",
        "| `precision_coverage.pdf` | Precision-coverage curve (field-standard) with both models overlaid |",
        "| `precision_yield.pdf` | Continuous precision-yield tradeoff curve |",
        "| `calibration_reliability.pdf` | Calibration reliability diagram with ECE per strategy |",
        "| `feature_discrimination.pdf` | Per-feature AUC-ROC bar chart for calibration features |",
        "| `model_agreement.pdf` | Head-to-head model hexbin scatter (AlphaNovo vs InstaNovo) |",
        "",
        "## Supplementary Figures",
        "",
        "| Output | Description |",
        "|--------|-------------|",
        "| `mass_error_distributions.pdf` | Delta mass (ppm) distributions by match status |",
        "| `performance_by_length.pdf` | Precision stratified by peptide length |",
        "| `per_experiment_breakdown.pdf` | Match rates by enzyme/experiment group |",
        "| `beam_analysis.pdf` | Beam margin and entropy analysis |",
        "",
        "## Tables",
        "",
        "| Output | Description |",
        "|--------|-------------|",
        "| `summary.csv` | Dataset overview: total predictions and FASTA match rates per model |",
        "| `ids_at_thresholds.csv` | ID counts at confidence thresholds (0.5, 0.7, 0.9) per score type |",
        "",
        "## Data Sources",
        "",
        f"- **AlphaNovo:** {data.n_alphanovo:,} predictions",
    ]
    if data.instanovo is not None:
        lines.append(f"- **InstaNovo:** {data.n_instanovo:,} predictions")
    lines.append(f"- **Calibration strategies:** {strat_list}")
    lines.append(f"- **Proteome:** {organism} UniProtKB FASTA")
    lines.append("")

    readme_path = out / "README.md"
    readme_path.write_text("\n".join(lines))
    logger.info(f"Generated README: {readme_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@app.command()
def main(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
) -> None:
    """Generate all benchmark analysis outputs."""
    setup_plot_style()

    paths = dataset_paths(dataset)
    out = paths.root / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading data for {dataset}...")
    data = load_data(dataset=dataset)

    # --- Main figures ---

    # Figure 1: Score distributions (KDE + KS)
    fig = plot_score_distributions(data)
    save_figure(fig, out / "score_distributions.pdf", "score distributions")

    # Figure 2: Precision-coverage curve
    fig = plot_precision_coverage(data)
    save_figure(fig, out / "precision_coverage.pdf", "precision-coverage")

    # Figure 3: Precision-yield curve
    fig = plot_precision_yield(data)
    save_figure(fig, out / "precision_yield.pdf", "precision-yield")

    # Figure 4: Calibration reliability diagram
    fig = plot_calibration_reliability(data)
    save_figure(fig, out / "calibration_reliability.pdf", "calibration reliability")

    # Figure 5: Feature discrimination
    fig = plot_feature_discrimination(data)
    save_figure(fig, out / "feature_discrimination.pdf", "feature discrimination")

    # Figure 6: Head-to-head model agreement
    fig = plot_model_agreement(data)
    if fig is not None:
        save_figure(fig, out / "model_agreement.pdf", "model agreement")

    # --- Supplementary figures ---

    # Figure S1: Mass error distributions
    fig = plot_mass_error_distributions(data)
    if fig is not None:
        save_figure(fig, out / "mass_error_distributions.pdf", "mass error distributions")

    # Figure S2: Performance by peptide length
    fig = plot_performance_by_length(data)
    if fig is not None:
        save_figure(fig, out / "performance_by_length.pdf", "performance by peptide length")

    # Figure S3: Per-experiment breakdown
    fig = plot_per_experiment_breakdown(data)
    if fig is not None:
        save_figure(fig, out / "per_experiment_breakdown.pdf", "per-experiment breakdown")

    # Figure S4: Beam search analysis
    fig = plot_beam_analysis(data)
    if fig is not None:
        save_figure(fig, out / "beam_analysis.pdf", "beam analysis")

    # --- Tables ---

    tbl = summary_table(data)
    save_table(tbl, out / "summary.csv", "Dataset overview")

    tbl = ids_at_thresholds(data)
    save_table(tbl, out / "ids_at_thresholds.csv", "IDs at confidence thresholds")

    # --- README ---

    generate_readme(out, data, dataset=dataset)

    logger.info("Analysis complete!")


if __name__ == "__main__":
    app()
