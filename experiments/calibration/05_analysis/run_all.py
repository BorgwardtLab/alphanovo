#!/usr/bin/env python3
"""Benchmark analysis — five figures with search engine ground truth.

Produces five figures grouped into two narratives, plus two tables and a README:

**Narrative A — Which calibration method is best?**

A1. **Precision-recall** per calibration strategy (deleaked)
A2. **Calibration curve** — reliability diagram with ECE per strategy (deleaked)
A3. **Score distribution** — histogram of calibrated scores (full set)

**Narrative B — Which model recovers the most high-quality hits?**

B1. **Precision at coverage** — precision vs fraction of spectra retained (full set)
B2. **Cumulative ID count** — IDs above score threshold (full set)

Usage
-----
Run all analyses::

    uv run python experiments/calibration/05_analysis/run_all.py \
        --deleaked-hdf /path/to/filtered_validation/Organism/validation.hdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

# Add the 05_analysis directory to sys.path so modules can be imported.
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
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from analysis_utils import (  # noqa: E402
    ALPHANOVO_COLOR,
    GRAY_COLOR,
    INSTANOVO_COLOR,
    MATCH_COLOR,
    NOMATCH_COLOR,
    ROPE_COLOR,
    SINGLE_COL_WIDTH,
    STRATEGIES,
    STRATEGY_COLORS,
    STRATEGY_LABELS,
    STRATEGY_LINESTYLES,
    BenchmarkData,
    compute_groundtruth_fdr,
    compute_nonparametric_qvalues,
    dataset_paths,
    load_data,
    psm_count_at_fdr,
    save_figure,
    save_table,
    setup_plot_style,
)
from search_engine_loader import load_deleaked_hdf, load_search_engine_results  # noqa: E402

app = typer.Typer(help="Benchmark analysis — figures, tables, README.")


# ---------------------------------------------------------------------------
# Figure 1: Precision-Recall per Calibration Strategy (deleaked)
# ---------------------------------------------------------------------------


def _compute_ap(df: pd.DataFrame, score_col: str) -> float:
    """Compute average precision for a model on its search engine subset.

    Parameters
    ----------
    df : pd.DataFrame
        Model predictions with ``has_search_result`` and
        ``matches_search_result`` columns.
    score_col : str
        Column name for the score to rank by.

    Returns
    -------
    float
        Average precision, or NaN if insufficient data.
    """
    subset = df[df["has_search_result"]]
    labels = subset["matches_search_result"].astype(int).values
    scores = subset[score_col].values
    valid = np.isfinite(scores)
    if valid.sum() < 10 or labels[valid].sum() == 0:
        return float("nan")
    return average_precision_score(labels[valid], scores[valid])


def select_best_strategy(data: BenchmarkData) -> dict[str, str]:
    """Select the calibration strategy with highest AP per model.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data.

    Returns
    -------
    dict[str, str]
        Mapping ``{model_name: best_strategy_key}``.
    """
    best: dict[str, str] = {}
    for model_name, df in (
        [("AlphaNovo", data.alphanovo)]
        + ([("AlphaNovo RoPE", data.alphanovo_rope)] if data.alphanovo_rope is not None else [])
        + ([("InstaNovo", data.instanovo)] if data.instanovo is not None else [])
    ):
        best_ap = -1.0
        best_strat = data.strategies[0] if data.strategies else ""
        for strat in data.strategies:
            cal_col = STRATEGIES[strat]
            if cal_col not in df.columns:
                continue
            ap = _compute_ap(df, cal_col)
            if np.isfinite(ap) and ap > best_ap:
                best_ap = ap
                best_strat = strat
        best[model_name] = best_strat
        logger.info(f"Best strategy for {model_name}: {STRATEGY_LABELS[best_strat]} (AP={best_ap:.3f})")
    return best


def plot_precision_recall(data: BenchmarkData) -> plt.Figure:
    """Step 1 — Precision-recall curve per calibration strategy.

    One panel per calibration strategy, both models overlaid in each panel.
    Raw score shown as dotted baseline.  AP values in the legend.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data (deleaked subset).

    Returns
    -------
    plt.Figure
        Figure with one panel per calibration strategy.
    """
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.alphanovo_rope is not None:
        models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    strategies = data.strategies
    n_cols = len(strategies)
    if n_cols == 0:
        fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))
        ax.text(0.5, 0.5, "No calibration strategies", transform=ax.transAxes, ha="center", va="center")
        return fig

    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(SINGLE_COL_WIDTH * n_cols, 2.8),
        squeeze=False,
    )

    for col_idx, strat in enumerate(strategies):
        ax = axes[0, col_idx]
        cal_col = STRATEGIES[strat]

        for model_name, df, model_color in models:
            subset = df[df["has_search_result"]].copy()
            labels = subset["matches_search_result"].astype(int).values

            if len(labels) == 0 or labels.sum() == 0:
                continue

            # Raw score baseline.
            raw_scores = subset["raw_score"].values
            ap_raw = average_precision_score(labels, raw_scores)
            prec_raw, rec_raw, _ = precision_recall_curve(labels, raw_scores)
            ax.plot(
                rec_raw,
                prec_raw,
                color=model_color,
                linestyle=":",
                alpha=0.4,
                label=f"{model_name} Raw (AP={ap_raw:.3f})",
            )

            # Calibrated score.
            if cal_col not in subset.columns:
                continue
            scores = subset[cal_col].values
            valid = np.isfinite(scores)
            if valid.sum() < 10:
                continue

            prec, rec, _ = precision_recall_curve(labels[valid], scores[valid])
            ap = average_precision_score(labels[valid], scores[valid])
            ax.plot(
                rec,
                prec,
                color=model_color,
                linestyle="-",
                label=f"{model_name} (AP={ap:.3f})",
            )

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision" if col_idx == 0 else "")
        ax.set_title(STRATEGY_LABELS[strat])
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=5, loc="lower left")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Calibration Curve (reliability diagram)
# ---------------------------------------------------------------------------


def _compute_ece(
    labels: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Parameters
    ----------
    labels : np.ndarray
        Binary ground truth (1 = correct, 0 = incorrect).
    scores : np.ndarray
        Predicted probabilities in [0, 1].
    n_bins : int
        Number of uniform bins.

    Returns
    -------
    float
        Weighted mean absolute deviation between predicted and observed
        probability across bins.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (scores > lo) & (scores <= hi)
        if mask.sum() == 0:
            continue
        bin_weight = mask.sum() / len(scores)
        bin_acc = labels[mask].mean()
        bin_conf = scores[mask].mean()
        ece += bin_weight * abs(bin_acc - bin_conf)
    return ece


def plot_calibration_curve(
    data: BenchmarkData,
    best_strategies: dict[str, str],
    n_bins: int = 15,
) -> plt.Figure:
    """Step 2 — Reliability diagram for all calibration strategies per model.

    For each bin of predicted P(correct), plots the observed fraction of
    spectra that actually match the search engine result.  A perfectly
    calibrated model lies on the diagonal.  The best strategy (lowest ECE)
    is highlighted with a star marker in the legend.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data.
    best_strategies : dict[str, str]
        Mapping ``{model_name: best_strategy_key}``.
    n_bins : int
        Number of bins for the calibration curve.

    Returns
    -------
    plt.Figure
        Figure with one panel per model.
    """
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.alphanovo_rope is not None:
        models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    n_cols = len(models)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(SINGLE_COL_WIDTH * n_cols, 2.8),
        squeeze=False,
    )

    for col_idx, (model_name, df, model_color) in enumerate(models):
        ax = axes[0, col_idx]

        subset = df[df["has_search_result"]].copy()
        labels = subset["matches_search_result"].astype(int).values

        if len(labels) == 0 or labels.sum() == 0:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(model_name)
            continue

        # Perfect calibration diagonal.
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=0.8, label="Perfect")

        # Raw score baseline.
        raw_scores = subset["raw_score"].values
        raw_ece = _compute_ece(labels, raw_scores, n_bins=n_bins)
        frac_pos_raw, mean_pred_raw = calibration_curve(labels, raw_scores, n_bins=n_bins, strategy="uniform")
        ax.plot(
            mean_pred_raw,
            frac_pos_raw,
            "o:",
            color=model_color,
            alpha=0.4,
            markersize=3,
            label=f"Raw (ECE={raw_ece:.3f})",
        )

        # All calibration strategies — track ECE to find the best.
        best_strat = best_strategies.get(model_name)
        strat_eces: list[tuple[str, float]] = []

        for strat_key, cal_col in STRATEGIES.items():
            if cal_col not in subset.columns:
                continue
            scores = subset[cal_col].values
            valid = np.isfinite(scores)
            if valid.sum() < 10:
                continue

            ece = _compute_ece(labels[valid], scores[valid], n_bins=n_bins)
            strat_eces.append((strat_key, ece))

            frac_pos, mean_pred = calibration_curve(
                labels[valid],
                scores[valid],
                n_bins=n_bins,
                strategy="uniform",
            )
            is_best = strat_key == best_strat
            ax.plot(
                mean_pred,
                frac_pos,
                marker="*" if is_best else "o",
                linestyle=STRATEGY_LINESTYLES[strat_key],
                color=STRATEGY_COLORS[strat_key],
                markersize=5 if is_best else 3,
                linewidth=1.2 if is_best else 0.8,
                label=f"{STRATEGY_LABELS[strat_key]} (ECE={ece:.3f})" + (" \u2605" if is_best else ""),
            )

        ax.set_xlabel("Predicted P(correct)")
        ax.set_ylabel("Observed fraction correct" if col_idx == 0 else "")
        ax.set_title(model_name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=5, loc="upper left")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Score Distribution Histogram (full set)
# ---------------------------------------------------------------------------


def plot_score_distribution(
    data: BenchmarkData,
    best_strategies: dict[str, str],
    n_bins: int = 50,
) -> plt.Figure:
    """Step 3 — Histogram of calibrated scores for all spectra.

    Shows the distribution of calibrated P(correct) for the full spectrum
    set.  Labeled spectra are colored by match status (green = match,
    red = no match); unlabeled spectra are gray.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data (full set with calibrated scores).
    best_strategies : dict[str, str]
        Best strategy per model.
    n_bins : int
        Number of histogram bins.

    Returns
    -------
    plt.Figure
    """
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.alphanovo_rope is not None:
        models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    n_cols = len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 2.8), squeeze=False)
    bins = np.linspace(0, 1, n_bins + 1)

    for col_idx, (model_name, df, _model_color) in enumerate(models):
        ax = axes[0, col_idx]
        strat = best_strategies.get(model_name)
        if strat is None:
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue

        scores = df[cal_col].values
        has_search = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        matches = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        # Unlabeled spectra (no search engine result)
        unlabeled_scores = scores[~has_search & np.isfinite(scores)]
        # Labeled: match vs no-match
        match_scores = scores[has_search & matches & np.isfinite(scores)]
        nomatch_scores = scores[has_search & ~matches & np.isfinite(scores)]

        ax.hist(
            unlabeled_scores, bins=bins, alpha=0.4, color=GRAY_COLOR, label=f"Unlabeled ({len(unlabeled_scores):,})"
        )
        ax.hist(nomatch_scores, bins=bins, alpha=0.6, color=NOMATCH_COLOR, label=f"No match ({len(nomatch_scores):,})")
        ax.hist(match_scores, bins=bins, alpha=0.6, color=MATCH_COLOR, label=f"Match ({len(match_scores):,})")

        ax.set_xlabel("Calibrated P(correct)")
        ax.set_ylabel("Count" if col_idx == 0 else "")
        ax.set_title(f"{model_name} — {STRATEGY_LABELS[strat]}")
        ax.legend(fontsize=5, loc="upper center")
        ax.set_xlim(0, 1)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Precision at Coverage (full set)
# ---------------------------------------------------------------------------


def plot_precision_at_coverage(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure:
    """Step 4 — Precision vs fraction of spectra retained.

    X-axis = fraction of all spectra whose calibrated score exceeds the
    threshold (coverage).  Y-axis = precision among labeled spectra above
    that threshold.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data (full set).
    best_strategies : dict[str, str]
        Best strategy per model.

    Returns
    -------
    plt.Figure
    """
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.alphanovo_rope is not None:
        models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))

    thresholds = np.linspace(0, 1, 500)

    for model_name, df, model_color in models:
        strat = best_strategies.get(model_name)
        if strat is None:
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue

        scores = df[cal_col].values
        valid = np.isfinite(scores)
        has_search = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        matches = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        n_total = valid.sum()
        coverages = []
        precisions = []

        for t in thresholds:
            above = valid & (scores >= t)
            coverage = above.sum() / n_total if n_total > 0 else 0
            # Precision: among labeled spectra above threshold
            labeled_above = above & has_search
            n_labeled_above = labeled_above.sum()
            if n_labeled_above > 0:
                precision = (labeled_above & matches).sum() / n_labeled_above
            else:
                precision = np.nan
            coverages.append(coverage)
            precisions.append(precision)

        ax.plot(coverages, precisions, color=model_color, label=f"{model_name} ({STRATEGY_LABELS[strat]})")

    # Reference lines
    for ref in (0.90, 0.95):
        ax.axhline(y=ref, color="gray", linestyle="--", alpha=0.3, linewidth=0.6)
        ax.text(0.02, ref + 0.01, f"{ref:.0%}", fontsize=5, color="gray", transform=ax.get_yaxis_transform())

    ax.set_xlabel("Coverage (fraction of spectra retained)")
    ax.set_ylabel("Precision (on labeled spectra)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=5, loc="lower left")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Cumulative ID Count (full set)
# ---------------------------------------------------------------------------


def plot_cumulative_ids(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure:
    """Step 5 — Cumulative IDs above score threshold.

    X-axis = calibrated score threshold (descending from 1.0).
    Y-axis = cumulative count of spectra.  Two lines per model:
    total above threshold, and search engine matches above threshold.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data (full set).
    best_strategies : dict[str, str]
        Best strategy per model.

    Returns
    -------
    plt.Figure
    """
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.alphanovo_rope is not None:
        models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))

    thresholds = np.linspace(1, 0, 500)

    n_search: int | None = None

    for model_name, df, model_color in models:
        strat = best_strategies.get(model_name)
        if strat is None:
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue

        scores = df[cal_col].values
        valid = np.isfinite(scores)
        has_search = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        matches = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        if n_search is None:
            n_search = int(has_search.sum())

        total_above = np.array([(valid & (scores >= t)).sum() for t in thresholds])
        matches_above = np.array([(valid & has_search & matches & (scores >= t)).sum() for t in thresholds])

        ax.plot(thresholds, total_above, color=model_color, linestyle="-", label=f"{model_name} total")
        ax.plot(thresholds, matches_above, color=model_color, linestyle="--", label=f"{model_name} search matches")

    if n_search is not None:
        ax.axhline(n_search, color="black", linestyle=":", linewidth=0.8, label="Search engine")

    ax.set_xlabel("Calibrated score threshold")
    ax.set_ylabel("Spectra identified")
    ax.set_xlim(1, 0)  # Descending
    ax.legend(fontsize=5, loc="upper right")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# B3: FASTA match rate over score threshold
# ---------------------------------------------------------------------------


def plot_fasta_match_rate(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure | None:
    """B3 — Fraction of predictions mapping to FASTA as a function of score threshold.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data (full set).
    best_strategies : dict[str, str]
        Best strategy per model.

    Returns
    -------
    plt.Figure or None
        Figure, or None if no model has FASTA mapping data.
    """
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.alphanovo_rope is not None:
        models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))
    thresholds = np.linspace(1, 0, 500)
    any_plotted = False

    for model_name, df, model_color in models:
        strat = best_strategies.get(model_name)
        if strat is None or "maps_to_fasta" not in df.columns:
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue

        scores = df[cal_col].values
        valid = np.isfinite(scores)
        maps = df["maps_to_fasta"].values

        rates = np.array(
            [(valid & (scores >= t) & maps).sum() / max((valid & (scores >= t)).sum(), 1) for t in thresholds]
        )
        ax.plot(thresholds, rates, color=model_color, linestyle="-", label=model_name)
        any_plotted = True

    if not any_plotted:
        plt.close(fig)
        return None

    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, label="Search engine")
    ax.set_xlabel("Calibrated score threshold")
    ax.set_ylabel("FASTA match rate")
    ax.set_xlim(1, 0)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=5, loc="lower right")

    fig.tight_layout()
    return fig


def _build_model_list(
    data: BenchmarkData,
) -> list[tuple[str, pd.DataFrame, str]]:
    """Return the list of (name, df, color) for available models."""
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.alphanovo_rope is not None:
        models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))
    return models


def plot_qvalue_profile(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure:
    """C1 — Non-parametric q-values vs ground-truth q-values.

    One panel per model.  PSMs are ranked by descending calibrated
    confidence.  The non-parametric curve uses PEP = 1 - calibrated_score
    (all spectra); the ground-truth curve uses search engine labels.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data (deleaked subset).
    best_strategies : dict[str, str]
        Best strategy per model.

    Returns
    -------
    plt.Figure
    """
    models = _build_model_list(data)
    n_cols = len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 2.8), squeeze=False)

    for col_idx, (model_name, df, model_color) in enumerate(models):
        ax = axes[0, col_idx]
        strat = best_strategies.get(model_name)
        if strat is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(model_name)
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue

        scores = df[cal_col].values
        valid = np.isfinite(scores)
        n_nan = (~valid).sum()
        if n_nan > 0:
            logger.warning(f"{model_name}: {n_nan:,} NaN calibrated scores excluded from C1")

        has_label = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        is_correct = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        scores_v = scores[valid]
        has_label_v = has_label[valid]
        is_correct_v = is_correct[valid]

        order = np.argsort(-scores_v)
        qvals_np = compute_nonparametric_qvalues(scores_v)[order]
        qvals_gt = compute_groundtruth_fdr(scores_v, has_label_v, is_correct_v)[order]

        ranks = np.arange(1, len(scores_v) + 1)
        ax.plot(ranks, qvals_np, color=model_color, linestyle="-", linewidth=1.0, label="Non-parametric")
        gt_valid = np.isfinite(qvals_gt)
        ax.plot(
            ranks[gt_valid],
            qvals_gt[gt_valid],
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
            label="Ground truth",
        )

        ax.set_xlabel("PSMs accepted" if col_idx == n_cols // 2 else "")
        ax.set_ylabel("q-value" if col_idx == 0 else "")
        ax.set_title(f"{model_name} — {STRATEGY_LABELS[strat]}")
        ax.set_ylim(
            0, min(1.0, max(0.3, np.nanmax(qvals_gt[gt_valid][: len(ranks) // 2]) * 2) if gt_valid.any() else 0.3)
        )
        ax.legend(fontsize=5, loc="upper left")

    fig.tight_layout()
    return fig


def plot_fdr_pep_profile(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure:
    """C2 — FDR and PEP profiles across ranked predictions.

    One panel per model.  FDR is the cumulative mean of PEP (same as
    non-parametric q-value).  PEP = 1 - calibrated_score is the local
    error probability.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data.
    best_strategies : dict[str, str]
        Best strategy per model.

    Returns
    -------
    plt.Figure
    """
    models = _build_model_list(data)
    n_cols = len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 2.8), squeeze=False)

    for col_idx, (model_name, df, model_color) in enumerate(models):
        ax = axes[0, col_idx]
        strat = best_strategies.get(model_name)
        if strat is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(model_name)
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue

        scores = df[cal_col].values
        valid = np.isfinite(scores)
        scores_v = scores[valid]

        order = np.argsort(-scores_v)
        pep_sorted = 1.0 - scores_v[order]
        fdr_sorted = np.cumsum(pep_sorted) / np.arange(1, len(pep_sorted) + 1)
        fdr_sorted = np.minimum.accumulate(fdr_sorted[::-1])[::-1]

        ranks = np.arange(1, len(scores_v) + 1)
        ax.plot(ranks, fdr_sorted, color=model_color, linestyle="-", linewidth=1.0, label="FDR (cumulative)")
        ax.plot(ranks, pep_sorted, color=model_color, linestyle="--", linewidth=0.8, alpha=0.6, label="PEP (local)")

        ax.set_xlabel("PSMs accepted" if col_idx == n_cols // 2 else "")
        ax.set_ylabel("FDR / PEP" if col_idx == 0 else "")
        ax.set_title(f"{model_name} — {STRATEGY_LABELS[strat]}")
        ax.set_ylim(0, min(1.0, max(0.3, fdr_sorted[len(ranks) // 2] * 2)))
        ax.legend(fontsize=5, loc="upper left")

    fig.tight_layout()
    return fig


def plot_fdr_estimation_comparison(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure:
    """C3 — FDR estimation comparison: three approaches.

    One panel per model with three curves:
    (a) Non-parametric FDR from calibrated scores
    (b) Database-grounded FDR on calibrated scores
    (c) Database-grounded FDR on raw scores

    Each curve uses its own ranking.  X-axis = PSMs accepted.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data.
    best_strategies : dict[str, str]
        Best strategy per model.

    Returns
    -------
    plt.Figure
    """
    models = _build_model_list(data)
    n_cols = len(models)
    fig, axes = plt.subplots(1, n_cols, figsize=(SINGLE_COL_WIDTH * n_cols, 2.8), squeeze=False)

    for col_idx, (model_name, df, model_color) in enumerate(models):
        ax = axes[0, col_idx]
        strat = best_strategies.get(model_name)
        if strat is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(model_name)
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue

        scores_cal = df[cal_col].values
        scores_raw = df["raw_score"].values
        valid_cal = np.isfinite(scores_cal)
        valid_raw = np.isfinite(scores_raw)
        has_label = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        is_correct = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        # (a) Non-parametric FDR from calibrated scores
        sc = scores_cal[valid_cal]
        order_a = np.argsort(-sc)
        qvals_a = compute_nonparametric_qvalues(sc)[order_a]
        ranks_a = np.arange(1, len(sc) + 1)
        ax.plot(ranks_a, qvals_a, color=model_color, linestyle="-", linewidth=1.0, label="Non-parametric (cal.)")

        # (b) Database-grounded FDR on calibrated scores
        hl_cal = has_label[valid_cal]
        ic_cal = is_correct[valid_cal]
        gt_cal = compute_groundtruth_fdr(sc, hl_cal, ic_cal)[order_a]
        gt_cal_valid = np.isfinite(gt_cal)
        ax.plot(
            ranks_a[gt_cal_valid],
            gt_cal[gt_cal_valid],
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
            label="DB-grounded (cal.)",
        )

        # (c) Database-grounded FDR on raw scores
        sr = scores_raw[valid_raw]
        hl_raw = has_label[valid_raw]
        ic_raw = is_correct[valid_raw]
        order_c = np.argsort(-sr)
        gt_raw = compute_groundtruth_fdr(sr, hl_raw, ic_raw)[order_c]
        gt_raw_valid = np.isfinite(gt_raw)
        ranks_c = np.arange(1, len(sr) + 1)
        ax.plot(
            ranks_c[gt_raw_valid],
            gt_raw[gt_raw_valid],
            color="gray",
            linestyle=":",
            linewidth=0.8,
            alpha=0.7,
            label="DB-grounded (raw)",
        )

        ax.set_xlabel("PSMs accepted" if col_idx == n_cols // 2 else "")
        ax.set_ylabel("FDR" if col_idx == 0 else "")
        ax.set_title(f"{model_name} — {STRATEGY_LABELS[strat]}")
        max_fdr = 0.3
        if gt_cal_valid.any():
            half = len(ranks_a) // 2
            max_fdr = max(max_fdr, np.nanmax(gt_cal[gt_cal_valid][:half]) * 2)
        ax.set_ylim(0, min(1.0, max_fdr))
        ax.legend(fontsize=5, loc="upper left")

    fig.tight_layout()
    return fig


FDR_THRESHOLDS = [0.01, 0.05, 0.10]


def plot_psm_recovery_at_fdr(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure:
    """C4 — Correct PSMs recovered at standard FDR thresholds.

    Grouped bar chart comparing models at 1%, 5%, and 10% FDR.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data.
    best_strategies : dict[str, str]
        Best strategy per model.

    Returns
    -------
    plt.Figure
    """
    models = _build_model_list(data)

    model_counts: list[tuple[str, str, dict[float, int]]] = []
    for model_name, df, model_color in models:
        strat = best_strategies.get(model_name)
        if strat is None:
            continue
        cal_col = STRATEGIES[strat]
        if cal_col not in df.columns:
            continue
        scores = df[cal_col].values
        valid = np.isfinite(scores)
        has_label = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        is_correct = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        counts = psm_count_at_fdr(scores[valid], has_label[valid], is_correct[valid], FDR_THRESHOLDS)
        model_counts.append((model_name, model_color, counts))

    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))

    if not model_counts:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        fig.tight_layout()
        return fig

    n_groups = len(FDR_THRESHOLDS)
    n_bars = len(model_counts)
    bar_width = 0.8 / n_bars
    x = np.arange(n_groups)

    for i, (model_name, model_color, counts) in enumerate(model_counts):
        offsets = x + (i - (n_bars - 1) / 2) * bar_width
        heights = [counts[t] for t in FDR_THRESHOLDS]
        bars = ax.bar(offsets, heights, bar_width, label=model_name, color=model_color, alpha=0.8)
        for bar, h in zip(bars, heights):
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:,}", ha="center", va="bottom", fontsize=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.0%}" for t in FDR_THRESHOLDS])
    ax.set_xlabel("FDR threshold")
    ax.set_ylabel("Correct PSMs recovered")
    ax.legend(fontsize=5, loc="upper left")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# E — Feature-based ranking (sequence coverage / intensity coverage)
# ---------------------------------------------------------------------------

FEATURE_RANKINGS: list[tuple[str, str]] = [
    ("sequence_coverage", "Sequence coverage"),
    ("pif", "Intensity coverage"),
]


def _get_feature_scores(
    df: pd.DataFrame,
    feature_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature values and a validity mask from a model DataFrame."""
    if feature_col not in df.columns:
        return np.array([]), np.array([], dtype=bool)
    scores = df[feature_col].values.astype(float)
    valid = np.isfinite(scores)
    return scores, valid


def plot_coverage_distribution(
    data: BenchmarkData,
    feature_col: str,
    feature_label: str,
    n_bins: int = 50,
) -> plt.Figure:
    """Distribution of a coverage feature per de novo method."""
    models = _build_model_list(data)
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))
    bins = np.linspace(0, 1, n_bins + 1)

    for model_name, df, model_color in models:
        if feature_col not in df.columns:
            continue
        vals = df[feature_col].values.astype(float)
        valid = np.isfinite(vals)
        vals = vals[valid]
        if len(vals) < 10:
            continue
        ax.hist(
            vals,
            bins=bins,
            alpha=0.5,
            color=model_color,
            label=f"{model_name} (med={np.median(vals):.2f})",
            histtype="stepfilled",
            edgecolor=model_color,
            linewidth=0.5,
        )

    ax.set_xlabel(feature_label)
    ax.set_ylabel("Count")
    ax.set_title(f"Distribution of {feature_label}")
    ax.set_xlim(0, 1)
    ax.set_yscale("log")
    ax.legend(fontsize=5, loc="upper right")
    fig.tight_layout()
    return fig


def plot_precision_recall_by_feature(
    data: BenchmarkData,
    feature_col: str,
    feature_label: str,
) -> plt.Figure:
    """Precision-recall using a raw feature as the ranking score."""
    models = _build_model_list(data)
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))

    for model_name, df, model_color in models:
        subset = df[df["has_search_result"]].copy()
        labels = subset["matches_search_result"].astype(int).values
        if len(labels) == 0 or labels.sum() == 0:
            continue

        scores, valid = _get_feature_scores(subset, feature_col)
        if valid.sum() < 10:
            continue

        prec, rec, _ = precision_recall_curve(labels[valid], scores[valid])
        ap = average_precision_score(labels[valid], scores[valid])
        ax.plot(rec, prec, color=model_color, linestyle="-", label=f"{model_name} (AP={ap:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Ranked by {feature_label}")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=5, loc="lower left")

    fig.tight_layout()
    return fig


def plot_precision_at_coverage_by_feature(
    data: BenchmarkData,
    feature_col: str,
    feature_label: str,
) -> plt.Figure:
    """Precision at coverage using a raw feature as the threshold."""
    models = _build_model_list(data)
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))
    thresholds = np.linspace(0, 1, 500)

    for model_name, df, model_color in models:
        scores, valid = _get_feature_scores(df, feature_col)
        if valid.sum() < 10:
            continue

        has_search = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        matches = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        n_total = valid.sum()
        coverages = []
        precisions = []

        for t in thresholds:
            above = valid & (scores >= t)
            coverage = above.sum() / n_total if n_total > 0 else 0
            labeled_above = above & has_search
            n_labeled_above = labeled_above.sum()
            if n_labeled_above > 0:
                precision = (labeled_above & matches).sum() / n_labeled_above
            else:
                precision = np.nan
            coverages.append(coverage)
            precisions.append(precision)

        ax.plot(coverages, precisions, color=model_color, label=model_name)

    for ref in (0.90, 0.95):
        ax.axhline(y=ref, color="gray", linestyle="--", alpha=0.3, linewidth=0.6)
        ax.text(0.02, ref + 0.01, f"{ref:.0%}", fontsize=5, color="gray", transform=ax.get_yaxis_transform())

    ax.set_xlabel(f"Coverage (ranked by {feature_label.lower()})")
    ax.set_ylabel("Precision (on labeled spectra)")
    ax.set_title(f"Ranked by {feature_label}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=5, loc="lower left")

    fig.tight_layout()
    return fig


def plot_cumulative_ids_by_feature(
    data: BenchmarkData,
    feature_col: str,
    feature_label: str,
) -> plt.Figure:
    """Cumulative IDs using a raw feature as the threshold."""
    models = _build_model_list(data)
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))
    thresholds = np.linspace(1, 0, 500)

    n_search: int | None = None

    for model_name, df, model_color in models:
        scores, valid = _get_feature_scores(df, feature_col)
        if valid.sum() < 10:
            continue

        has_search = (
            df["has_search_result"].values if "has_search_result" in df.columns else np.zeros(len(df), dtype=bool)
        )
        matches = (
            df["matches_search_result"].values
            if "matches_search_result" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        if n_search is None:
            n_search = int(has_search.sum())

        total_above = np.array([(valid & (scores >= t)).sum() for t in thresholds])
        matches_above = np.array([(valid & has_search & matches & (scores >= t)).sum() for t in thresholds])

        ax.plot(thresholds, total_above, color=model_color, linestyle="-", label=f"{model_name} total")
        ax.plot(thresholds, matches_above, color=model_color, linestyle="--", label=f"{model_name} search matches")

    if n_search is not None:
        ax.axhline(n_search, color="black", linestyle=":", linewidth=0.8, label="Search engine")

    ax.set_xlabel(f"{feature_label} threshold")
    ax.set_ylabel("Spectra identified")
    ax.set_title(f"Ranked by {feature_label}")
    ax.set_xlim(1, 0)
    ax.legend(fontsize=5, loc="upper right")

    fig.tight_layout()
    return fig


def plot_fasta_match_rate_by_feature(
    data: BenchmarkData,
    feature_col: str,
    feature_label: str,
) -> plt.Figure | None:
    """FASTA match rate using a raw feature as the threshold."""
    models = _build_model_list(data)
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_WIDTH, 2.8))
    thresholds = np.linspace(1, 0, 500)
    any_plotted = False

    for model_name, df, model_color in models:
        if "maps_to_fasta" not in df.columns:
            continue
        scores, valid = _get_feature_scores(df, feature_col)
        if valid.sum() < 10:
            continue

        maps = df["maps_to_fasta"].values
        rates = np.array(
            [(valid & (scores >= t) & maps).sum() / max((valid & (scores >= t)).sum(), 1) for t in thresholds]
        )
        ax.plot(thresholds, rates, color=model_color, linestyle="-", label=model_name)
        any_plotted = True

    if not any_plotted:
        plt.close(fig)
        return None

    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, label="Search engine")
    ax.set_xlabel(f"{feature_label} threshold")
    ax.set_ylabel("FASTA match rate")
    ax.set_title(f"Ranked by {feature_label}")
    ax.set_xlim(1, 0)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=5, loc="lower right")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Table 1: Summary
# ---------------------------------------------------------------------------


def summary_table(data: BenchmarkData) -> pd.DataFrame:
    """Dataset overview: predictions and search engine match statistics.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data.

    Returns
    -------
    pd.DataFrame
        Summary table with one row per model.
    """
    entries: list[tuple[str, pd.DataFrame]] = [("AlphaNovo", data.alphanovo)]
    if data.instanovo is not None:
        entries.append(("InstaNovo", data.instanovo))

    rows = []
    for name, df in entries:
        n = len(df)
        n_with_search = int(df["has_search_result"].sum()) if "has_search_result" in df.columns else 0
        n_matches = int(df["matches_search_result"].sum()) if "matches_search_result" in df.columns else 0
        rows.append(
            {
                "model": name,
                "n_predictions": n,
                "n_with_search_result": n_with_search,
                "n_matches_search": n_matches,
                "match_rate_pct": round(100 * n_matches / n_with_search, 2) if n_with_search > 0 else 0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table 2: IDs at Thresholds
# ---------------------------------------------------------------------------


def ids_at_thresholds(data: BenchmarkData) -> pd.DataFrame:
    """Search engine match counts at confidence thresholds.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data.

    Returns
    -------
    pd.DataFrame
        Table with rows for each (model, score_type, threshold) combo.
    """
    threshold_values = [0.5, 0.7, 0.9]

    configs: list[tuple[str, str, pd.DataFrame, str]] = []
    for model_name, df in (
        [("AlphaNovo", data.alphanovo)]
        + ([("AlphaNovo RoPE", data.alphanovo_rope)] if data.alphanovo_rope is not None else [])
        + ([("InstaNovo", data.instanovo)] if data.instanovo is not None else [])
    ):
        configs.append((model_name, "Raw", df, "raw_score_pctile"))
        for strat in data.strategies:
            cal_col = STRATEGIES[strat]
            if cal_col in df.columns:
                configs.append((model_name, STRATEGY_LABELS[strat], df, cal_col))

    rows = []
    for model, score_type, df, col in configs:
        if "has_search_result" not in df.columns:
            continue
        search_subset = df[df["has_search_result"]]
        for t in threshold_values:
            above = search_subset[search_subset[col] >= t]
            n_above = len(above)
            n_matched = int(above["matches_search_result"].sum())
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


def generate_readme(
    out: Path,
    data_deleaked: BenchmarkData,
    data_full: BenchmarkData,
    best_strategies: dict[str, str],
    dataset: str = "monodelphis",
) -> None:
    """Write the analysis README.

    Parameters
    ----------
    out : Path
        Output directory.
    data_deleaked : BenchmarkData
        Benchmark data loaded with deleaked ground truth (Figure 1).
    data_full : BenchmarkData
        Benchmark data loaded with full search engine results (Figure 2).
    best_strategies : dict[str, str]
        Best strategy per model.
    dataset : str
        Dataset name for display.
    """
    organism = dataset.replace("_", " ").title()
    strat_list = ", ".join(STRATEGY_LABELS[s] for s in data_deleaked.strategies) or "none"
    best_list = ", ".join(f"{m}: {STRATEGY_LABELS[s]}" for m, s in best_strategies.items())

    lines = [
        "# Benchmark Analysis",
        "",
        f"Auto-generated analysis outputs for the {organism} benchmark.",
        "",
        "## Figures",
        "",
        "### `A_calibration/` — Which calibration method is best?",
        "",
        "| Figure | Description |",
        "|--------|-------------|",
        "| `A1_precision_recall.pdf` | **A1** — Precision-recall per calibration strategy (deleaked subset) |",
        "| `A2_calibration_curve.pdf` | **A2** — Reliability diagram with ECE per strategy (deleaked subset) |",
        "| `A3_score_distribution.pdf` | **A3** — Histogram of calibrated scores (full set) |",
        "",
        "### `B_identification/` — Which model recovers the most high-quality hits?",
        "",
        "| Figure | Description |",
        "|--------|-------------|",
        "| `B1_precision_at_coverage.pdf` | **B1** — Precision vs coverage (full set) |",
        "| `B2_cumulative_ids.pdf` | **B2** — Cumulative IDs above score threshold (full set) |",
        "| `B3_fasta_match_rate.pdf` | **B3** — FASTA match rate over score threshold (full set) |",
        "",
        "### `C_fdr/` — FDR analysis (Winnow Figure 4-style)",
        "",
        "| Figure | Description |",
        "|--------|-------------|",
        "| `C1_qvalue_profile.pdf` | **C1** — Non-parametric vs ground-truth q-values (deleaked subset) |",
        "| `C2_fdr_pep_profile.pdf` | **C2** — FDR and PEP profiles across ranked predictions (deleaked subset) |",
        "| `C3_fdr_estimation_comparison.pdf` | **C3** — FDR estimation: non-parametric vs database-grounded (deleaked subset) |",
        "| `C4_psm_recovery_at_fdr.pdf` | **C4** — Correct PSMs recovered at 1%/5%/10% FDR (deleaked subset) |",
        "",
        "## Tables",
        "",
        "| Output | Description |",
        "|--------|-------------|",
        "| `summary.csv` | Dataset overview: predictions and search engine match rates per model |",
        "| `ids_at_thresholds.csv` | Search engine match counts at confidence thresholds per score type |",
        "",
        "## Data Sources",
        "",
        f"- **AlphaNovo:** {data_deleaked.n_alphanovo:,} predictions",
    ]
    if data_deleaked.instanovo is not None:
        lines.append(f"- **InstaNovo:** {data_deleaked.n_instanovo:,} predictions")
    lines.append(f"- **Deleaked search engine results (Fig 1):** {data_deleaked.n_search_engine_results:,} PSMs")
    lines.append(f"- **Full search engine results (Fig 2):** {data_full.n_search_engine_results:,} PSMs")
    lines.append(f"- **Calibration strategies:** {strat_list}")
    lines.append(f"- **Best strategy:** {best_list}")
    lines.append("")

    readme_path = out / "README.md"
    readme_path.write_text("\n".join(lines))
    logger.info(f"Generated README: {readme_path}")


# ---------------------------------------------------------------------------
# Figure D1: Training Label Distribution
# ---------------------------------------------------------------------------


def plot_label_distribution(data: BenchmarkData) -> plt.Figure:
    """Bar chart showing positive/negative/unlabeled counts per model.

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data with search engine labels.

    Returns
    -------
    plt.Figure
    """
    models = []
    positives = []
    negatives = []
    unlabeled = []
    colors_map = {"AlphaNovo": ALPHANOVO_COLOR, "InstaNovo": INSTANOVO_COLOR}

    for name, df in [("AlphaNovo", data.alphanovo), ("InstaNovo", data.instanovo)]:
        if df is None:
            continue
        has_label = df["has_search_result"].values.astype(bool)
        matches = df["matches_search_result"].values.astype(bool)
        n_pos = int((has_label & matches).sum())
        n_neg = int((has_label & ~matches).sum())
        n_unlabeled = int((~has_label).sum())
        models.append(name)
        positives.append(n_pos)
        negatives.append(n_neg)
        unlabeled.append(n_unlabeled)

    if data.alphanovo_rope is not None:
        df = data.alphanovo_rope
        has_label = df["has_search_result"].values.astype(bool)
        matches = df["matches_search_result"].values.astype(bool)
        models.append("AlphaNovo RoPE")
        positives.append(int((has_label & matches).sum()))
        negatives.append(int((has_label & ~matches).sum()))
        unlabeled.append(int((~has_label).sum()))
        colors_map["AlphaNovo RoPE"] = ROPE_COLOR

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH * 1.2, SINGLE_COL_WIDTH * 0.8))
    x = np.arange(len(models))
    width = 0.55

    bars_pos = ax.bar(x, positives, width, label="Positive (matches SE)", color=MATCH_COLOR)
    bars_neg = ax.bar(x, negatives, width, bottom=positives, label="Negative (no match)", color=NOMATCH_COLOR)
    bottom_unlabeled = [p + n for p, n in zip(positives, negatives)]
    bars_unl = ax.bar(
        x, unlabeled, width, bottom=bottom_unlabeled, label="Unlabeled (no SE result)", color="#999999", alpha=0.5
    )

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Number of spectra")
    ax.set_title("Training label distribution")
    ax.legend(fontsize=7, loc="upper right")

    for i in range(len(models)):
        total = positives[i] + negatives[i] + unlabeled[i]
        labeled = positives[i] + negatives[i]
        pct_pos = 100 * positives[i] / labeled if labeled > 0 else 0
        ax.annotate(
            f"{positives[i]:,}\n({pct_pos:.0f}%)",
            xy=(x[i], positives[i] / 2),
            ha="center",
            va="center",
            fontsize=6,
            color="white",
            fontweight="bold",
        )
        ax.annotate(
            f"{labeled:,} labeled\n/ {total:,} total",
            xy=(x[i], total),
            ha="center",
            va="bottom",
            fontsize=6,
        )

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v >= 1000 else f"{v:.0f}"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@app.command()
def main(
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset name")] = "monodelphis",
    output_dir: Annotated[str, typer.Option("--output-dir", help="Output subdirectory name")] = "analysis",
    alphanovo_key: Annotated[
        str,
        typer.Option("--alphanovo-key", help="Model key for AlphaNovo data (e.g. alphanovo_noconstraint)"),
    ] = "alphanovo",
    deleaked_hdf: Annotated[
        str | None,
        typer.Option(
            "--deleaked-hdf",
            help="Path to deleaked validation.hdf (training-set-filtered ground truth). "
            "Used for Figure 1 (precision-recall). Figure 2 always uses full search engine results.",
        ),
    ] = None,
) -> None:
    """Generate all benchmark analysis outputs."""
    setup_plot_style()

    paths = dataset_paths(dataset)
    out = paths.root / output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Load full search engine results (always needed for Figure 2).
    logger.info(f"Loading full search engine results for {dataset}...")
    full_search_df = load_search_engine_results(dataset)

    # Load deleaked ground truth for Figure 1 (if provided).
    if deleaked_hdf is not None:
        deleaked_path = Path(deleaked_hdf)
        logger.info(f"Loading deleaked ground truth from {deleaked_path}...")
        deleaked_search_df = load_deleaked_hdf(deleaked_path)
    else:
        logger.info("No --deleaked-hdf provided; using full search engine results for both figures.")
        deleaked_search_df = full_search_df

    # Load de novo predictions with deleaked ground truth (for Figure 1).
    logger.info(f"Loading de novo predictions for {dataset} (alphanovo_key={alphanovo_key})...")
    data_deleaked = load_data(dataset=dataset, alphanovo_key=alphanovo_key, search_df=deleaked_search_df)

    # Select best calibration strategy per model (by AP on deleaked data).
    best_strategies = select_best_strategy(data_deleaked)

    # ===================================================================
    # Data Overview — Training label distribution
    # ===================================================================
    dir_d = out / "D_data_overview"
    dir_d.mkdir(parents=True, exist_ok=True)

    fig = plot_label_distribution(data_deleaked)
    save_figure(fig, dir_d / "D1_label_distribution.pdf", "D1: training label distribution (deleaked)")

    # ===================================================================
    # Narrative A — Which calibration method is best?
    # ===================================================================
    dir_a = out / "A_calibration"
    dir_a.mkdir(parents=True, exist_ok=True)

    fig = plot_precision_recall(data_deleaked)
    save_figure(fig, dir_a / "A1_precision_recall.pdf", "A1: precision-recall (deleaked)")

    fig = plot_calibration_curve(data_deleaked, best_strategies)
    save_figure(fig, dir_a / "A2_calibration_curve.pdf", "A2: calibration curve (deleaked)")

    # Load de novo predictions with full search engine results.
    logger.info("Loading de novo predictions with full search engine results...")
    data_full = load_data(dataset=dataset, alphanovo_key=alphanovo_key, search_df=full_search_df)

    fig = plot_score_distribution(data_full, best_strategies)
    save_figure(fig, dir_a / "A3_score_distribution.pdf", "A3: score distribution (full)")

    # ===================================================================
    # Narrative B — Which model recovers the most high-quality hits?
    # ===================================================================
    dir_b = out / "B_identification"
    dir_b.mkdir(parents=True, exist_ok=True)

    fig = plot_precision_at_coverage(data_full, best_strategies)
    save_figure(fig, dir_b / "B1_precision_at_coverage.pdf", "B1: precision at coverage (full)")

    fig = plot_cumulative_ids(data_full, best_strategies)
    save_figure(fig, dir_b / "B2_cumulative_ids.pdf", "B2: cumulative IDs (full)")

    fig = plot_fasta_match_rate(data_full, best_strategies)
    if fig is not None:
        save_figure(fig, dir_b / "B3_fasta_match_rate.pdf", "B3: FASTA match rate (full)")

    # ===================================================================
    # Narrative C — FDR Analysis (Winnow Figure 4-style)
    # ===================================================================
    dir_c = out / "C_fdr"
    dir_c.mkdir(parents=True, exist_ok=True)

    fig = plot_qvalue_profile(data_deleaked, best_strategies)
    save_figure(fig, dir_c / "C1_qvalue_profile.pdf", "C1: q-value profile (deleaked)")

    fig = plot_fdr_pep_profile(data_deleaked, best_strategies)
    save_figure(fig, dir_c / "C2_fdr_pep_profile.pdf", "C2: FDR and PEP profile (deleaked)")

    fig = plot_fdr_estimation_comparison(data_deleaked, best_strategies)
    save_figure(fig, dir_c / "C3_fdr_estimation_comparison.pdf", "C3: FDR estimation comparison (deleaked)")

    fig = plot_psm_recovery_at_fdr(data_deleaked, best_strategies)
    save_figure(fig, dir_c / "C4_psm_recovery_at_fdr.pdf", "C4: PSM recovery at FDR thresholds (deleaked)")

    # ===================================================================
    # Narrative E — Feature-based ranking (sequence / intensity coverage)
    # ===================================================================
    dir_e = out / "E_feature_ranking"
    dir_e.mkdir(parents=True, exist_ok=True)

    for feature_col, feature_label in FEATURE_RANKINGS:
        tag = feature_col

        fig = plot_coverage_distribution(data_full, feature_col, feature_label)
        save_figure(fig, dir_e / f"E_distribution_{tag}.pdf", f"E: {feature_label} distribution (full)")

        fig = plot_precision_recall_by_feature(data_deleaked, feature_col, feature_label)
        save_figure(fig, dir_e / f"E_precision_recall_{tag}.pdf", f"E: PR by {feature_label} (deleaked)")

        fig = plot_precision_at_coverage_by_feature(data_full, feature_col, feature_label)
        save_figure(fig, dir_e / f"E_precision_at_coverage_{tag}.pdf", f"E: precision@cov by {feature_label} (full)")

        fig = plot_cumulative_ids_by_feature(data_full, feature_col, feature_label)
        save_figure(fig, dir_e / f"E_cumulative_ids_{tag}.pdf", f"E: cum. IDs by {feature_label} (full)")

        fig = plot_fasta_match_rate_by_feature(data_full, feature_col, feature_label)
        if fig is not None:
            save_figure(fig, dir_e / f"E_fasta_match_rate_{tag}.pdf", f"E: FASTA match by {feature_label} (full)")

    # --- Tables ---
    tbl = summary_table(data_full)
    save_table(tbl, out / "summary.csv", "Dataset overview (full)")

    tbl = ids_at_thresholds(data_full)
    save_table(tbl, out / "ids_at_thresholds.csv", "IDs at confidence thresholds (full)")

    # --- README ---
    generate_readme(out, data_deleaked, data_full, best_strategies, dataset=dataset)

    logger.info("Analysis complete!")


if __name__ == "__main__":
    app()
