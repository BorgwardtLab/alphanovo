#!/usr/bin/env python3
"""Combined multi-dataset panel figures (3x2 grids).

Produces five combined figures showing all datasets side-by-side:

A1. Precision-recall (deleaked) — best strategy, both models per panel
A2. Calibration curve (deleaked) — AlphaNovo, all strategies per panel
A3. Score distribution (full) — AlphaNovo best strategy, stacked histogram
B1. Precision at coverage (full) — both models, best strategy per panel
B2. Cumulative IDs (full) — both models, best strategy per panel

Usage
-----
::

    uv run python experiments/new_benchmark/05_analysis/run_combined.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_CALIBRATION_DIR = str(_SCRIPT_DIR.parent / "03_calibration")
if _CALIBRATION_DIR not in sys.path:
    sys.path.insert(0, _CALIBRATION_DIR)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import typer  # noqa: E402
from loguru import logger  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from common import DATA_ROOT  # noqa: E402
from analysis_utils import (  # noqa: E402
    ALPHANOVO_COLOR,
    DOUBLE_COL_WIDTH,
    GRAY_COLOR,
    INSTANOVO_COLOR,
    MATCH_COLOR,
    NOMATCH_COLOR,
    ROPE_COLOR,
    STRATEGIES,
    STRATEGY_COLORS,
    STRATEGY_LABELS,
    STRATEGY_LINESTYLES,
    BenchmarkData,
    compute_groundtruth_fdr,
    compute_nonparametric_qvalues,
    load_data,
    psm_count_at_fdr,
    save_figure,
    setup_plot_style,
)
from run_all import FDR_THRESHOLDS, _build_model_list, _compute_ece, select_best_strategy  # noqa: E402
from search_engine_loader import load_deleaked_hdf, load_search_engine_results  # noqa: E402

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------

# Ordered list of (dataset_key, short_display_name) for the 3x2 grid.
DATASETS: list[tuple[str, str]] = [
    ("chromera_velia", "C. velia (non-specific)"),
    ("monodelphis", "M. domestica (non-specific)"),
    ("neurospora_crassa", "N. crassa (phospho)"),
    ("oryzias_latipes", "O. latipes (non-specific)"),
    ("phaeodactylum_tricornutum", "P. tricornutum (tryptic)"),
]

# Deleaked validation HDF paths (copied from run_full_pipeline.py to avoid
# importing the heavy orchestrator module).
_DELEAKED_BASE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/filtered_validation")
DELEAKED_HDF_MAP: dict[str, Path] = {
    "monodelphis": _DELEAKED_BASE / "Monodelphis_domestica" / "validation.hdf",
    "chromera_velia": _DELEAKED_BASE / "Chromera_Velia" / "validation.hdf",
    "neurospora_crassa": _DELEAKED_BASE / "N_crassa" / "validation.hdf",
    "oryzias_latipes": _DELEAKED_BASE / "Oryzias_latipes" / "validation.hdf",
    "phaeodactylum_tricornutum": _DELEAKED_BASE / "Phaeodactylum_tricornutum" / "validation.hdf",
}

NROWS, NCOLS = 3, 2
FIG_WIDTH = DOUBLE_COL_WIDTH  # 7.2"
ROW_HEIGHT = 2.5
FIG_HEIGHT = ROW_HEIGHT * NROWS  # ~7.5"

# Output directory.
OUTPUT_DIR = DATA_ROOT / "combined_analysis"


# ---------------------------------------------------------------------------
# Per-dataset loaded data
# ---------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    """All loaded data for one dataset."""

    key: str
    short_name: str
    data_deleaked: BenchmarkData
    data_full: BenchmarkData
    best_strategies: dict[str, str]


def _load_all_datasets(alphanovo_key: str = "alphanovo") -> list[DatasetBundle]:
    """Load deleaked + full data for every dataset, select best strategies."""
    bundles: list[DatasetBundle] = []
    for ds_key, short_name in DATASETS:
        logger.info(f"Loading dataset: {ds_key} ({short_name})")

        # Deleaked search results.
        deleaked_path = DELEAKED_HDF_MAP.get(ds_key)
        if deleaked_path is not None and deleaked_path.exists():
            deleaked_search_df = load_deleaked_hdf(deleaked_path)
        else:
            logger.warning(f"No deleaked HDF for {ds_key}; using full search results")
            deleaked_search_df = load_search_engine_results(ds_key)

        # Full search results.
        full_search_df = load_search_engine_results(ds_key)

        # Load de novo predictions with each ground truth.
        data_deleaked = load_data(dataset=ds_key, alphanovo_key=alphanovo_key, search_df=deleaked_search_df)
        data_full = load_data(dataset=ds_key, alphanovo_key=alphanovo_key, search_df=full_search_df)

        # Best strategy (by AP on deleaked data).
        best = select_best_strategy(data_deleaked)

        bundles.append(
            DatasetBundle(
                key=ds_key,
                short_name=short_name,
                data_deleaked=data_deleaked,
                data_full=data_full,
                best_strategies=best,
            )
        )
    return bundles


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------


def _make_grid() -> tuple[plt.Figure, list[plt.Axes]]:
    """Create a 3x2 figure with the 6th cell hidden. Returns (fig, flat_axes[0..4])."""
    fig, axes = plt.subplots(
        NROWS,
        NCOLS,
        figsize=(FIG_WIDTH, FIG_HEIGHT),
        squeeze=False,
    )
    # Hide the 6th cell (row 2, col 1).
    axes[2, 1].set_visible(False)
    # Return the 5 visible axes in row-major order.
    flat: list[plt.Axes] = [axes[r, c] for r in range(NROWS) for c in range(NCOLS)]
    return fig, flat[:5]


def _panel_title(ax: plt.Axes, name: str) -> None:
    """Set italic organism name as panel title."""
    ax.set_title(name, fontstyle="italic")


def _strip_inner_labels(
    axes_flat: list[plt.Axes],
    xlabel: str,
    ylabel: str,
) -> None:
    """Keep y-labels only on left column, x-labels only on bottom row."""
    for idx, ax in enumerate(axes_flat):
        row, col = divmod(idx, NCOLS)
        # Y-axis label: left column only.
        if col == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.set_ylabel("")
        # X-axis label: bottom row, OR last panel (idx == 4 which is row 2, col 0).
        is_bottom = (row == NROWS - 1) or (idx == len(axes_flat) - 1)
        if is_bottom:
            ax.set_xlabel(xlabel)
        else:
            ax.set_xlabel("")


# ---------------------------------------------------------------------------
# A1 — Precision-Recall (deleaked, best strategy only)
# ---------------------------------------------------------------------------


def plot_combined_precision_recall(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined A1: precision-recall with best strategy, both models."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        best = b.best_strategies

        models: list[tuple[str, pd.DataFrame, str]] = [
            ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
        ]
        if data.alphanovo_rope is not None:
            models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
        if data.instanovo is not None:
            models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

        for model_name, df, model_color in models:
            strat = best.get(model_name)
            if strat is None:
                continue
            cal_col = STRATEGIES[strat]

            subset = df[df["has_search_result"]].copy()
            labels = subset["matches_search_result"].astype(int).values
            if len(labels) == 0 or labels.sum() == 0:
                continue

            # Raw score baseline (dotted).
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

            # Calibrated best strategy.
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

        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=4.5, loc="lower left")

    _strip_inner_labels(axes, xlabel="Recall", ylabel="Precision")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# A2 — Calibration Curve (deleaked, AlphaNovo only, all strategies)
# ---------------------------------------------------------------------------


def plot_combined_calibration_curve(
    bundles: list[DatasetBundle],
    n_bins: int = 15,
) -> plt.Figure:
    """Combined A2: reliability diagram for AlphaNovo, all strategies."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        df = data.alphanovo
        best_strat = b.best_strategies.get("AlphaNovo")

        subset = df[df["has_search_result"]].copy()
        labels = subset["matches_search_result"].astype(int).values
        if len(labels) == 0 or labels.sum() == 0:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            continue

        # Perfect calibration diagonal.
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=0.8, label="Perfect")

        for strat_key, cal_col in STRATEGIES.items():
            if cal_col not in subset.columns:
                continue
            scores = subset[cal_col].values
            valid = np.isfinite(scores)
            if valid.sum() < 10:
                continue

            ece = _compute_ece(labels[valid], scores[valid], n_bins=n_bins)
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

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=4.5, loc="upper left")

    _strip_inner_labels(
        axes,
        xlabel="Predicted P(correct)",
        ylabel="Observed fraction correct",
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# A3 — Score Distribution (full, AlphaNovo best strategy)
# ---------------------------------------------------------------------------


def plot_combined_score_distribution(
    bundles: list[DatasetBundle],
    n_bins: int = 50,
) -> plt.Figure:
    """Combined A3: stacked histogram of calibrated scores."""
    fig, axes = _make_grid()
    bins = np.linspace(0, 1, n_bins + 1)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        df = b.data_full.alphanovo
        strat = b.best_strategies.get("AlphaNovo")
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

        unlabeled = scores[~has_search & np.isfinite(scores)]
        match = scores[has_search & matches & np.isfinite(scores)]
        nomatch = scores[has_search & ~matches & np.isfinite(scores)]

        ax.hist(unlabeled, bins=bins, alpha=0.4, color=GRAY_COLOR, label=f"Unlabeled ({len(unlabeled):,})")
        ax.hist(nomatch, bins=bins, alpha=0.6, color=NOMATCH_COLOR, label=f"No match ({len(nomatch):,})")
        ax.hist(match, bins=bins, alpha=0.6, color=MATCH_COLOR, label=f"Match ({len(match):,})")

        ax.set_xlim(0, 1)
        ax.legend(fontsize=4.5, loc="upper center")

    _strip_inner_labels(axes, xlabel="Calibrated P(correct)", ylabel="Count")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# B1 — Precision at Coverage (full, both models, best strategy)
# ---------------------------------------------------------------------------


def plot_combined_precision_at_coverage(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined B1: precision vs coverage for both models."""
    fig, axes = _make_grid()
    thresholds = np.linspace(0, 1, 500)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_full
        best = b.best_strategies

        models: list[tuple[str, pd.DataFrame, str]] = [
            ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
        ]
        if data.alphanovo_rope is not None:
            models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
        if data.instanovo is not None:
            models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

        for model_name, df, model_color in models:
            strat = best.get(model_name)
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
                labeled_above = above & has_search
                n_labeled_above = labeled_above.sum()
                if n_labeled_above > 0:
                    precision = (labeled_above & matches).sum() / n_labeled_above
                else:
                    precision = np.nan
                coverages.append(coverage)
                precisions.append(precision)

            ax.plot(
                coverages,
                precisions,
                color=model_color,
                label=f"{model_name} ({STRATEGY_LABELS[strat]})",
            )

        # Reference lines.
        for ref in (0.90, 0.95):
            ax.axhline(y=ref, color="gray", linestyle="--", alpha=0.3, linewidth=0.6)
            ax.text(
                0.02,
                ref + 0.01,
                f"{ref:.0%}",
                fontsize=4.5,
                color="gray",
                transform=ax.get_yaxis_transform(),
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=4.5, loc="lower left")

    _strip_inner_labels(
        axes,
        xlabel="Coverage (fraction of spectra retained)",
        ylabel="Precision (on labeled spectra)",
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# B2 — Cumulative IDs (full, both models, best strategy)
# ---------------------------------------------------------------------------


def plot_combined_cumulative_ids(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined B2: cumulative IDs above score threshold for both models."""
    fig, axes = _make_grid()
    thresholds = np.linspace(1, 0, 500)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_full
        best = b.best_strategies

        models: list[tuple[str, pd.DataFrame, str]] = [
            ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
        ]
        if data.alphanovo_rope is not None:
            models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
        if data.instanovo is not None:
            models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

        n_search: int | None = None

        for model_name, df, model_color in models:
            strat = best.get(model_name)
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

            ax.plot(
                thresholds,
                total_above,
                color=model_color,
                linestyle="-",
                label=f"{model_name} total",
            )
            ax.plot(
                thresholds,
                matches_above,
                color=model_color,
                linestyle="--",
                label=f"{model_name} search matches",
            )

        if n_search is not None:
            ax.axhline(n_search, color="black", linestyle=":", linewidth=0.8, label="Search engine")

        ax.set_xlim(1, 0)  # Descending.
        ax.legend(fontsize=4.5, loc="upper right")

    _strip_inner_labels(
        axes,
        xlabel="Calibrated score threshold",
        ylabel="Spectra identified",
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# B3 — FASTA match rate over score threshold
# ---------------------------------------------------------------------------


def plot_combined_fasta_match_rate(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined B3: fraction of predictions mapping to FASTA over score threshold."""
    fig, axes = _make_grid()
    thresholds = np.linspace(1, 0, 500)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_full
        best = b.best_strategies

        models: list[tuple[str, pd.DataFrame, str]] = [
            ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
        ]
        if data.alphanovo_rope is not None:
            models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
        if data.instanovo is not None:
            models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

        any_plotted = False
        for model_name, df, model_color in models:
            strat = best.get(model_name)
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

        if any_plotted:
            ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, label="Search engine")

        ax.set_xlim(1, 0)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=4.5, loc="lower right")

    _strip_inner_labels(
        axes,
        xlabel="Calibrated score threshold",
        ylabel="FASTA match rate",
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# C1 — Strategy Comparison: PR curves, AlphaNovo, all strategies (deleaked)
# ---------------------------------------------------------------------------


def plot_combined_strategy_comparison(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined C1: precision-recall for AlphaNovo with all 4 strategies."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        df = data.alphanovo
        best_strat = b.best_strategies.get("AlphaNovo")

        subset = df[df["has_search_result"]].copy()
        labels = subset["matches_search_result"].astype(int).values
        if len(labels) == 0 or labels.sum() == 0:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            continue

        # Raw score baseline.
        raw_scores = subset["raw_score"].values
        ap_raw = average_precision_score(labels, raw_scores)
        prec_raw, rec_raw, _ = precision_recall_curve(labels, raw_scores)
        ax.plot(
            rec_raw,
            prec_raw,
            color="gray",
            linestyle=":",
            alpha=0.5,
            label=f"Raw (AP={ap_raw:.3f})",
        )

        # All 4 calibration strategies.
        for strat_key, cal_col in STRATEGIES.items():
            if cal_col not in subset.columns:
                continue
            scores = subset[cal_col].values
            valid = np.isfinite(scores)
            if valid.sum() < 10:
                continue

            prec, rec, _ = precision_recall_curve(labels[valid], scores[valid])
            ap = average_precision_score(labels[valid], scores[valid])
            is_best = strat_key == best_strat
            ax.plot(
                rec,
                prec,
                color=STRATEGY_COLORS[strat_key],
                linestyle=STRATEGY_LINESTYLES[strat_key],
                linewidth=1.4 if is_best else 0.8,
                label=f"{STRATEGY_LABELS[strat_key]} (AP={ap:.3f})" + (" \u2605" if is_best else ""),
            )

        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=4.5, loc="lower left")

    _strip_inner_labels(axes, xlabel="Recall", ylabel="Precision")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# C2 — Model Comparison: PR curves, fixed TabPFN-Prosit strategy (deleaked)
# ---------------------------------------------------------------------------

FIXED_STRATEGY = "tabpfn_prosit"


def plot_combined_model_comparison(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined C2: AlphaNovo vs InstaNovo, both using TabPFN-Prosit."""
    fig, axes = _make_grid()
    cal_col = STRATEGIES[FIXED_STRATEGY]

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked

        models: list[tuple[str, pd.DataFrame, str]] = [
            ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
        ]
        if data.alphanovo_rope is not None:
            models.append(("AlphaNovo RoPE", data.alphanovo_rope, ROPE_COLOR))
        if data.instanovo is not None:
            models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

        for model_name, df, model_color in models:
            subset = df[df["has_search_result"]].copy()
            labels = subset["matches_search_result"].astype(int).values
            if len(labels) == 0 or labels.sum() == 0:
                continue

            # Raw score baseline (dotted).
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

            # TabPFN-Prosit calibrated score.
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

        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=4.5, loc="lower left")

    _strip_inner_labels(axes, xlabel="Recall", ylabel="Precision")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# D1 — Q-value Profile (deleaked, one panel per model per dataset)
# ---------------------------------------------------------------------------


def plot_combined_qvalue_profile(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined D1: non-parametric vs ground-truth q-values across datasets."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        best = b.best_strategies
        models = _build_model_list(data)

        for model_name, df, model_color in models:
            strat = best.get(model_name)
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

            scores_v = scores[valid]
            order = np.argsort(-scores_v)
            qvals_np = compute_nonparametric_qvalues(scores_v)[order]
            qvals_gt = compute_groundtruth_fdr(scores_v, has_label[valid], is_correct[valid])[order]

            ranks = np.arange(1, len(scores_v) + 1)
            ax.plot(ranks, qvals_np, color=model_color, linestyle="-", linewidth=1.0, label=f"{model_name} NP")
            gt_valid = np.isfinite(qvals_gt)
            ax.plot(
                ranks[gt_valid],
                qvals_gt[gt_valid],
                color=model_color,
                linestyle="--",
                linewidth=0.8,
                alpha=0.7,
                label=f"{model_name} GT",
            )

        ax.set_ylim(0, 0.3)
        ax.legend(fontsize=4, loc="upper left")

    _strip_inner_labels(axes, xlabel="PSMs accepted", ylabel="q-value")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# D2 — FDR and PEP Profile (deleaked)
# ---------------------------------------------------------------------------


def plot_combined_fdr_pep_profile(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined D2: FDR and PEP profiles across datasets."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        best = b.best_strategies
        models = _build_model_list(data)

        for model_name, df, model_color in models:
            strat = best.get(model_name)
            if strat is None:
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
            ax.plot(ranks, fdr_sorted, color=model_color, linestyle="-", linewidth=1.0, label=f"{model_name} FDR")
            ax.plot(
                ranks,
                pep_sorted,
                color=model_color,
                linestyle="--",
                linewidth=0.8,
                alpha=0.6,
                label=f"{model_name} PEP",
            )

        ax.set_ylim(0, 0.3)
        ax.legend(fontsize=4, loc="upper left")

    _strip_inner_labels(axes, xlabel="PSMs accepted", ylabel="FDR / PEP")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# D3 — FDR Estimation Comparison (deleaked)
# ---------------------------------------------------------------------------


def plot_combined_fdr_estimation_comparison(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined D3: three FDR estimation approaches across datasets."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        best = b.best_strategies
        models = _build_model_list(data)

        for model_name, df, model_color in models:
            strat = best.get(model_name)
            if strat is None:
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

            # (a) Non-parametric from calibrated
            sc = scores_cal[valid_cal]
            order_a = np.argsort(-sc)
            qvals_a = compute_nonparametric_qvalues(sc)[order_a]
            ranks_a = np.arange(1, len(sc) + 1)
            ax.plot(ranks_a, qvals_a, color=model_color, linestyle="-", linewidth=1.0, label=f"{model_name} NP")

            # (b) DB-grounded on calibrated
            gt_cal = compute_groundtruth_fdr(sc, has_label[valid_cal], is_correct[valid_cal])[order_a]
            gt_cal_valid = np.isfinite(gt_cal)
            ax.plot(
                ranks_a[gt_cal_valid],
                gt_cal[gt_cal_valid],
                color=model_color,
                linestyle="--",
                linewidth=0.8,
                alpha=0.7,
                label=f"{model_name} DB-cal",
            )

            # (c) DB-grounded on raw
            sr = scores_raw[valid_raw]
            order_c = np.argsort(-sr)
            gt_raw = compute_groundtruth_fdr(sr, has_label[valid_raw], is_correct[valid_raw])[order_c]
            gt_raw_valid = np.isfinite(gt_raw)
            ranks_c = np.arange(1, len(sr) + 1)
            ax.plot(
                ranks_c[gt_raw_valid],
                gt_raw[gt_raw_valid],
                color=model_color,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
                label=f"{model_name} DB-raw",
            )

        ax.set_ylim(0, 0.3)
        ax.legend(fontsize=3.5, loc="upper left")

    _strip_inner_labels(axes, xlabel="PSMs accepted", ylabel="FDR")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# D4 — PSM Recovery at FDR Thresholds (deleaked)
# ---------------------------------------------------------------------------


def plot_combined_psm_recovery_at_fdr(bundles: list[DatasetBundle]) -> plt.Figure:
    """Combined D4: correct PSMs recovered at FDR thresholds across datasets."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        best = b.best_strategies
        models = _build_model_list(data)

        model_counts: list[tuple[str, str, dict[float, int]]] = []
        for model_name, df, model_color in models:
            strat = best.get(model_name)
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

        if not model_counts:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            continue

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
                    ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:,}", ha="center", va="bottom", fontsize=4)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{t:.0%}" for t in FDR_THRESHOLDS])
        ax.legend(fontsize=4, loc="upper left")

    _strip_inner_labels(axes, xlabel="FDR threshold", ylabel="Correct PSMs")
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


def plot_combined_coverage_distribution(
    bundles: list[DatasetBundle],
    feature_col: str,
    feature_label: str,
    n_bins: int = 50,
) -> plt.Figure:
    """Distribution of a coverage feature per de novo method across datasets."""
    fig, axes = _make_grid()
    bins = np.linspace(0, 1, n_bins + 1)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_full
        models = _build_model_list(data)

        for model_name, df, model_color in models:
            scores, valid = _get_feature_scores(df, feature_col)
            if valid.sum() < 10:
                continue
            vals = scores[valid]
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

        ax.set_xlim(0, 1)
        ax.set_yscale("log")
        ax.legend(fontsize=4.5, loc="upper right")

    _strip_inner_labels(axes, xlabel=feature_label, ylabel="Count")
    fig.suptitle(f"Distribution of {feature_label}", fontsize=8, y=1.01)
    fig.tight_layout()
    return fig


def plot_combined_precision_recall_by_feature(
    bundles: list[DatasetBundle],
    feature_col: str,
    feature_label: str,
) -> plt.Figure:
    """Precision-recall using a raw feature as the ranking score."""
    fig, axes = _make_grid()

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_deleaked
        models = _build_model_list(data)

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

        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=4.5, loc="lower left")

    _strip_inner_labels(axes, xlabel="Recall", ylabel="Precision")
    fig.suptitle(f"Ranked by {feature_label}", fontsize=8, y=1.01)
    fig.tight_layout()
    return fig


def plot_combined_precision_at_coverage_by_feature(
    bundles: list[DatasetBundle],
    feature_col: str,
    feature_label: str,
) -> plt.Figure:
    """Precision at coverage using a raw feature as the threshold score."""
    fig, axes = _make_grid()
    thresholds = np.linspace(0, 1, 500)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_full
        models = _build_model_list(data)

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
            ax.text(0.02, ref + 0.01, f"{ref:.0%}", fontsize=4.5, color="gray", transform=ax.get_yaxis_transform())

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=4.5, loc="lower left")

    _strip_inner_labels(
        axes,
        xlabel=f"Coverage (ranked by {feature_label.lower()})",
        ylabel="Precision (on labeled spectra)",
    )
    fig.suptitle(f"Ranked by {feature_label}", fontsize=8, y=1.01)
    fig.tight_layout()
    return fig


def plot_combined_cumulative_ids_by_feature(
    bundles: list[DatasetBundle],
    feature_col: str,
    feature_label: str,
) -> plt.Figure:
    """Cumulative IDs using a raw feature as the threshold score."""
    fig, axes = _make_grid()
    thresholds = np.linspace(1, 0, 500)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_full
        models = _build_model_list(data)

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

        ax.set_xlim(1, 0)
        ax.legend(fontsize=4.5, loc="upper right")

    _strip_inner_labels(
        axes,
        xlabel=f"{feature_label} threshold",
        ylabel="Spectra identified",
    )
    fig.suptitle(f"Ranked by {feature_label}", fontsize=8, y=1.01)
    fig.tight_layout()
    return fig


def plot_combined_fasta_match_rate_by_feature(
    bundles: list[DatasetBundle],
    feature_col: str,
    feature_label: str,
) -> plt.Figure:
    """FASTA match rate using a raw feature as the threshold score."""
    fig, axes = _make_grid()
    thresholds = np.linspace(1, 0, 500)

    for ax, b in zip(axes, bundles):
        _panel_title(ax, b.short_name)
        data = b.data_full
        models = _build_model_list(data)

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

        if any_plotted:
            ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, label="Search engine")

        ax.set_xlim(1, 0)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=4.5, loc="lower right")

    _strip_inner_labels(
        axes,
        xlabel=f"{feature_label} threshold",
        ylabel="FASTA match rate",
    )
    fig.suptitle(f"Ranked by {feature_label}", fontsize=8, y=1.01)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


app = typer.Typer(help="Combined multi-dataset panel figures.")


@app.command()
def main(
    alphanovo_key: Annotated[
        str,
        typer.Option("--alphanovo-key", help="Model key for AlphaNovo data (e.g. alphanovo_rope)"),
    ] = "alphanovo",
    output_dir: Annotated[
        str | None,
        typer.Option("--output-dir", help="Override output directory path"),
    ] = None,
) -> None:
    """Load all datasets and generate the combined panel figures."""
    setup_plot_style()
    out = Path(output_dir) if output_dir else OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading all datasets (alphanovo_key={alphanovo_key})...")
    bundles = _load_all_datasets(alphanovo_key=alphanovo_key)

    logger.info("Generating A1: combined precision-recall...")
    fig = plot_combined_precision_recall(bundles)
    save_figure(fig, out / "A1_precision_recall.pdf", "A1: combined precision-recall")

    logger.info("Generating A2: combined calibration curve...")
    fig = plot_combined_calibration_curve(bundles)
    save_figure(fig, out / "A2_calibration_curve.pdf", "A2: combined calibration curve")

    logger.info("Generating A3: combined score distribution...")
    fig = plot_combined_score_distribution(bundles)
    save_figure(fig, out / "A3_score_distribution.pdf", "A3: combined score distribution")

    logger.info("Generating B1: combined precision at coverage...")
    fig = plot_combined_precision_at_coverage(bundles)
    save_figure(fig, out / "B1_precision_at_coverage.pdf", "B1: combined precision at coverage")

    logger.info("Generating B2: combined cumulative IDs...")
    fig = plot_combined_cumulative_ids(bundles)
    save_figure(fig, out / "B2_cumulative_ids.pdf", "B2: combined cumulative IDs")

    logger.info("Generating B3: combined FASTA match rate...")
    fig = plot_combined_fasta_match_rate(bundles)
    save_figure(fig, out / "B3_fasta_match_rate.pdf", "B3: combined FASTA match rate")

    logger.info("Generating C1: strategy comparison (AlphaNovo, all strategies)...")
    fig = plot_combined_strategy_comparison(bundles)
    save_figure(fig, out / "C1_strategy_comparison.pdf", "C1: strategy comparison")

    logger.info("Generating C2: model comparison (TabPFN-Prosit fixed)...")
    fig = plot_combined_model_comparison(bundles)
    save_figure(fig, out / "C2_model_comparison.pdf", "C2: model comparison")

    logger.info("Generating D1: combined q-value profile...")
    fig = plot_combined_qvalue_profile(bundles)
    save_figure(fig, out / "D1_qvalue_profile.pdf", "D1: combined q-value profile")

    logger.info("Generating D2: combined FDR/PEP profile...")
    fig = plot_combined_fdr_pep_profile(bundles)
    save_figure(fig, out / "D2_fdr_pep_profile.pdf", "D2: combined FDR/PEP profile")

    logger.info("Generating D3: combined FDR estimation comparison...")
    fig = plot_combined_fdr_estimation_comparison(bundles)
    save_figure(fig, out / "D3_fdr_estimation_comparison.pdf", "D3: combined FDR estimation comparison")

    logger.info("Generating D4: combined PSM recovery at FDR thresholds...")
    fig = plot_combined_psm_recovery_at_fdr(bundles)
    save_figure(fig, out / "D4_psm_recovery_at_fdr.pdf", "D4: combined PSM recovery at FDR")

    for feature_col, feature_label in FEATURE_RANKINGS:
        tag = feature_col  # e.g. "ion_match_rate", "intensity_fraction"

        logger.info(f"Generating E: {feature_label} distribution...")
        fig = plot_combined_coverage_distribution(bundles, feature_col, feature_label)
        save_figure(fig, out / f"E_distribution_{tag}.pdf", f"E: {feature_label} distribution")

        logger.info(f"Generating E: precision-recall ranked by {feature_label}...")
        fig = plot_combined_precision_recall_by_feature(bundles, feature_col, feature_label)
        save_figure(fig, out / f"E_precision_recall_{tag}.pdf", f"E: PR ranked by {feature_label}")

        logger.info(f"Generating E: precision at coverage ranked by {feature_label}...")
        fig = plot_combined_precision_at_coverage_by_feature(bundles, feature_col, feature_label)
        save_figure(fig, out / f"E_precision_at_coverage_{tag}.pdf", f"E: precision@cov by {feature_label}")

        logger.info(f"Generating E: cumulative IDs ranked by {feature_label}...")
        fig = plot_combined_cumulative_ids_by_feature(bundles, feature_col, feature_label)
        save_figure(fig, out / f"E_cumulative_ids_{tag}.pdf", f"E: cum. IDs by {feature_label}")

        logger.info(f"Generating E: FASTA match rate ranked by {feature_label}...")
        fig = plot_combined_fasta_match_rate_by_feature(bundles, feature_col, feature_label)
        save_figure(fig, out / f"E_fasta_match_rate_{tag}.pdf", f"E: FASTA match by {feature_label}")

    logger.info(f"All combined figures saved to {out}")


if __name__ == "__main__":
    app()
