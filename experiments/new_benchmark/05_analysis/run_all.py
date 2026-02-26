#!/usr/bin/env python3
"""Benchmark analysis — two-figure architecture with search engine ground truth.

Produces two main figures, two tables, and a README:

1. **Precision-recall** per calibration strategy on deleaked spectra
2. **Recovery** of search engine hits on the full spectrum set (best strategy)

Usage
-----
Run all analyses::

    uv run python experiments/new_benchmark/05_analysis/run_all.py \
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
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from analysis_utils import (  # noqa: E402
    ALPHANOVO_COLOR,
    INSTANOVO_COLOR,
    SINGLE_COL_WIDTH,
    STRATEGIES,
    STRATEGY_LABELS,
    BenchmarkData,
    dataset_paths,
    load_data,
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
    for model_name, df in [("AlphaNovo", data.alphanovo)] + (
        [("InstaNovo", data.instanovo)] if data.instanovo is not None else []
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

        # Step number label.
        if col_idx == 0:
            ax.text(
                0.03,
                0.97,
                "1",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: Recovery of Search Engine Hits (full set, best strategy)
# ---------------------------------------------------------------------------


def plot_search_engine_recovery(
    data: BenchmarkData,
    best_strategies: dict[str, str],
) -> plt.Figure:
    """Step 2 — Recovery of search engine IDs using the best calibration strategy.

    For each calibrated score threshold, computes what fraction of
    search-engine-identified spectra are recovered (the de novo prediction
    matches the search engine sequence AND the calibrated score >= threshold).

    Parameters
    ----------
    data : BenchmarkData
        Loaded benchmark data (full search engine results).
    best_strategies : dict[str, str]
        Mapping ``{model_name: best_strategy_key}`` from
        :func:`select_best_strategy`.

    Returns
    -------
    plt.Figure
        Figure with one panel per model.
    """
    models: list[tuple[str, pd.DataFrame, str]] = [
        ("AlphaNovo", data.alphanovo, ALPHANOVO_COLOR),
    ]
    if data.instanovo is not None:
        models.append(("InstaNovo", data.instanovo, INSTANOVO_COLOR))

    n_cols = len(models)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(SINGLE_COL_WIDTH * n_cols, 2.8),
        squeeze=False,
    )

    thresholds = np.linspace(0, 1, 500)

    for col_idx, (model_name, df, model_color) in enumerate(models):
        ax = axes[0, col_idx]

        search_subset = df[df["has_search_result"]]
        n_denominator = len(search_subset)

        if n_denominator == 0:
            ax.text(
                0.5,
                0.5,
                "No search engine results",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
            ax.set_title(model_name)
            continue

        matches = search_subset["matches_search_result"].values

        # Raw score baseline.
        raw_scores = search_subset["raw_score"].values
        recovery_raw = np.array([(matches & (raw_scores >= t)).sum() / n_denominator for t in thresholds])
        ax.plot(
            thresholds,
            recovery_raw,
            color=model_color,
            linestyle=":",
            alpha=0.5,
            label="Raw",
        )

        # Best calibration strategy.
        strat = best_strategies.get(model_name)
        if strat is not None:
            cal_col = STRATEGIES[strat]
            if cal_col in search_subset.columns:
                scores = search_subset[cal_col].values
                valid = np.isfinite(scores)
                if valid.sum() >= 10:
                    scores_v = scores[valid]
                    matches_v = matches[valid]
                    n_denom_v = valid.sum()

                    recovery = np.array([(matches_v & (scores_v >= t)).sum() / n_denom_v for t in thresholds])
                    ax.plot(
                        thresholds,
                        recovery,
                        color=model_color,
                        linestyle="-",
                        label=STRATEGY_LABELS[strat],
                    )

        # Reference lines.
        for ref in (0.90, 0.95):
            ax.axhline(
                y=ref,
                color="gray",
                linestyle="--",
                alpha=0.3,
                linewidth=0.6,
            )
            ax.text(
                0.98,
                ref + 0.01,
                f"{ref:.0%}",
                fontsize=5,
                color="gray",
                ha="right",
                transform=ax.get_yaxis_transform(),
            )

        ax.set_xlabel("Calibrated score threshold")
        ax.set_ylabel("Recovery of search engine IDs" if col_idx == 0 else "")
        ax.set_title(model_name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=5, loc="lower left")

        # Step number label.
        if col_idx == 0:
            ax.text(
                0.03,
                0.97,
                "2",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=10,
                fontweight="bold",
            )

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
    for model_name, df in [("AlphaNovo", data.alphanovo)] + (
        [("InstaNovo", data.instanovo)] if data.instanovo is not None else []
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
        "| Figure | Description |",
        "|--------|-------------|",
        "| `precision_recall.pdf` | **Step 1** — Precision-recall per calibration strategy (deleaked subset) |",
        "| `search_engine_recovery.pdf` | **Step 2** — Recovery of search engine IDs (full set, best strategy) |",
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

    # --- Figure 1: Precision-recall per strategy (deleaked) ---
    fig = plot_precision_recall(data_deleaked)
    save_figure(fig, out / "precision_recall.pdf", "precision-recall (Step 1, deleaked)")

    # Load de novo predictions with full search engine results (for Figure 2).
    logger.info("Loading de novo predictions with full search engine results...")
    data_full = load_data(dataset=dataset, alphanovo_key=alphanovo_key, search_df=full_search_df)

    # --- Figure 2: Recovery on full set (best strategy only) ---
    fig = plot_search_engine_recovery(data_full, best_strategies)
    save_figure(fig, out / "search_engine_recovery.pdf", "search engine recovery (Step 2, full)")

    # --- Tables (use full data) ---
    tbl = summary_table(data_full)
    save_table(tbl, out / "summary.csv", "Dataset overview (full)")

    tbl = ids_at_thresholds(data_full)
    save_table(tbl, out / "ids_at_thresholds.csv", "IDs at confidence thresholds (full)")

    # --- README ---
    generate_readme(out, data_deleaked, data_full, best_strategies, dataset=dataset)

    logger.info("Analysis complete!")


if __name__ == "__main__":
    app()
