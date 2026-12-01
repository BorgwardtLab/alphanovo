"""Relate current PTM performance to the producing checkpoint's training census."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.ticker import LogFormatter, PercentFormatter

from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.baselines import BASELINE_COLORS, BASELINE_MARKERS, MODEL_DISPLAY
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.layout import save_artwork
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.ptm_holdout_panels import DEFAULT_MIN_PSMS, HEAD_TO_HEAD, load_panel_data
from experiments.benchmark.registry import DEFAULT_RUNTAG

# Adapted from alphanovo_baselines.ptm_support_performance's relationship join and
# descriptive rank statistics, using current public products and shared styling:
# https://github.com/BorgwardtLab/alphanovo_baselines/blob/eb6fdf7a570c2458120fa94ab17eb84cebb3822c/integration/experiments/benchmark/ptm_support_performance.py
SUPPORT_DIMENSIONS = (
    ("training_psms", "Training PSMs containing modification"),
    ("training_unique_sequences", "Unique training backbones containing modification"),
)
RELATIONSHIP_HEIGHT_IN = 1.8


def _join_training_support(performance: pd.DataFrame, training_support: Path) -> pd.DataFrame:
    support = pd.read_csv(training_support)
    columns = ["stratum", "training_psms", "training_unique_sequences"]
    if support.stratum.duplicated().any():
        raise ValueError("training census repeats a modification stratum")
    data = performance.merge(support[columns], on="stratum", how="left", validate="one_to_one")
    counts = data[columns[1:]].to_numpy(dtype=float)
    if not (np.isfinite(counts) & (counts > 0) & (counts == np.floor(counts))).all():
        raise ValueError("each displayed stratum requires positive integral training PSM and backbone counts")
    assert (data.training_unique_sequences <= data.training_psms).all()
    assert not data.empty
    assert data.value.between(0, 1).all()
    data[columns[1:]] = counts.astype(np.int64)
    data["family"] = np.where(data.modification.isin(HEAD_TO_HEAD), "head_to_head", "capability")
    return data.sort_values(["training_psms", "training_unique_sequences", "stratum"]).reset_index(drop=True)


def _correlation_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Describe rank association without treating overlapping strata as independent."""
    return pd.DataFrame(
        [
            {
                "predictor": predictor,
                "n_modifications": len(data),
                "spearman_rho": float(data[predictor].rank().corr(data.value.rank())),
                "inference_status": "descriptive_only_overlapping_strata",
                "estimand": "psm_weighted_per_stratum_performance",
            }
            for predictor, _ in SUPPORT_DIMENSIONS
        ]
    )


def _draw_relationships(data: pd.DataFrame, statistics: pd.DataFrame, model: str) -> plt.Figure:
    width_in = plot_settings.preset_sizes["double"] / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(width_in, RELATIONSHIP_HEIGHT_IN), sharey=True)
    indexed = statistics.set_index("predictor")
    for ax, (column, xlabel) in zip(axes, SUPPORT_DIMENSIONS, strict=True):
        ax.scatter(
            data[column],
            data.value,
            s=plot_settings.marker_areas["large"],
            color=BASELINE_COLORS[model],
            marker=BASELINE_MARKERS[model],
            edgecolors="none",
            label=MODEL_DISPLAY[model],
            zorder=2,
        )
        ax.set_title(rf"Spearman $\rho$ = {indexed.loc[column, 'spearman_rho']:.3f}")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(LogFormatter(base=10, labelOnlyBase=True))
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_ylabel("Peptide recall\n(all reference PSMs)")
    axes[0].legend(loc="upper left", frameon=False, borderpad=plot_settings.legend["borderpad"])
    fig.tight_layout(pad=0.3, w_pad=1)
    validate_stroke_widths(fig)
    return fig


def render(
    prepared_root: Path,
    training_support: Path,
    out_dir: Path = Path("outputs/benchmark/figures/ptm_support_performance"),
    model: str = "AlphaNovo",
    min_psms: int = DEFAULT_MIN_PSMS,
) -> None:
    """Save current peptide-recall relationships and descriptive statistics.

    Parameters
    ----------
    prepared_root : pathlib.Path
        Prepared PTM inputs containing their current stratum manifest.
    training_support : pathlib.Path
        Explicit training PSM/backbone census for the producing checkpoint.
    out_dir : pathlib.Path, optional
        Destination for relationship data, statistics, editable PDF and PNG.
    model : str, optional
        Canonical model identity in those products.
    min_psms : int, optional
        Reference PSM display floor shared with the PTM figure.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(out_dir / "render.log")
    apply_panel_style()
    frame, _ = load_panel_data(DEFAULT_RUNTAG, prepared_root, min_psms)
    columns = [
        "stratum",
        "modification",
        "value",
        "psms_emitted",
        "n_backbones",
        "resampling_unit",
        "interval_status",
        "estimand",
        "pep_recall_backbone_balanced",
        "pep_precision_backbone_balanced",
    ]
    performance = frame.loc[frame.model.eq(model) & frame.short_metric.eq("pep_recall"), columns]
    data = _join_training_support(performance, training_support)
    statistics = _correlation_tests(data)
    stem = f"ptm_training_support_performance_{model}_pep_recall"
    data.to_csv(out_dir / f"{stem}.csv", index=False)
    statistics.to_csv(out_dir / f"{stem}_statistics.csv", index=False)
    figure = _draw_relationships(data, statistics, model)
    save_artwork(figure, out_dir / f"{stem}_relationships.pdf")
    plt.close(figure)
    logger.info("Saved relationships for {} modification strata and {}", len(data), MODEL_DISPLAY[model])


if __name__ == "__main__":
    typer.run(render)
