"""Relate per-modification de novo performance to checkpoint-training support.

One row is one modification stratum for one model. The two-dimensional figure shows the
relationships separately; the three-dimensional figure keeps training PSM count, unique training
peptide backbones, and peptide performance in one view.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import LogFormatter
from scipy.stats import spearmanr

from alphanovo.utils.figures.bands import validate_stroke_widths, validate_text_sizes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.labels import compact_count
from alphanovo.utils.figures.layout import POINTS_PER_INCH
from experiments.benchmark.ptm_holdout_panels import (
    DEFAULT_MIN_PSMS,
    HEAD_TO_HEAD,
    METRICS,
    load_panel_data,
)
from experiments.immunopeptidomics.shared.panel_style import (
    DBL_W,
    MODEL_DISPLAY,
    apply_panel_style,
    model_color,
    save_figure_formats,
)

app = typer.Typer(add_completion=False, help=__doc__)

DEFAULT_CELL_ROOT = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083_full"
)
DEFAULT_OUT = Path("outputs/supplementary_figures/ptm_support_performance")
DEFAULT_TRAINING_SUPPORT = DEFAULT_OUT / "ptm_training_support.csv"
RELATIONSHIP_HEIGHT_IN = 2.75
THREE_D_WIDTH_IN = plot_settings.preset_sizes["0.5"] / 25.4
THREE_D_HEIGHT_IN = 3.9
SUPPORT_DIMENSIONS = (
    ("training_psms", "training PSMs containing modification (log scale)"),
    ("training_unique_sequences", "unique training peptide backbones containing modification (log scale)"),
)
SCATTER_AREA_PT2 = 20.0


def _relationship_frame(  # noqa: PLR0913 - metrics source, support census and selection define the join
    runtag: str,
    cell_root: Path,
    training_support: Path,
    model: str,
    metric: str,
    min_psms: int,
) -> pd.DataFrame:
    """Join one model's metric to exact checkpoint-training support per modification."""
    frame, _ = load_panel_data(runtag, cell_root, min_psms)
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {', '.join(METRICS)}")

    performance = frame[(frame.panel_key == model) & (frame.short_metric == metric)][
        ["stratum", "modification", "value", "psms_emitted"]
    ].copy()
    if performance.empty:
        available = ", ".join(sorted(frame.panel_key.unique()))
        raise ValueError(f"no {metric} rows for model {model!r}; available model keys: {available}")
    if performance.stratum.duplicated().any():
        duplicate = performance.loc[performance.stratum.duplicated(), "stratum"].iloc[0]
        raise ValueError(f"multiple {metric} rows for {model!r} and stratum {duplicate!r}")

    support = pd.read_csv(training_support)
    required = {"stratum", "training_psms", "training_unique_sequences"}
    missing_columns = required - set(support.columns)
    if missing_columns:
        raise ValueError(f"{training_support} is missing columns: {', '.join(sorted(missing_columns))}")
    if support.stratum.duplicated().any():
        duplicate = support.loc[support.stratum.duplicated(), "stratum"].iloc[0]
        raise ValueError(f"multiple training-support rows for stratum {duplicate!r}")
    performance = performance.merge(
        support[["stratum", "training_psms", "training_unique_sequences"]],
        on="stratum",
        how="left",
        validate="one_to_one",
    )
    if performance.training_psms.isna().any():
        missing = performance.loc[performance.training_psms.isna(), "stratum"].iloc[0]
        raise ValueError(f"missing checkpoint-training support for {missing!r}")
    performance["training_psms"] = performance.training_psms.astype(np.int64)
    performance["training_unique_sequences"] = performance.training_unique_sequences.astype(np.int64)
    performance["family"] = np.where(performance.modification.isin(HEAD_TO_HEAD), "head_to_head", "capability")
    return performance.sort_values(["training_psms", "training_unique_sequences", "stratum"]).reset_index(drop=True)


def _decade_ticks(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Return log10 positions and compact labels for full decades inside ``values``."""
    if (values <= 0).any():
        raise ValueError("checkpoint-training support must be positive for logarithmic axes")
    first = int(np.ceil(np.log10(values.min())))
    last = int(np.floor(np.log10(values.max())))
    raw = np.power(10.0, np.arange(first, last + 1))
    return np.log10(raw), [compact_count(value) for value in raw]


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Control family-wise error across the support correlations with Holm's method."""
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values, dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(p_values) - rank) * float(p_values[index]))
        adjusted[index] = min(running_max, 1.0)
    return adjusted


def _correlation_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Run two-sided Spearman tests and Holm-correct the support predictors."""
    rows: list[dict[str, int | float | str]] = []
    for predictor, _ in SUPPORT_DIMENSIONS:
        result = spearmanr(data[predictor], data.value, alternative="two-sided")
        if not np.isfinite(result.statistic) or not np.isfinite(result.pvalue):
            raise ValueError(f"Spearman test for {predictor} is undefined")
        rows.append(
            {
                "predictor": predictor,
                "n_modifications": len(data),
                "spearman_rho": float(result.statistic),
                "p_value_two_sided": float(result.pvalue),
                "test": "Spearman rank correlation",
                "alternative": "two-sided",
            }
        )
    tests = pd.DataFrame(rows)
    tests["p_value_holm"] = _holm_adjust(tests.p_value_two_sided.to_numpy())
    tests["multiple_testing_correction"] = "Holm"
    return tests


def _model_handle(model: str) -> Line2D:
    """Return the single-model key used by both relationship figures."""
    return Line2D(
        [],
        [],
        marker="o",
        markersize=np.sqrt(SCATTER_AREA_PT2),
        markeredgewidth=0.0,
        linestyle="none",
        color=model_color(model),
        label=MODEL_DISPLAY.get(model, model),
    )


def _draw_relationships(
    data: pd.DataFrame,
    statistics: pd.DataFrame,
    model: str,
    metric: str,
) -> plt.Figure:
    """Draw performance against training PSM and unique-backbone support side by side."""
    _, ylabel = METRICS[metric]
    fig, axes = plt.subplots(1, 2, figsize=(DBL_W, RELATIONSHIP_HEIGHT_IN), sharey=True)
    indexed_statistics = statistics.set_index("predictor")
    for ax, (column, xlabel) in zip(axes, SUPPORT_DIMENSIONS, strict=True):
        ax.scatter(
            data[column],
            data.value,
            s=SCATTER_AREA_PT2,
            color=model_color(model),
            edgecolors="none",
            alpha=0.95,
            zorder=2,
        )
        test = indexed_statistics.loc[column]
        ax.set_title(f"Spearman $\\rho$ = {test.spearman_rho:.2f}; Holm $P$ = {test.p_value_holm:.1e}")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(LogFormatter(base=10, labelOnlyBase=True))
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.0, 1.0)
        ax.grid(color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)
    axes[0].set_ylabel(ylabel)
    fig.legend(
        [_model_handle(model)],
        [MODEL_DISPLAY.get(model, model)],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        frameon=False,
        borderpad=0.0,
    )
    fig.text(
        0.5,
        0.09,
        "two-sided Spearman tests; Holm correction over two predictors; modification strata overlap",
        ha="center",
        fontsize=plot_settings.font_sizes["small"],
    )
    fig.tight_layout(rect=(0.0, 0.17, 1.0, 1.0))
    return fig


def _draw_three_dimensional(data: pd.DataFrame, model: str, metric: str) -> plt.Figure:
    """Draw training PSMs, unique backbones and performance in one three-dimensional scatter."""
    _, zlabel = METRICS[metric]
    fig = plt.figure(figsize=(THREE_D_WIDTH_IN, THREE_D_HEIGHT_IN))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        np.log10(data.training_psms),
        np.log10(data.training_unique_sequences),
        data.value,
        s=SCATTER_AREA_PT2,
        color=model_color(model),
        edgecolors="none",
        alpha=0.95,
        depthshade=False,
    )
    ax.set_xlabel("training PSMs (log scale)", labelpad=6)
    ax.set_ylabel("unique sequences (log scale)", labelpad=ax.xaxis.labelpad)
    x_ticks, x_labels = _decade_ticks(data.training_psms)
    y_ticks, y_labels = _decade_ticks(data.training_unique_sequences)
    ax.set_xticks(x_ticks, x_labels)
    ax.set_yticks(y_ticks, y_labels)
    ax.set_zlim(0.0, 1.0)
    ax.set_box_aspect((1.35, 1.0, 0.85))
    ax.view_init(elev=24, azim=-56)
    ax.set_position([0.03, 0.15, 0.84, 0.78])
    ax.legend(handles=[_model_handle(model)], loc="upper left", frameon=False, borderpad=0.0)
    metric_label = fig.text(
        0.965,
        0.52,
        zlabel,
        rotation=90,
        ha="center",
        va="center",
        fontsize=plot_settings.axes["label_size"],
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clearance_px = plot_settings.linewidths["large"] * fig.dpi / POINTS_PER_INCH
    text_boxes = [
        text.get_window_extent(renderer) for text in fig.findobj(Text) if text.get_visible() and text.get_text()
    ]
    bottom_px = min(box.y0 for box in text_boxes) - clearance_px
    height_px = max(box.y1 for box in text_boxes) + clearance_px - bottom_px
    axis_box = ax.get_window_extent(renderer).frozen()
    metric_y_px = metric_label.get_position()[1] * fig.bbox.height
    # Compact the measured label bands while preserving physical axes and projection geometry.
    fig.set_figheight(height_px / fig.dpi)
    ax.set_position(
        [
            axis_box.x0 / fig.bbox.width,
            (axis_box.y0 - bottom_px) / height_px,
            axis_box.width / fig.bbox.width,
            axis_box.height / height_px,
        ]
    )
    metric_label.set_y((metric_y_px - bottom_px) / height_px)
    return fig


@app.command()
def render(  # noqa: PLR0913 - run, metrics, support census, selection and destination are independent
    runtag: str = typer.Option("20260628", help="Suite run tag"),
    cell_root: Path = typer.Option(DEFAULT_CELL_ROOT, help="Built PTM cell root"),
    training_support: Path = typer.Option(DEFAULT_TRAINING_SUPPORT, help="Exact checkpoint-training census CSV"),
    model: str = typer.Option("alphanovo", help="Panel-style model key"),
    metric: str = typer.Option("pep_recall", help=f"One of {', '.join(METRICS)}"),
    min_psms: int = typer.Option(DEFAULT_MIN_PSMS, help="Display floor shared with the PTM performance figure"),
    out_dir: Path = typer.Option(DEFAULT_OUT, help="Destination directory"),
) -> None:
    """Write the support table, two-dimensional relationships and three-dimensional scatter."""
    apply_panel_style()
    data = _relationship_frame(runtag, cell_root, training_support, model, metric, min_psms)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ptm_training_support_performance_{model}_{metric}"
    data.to_csv(out_dir / f"{stem}.csv", index=False)
    statistics = _correlation_tests(data)
    statistics_path = out_dir / f"{stem}_statistics.csv"
    statistics.to_csv(statistics_path, index=False)

    relationship_fig = _draw_relationships(data, statistics, model, metric)
    relationship_fig.canvas.draw()
    validate_stroke_widths(relationship_fig)
    validate_text_sizes(list(relationship_fig.findobj(Text)))
    relationship_path = save_figure_formats(
        relationship_fig,
        out_dir,
        f"{stem}_relationships",
        savefig_kwargs={"bbox_inches": relationship_fig.bbox_inches},
    )
    plt.close(relationship_fig)

    three_d_fig = _draw_three_dimensional(data, model, metric)
    three_d_fig.canvas.draw()
    validate_stroke_widths(three_d_fig)
    validate_text_sizes(list(three_d_fig.findobj(Text)))
    three_d_path = save_figure_formats(
        three_d_fig,
        out_dir,
        f"{stem}_3d",
        savefig_kwargs={"bbox_inches": three_d_fig.bbox_inches},
    )
    plt.close(three_d_fig)

    logger.info(
        f"wrote {len(data)} modification strata for {MODEL_DISPLAY.get(model, model)}: "
        f"{relationship_path}, {three_d_path}, {statistics_path}"
    )


if __name__ == "__main__":
    app()
