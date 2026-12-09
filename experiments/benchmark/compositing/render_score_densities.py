"""Score densities of correct and incorrect PSMs before and after the confidence head, per Fig. 2 benchmark group.

Both rows rank the same predictions: the top row by the native score of one model, the bottom row by a second model
entry that holds the confidence head's score of those predictions. Each panel draws the PSM counts per score bin of
the correct and the incorrect predictions and of both together, so the two groups add up to the drawn mixture. The
score axis is linear from 0 to 1 in bins of 0.02. Model scores below 0 fall into the first bin.

A third row draws the calibration curve of both rankings: the PSMs of a group are cut into equal-count bins of
ascending score, and each bin is drawn at its mean score against its share of correct PSMs.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.stats import rankdata

from alphanovo.cli.candidate_selection import _calibrated_score_cutoff
from alphanovo.utils.figures import layout
from alphanovo.utils.figures.baselines import (
    BASELINE_COLORS,
    BASELINE_LINESTYLES,
    BASELINE_MARKERS,
    MODEL_ABBREVIATIONS,
    display_models,
)
from alphanovo.utils.figures.colors import BLUE, INK, ORANGE
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style, create_figure
from experiments.benchmark.compositing.benchmark_panels import (
    BENCHMARK_COUNT_GID_PREFIX,
    BENCHMARK_HEADER_GAP_PT,
    BENCHMARK_SPECIES_GID_PREFIX,
    FIGURE_TEXT_SIZE_PT,
    PANEL_LETTER_LEFT_PT,
    PERFORMANCE_MARKER_SIZE_PT,
    align_benchmark_headers,
    draw_benchmark_header,
    gid_texts,
)
from experiments.benchmark.compositing.figure_data import DATASET
from experiments.benchmark.curve_products import load_psm_counts
from experiments.benchmark.gallery_figures import RegimeColumn, regime_columns
from experiments.benchmark.registry import CFG, load_models
from experiments.benchmark.report import load_digest_profile

SCORE_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
BIN_WIDTH = 0.02
FILL_ALPHA = 0.3
PREDICTED_ERROR = 0.05
CALIBRATION_BINS = 10
PAGE_WIDTH_PT = plot_settings.preset_sizes["0.75"] / 25.4 * 72.0
AXES_HEIGHT_PT = 52.0
EDGE_CLEARANCE_PT = 2.0

app = typer.Typer(add_completion=False, help=__doc__)


def area_under_curve(correct: np.ndarray, score: np.ndarray) -> float:
    """Probability that a random correct PSM outscores a random incorrect one, ties counted half.

    Parameters
    ----------
    correct : numpy.ndarray
        Boolean correctness per PSM.
    score : numpy.ndarray
        Score per PSM.

    Returns
    -------
    float
        Area under the receiver operating characteristic curve.

    Example
    -------
    >>> import numpy as np
    >>> from experiments.benchmark.compositing.render_score_densities import area_under_curve
    >>> area_under_curve(np.array([True, False, True, False]), np.array([0.9, 0.1, 0.5, 0.5]))
    0.875
    """
    ranks = rankdata(score)
    n_correct = int(correct.sum())
    n_incorrect = len(correct) - n_correct
    return float((ranks[correct].sum() - n_correct * (n_correct + 1) / 2) / (n_correct * n_incorrect))


def paired_psms(psm_dir: Path, before: str, after: str) -> pd.DataFrame:
    """Join the two rankings of the same predictions on their reference PSM.

    Parameters
    ----------
    psm_dir : pathlib.Path
        Directory with the scorer's ``<model>_five_deleaked.csv`` tables.
    before, after : str
        Models holding the native score and the confidence head score of the same predictions.

    Returns
    -------
    pandas.DataFrame
        One row per reference PSM with ``species``, ``source_file``, ``is_correct``, ``before`` and ``after``.
    """
    key = ["species", "source_file", "source_input_position"]
    columns = [*key, "sequence", "is_correct", "score"]
    tables = [pd.read_csv(psm_dir / f"{model}_{DATASET}.csv", usecols=columns) for model in (before, after)]
    joined = tables[0].merge(tables[1], on=key, suffixes=("_before", "_after"), validate="one_to_one")
    if len(joined) != len(tables[0]) or len(joined) != len(tables[1]):
        raise ValueError("the two rankings do not cover the same reference PSMs")
    if not joined["is_correct_before"].eq(joined["is_correct_after"]).all():
        raise ValueError("the two rankings disagree on correctness")
    if not joined["sequence_before"].fillna("").eq(joined["sequence_after"].fillna("")).all():
        raise ValueError("the two rankings hold different predictions")
    return joined.rename(columns={"is_correct_before": "is_correct", "score_before": "before", "score_after": "after"})[
        ["species", "source_file", "is_correct", "before", "after"]
    ]


def accepted_at_predicted_error(group: pd.DataFrame, ranking: str) -> pd.Series:
    """Mark the PSMs each acquisition accepts while the mean of 1 - score stays at or below ``PREDICTED_ERROR``.

    Parameters
    ----------
    group : pandas.DataFrame
        PSMs of one benchmark group with ``source_file`` and the ranking's score.
    ranking : str
        Score column, read as the probability that the prediction is correct.

    Returns
    -------
    pandas.Series
        Boolean acceptance per PSM, with the cutoff taken separately in every acquisition.
    """
    cutoffs = group.groupby("source_file")[ranking].agg(
        lambda scores: _calibrated_score_cutoff(scores.to_numpy(), PREDICTED_ERROR)
    )
    return group[ranking].ge(group["source_file"].map(cutoffs))


def measure(psms: pd.DataFrame, columns: tuple[RegimeColumn, ...], models: dict[str, str]) -> pd.DataFrame:
    """Count, separation and acceptance at 5% predicted error per benchmark group and ranking.

    Parameters
    ----------
    psms : pandas.DataFrame
        Output of :func:`paired_psms`.
    columns : tuple of RegimeColumn
        Benchmark groups in figure order.
    models : dict
        Ranking (``before``, ``after``) to model.

    Returns
    -------
    pandas.DataFrame
        One row per group and ranking. Histograms and areas under the curve use the PSMs scored by both rankings,
        acceptance counts every reference PSM.
    """
    rows = []
    for column in columns:
        group = psms.loc[psms["species"].isin(column.species)]
        scored = group.dropna(subset=["before", "after"])
        for ranking, model in models.items():
            correct = scored["is_correct"].to_numpy(bool)
            score = scored[ranking].to_numpy()
            selected_by_error = group.loc[accepted_at_predicted_error(group, ranking)]
            rows.append(
                {
                    "regime": column.regime,
                    "species": ";".join(column.species),
                    "ranking": ranking,
                    "model": model,
                    "reference_psms": len(group),
                    "plotted_psms": len(scored),
                    "correct": int(correct.sum()),
                    "incorrect": int((~correct).sum()),
                    "area_under_curve": area_under_curve(correct, score),
                    "median_score_correct": float(np.median(score[correct])),
                    "median_score_incorrect": float(np.median(score[~correct])),
                    "acquisitions": group["source_file"].nunique(),
                    "accepted_at_5_percent_predicted_error": len(selected_by_error),
                    "incorrect_at_5_percent_predicted_error": int((~selected_by_error["is_correct"]).sum()),
                }
            )
    return pd.DataFrame(rows)


def calibration_bins(psms: pd.DataFrame, columns: tuple[RegimeColumn, ...], models: dict[str, str]) -> pd.DataFrame:
    """Mean score and share of correct PSMs in equal-count bins of ascending score, per group and ranking.

    Parameters
    ----------
    psms : pandas.DataFrame
        Output of :func:`paired_psms`.
    columns : tuple of RegimeColumn
        Benchmark groups in figure order.
    models : dict
        Ranking (``before``, ``after``) to model.

    Returns
    -------
    pandas.DataFrame
        One row per group, ranking and bin. Scores below 0 count as 0, as in the histograms.
    """
    rows = []
    for column in columns:
        group = psms.loc[psms["species"].isin(column.species)].dropna(subset=["before", "after"])
        correct = group["is_correct"].to_numpy(bool)
        for ranking, model in models.items():
            score = np.clip(group[ranking].to_numpy(), 0.0, 1.0)
            for index, part in enumerate(np.array_split(np.argsort(score, kind="stable"), CALIBRATION_BINS)):
                rows.append(
                    {
                        "regime": column.regime,
                        "ranking": ranking,
                        "model": model,
                        "bin": index,
                        "psms": len(part),
                        "mean_score": float(score[part].mean()),
                        "correct_share": float(correct[part].mean()),
                    }
                )
    return pd.DataFrame(rows)


def draw_calibration_panel(ax: Axes, bins: pd.DataFrame, displayed: dict[str, str]) -> None:
    """Draw each bin's share of correct PSMs against its mean score for both rankings, over the diagonal."""
    ax.plot(
        [0, 1],
        [0, 1],
        color=INK,
        linewidth=plot_settings.linewidths["small"],
        label="Score = fraction correct",
        zorder=2,
    )
    for model, table in bins.groupby("model", sort=False):
        entry = displayed[model]
        ax.plot(
            table["mean_score"],
            table["correct_share"],
            color=BASELINE_COLORS[entry],
            linestyle=BASELINE_LINESTYLES[entry],
            linewidth=plot_settings.linewidths["large"],
            marker=BASELINE_MARKERS[entry],
            markersize=PERFORMANCE_MARKER_SIZE_PT,
            label=MODEL_ABBREVIATIONS[entry],
            clip_on=False,
            zorder=3,
        )


def draw_panel(ax: Axes, group: pd.DataFrame, ranking: str, edges: np.ndarray) -> float:
    """Draw the correct, incorrect and combined score histograms of one group and ranking.

    Returns
    -------
    float
        Highest bin count, for a shared vertical range.
    """
    position = np.clip(group[ranking].to_numpy(), 0.0, 1.0)
    correct = group["is_correct"].to_numpy(bool)
    counts = {
        name: np.histogram(position[mask], bins=edges)[0]
        for name, mask in (("correct", correct), ("incorrect", ~correct))
    }
    linewidth = plot_settings.linewidths["medium"]
    for name, color in (("correct", BLUE), ("incorrect", ORANGE)):
        ax.stairs(counts[name], edges, fill=True, color=color, alpha=FILL_ALPHA, linewidth=0, zorder=2)
        ax.stairs(counts[name], edges, color=color, linewidth=linewidth, zorder=3)
    total = counts["correct"] + counts["incorrect"]
    ax.stairs(total, edges, color=INK, linewidth=plot_settings.linewidths["small"], zorder=4)
    return float(total.max())


def histogram_handles() -> list[Patch | Line2D]:
    """Return the legend handles of the histogram groups."""
    linewidth = plot_settings.linewidths["medium"]
    return [
        Patch(facecolor=mpl.colors.to_rgba(BLUE, FILL_ALPHA), edgecolor=BLUE, linewidth=linewidth, label="Correct"),
        Patch(
            facecolor=mpl.colors.to_rgba(ORANGE, FILL_ALPHA), edgecolor=ORANGE, linewidth=linewidth, label="Incorrect"
        ),
        Line2D([], [], color=INK, linewidth=plot_settings.linewidths["small"], label="All PSMs"),
    ]


def draw_legend(fig: Figure, handles: Sequence[Patch | Line2D]) -> Legend:
    """Draw one row of legend entries, to be placed under the panels it explains."""
    return fig.legend(
        handles=handles,
        loc="center",
        frameon=False,
        ncol=len(handles),
        fontsize=FIGURE_TEXT_SIZE_PT,
        borderaxespad=0,
        borderpad=0,
        columnspacing=1.0,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.2,
    )


def height_pt(fig: Figure, text: Text) -> float:
    """Return the drawn height of one text in points."""
    _, top, _, bottom = layout.extent_pt(fig, [text])
    return bottom - top


def place(fig: Figure, axes: Sequence[Axes], legends: Sequence[Legend], letters: Sequence[Text]) -> list[float]:
    """Size the page and place header, rows, legends and panel letters from the drawn artists, in points.

    The first six axes are the two histogram rows and the last three the calibration row, whose panels are square.
    Each legend sits under the rows it explains.
    """
    texts = gid_texts(fig)
    header_lines = (
        [ax.title for ax in axes[:3]],
        [texts[f"{BENCHMARK_SPECIES_GID_PREFIX}{index}"] for index in range(3)],
        [texts[f"{BENCHMARK_COUNT_GID_PREFIX}{index}"] for index in range(3)],
    )
    header_block = sum(max(height_pt(fig, text) for text in line) for line in header_lines)
    header_block += 2 * BENCHMARK_HEADER_GAP_PT
    tick_overhang = max(
        layout.page_size_pt(fig)[1] * (1 - ax.get_position().y1) - layout.extent_pt(fig, [ax.yaxis])[1]
        for ax in axes[:3]
    )
    # The first panel letter shares the title baseline and rises above the title by its lead.
    header_margin = max(BENCHMARK_HEADER_GAP_PT + max(tick_overhang, 0.0), EDGE_CLEARANCE_PT + layout.letter_lead(fig))
    header_band = header_block + 2 * header_margin
    decorations = [layout.decorations_pt(ax) for ax in axes]
    axes_left = EDGE_CLEARANCE_PT + max(decorations[index][0] for index in (0, 3, 6))
    column_gap = layout.TILE_GAP_PT + max(decorations[index][0] for index in (1, 2, 4, 5, 7, 8))
    right = EDGE_CLEARANCE_PT + max(decorations[index][2] for index in (2, 5, 8))
    width = (PAGE_WIDTH_PT - axes_left - right - 2 * column_gap) / 3
    histogram_bottom = max(d[3] for d in decorations[3:6])
    letter_ascent = layout.line_ascent(fig, plot_settings.panel_label["size"])
    calibration_room = max(letter_ascent, *(d[1] for d in decorations[6:]))
    calibration_bottom = max(d[3] for d in decorations[6:])
    legend_heights = [bottom - top for _, top, _, bottom in (layout.extent_pt(fig, [legend]) for legend in legends)]
    rows_top = (header_band, header_band + AXES_HEIGHT_PT + layout.ROW_GAP_PT)
    histogram_legend_top = rows_top[1] + AXES_HEIGHT_PT + histogram_bottom + layout.LEGEND_GAP_PT
    calibration_top = histogram_legend_top + legend_heights[0] + layout.ROW_GAP_PT + calibration_room
    calibration_legend_top = calibration_top + width + calibration_bottom + layout.LEGEND_GAP_PT
    height = calibration_legend_top + legend_heights[1] + EDGE_CLEARANCE_PT
    fig.set_size_inches(PAGE_WIDTH_PT / 72, height / 72)
    for index, ax in enumerate(axes[:6]):
        row, column = divmod(index, 3)
        ax.set_position(
            layout.page_rect(fig, axes_left + column * (width + column_gap), rows_top[row], width, AXES_HEIGHT_PT)
        )
    for column, ax in enumerate(axes[6:]):
        ax.set_position(layout.page_rect(fig, axes_left + column * (width + column_gap), calibration_top, width, width))
    for legend, top, legend_height in zip(
        legends, (histogram_legend_top, calibration_legend_top), legend_heights, strict=True
    ):
        legend.set_bbox_to_anchor(
            layout.page_point(fig, PAGE_WIDTH_PT / 2, top + legend_height / 2), transform=fig.transFigure
        )
    align_benchmark_headers(fig, axes[:3])
    letter_baselines = (layout.title_baseline_pt(axes[0]), calibration_top)
    for letter, baseline in zip(letters, letter_baselines, strict=True):
        letter.set_position(layout.page_point(fig, PANEL_LETTER_LEFT_PT, baseline))
    return [
        height,
        axes_left,
        column_gap,
        right,
        width,
        header_band,
        calibration_top,
        *legend_heights,
        *letter_baselines,
    ]


def draw_figure(
    psms: pd.DataFrame,
    metrics: pd.DataFrame,
    calibration: pd.DataFrame,
    columns: tuple[RegimeColumn, ...],
    models: dict[str, str],
) -> Figure:
    """Draw the histograms and calibration curves of the two rankings under the Fig. 2 group headers."""
    fig, axm = create_figure(nrows=3, ncols=3, figsize=(PAGE_WIDTH_PT / 72.0, 8 * AXES_HEIGHT_PT / 72.0))
    fig.set_layout_engine(None)
    axes = [axm.next() for _ in range(9)]
    edges = np.linspace(0.0, 1.0, round(1.0 / BIN_WIDTH) + 1)
    displayed = display_models(models.values())
    for index, column in enumerate(columns):
        group = psms.loc[psms["species"].isin(column.species)].dropna(subset=["before", "after"])
        pair = [axes[index], axes[index + 3]]
        heights = []
        for ax, (ranking, model) in zip(pair, models.items(), strict=True):
            heights.append(draw_panel(ax, group, ranking, edges))
            ax.annotate(
                MODEL_ABBREVIATIONS[displayed[model]],
                xy=(0, 1),
                xycoords="axes fraction",
                xytext=(layout.BAR_LABEL_PAD_PT, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=FIGURE_TEXT_SIZE_PT,
                fontweight="bold",
            )
        for ax in pair:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, max(heights) * 1.05)
            ax.set_xticks(SCORE_TICKS, [f"{tick:g}" for tick in SCORE_TICKS])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value >= 1000 else f"{value:g}")
            )
            ax.tick_params(axis="y", pad=1)
            ax.grid(alpha=0.2, zorder=0)
        pair[0].tick_params(axis="x", labelbottom=False)
        pair[1].set_xlabel("Score", labelpad=1.0)
        total = int(metrics.loc[metrics["regime"].eq(column.regime), "reference_psms"].iloc[0])
        draw_benchmark_header(pair[0], column, total, index)
        ax = axes[index + 6]
        draw_calibration_panel(ax, calibration.loc[calibration["regime"].eq(column.regime)], displayed)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(SCORE_TICKS, [f"{tick:g}" for tick in SCORE_TICKS])
        ax.set_yticks(SCORE_TICKS, [f"{tick:g}" for tick in SCORE_TICKS])
        ax.tick_params(axis="y", pad=1, labelleft=index == 0)
        ax.grid(alpha=0.2, zorder=0)
        ax.set_xlabel("Mean score in bin", labelpad=1.0)
    for ax in axes[:6:3]:
        ax.set_ylabel("PSMs per bin", labelpad=1.0)
    axes[6].set_ylabel("Correct / PSMs in bin", labelpad=1.0)
    legends = [draw_legend(fig, histogram_handles()), draw_legend(fig, axes[6].get_legend_handles_labels()[0])]
    letters = [layout.panel_letter(fig, PANEL_LETTER_LEFT_PT, 0.0, letter) for letter in "ab"]
    with mpl.rc_context():
        apply_panel_style()
        layout.settle_layout(fig, lambda: place(fig, axes, legends, letters))
    return fig


@app.command()
def main(
    before: str = typer.Option(..., help="Model in models.yaml whose native score ranks the top row."),
    after: str = typer.Option(
        ..., help="Model in models.yaml holding the confidence head score of the same predictions."
    ),
    psm_root: Path = typer.Option(..., exists=True, file_okay=False, help="Figure-data directory containing psm/."),
    output_dir: Path = typer.Option(
        Path("outputs/benchmark/score_densities"), file_okay=False, help="Directory for the figure and tables."
    ),
) -> None:
    """Draw the score densities of correct and incorrect PSMs for both rankings."""
    configured = load_models(CFG / "models.yaml")
    missing = {before, after}.difference(configured)
    if missing:
        raise typer.BadParameter(f"{sorted(missing)} are not in {CFG / 'models.yaml'}")
    models = {"before": before, "after": after}
    digest = load_digest_profile(psm_root, DATASET)
    columns = regime_columns(digest, list(load_psm_counts(psm_root, DATASET)))
    psms = paired_psms(psm_root / "psm", before, after)
    metrics = measure(psms, columns, models)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "score_densities.csv", index=False)
    logger.info(f"\n{metrics.to_string(index=False)}")
    calibration = calibration_bins(psms, columns, models)
    calibration.to_csv(output_dir / "calibration_bins.csv", index=False)
    fig = draw_figure(psms, metrics, calibration, columns, models)
    try:
        with mpl.rc_context({"savefig.transparent": False}):
            layout.save_artwork(fig, output_dir / "score_densities.pdf")
    finally:
        plt.close(fig)
    logger.info(f"wrote {output_dir / 'score_densities.pdf'} and its PNG")


if __name__ == "__main__":
    app()
