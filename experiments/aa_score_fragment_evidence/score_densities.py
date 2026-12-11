"""Score densities and calibration of the per-residue probabilities, laid out like the peptide-level figure.

One column per digest regime of the Figure 2 benchmark. The first two rows count the right and the wrong residues
of labelled first candidates per score bin, for the generating decoder's token probability and for the head's
residue probability; the score axis is linear from 0 to 1 in bins of 0.02.
The third row draws the calibration of both scores: the residues of a regime are cut into score bins of equal
width (0.1), and each bin is drawn at its mean score against its share of right residues. Counts and shares carry
95% intervals from resampling spectra within each species; a fourth row repeats the calibration for scores from
0.9 in bins of 0.01, where most residues lie (``histogram_intervals``, ``calibration_bins``).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import BLUE, INK, MUTED, ORANGE
from alphanovo.utils.figures.defaults import MIN_FONT_PT, plot_settings
from alphanovo.utils.figures.figure import apply_panel_style, create_figure
from alphanovo.utils.figures.units import PT_PER_MM
from alphanovo.utils.prediction_speclib_writer import SPECTRUM_IDENTITY
from experiments.aa_score_fragment_evidence.figure_helpers import calibration_bins, histogram_intervals

SCORE_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
BIN_WIDTH = 0.02
FILL_ALPHA = 0.3
INTERVAL_ALPHA = 0.5
INTERVAL_CAP_PT = 1.5
CALIBRATION_EDGES = np.linspace(0.0, 1.0, 11)
ZOOM_EDGES = np.linspace(0.9, 1.0, 11)
ZOOM_TICKS = (0.9, 0.92, 0.94, 0.96, 0.98, 1.0)
ZOOM_FINE_RANGE_MAX = 0.4
SCORE_EDGES = np.linspace(0.0, 1.0, round(1.0 / BIN_WIDTH) + 1)
PAGE_WIDTH_PT = plot_settings.preset_sizes["0.75"] * PT_PER_MM
AXES_HEIGHT_PT = 52.0
EDGE_CLEARANCE_PT = 2.0
HEADER_GAP_PT = 1.0
PANEL_LETTER_LEFT_PT = 2.0
MARKER_SIZE_PT = 1.5
TEXT_SIZE_PT = plot_settings.font_sizes["medium"]
# Score column to its panel tag, legend label, colour, line style and marker.
SCORE_STYLES = {
    "decoder_probability": ("Decoder", "Decoder token probability", MUTED, "--", "h"),
    "aa_score": ("Head", "Head residue probability", BASELINE_COLORS["AlphaNovo"], "-", "o"),
}


def regime_residues(residues: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Labelled first-candidate residues of the spectra ``names`` with a ``spectrum`` code."""
    kept = residues[residues["spectra"].isin(names) & residues["residue_correct"].notna() & residues["beam_rank"].eq(0)]
    return kept.assign(
        residue_correct=kept["residue_correct"].astype(bool),
        spectrum=kept.groupby(["spectra", *SPECTRUM_IDENTITY]).ngroup(),
    )


def draw_histograms(ax: Axes, counts: pd.DataFrame, edges: np.ndarray) -> float:
    """Draw the right, wrong and combined residue counts per score bin with their intervals.

    Returns
    -------
    float
        Highest upper interval bound, for a shared vertical range.
    """
    for name, color in (("right", BLUE), ("wrong", ORANGE)):
        ax.stairs(counts[name], edges, fill=True, color=color, alpha=FILL_ALPHA, linewidth=0, zorder=2)
        ax.stairs(counts[name], edges, color=color, linewidth=plot_settings.linewidths["medium"], zorder=4)
    ax.stairs(counts["all"], edges, color=INK, linewidth=plot_settings.linewidths["small"], zorder=5)
    for name, color in (("right", BLUE), ("wrong", ORANGE), ("all", INK)):
        ax.stairs(
            counts[f"{name}_high"],
            edges,
            baseline=counts[f"{name}_low"],
            fill=True,
            color=color,
            alpha=INTERVAL_ALPHA,
            linewidth=0,
            zorder=3,
        )
    return float(counts["all_high"].max())


def draw_calibration(ax: Axes, bins: pd.DataFrame) -> None:
    """Draw each bin's share of right residues against its mean score with its interval, over the diagonal."""
    ax.plot([0, 1], [0, 1], color=INK, linewidth=plot_settings.linewidths["small"], zorder=2)
    for score, (_, _, color, linestyle, marker) in SCORE_STYLES.items():
        table = bins[bins["score"].eq(score)]
        ax.plot(
            table["mean_score"],
            table["correct_share"],
            color=color,
            linestyle=linestyle,
            linewidth=plot_settings.linewidths["large"],
            marker=marker,
            markersize=MARKER_SIZE_PT,
            clip_on=False,
            zorder=3,
        )
        ax.errorbar(
            table["mean_score"],
            table["correct_share"],
            yerr=[table["correct_share"] - table["low"], table["high"] - table["correct_share"]],
            linestyle="none",
            ecolor=INK,
            elinewidth=plot_settings.linewidths["medium"],
            capsize=INTERVAL_CAP_PT,
            capthick=plot_settings.linewidths["medium"],
            clip_on=False,
            zorder=4,
        )


def histogram_handles() -> list[Patch | Line2D]:
    """Legend handles of the histogram groups."""
    linewidth = plot_settings.linewidths["medium"]
    return [
        Patch(facecolor=mpl.colors.to_rgba(BLUE, FILL_ALPHA), edgecolor=BLUE, linewidth=linewidth, label="Correct"),
        Patch(
            facecolor=mpl.colors.to_rgba(ORANGE, FILL_ALPHA), edgecolor=ORANGE, linewidth=linewidth, label="Incorrect"
        ),
        Line2D([], [], color=INK, linewidth=plot_settings.linewidths["small"], label="All residues"),
    ]


def calibration_handles() -> list[Patch | Line2D]:
    """Legend handles of the diagonal, the two scores and their interval."""
    scores = [
        Line2D(
            [],
            [],
            color=color,
            linestyle=linestyle,
            linewidth=plot_settings.linewidths["large"],
            marker=marker,
            markersize=MARKER_SIZE_PT,
            label=label,
        )
        for _, label, color, linestyle, marker in SCORE_STYLES.values()
    ]
    return [
        Line2D([], [], color=INK, linewidth=plot_settings.linewidths["small"], label="Score = fraction correct"),
        *scores,
        Line2D(
            [],
            [],
            color=INK,
            linestyle="none",
            marker="|",
            markersize=TEXT_SIZE_PT,
            markeredgewidth=plot_settings.linewidths["medium"],
            label="95% interval",
        ),
    ]


def draw_legend(fig: Figure, handles: Sequence[Patch | Line2D]) -> Legend:
    """Draw one row of legend entries, to be placed under the panels it explains."""
    return fig.legend(
        handles=handles,
        loc="center",
        frameon=False,
        ncol=len(handles),
        fontsize=TEXT_SIZE_PT,
        borderaxespad=0,
        borderpad=0,
        columnspacing=1.0,
        handlelength=1.2,
        handletextpad=0.4,
        labelspacing=0.2,
    )


def height_pt(fig: Figure, artist: Text | Legend) -> float:
    """Drawn height of one artist in points."""
    _, top, _, bottom = layout.extent_pt(fig, [artist])
    return bottom - top


def place(
    fig: Figure,
    axes: Sequence[Axes],
    headers: Sequence[Sequence[Text]],
    legends: Sequence[Legend],
    letters: Sequence[Text],
) -> list[float]:
    """Size the page and place headers, rows, legends and panel letters from the drawn artists, in points.

    The first six axes are the two histogram rows, the next three the calibration row and the last three its
    zoom, both with square panels. ``headers`` holds the lines of every column from the top. Each legend sits
    under the rows it explains.
    """
    line_heights = [max(height_pt(fig, column[line]) for column in headers) for line in range(len(headers[0]))]
    # The first panel letter shares the baseline of the first header line and rises above it by its lead.
    header_top = EDGE_CLEARANCE_PT + layout.letter_lead(fig)
    line_tops = [header_top + sum(line_heights[:line]) + line * HEADER_GAP_PT for line in range(len(line_heights))]
    tick_overhang = max(
        layout.page_size_pt(fig)[1] * (1 - ax.get_position().y1) - layout.extent_pt(fig, [ax.yaxis])[1]
        for ax in axes[:3]
    )
    header_band = line_tops[-1] + line_heights[-1] + HEADER_GAP_PT + max(tick_overhang, 0.0) + EDGE_CLEARANCE_PT
    decorations = [layout.decorations_pt(ax) for ax in axes]
    axes_left = EDGE_CLEARANCE_PT + max(d[0] for d in decorations[0::3])
    column_gap = layout.TILE_GAP_PT + max(d[0] for index, d in enumerate(decorations) if index % 3)
    right = EDGE_CLEARANCE_PT + max(d[2] for d in decorations[2::3])
    width = (PAGE_WIDTH_PT - axes_left - right - 2 * column_gap) / 3
    histogram_bottom = max(d[3] for d in decorations[3:6])
    letter_ascent = layout.line_ascent(fig, plot_settings.panel_label["size"])
    calibration_room, zoom_room = (
        max(letter_ascent, *(d[1] for d in decorations[first : first + 3])) for first in (6, 9)
    )
    calibration_bottom, zoom_bottom = (max(d[3] for d in decorations[first : first + 3]) for first in (6, 9))
    legend_heights = [height_pt(fig, legend) for legend in legends]
    rows_top = (header_band, header_band + AXES_HEIGHT_PT + layout.ROW_GAP_PT)
    histogram_legend_top = rows_top[1] + AXES_HEIGHT_PT + histogram_bottom + layout.LEGEND_GAP_PT
    calibration_top = histogram_legend_top + legend_heights[0] + layout.ROW_GAP_PT + calibration_room
    zoom_top = calibration_top + width + calibration_bottom + layout.ROW_GAP_PT + zoom_room
    calibration_legend_top = zoom_top + width + zoom_bottom + layout.LEGEND_GAP_PT
    height = calibration_legend_top + legend_heights[1] + EDGE_CLEARANCE_PT
    fig.set_size_inches(PAGE_WIDTH_PT / 72, height / 72)
    lefts = [axes_left + column * (width + column_gap) for column in range(3)]
    for index, ax in enumerate(axes[:6]):
        row, column = divmod(index, 3)
        ax.set_position(layout.page_rect(fig, lefts[column], rows_top[row], width, AXES_HEIGHT_PT))
    for left, ax, zoom, column in zip(lefts, axes[6:9], axes[9:], headers, strict=True):
        ax.set_position(layout.page_rect(fig, left, calibration_top, width, width))
        zoom.set_position(layout.page_rect(fig, left, zoom_top, width, width))
        for text, top in zip(column, line_tops, strict=True):
            text.set_position(layout.page_point(fig, left + width / 2, top))
    for legend, top, legend_height in zip(
        legends, (histogram_legend_top, calibration_legend_top), legend_heights, strict=True
    ):
        legend.set_bbox_to_anchor(
            layout.page_point(fig, PAGE_WIDTH_PT / 2, top + legend_height / 2), transform=fig.transFigure
        )
    letter_baselines = (header_top + layout.line_ascent(fig, TEXT_SIZE_PT), calibration_top, zoom_top)
    for letter, baseline in zip(letters, letter_baselines, strict=True):
        letter.set_position(layout.page_point(fig, PANEL_LETTER_LEFT_PT, baseline))
    return [height, axes_left, column_gap, right, width, header_band, calibration_top, zoom_top, *legend_heights]


def count_label(value: float, _: int) -> str:
    """Tick label of a residue count, in thousands from 1,000."""
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


def draw_header(fig: Figure, regime: dict[str, Any], group: pd.DataFrame) -> list[Text]:
    """Write a column's regime, species and counting-unit lines, to be placed above its panels."""
    counts = f"N = {len(group):,} residues of {group['spectrum'].nunique():,} PSMs"
    lines = (
        (regime["title"], TEXT_SIZE_PT, "normal"),
        (regime["species"], MIN_FONT_PT, "italic"),
        (counts, TEXT_SIZE_PT, "normal"),
    )
    return [
        fig.text(0.5, 0.5, text, ha="center", va="top", fontsize=size, fontstyle=style) for text, size, style in lines
    ]


def draw_figure(
    groups: Sequence[pd.DataFrame],
    regimes: Sequence[dict[str, Any]],
    histograms: pd.DataFrame,
    calibration: pd.DataFrame,
    zoom: pd.DataFrame,
) -> Figure:
    """Draw the histograms, calibration curves and their zoom for both scores under the regime headers."""
    fig, axm = create_figure(nrows=4, ncols=3, figsize=(PAGE_WIDTH_PT / 72.0, 12 * AXES_HEIGHT_PT / 72.0))
    fig.set_layout_engine(None)
    axes = [axm.next() for _ in range(12)]
    # The zoom panels share a vertical range that holds every interval, in tick steps of 0.05 or, for a range
    # above 0.4, of 0.1.
    lowest = zoom["low"].min()
    zoom_step = 0.05 if 1.0 - lowest <= ZOOM_FINE_RANGE_MAX else 0.1
    zoom_floor = np.floor(lowest / zoom_step) * zoom_step
    zoom_ticks = np.linspace(zoom_floor, 1.0, round((1.0 - zoom_floor) / zoom_step) + 1).round(2)
    headers = []
    for index, (regime, group) in enumerate(zip(regimes, groups, strict=True)):
        counts = histograms[histograms["regime"].eq(regime["title"])]
        pair = [axes[index], axes[index + 3]]
        heights = []
        for ax, (score, (tag, *_)) in zip(pair, SCORE_STYLES.items(), strict=True):
            heights.append(draw_histograms(ax, counts[counts["score"].eq(score)], SCORE_EDGES))
            ax.annotate(
                tag,
                xy=(0, 1),
                xycoords="axes fraction",
                xytext=(layout.BAR_LABEL_PAD_PT, 0),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=TEXT_SIZE_PT,
                fontweight="bold",
            )
        for ax in pair:
            ax.set_xlim(0, 1)
            ax.set_ylim(0, max(heights) * 1.05)
            ax.set_xticks(SCORE_TICKS, [f"{tick:g}" for tick in SCORE_TICKS])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.yaxis.set_major_formatter(FuncFormatter(count_label))
            ax.tick_params(axis="y", pad=1)
            ax.grid(alpha=0.2, zorder=0)
        pair[0].tick_params(axis="x", labelbottom=False)
        pair[1].set_xlabel("Score", labelpad=1.0)
        headers.append(draw_header(fig, regime, group))
        ax = axes[index + 6]
        draw_calibration(ax, calibration[calibration["regime"].eq(regime["title"])])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(SCORE_TICKS, [f"{tick:g}" for tick in SCORE_TICKS])
        ax.set_yticks(SCORE_TICKS, [f"{tick:g}" for tick in SCORE_TICKS])
        ax.tick_params(axis="y", pad=1, labelleft=index == 0)
        ax.grid(alpha=0.2, zorder=0)
        ax = axes[index + 9]
        draw_calibration(ax, zoom[zoom["regime"].eq(regime["title"])])
        ax.set_xlim(ZOOM_EDGES[0], 1)
        ax.set_ylim(zoom_floor, 1)
        ax.set_xticks(ZOOM_TICKS, [f"{tick:g}" for tick in ZOOM_TICKS])
        ax.set_yticks(zoom_ticks, [f"{tick:g}" for tick in zoom_ticks])
        ax.tick_params(axis="y", pad=1, labelleft=index == 0)
        ax.grid(alpha=0.2, zorder=0)
    for ax in axes[6:]:
        ax.set_xlabel("Mean score in bin", labelpad=1.0)
    for ax in axes[:6:3]:
        ax.set_ylabel("Residues per bin", labelpad=1.0)
    for ax in axes[6::3]:
        ax.set_ylabel("Correct / residues in bin", labelpad=1.0)
    legends = [draw_legend(fig, histogram_handles()), draw_legend(fig, calibration_handles())]
    letters = [layout.panel_letter(fig, PANEL_LETTER_LEFT_PT, 0.0, letter) for letter in "abc"]
    with mpl.rc_context():
        apply_panel_style()
        layout.settle_layout(fig, lambda: place(fig, axes, headers, legends, letters))
    return fig


def plot_score_densities(residues: pd.DataFrame, regimes: Sequence[dict[str, Any]], figure_dir: Path) -> None:
    """Write ``score_densities`` with the histogram and calibration bins of every regime and score.

    Parameters
    ----------
    residues : pd.DataFrame
        Residues of every spectra name with ``aa_score``, ``decoder_probability`` and ``residue_correct``.
    regimes : sequence of dict
        Figure columns: ``title``, the ``species`` line and the spectra ``names`` each pools.
    figure_dir : Path
        Directory of the figure and its ``score_densities_<table>.csv`` histogram, calibration and zoom tables.
    """
    groups = [regime_residues(residues, regime["names"]) for regime in regimes]
    tables = {"histograms": [], "calibration": [], "calibration_zoom": []}
    for regime, group in zip(regimes, groups, strict=True):
        correct, spectrum, species = (group[column].to_numpy() for column in ("residue_correct", "spectrum", "spectra"))
        for score in SCORE_STYLES:
            values = group[score].to_numpy()
            identity = {"regime": regime["title"], "score": score}
            tables["histograms"].append(
                histogram_intervals(values, correct, spectrum, species, SCORE_EDGES).assign(**identity)
            )
            for name, edges in (("calibration", CALIBRATION_EDGES), ("calibration_zoom", ZOOM_EDGES)):
                tables[name].append(calibration_bins(values, correct, spectrum, species, edges).assign(**identity))
    histograms, calibration, zoom = (pd.concat(parts, ignore_index=True) for parts in tables.values())
    for name, table in zip(tables, (histograms, calibration, zoom), strict=True):
        table.to_csv(figure_dir / f"score_densities_{name}.csv", index=False)
    fig = draw_figure(groups, regimes, histograms, calibration, zoom)
    try:
        with mpl.rc_context({"savefig.transparent": False}):
            layout.save_artwork(fig, figure_dir / "score_densities.pdf")
    finally:
        plt.close(fig)
    logger.info("Wrote {}", figure_dir / "score_densities.png")
