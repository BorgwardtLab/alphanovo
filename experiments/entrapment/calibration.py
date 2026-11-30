"""Entrapment calibration tiles shared by Figure 3b-e and the DDA supplementary figure.

A tile plots the Wen et al. lower-bound, combined and paired FDP estimates against the
FDR threshold the search was filtered at, on a square axis with the equality diagonal and
the 1 % working point marked. Both figures draw the tile from here so the estimator
colours, dash patterns, annotation placement and axis furniture stay identical.

The curves are means over the target species. Shaded bands are the within-search bootstrap
intervals the sweeps write (:mod:`alphanovo.entrapment.intervals`): they describe how precisely
these searches estimate their mean, not how FDP varies across other target species.
"""

from typing import NamedTuple

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from alphanovo.utils.figures import layout
from alphanovo.utils.figures.colors import BLUE, INK, MUTED, ORANGE, TEAL
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import percent_ticks

ESTIMATOR_STYLE = {
    "combined": (BLUE, "-", "combined"),
    "paired": (TEAL, "--", "paired"),
    "lower_bound": (ORANGE, ":", "lower bound"),
}
CALIBRATION_AXIS_MAX = 2.0
WORKING_LEVEL = 0.01
INTERVAL_ALPHA = 0.15
INTERVAL_REPLICATES = 20_000
CALIBRATION_TILES = (
    ("foreign", ("lower_bound", "combined"), "none"),
    ("shuffled", ("lower_bound", "combined", "paired"), "none"),
    ("foreign", ("lower_bound", "combined"), "accept_list"),
    ("shuffled", ("lower_bound", "combined", "paired"), "accept_list"),
)


def square_percent_axes(ax: plt.Axes) -> None:
    """Square the tile and label both axes in percent from 0 to the calibration maximum."""
    ticks = [0, CALIBRATION_AXIS_MAX / 2, CALIBRATION_AXIS_MAX]
    ax.set_box_aspect(1)
    ax.set_xlim(0, CALIBRATION_AXIS_MAX)
    ax.set_ylim(0, CALIBRATION_AXIS_MAX)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    percent_ticks(ax.xaxis, ax.yaxis)
    ax.set_xlabel("FDR threshold")
    ax.set_ylabel("estimated FDP")


def calibration_tile(  # noqa: PLR0913
    ax: plt.Axes,
    sweep: pd.DataFrame,
    arm: str,
    estimators: list[str],
    evidence_filter: str,
    level_column: str,
    annotation_format: str = ".2f",
    intervals: pd.DataFrame | None = None,
) -> None:
    """Draw the mean estimator curves of one entrapment construction and annotate the 1 % values.

    The annotations list the estimators in the order of :data:`ESTIMATOR_STYLE`, the legend's order.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    sweep : pd.DataFrame
        One row per target, level and evidence filter, with ``arm``, ``target``,
        ``evidence_filter``, ``level_column`` and one column per estimator.
    arm : str
        Entrapment construction, ``"foreign"`` or ``"shuffled"``.
    estimators : list[str]
        Keys of :data:`ESTIMATOR_STYLE` to draw.
    evidence_filter : str
        Value of the ``evidence_filter`` column to plot.
    level_column : str
        Column holding the FDR threshold as a fraction (``q_cut`` for the DIA sweep,
        ``fdr_level`` for the DDA sweep).
    annotation_format : str
        Numeric format for the annotated percentage, allowing small nonzero
        estimates to remain visible.
    intervals : pd.DataFrame, optional
        Interval table of the same sweep from :func:`alphanovo.entrapment.intervals.mean_fdp_intervals`,
        with ``arm``, ``evidence_filter``, ``level_column``, ``estimator``, ``lower``, ``upper``
        and ``status``. When given, shade each interval and annotate its limits at 1 %.

    Example
    -------
    >>> import matplotlib.pyplot as plt
    >>> import pandas as pd
    >>> from experiments.entrapment.calibration import calibration_tile
    >>> sweep = pd.DataFrame(
    ...     {
    ...         "target": ["a", "a", "b", "b"],
    ...         "arm": "foreign",
    ...         "evidence_filter": "none",
    ...         "q_cut": [0.005, 0.01, 0.005, 0.01],
    ...         "combined": [0.4, 0.8, 0.6, 1.2],
    ...     }
    ... )
    >>> fig, ax = plt.subplots()
    >>> calibration_tile(ax, sweep, "foreign", ["combined"], "none", "q_cut")
    >>> [text.get_text() for text in ax.texts]
    ['1.00% at 1%']
    """
    widths = plot_settings.linewidths
    small = plot_settings.font_sizes["small"]
    subset = sweep[(sweep.arm == arm) & (sweep.evidence_filter == evidence_filter)]
    ax.plot(
        [0, CALIBRATION_AXIS_MAX],
        [0, CALIBRATION_AXIS_MAX],
        color=INK,
        linestyle="--",
        linewidth=widths["small"],
        zorder=2,
    )
    ax.axvline(WORKING_LEVEL * 100, color=MUTED, linestyle=":", linewidth=widths["small"], zorder=1)
    labels = {}
    for estimator in estimators:
        color, linestyle, _ = ESTIMATOR_STYLE[estimator]
        mean = subset.groupby(level_column)[estimator].mean()
        working = min(mean.index, key=lambda level: abs(level - WORKING_LEVEL))
        ax.plot(mean.index * 100, mean.values, color=color, linestyle=linestyle, linewidth=widths["large"], zorder=3)
        label = f"{mean.loc[working]:{annotation_format}}%"
        if intervals is not None:
            selected = (
                (intervals.arm == arm)
                & (intervals.evidence_filter == evidence_filter)
                & (intervals.estimator == estimator)
            )
            band = intervals[selected].set_index(level_column).loc[mean.index]
            ax.fill_between(
                mean.index * 100, band.lower, band.upper, color=color, alpha=INTERVAL_ALPHA, linewidth=0, zorder=2
            )
            if band.status.loc[working] == "estimable":
                lower, upper = band.lower.loc[working], band.upper.loc[working]
                label += f" ({lower:{annotation_format}} to {upper:{annotation_format}}%)"
            else:
                label += " (CI unavailable)"
        labels[estimator] = label
    for row, estimator in enumerate(estimator for estimator in ESTIMATOR_STYLE if estimator in labels):
        color = ESTIMATOR_STYLE[estimator][0]
        ax.annotate(
            f"{labels[estimator]} at {WORKING_LEVEL:.0%}",
            (0.15, 0.92 - 0.105 * row),
            xycoords="axes fraction",
            ha="left",
            fontsize=small,
            color=color,
            bbox=None if intervals is None else {"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    square_percent_axes(ax)


def tile_title(arm: str, evidence_filter: str, per_peptide_filter: str, *, wrap: bool = False) -> str:
    """Title of one tile: the entrapment construction, then the per-peptide filter when it applies."""
    title = f"{arm} entrapment"
    if evidence_filter == "accept_list":
        title += "\nper-peptide filter" + ("\n" if wrap else " ") + f"({per_peptide_filter})"
    return title


def estimator_handles() -> list[Line2D]:
    """Legend handles of every estimator in :data:`ESTIMATOR_STYLE`."""
    return [
        Line2D([], [], color=color, linestyle=linestyle, linewidth=plot_settings.linewidths["large"], label=label)
        for color, linestyle, label in ESTIMATOR_STYLE.values()
    ]


def estimator_legend(fig: plt.Figure) -> Legend:
    """One-row figure legend of every estimator in :data:`ESTIMATOR_STYLE`."""
    handles = estimator_handles()
    return fig.legend(handles=handles, ncol=len(handles), loc="center")


class CalibrationGrid(NamedTuple):
    """Placement of the four calibration tiles and their legend, in page points from the top left.

    ``boxes`` lists the tile boxes in reading order as ``(left, top, width, height)``;
    ``letters`` gives the left edge of each tile's panel letter; ``title_lines`` gives the
    top of each tile row's letter line; ``bottom`` is the lower edge of the legend, or of the
    lower tiles' decorations when the grid has no legend row.
    """

    boxes: list[tuple[float, float, float, float]]
    legend_centre: tuple[float, float] | None
    letters: list[float]
    title_lines: tuple[float, ...]
    bottom: float


def calibration_grid(  # noqa: PLR0913
    fig: plt.Figure,
    axes: list[plt.Axes],
    legend: Legend | None,
    left: float,
    top: float,
    width: float,
    height: float | None = None,
) -> CalibrationGrid:
    """Fit the drawn calibration tiles and the estimator legend below them into a block.

    The tiles stay square. The left tiles start where their y-axis labels fit inside
    ``left``, the right tiles end where their tick labels fit inside ``left + width``, and
    the legend, when given, is centred under the tiles. Without ``height`` the tile side fills the width
    with ``layout.TILE_GAP_PT`` between the columns' decorations; with it the side fills the
    height.

    Parameters
    ----------
    fig : plt.Figure
        Figure on a drawn canvas.
    axes : list[plt.Axes]
        Tiles in reading order, with two columns.
    legend : Legend or None
        The estimator legend from :func:`estimator_legend`, or None when the legend sits
        inside a tile and the grid has no legend row.
    left, top : float
        Points from the page's left and top edges to the block.
    width : float
        Width of the block in points.
    height : float, optional
        Height of the block in points, down to the legend's lower edge.

    Returns
    -------
    CalibrationGrid
        Tile boxes, legend centre, letter positions, row letter lines and the block's bottom.
    """
    left_dec, top_dec, right_dec, bottom_dec = zip(*(layout.decorations_pt(ax) for ax in axes), strict=True)
    lead = layout.letter_lead(fig)
    legend_h, legend_gap = 0.0, 0.0
    if legend is not None:
        _, legend_top_edge, _, legend_bottom_edge = layout.extent_pt(fig, [legend])
        legend_h, legend_gap = legend_bottom_edge - legend_top_edge, layout.LEGEND_GAP_PT
    n_rows = len(axes) // 2
    row_top = [max(top_dec[i : i + 2]) for i in range(0, len(axes), 2)]
    row_bottom = [max(bottom_dec[i : i + 2]) for i in range(0, len(axes), 2)]
    left_room, right_room = max(left_dec[::2]), max(right_dec[1::2])
    middle = max(right_dec[::2]) + layout.TILE_GAP_PT + max(left_dec[1::2])
    if height is None:
        side = (width - left_room - middle - right_room) / 2
    else:
        decorations = sum(row_top) + sum(row_bottom) + (n_rows - 1) * layout.ROW_GAP_PT
        side = (height - n_rows * lead - decorations - legend_gap - legend_h) / n_rows
    left_spine = left + left_room
    right_spine = left + width - right_room - side
    boxes, title_lines = [], []
    row_line = top
    for above, below in zip(row_top, row_bottom, strict=True):
        title_lines.append(row_line)
        y = row_line + lead + above
        boxes.extend((x, y, side, side) for x in (left_spine, right_spine))
        row_line = y + side + below + layout.ROW_GAP_PT
    legend_top = row_line - layout.ROW_GAP_PT + legend_gap
    return CalibrationGrid(
        boxes=boxes,
        legend_centre=None if legend is None else ((left_spine + right_spine + side) / 2, legend_top + legend_h / 2),
        letters=[left, right_spine - max(left_dec[1::2])] * n_rows,
        title_lines=tuple(title_lines),
        bottom=legend_top + legend_h,
    )


def place_grid(fig: plt.Figure, axes: list[plt.Axes], legend: Legend, grid: CalibrationGrid) -> None:
    """Move the tiles and the legend to the positions of a :class:`CalibrationGrid`."""
    for ax, box in zip(axes, grid.boxes, strict=True):
        ax.set_position(layout.page_rect(fig, *box))
    legend.set_bbox_to_anchor(layout.page_point(fig, *grid.legend_centre), transform=fig.transFigure)
