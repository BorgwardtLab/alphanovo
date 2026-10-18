"""Shared plotting conventions for benchmark publication figures."""

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.baselines import baseline_color
from alphanovo.utils.figures.config import MODEL_MARKERS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import save_figure

MODEL_ORDER = (
    "AlphaNovo",
    "Casanovo",
    "InstaNovo",
    "InstaNovo+",
    "PiPrimeNovo",
    "AdaNovo",
    "PiHelixNovo",
    "PiHelixNovo2",
    "RefineNovo",
    "ContraNovo",
    "ModaNovo",
    "RNoVA",
    "InstaNovo-P",
    "PrimeNovo-PTM",
)
MAIN_FIGURE_EXCLUDED_MODEL_KEYS = frozenset({"instanovo", "pihelixnovo", "helixnovo"})
STATUS_ORDER = ("missing", "not_evaluated", "not_applicable", "partial")

# Atlas geometry, shared by the curve atlases and the regime bar stacks. The axes box --
# where the graphing happens -- is the fixed quantity: every cell in every atlas-style
# figure is ATLAS_CELL_PT, so a curve cell and a bar cell are interchangeable on the page
# and their spines line up when the figures are placed together. Margins and the page are
# derived from it. Measured in points, because a cell that has to match another figure's
# cell is an absolute size, not a fraction of whatever page it landed on.
#
# The width is set by the hardest placement these figures have to survive: a three-column
# regime bar atlas beside a three-column curve atlas, inside Nature's 183 mm measure. Six
# cells and two sets of margins have to fit 518.7 pt, which puts the cell at 67 -- the pair
# then lands at 508 pt, leaving a 3.8 mm gutter. A cell of 80 needs 574 pt and can only be
# placed by scaling, which drags 5 pt type under the 5 pt floor. Height is under no such
# pressure -- the tallest grid is 158 mm against a 170 mm ceiling -- so it stays at 80 and
# the cell is no longer square.
ATLAS_CELL_PT = (67.0, 80.0)
# Both margins are measured from what they hold, at 5 pt type in Arimo. Left: the widest y
# tick label ("100%", 12.9 pt) + tick mark and pad (7.0) + the rotated axis label (5.8) =
# 25.6. Right: the half of the last x tick label that overhangs the spine, 6.4.
ATLAS_LEFT_PT = 26.0
ATLAS_RIGHT_PT = 7.0
# Inner columns carry no y tick labels, but the gap still has to clear adjacent
# percentage tick labels while reading as one shared grid.
ATLAS_XGAP_PT = 12.5
# The row gap holds the next row's title, so it cannot go below one. Grids whose inner rows
# are untitled (the regime composite titles row 0 only) pass ygap_pt to close it up.
ATLAS_YGAP_PT = 32.0
ATLAS_MIN_YGAP_PT = 8.0
ATLAS_TOP_PT = 24.0
ATLAS_BOTTOM_PT = 26.0
ATLAS_LEGEND_ROW_PT = 12.5
ATLAS_LEGEND_GAP_PT = 20.0
ATLAS_TITLE_PAD_PT = 5.0


def atlas_grid_metrics(nrows: int, *, legend_rows: int = 0, extra_bottom_pt: float = 0.0) -> tuple[float, float]:
    """Row gap and cell height for an ``nrows`` grid, both kept under the page ceiling.

    The cell is the fixed quantity everywhere else, but a tall grid has to give somewhere: a
    five-metric stack at the full gap stands 195 mm against Nature's 170 mm, and a figure
    over the ceiling is scaled down at placement, which drags its 5 pt labels under the 5 pt
    floor. The gap goes first -- these stacks carry no titles or tick labels between rows --
    and only when the gap is spent does the cell lose height. Width never changes, so
    columns still line up with every other atlas.

    Parameters
    ----------
    nrows : int
        Panel rows in the grid.
    legend_rows : int
        Rows in the shared model legend.
    extra_bottom_pt : float
        Further points below the cells.

    Returns
    -------
    tuple[float, float]
        Row gap and cell height, in points.
    """
    cell_h = ATLAS_CELL_PT[1]
    if nrows < 2:
        return ATLAS_YGAP_PT, cell_h
    outside = ATLAS_TOP_PT + ATLAS_BOTTOM_PT + legend_rows * ATLAS_LEGEND_ROW_PT + extra_bottom_pt
    room = plot_settings.max_figure_height_mm / 25.4 * 72.0 - outside
    gap = max(ATLAS_MIN_YGAP_PT, min(ATLAS_YGAP_PT, (room - nrows * cell_h) / (nrows - 1)))
    return gap, min(cell_h, (room - (nrows - 1) * gap) / nrows)


def _atlas_cell_width(cell_width_pt: float | None) -> float:
    cell_width = ATLAS_CELL_PT[0] if cell_width_pt is None else cell_width_pt
    if cell_width <= 0:
        raise ValueError("atlas cell width must be positive")
    return cell_width


def atlas_figsize(  # noqa: PLR0913 - explicit absolute-grid dimensions must remain paired
    nrows: int,
    ncols: int,
    *,
    legend_rows: int = 0,
    extra_bottom_pt: float = 0.0,
    ygap_pt: float | None = None,
    cell_width_pt: float | None = None,
) -> tuple[float, float]:
    """Figure size in inches that holds an ``nrows`` x ``ncols`` grid of pinned cells.

    Derived from the cell box outwards rather than the other way round, so the axes box is
    the fixed quantity and the page grows to fit it.

    Parameters
    ----------
    nrows : int
        Panel rows in the grid.
    ncols : int
        Panel columns in the grid.
    legend_rows : int
        Rows in the shared model legend. The band below the cells has to be reserved up
        front: the cells are pinned afterwards and will not yield, so a legend that does
        not fit lands on top of the bottom row's tick labels.
    extra_bottom_pt : float
        Further points below the cells, for rotated tick labels that hang past the axes.
    ygap_pt : float, optional
        Row gap. Defaults to :func:`atlas_grid_metrics`, which shrinks the gap, then the
        cell, when the grid would otherwise stand taller than the page allows.
    cell_width_pt : float, optional
        Width of each axes box. Defaults to the shared atlas cell width.

    Returns
    -------
    tuple[float, float]
        Width and height in inches.
    """
    cell_w = _atlas_cell_width(cell_width_pt)
    gap, cell_h = atlas_grid_metrics(nrows, legend_rows=legend_rows, extra_bottom_pt=extra_bottom_pt)
    if ygap_pt is not None:
        gap = ygap_pt
    width = ATLAS_LEFT_PT + ncols * cell_w + (ncols - 1) * ATLAS_XGAP_PT + ATLAS_RIGHT_PT
    bottom = ATLAS_BOTTOM_PT + legend_rows * ATLAS_LEGEND_ROW_PT + extra_bottom_pt
    height = ATLAS_TOP_PT + nrows * cell_h + (nrows - 1) * gap + bottom
    return width / 72.0, height / 72.0


def pin_atlas_grid(  # noqa: PLR0913 - the grid is identified by its figure, axes, shape and spacing
    fig: Figure,
    axes: Sequence[Axes],
    nrows: int,
    ncols: int,
    *,
    legend: Legend | None = None,
    legend_rows: int = 0,
    extra_bottom_pt: float = 0.0,
    ygap_pt: float | None = None,
    cell_width_pt: float | None = None,
) -> None:
    """Force every axes onto the shared cell grid, in points, and freeze the layout.

    Constrained layout sizes margins from content, so the same nominal panel came out
    58.7 pt wide in the curve atlas and 66.9 pt wide in the regime bar stack -- the bar
    stack suppresses its y tick labels, and its cells absorbed the space those would have
    taken. Pinning makes the axes box the invariant instead of the leftover.

    Call after every artist is placed and after one draw.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding the grid.
    axes : sequence of matplotlib.axes.Axes
        Cells in row-major order.
    nrows : int
        Panel rows in the grid.
    ncols : int
        Panel columns in the grid.
    legend : matplotlib.legend.Legend, optional
        The shared model key. Pinned directly under the grid: constrained layout anchors it
        to the page bottom, which opens a void once the cells stop stretching to meet it.
    legend_rows : int
        Rows in that key. Must match what the page was sized with.
    extra_bottom_pt : float
        Points below the cells. Must match what the page was sized with: a tall grid loses
        cell height to stay under the ceiling, and sizing the page for a 74 pt cell while
        pinning an 80 pt one is what ran the five-metric stack off the bottom.
    ygap_pt : float, optional
        Row gap. Must match the value the page was sized with, or the pinned rows and the
        page disagree; defaults to :func:`atlas_grid_metrics` as :func:`atlas_figsize` does.
    cell_width_pt : float, optional
        Width of each axes box. Defaults to the shared atlas cell width.
    """
    fig.set_layout_engine("none")
    cell_w = _atlas_cell_width(cell_width_pt)
    gap, cell_h = atlas_grid_metrics(nrows, legend_rows=legend_rows, extra_bottom_pt=extra_bottom_pt)
    if ygap_pt is not None:
        gap = ygap_pt
    width_pt, height_pt = (dim * 72.0 for dim in fig.get_size_inches())

    # The titles size the top band, they do not get a fixed allowance. A column title runs
    # to two or three lines depending on whether it names a species list and a spectrum
    # count, and the cells below it are pinned -- so a band guessed too small does not
    # compress the layout, it runs the title off the top of the page.
    renderer = fig.canvas.get_renderer()
    title_pt = max(
        (ax.title.get_window_extent(renderer=renderer).height * 72.0 / fig.dpi for ax in axes if ax.get_title()),
        default=0.0,
    )
    top_band = max(ATLAS_TOP_PT, title_pt + ATLAS_TITLE_PAD_PT)
    if top_band > ATLAS_TOP_PT:
        height_pt += top_band - ATLAS_TOP_PT
        fig.set_size_inches(width_pt / 72.0, height_pt / 72.0)

    for index, ax in enumerate(axes):
        row, col = divmod(index, ncols)
        x0 = ATLAS_LEFT_PT + col * (cell_w + ATLAS_XGAP_PT)
        top = top_band + row * (cell_h + gap)
        ax.set_position([x0 / width_pt, (height_pt - top - cell_h) / height_pt, cell_w / width_pt, cell_h / height_pt])

    if legend is not None:
        grid_bottom = top_band + nrows * cell_h + (nrows - 1) * gap
        legend.set_loc("upper center")
        legend.set_bbox_to_anchor((0.5, (height_pt - grid_bottom - ATLAS_LEGEND_GAP_PT) / height_pt), fig.transFigure)


HEADLINE_CELLS = ("five_deleaked", "nine_species")
PR_COMPARISON_ROWS = (
    ("five_leaked", "five_deleaked"),
    ("nine_species",),
)
# ALPHANOVO_PR_CELLS restricts the comparison to a comma-separated subset, so a machine
# holding only one cell's per-PSM tables can still render its curves. Unset -- the
# default -- every configured cell is loaded exactly as before.
_PR_CELL_FILTER = {cell for cell in os.environ.get("ALPHANOVO_PR_CELLS", "").split(",") if cell}
if _PR_CELL_FILTER:
    PR_COMPARISON_ROWS = tuple(
        row for row in (tuple(cell for cell in row if cell in _PR_CELL_FILTER) for row in PR_COMPARISON_ROWS) if row
    )
PR_COMPARISON_CELLS = tuple(cell for row in PR_COMPARISON_ROWS for cell in row)

DISPLAY_LABELS = {
    "five_deleaked": "Four test species\nCandidate holdout",
    "five_leaked": "Four test species\nLeaked control",
    "nine_species": "Nine species",
    "coverage": "Coverage",
    "pep_recall": "Peptide mass recall",
    "pep_precision": "Peptide mass precision",
    "aa_recall": "Residue mass recall",
    "aa_precision": "Residue mass precision",
    "fdr_recall": "Retrospective mass recall at FDR",
    "PiPrimeNovo": r"$\pi$-PrimeNovo",
    "PiHelixNovo": r"$\pi$-HelixNovo",
    "PiHelixNovo2": r"$\pi$-HelixNovo 2",
    "InstaNovo-P": "InstaNovo-P",
    "PrimeNovo-PTM": r"$\pi$-PrimeNovo-PTM",
    "not_applicable": "Not applicable",
    "not_evaluated": "Not evaluated by policy",
    "missing": "No result",
    "partial": "Partial coverage",
}

# Two-letter tags for axes too narrow to carry a display name: a six-column composite has
# ~69 pt per cell, which does not hold "PiPrimeNovo" at 5 pt. Paired with DISPLAY_LABELS in
# a legend that expands the tag, so the abbreviation never has to be guessed from the panel.
MODEL_ABBREVIATIONS = {
    "AlphaNovo": "AN",
    "Casanovo": "CN",
    "InstaNovo": "IN",
    "InstaNovo+": "IN+",
    "PiPrimeNovo": "PP",
    "AdaNovo": "AD",
    "PiHelixNovo": "PH",
    "PiHelixNovo2": "H2",
    "RefineNovo": "RF",
    "ContraNovo": "CT",
    "ModaNovo": "MD",
    "RNoVA": "RN",
    "InstaNovo-P": "IP",
    "PrimeNovo-PTM": "PP-P",
}

MISSING_GLYPH_COLOR = "#6b7280"


def ordered_models(models: Iterable[str]) -> list[str]:
    """Return unique model names in the stable benchmark display order.

    Parameters
    ----------
    models : Iterable[str]
        Model names to order.

    Returns
    -------
    list[str]
        Known models in :data:`MODEL_ORDER`, followed by unknown names in
        alphabetical order.
    """
    unique = set(models)
    known = [model for model in MODEL_ORDER if model in unique]
    unknown = sorted(unique.difference(MODEL_ORDER))
    return [*known, *unknown]


def model_legend_handles(models: Iterable[str]) -> list[Line2D]:
    """Build one stable legend handle for each supplied model.

    Parameters
    ----------
    models : Iterable[str]
        Model names that appear in a figure.

    Returns
    -------
    list[Line2D]
        Unique handles ordered by :func:`ordered_models`.
    """
    handles = []
    for model in ordered_models(models):
        is_alphanovo = model == "AlphaNovo"
        handles.append(
            Line2D(
                [],
                [],
                color=baseline_color(model),
                label=DISPLAY_LABELS.get(model, model),
                linewidth=plot_settings.linewidths["emphasis" if is_alphanovo else "large"],
                marker=MODEL_MARKERS[model],
                markersize=4 if is_alphanovo else 3,
            )
        )
    return handles


def add_shared_model_legend(fig: Figure, models: Iterable[str], *, ncol: int = 4) -> Legend:
    """Add the figure's single shared model legend below its data axes.

    Parameters
    ----------
    fig : Figure
        Figure receiving the legend.
    models : Iterable[str]
        Models represented in the figure.
    ncol : int, default=4
        Number of legend columns.

    Returns
    -------
    Legend
        The figure-level legend.
    """
    handles = model_legend_handles(models)
    legend = fig.legend(
        handles=handles,
        loc="outside lower center",
        frameon=False,
        ncol=ncol,
        fontsize=plot_settings.legend["font_size"],
    )
    for text in legend.get_texts():
        if text.get_text() == "AlphaNovo":
            text.set_fontweight("bold")
    return legend


def draw_missing_mark(ax: Axes, x: float, y: float, status: str) -> None:
    """Draw a neutral glyph for an unavailable or policy-excluded result.

    Parameters
    ----------
    ax : Axes
        Target axes.
    x : float
        Glyph x-coordinate.
    y : float
        Glyph y-coordinate.
    status : str
        ``"missing"`` for the multiplication sign, ``"not_evaluated"`` for
        the lozenge, or ``"not_applicable"`` for the em dash.

    Raises
    ------
    ValueError
        If ``status`` does not denote an unavailable result.
    """
    glyphs = {
        "missing": "\N{MULTIPLICATION SIGN}",
        "not_evaluated": "\N{LOZENGE}",
        "not_applicable": "—",
    }
    if status not in glyphs:
        raise ValueError(f"Cannot draw availability mark for status {status!r}")
    ax.text(
        x,
        y,
        glyphs[status],
        color=MISSING_GLYPH_COLOR,
        fontsize=plot_settings.font_sizes["medium"],
        ha="center",
        va="center",
    )


def status_legend_handles(statuses: Iterable[str]) -> list[Line2D]:
    """Build one legend handle per unavailable-result status.

    Parameters
    ----------
    statuses : Iterable[str]
        Availability statuses to represent.

    Returns
    -------
    list[matplotlib.lines.Line2D]
        Handles in :data:`STATUS_ORDER`.

    Raises
    ------
    ValueError
        If an availability status is unknown.
    """
    requested = set(statuses)
    unknown = requested.difference(STATUS_ORDER)
    if unknown:
        raise ValueError(f"Unknown availability statuses: {sorted(unknown)}")
    marker_by_status = {
        "missing": "x",
        "not_evaluated": r"$\diamond$",
        "not_applicable": "_",
        "partial": r"$n/N$",
    }
    return [
        Line2D(
            [],
            [],
            color=MISSING_GLYPH_COLOR,
            linestyle="none",
            marker=marker_by_status[status],
            markersize=7 if status == "partial" else (6 if status == "not_evaluated" else 4),
            label=DISPLAY_LABELS[status],
        )
        for status in STATUS_ORDER
        if status in requested
    ]


def add_status_legend(
    fig: Figure,
    statuses: Iterable[str],
    *,
    loc: str = "outside lower center",
    ncol: int = 2,
) -> Legend:
    """Add a figure-level key for unavailable-result glyphs.

    Parameters
    ----------
    fig : Figure
        Figure receiving the status key.
    statuses : Iterable[str]
        Availability statuses represented in the figure.
    loc : str, default="outside lower center"
        Matplotlib figure-legend location.
    ncol : int, default=2
        Number of legend columns.

    Returns
    -------
    Legend
        The separate figure-level status legend.

    Raises
    ------
    ValueError
        If an availability status is unknown.
    """
    handles = status_legend_handles(statuses)
    return fig.legend(
        handles=handles,
        loc=loc,
        frameon=False,
        ncol=min(ncol, len(handles)),
        fontsize=plot_settings.legend["font_size"],
    )


FIGURE_FORMATS = ("pdf", "png")


def export_figure_bundle(fig: Figure, name: str, output_dir: Path) -> dict[str, Path]:
    """Export a publication figure as PDF and 300 dpi PNG.

    Parameters
    ----------
    fig : Figure
        Figure to export.
    name : str
        Extension-free deterministic output name.
    output_dir : Path
        Destination directory.

    Returns
    -------
    dict[str, Path]
        Paths keyed by ``"pdf"`` and ``"png"``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {suffix: output_dir / f"{name}.{suffix}" for suffix in FIGURE_FORMATS}
    fig.canvas.draw()
    fig.set_layout_engine(None)
    validate_stroke_widths(fig)
    for path in paths.values():
        save_figure(fig, path.name, output_dir, dpi=300, transparent=False)
    return paths
