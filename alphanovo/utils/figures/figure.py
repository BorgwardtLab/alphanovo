"""Figure creation and styling helpers built on alphapepttools."""

from collections.abc import Sequence
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from alphapepttools.pl.figure import AxisManager, label_axes, save_figure, stylize
from alphapepttools.pl.figure import create_figure as _create_figure
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.backend_bases import RendererBase
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

__all__ = [
    "PANEL_TITLE_INSET_PT",
    "AxisManager",
    "create_figure",
    "create_legend_figure",
    "label_axes",
    "pin_panel_axes",
    "save_figure",
    "set_panel_title",
    "stylize",
]


def _parse_figsize(figsize: tuple[float, float] | tuple[str, str] | None = None) -> tuple[float, float]:
    valid_preset_sizes = plot_settings.preset_sizes
    if figsize is None:
        # Widest legal figure; a square at 183 mm would exceed the 170 mm ceiling.
        width_mm = valid_preset_sizes["double"]
        return (width_mm / 25.4, min(width_mm, plot_settings.max_figure_height_mm) / 25.4)
    if isinstance(figsize[0], str) and isinstance(figsize[1], str):
        try:
            return (valid_preset_sizes[figsize[0]] / 25.4, valid_preset_sizes[figsize[1]] / 25.4)
        except KeyError as e:
            raise ValueError(f"Invalid preset keys {figsize[0]!r}, {figsize[1]!r}") from e
    if isinstance(figsize[0], int | float) and isinstance(figsize[1], int | float):
        return (figsize[0], figsize[1])
    raise ValueError("figsize must be a tuple of two preset keys or two numbers")


def create_figure(  # noqa: PLR0913
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] | tuple[str, str] | None = None,
    height_ratios: list[float] | None = None,
    width_ratios: list[float] | None = None,
    subplots_kwargs: dict | None = None,
    gridspec_kwargs: dict | None = None,
) -> tuple[plt.Figure, AxisManager]:
    """Create an auto-styled figure using alphapepttools with manuscript presets."""
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    assert_manuscript_font()
    return cast(
        "tuple[plt.Figure, AxisManager]",
        _create_figure(
            nrows=nrows,
            ncols=ncols,
            figsize=_parse_figsize(figsize),
            height_ratios=height_ratios,
            width_ratios=width_ratios,
            subplots_kwargs=subplots_kwargs,
            gridspec_kwargs=gridspec_kwargs,
        ),
    )


# `pin_panel_axes` measures every band from the artists that occupy it, at draw time. The four
# values below are floors, not allowances: they apply only where there is nothing to measure -- an
# axes with no tick labels and no axis label -- and they keep the spine off the canvas rather than
# reserving room for content. 3.0 pt is the gap constrained layout leaves an unpinned panel of this
# family (its default 0.04167 in pad), so a band holding nothing reads as the margin the rest of
# the family already shows.
#
# The absolute constants these replaced were sums measured against 6 pt tick labels and a 6 pt axis
# label, and all four went stale together when this family moved its tick labels and x axis labels
# to 5 pt: the widest y tick label one of them reserved 12.9 pt for measures 11.2 at 5 pt, and the
# row of x tick labels another reserved 7.2 pt for measures 5.0. A margin cannot be a constant,
# which is why these four are floors and nothing more.
PANEL_LEFT_FLOOR_PT = 3.0
PANEL_RIGHT_FLOOR_PT = 3.0
PANEL_BOTTOM_FLOOR_PT = 3.0
# Also a floor, not an allowance: `pin_panel_axes` measures the rendered title and grows the band
# when it needs more, because a two-line title against a fixed band runs off the canvas. 14.0 pt
# holds a one-line 7 pt title and its pad clear of the edge.
PANEL_TOP_FLOOR_PT = 14.0
PANEL_TITLE_PAD_PT = 4.0
# A band sized to exactly what it holds puts that artist's outermost ink in the canvas edge pixel,
# which `save_panel` rejects. A text bbox under-reports its own antialiased ink, and a rotated y
# axis label under-reports it most: measured on `ig_donor_spread`, a label whose bbox sat 1.0 pt
# clear of the edge still put ink in the edge pixel. `save_panel` thresholds the figure canvas at
# the figure's own dpi, not the 300 dpi it writes, so one guard pixel is 0.72 pt and the clearance
# has to cover about three of them. This is the same 2.0 pt the old LEFT constant carried, for the
# same reason.
PANEL_EDGE_CLEARANCE_PT = 2.0
# Sizing a band moves the axes box, which moves an automatic locator's ticks, which can change the
# furniture that was just measured. Every panel in this family settles on the second measurement;
# the budget is four, and the failure below names the bands that will not settle rather than
# shipping a clipped panel.
PANEL_PIN_PASSES = 4
# One pixel of the emitted raster: two bands that disagree by less than this cannot reach the page.
PANEL_PIN_TOLERANCE_PT = 72.0 / plot_settings.resolution["dpi"]
# The composite stamps every panel letter at a fixed 1 mm inset (`LETTER_INSET_MM`) in 8 pt bold,
# so a title placed at the same inset would sit under its own letter. Measured with the
# manuscript font at that weight and size: 1 mm is 2.83 pt, the widest lowercase letter ("m")
# advances 6.66 pt, and one space advances 2.25 pt, giving 11.74 pt rounded up to the quarter
# point. The widest letter rather than the first one, so panel "m" of a composite reads the same
# as panel "a" and no reordering can move a title under a letter.
PANEL_TITLE_INSET_PT = 11.75


def _tick_mark_reach_pt(axis: Axis) -> tuple[float, float]:
    """Points an axis's tick marks reach outside the axes box, on each of its two sides.

    ``Axis.get_tightbbox`` reports the tick labels, the axis label and the offset text, but never
    the tick marks, so an axes whose tick labels are hidden would measure its marks as nothing and
    draw them into the canvas edge.

    Parameters
    ----------
    axis : matplotlib.axis.Axis
        Axis whose ticks are measured.

    Returns
    -------
    tuple of float
        Reach past side one and side two of the axis: left then right for a y axis, bottom then
        top for an x axis.
    """
    reach = [0.0, 0.0]
    for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
        for index, line in enumerate((tick.tick1line, tick.tick2line)):
            if line.get_visible():
                reach[index] = max(reach[index], tick.get_tick_padding())
    return reach[0], reach[1]


def _furniture_reach_pt(fig: plt.Figure, ax: Axes, twins: Sequence[Axes], renderer: RendererBase) -> dict[str, float]:
    """Points the axis furniture reaches past each side of the shared axes box.

    The distance is read from the rendered artists rather than rebuilt from tick sizes and pads:
    Matplotlib derives an axis label's position from the union of the tick label extents, so the
    span from the spine to the label's outer edge already carries the tick mark, the tick pad, the
    widest tick label and the labelpad, at whatever type sizes the panel drew them.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding the panel, read for its dpi.
    ax : matplotlib.axes.Axes
        Primary axes, whose box every reach is measured against.
    twins : Sequence[matplotlib.axes.Axes]
        Axes sharing that box; their furniture occupies the same bands.
    renderer : matplotlib.backend_bases.RendererBase
        Renderer of the current draw.

    Returns
    -------
    dict of str to float
        Reach in points keyed by ``"left"``, ``"right"``, ``"bottom"`` and ``"top"``.
    """
    points_per_pixel = 72.0 / fig.dpi
    box = ax.get_window_extent(renderer)
    reach = dict.fromkeys(("left", "right", "bottom", "top"), 0.0)
    for target in (ax, *twins):
        for axis, sides in ((target.xaxis, ("bottom", "top")), (target.yaxis, ("left", "right"))):
            # `Axes.twinx` hides the twin's x axis, which still holds visible tick label artists at
            # the rcParam size, so an unchecked twin would size the bottom band from labels that
            # are never drawn.
            if not axis.get_visible():
                continue
            for side, marks in zip(sides, _tick_mark_reach_pt(axis), strict=True):
                reach[side] = max(reach[side], marks)
            furniture = axis.get_tightbbox(renderer)
            if furniture is None:
                continue
            reach["left"] = max(reach["left"], (box.x0 - furniture.x0) * points_per_pixel)
            reach["right"] = max(reach["right"], (furniture.x1 - box.x1) * points_per_pixel)
            reach["bottom"] = max(reach["bottom"], (box.y0 - furniture.y0) * points_per_pixel)
            reach["top"] = max(reach["top"], (furniture.y1 - box.y1) * points_per_pixel)
    return reach


def _title_height_pt(ax: Axes, renderer: RendererBase, points_per_pixel: float) -> float:
    """Height of the tallest rendered title on an axes, in points.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose titles are measured.
    renderer : matplotlib.backend_bases.RendererBase
        Renderer of the current draw.
    points_per_pixel : float
        Conversion from the renderer's pixels to points.

    Returns
    -------
    float
        Rendered height in points, or ``0.0`` when the axes carries no title.
    """
    # Matplotlib keeps only the centred title on a public attribute, and a title placed by
    # `set_panel_title` is the flush-left one, so every title has to be measured here.
    titles = [title for title in (ax.title, ax._left_title, ax._right_title) if title.get_text()]
    return max(
        (title.get_window_extent(renderer=renderer).height * points_per_pixel for title in titles),
        default=0.0,
    )


def pin_panel_axes(  # noqa: PLR0913 - one keyword per band; grouping them would hide which is which
    fig: plt.Figure,
    ax: Axes,
    *,
    left_floor_pt: float = PANEL_LEFT_FLOOR_PT,
    right_floor_pt: float = PANEL_RIGHT_FLOOR_PT,
    top_floor_pt: float = PANEL_TOP_FLOOR_PT,
    bottom_floor_pt: float = PANEL_BOTTOM_FLOOR_PT,
    cell_pt: tuple[float, float, float, float] | None = None,
) -> None:
    """Size one panel's four margins from the artists in them and freeze the layout.

    Constrained layout sizes margins from content, so a panel that suppresses its y tick labels
    hands that space to its axes while its neighbour does not. Two such panels pasted side by
    side in a composite have plot areas of different size at different heights: their spines,
    gridlines and baselines do not line up, and the figure reads as independent tiles rather than
    one grid. Pinning makes the rule the invariant: every band holds exactly the furniture that
    sits in it, measured on this draw, so a panel keeps its box when its data changes and moves it
    when its type sizes do.

    Each band is measured from what occupies it:

    - **left**: the widest rendered y tick label, the tick mark and its pad, and the rotated y
      axis label -- one span from the spine to the outer edge of the y axis furniture.
    - **bottom**: the same span for the x axis: the tallest x tick label, the tick and its pad,
      and the x axis label.
    - **right**: what overhangs the right spine, which is half of the last x tick label, and, when
      the axes carries a twin, the twin's own y furniture measured exactly as the left band is.
    - **top**: the rendered title plus ``PANEL_TITLE_PAD_PT``.

    Every band clears the canvas by ``PANEL_EDGE_CLEARANCE_PT`` and cannot fall below its floor.
    A twinned axes shares its parent's box, so it is found here and repositioned with it; callers
    do not declare one.

    Sizing the bands moves the box, and a narrower box can move an automatic locator's ticks, so
    measuring and repositioning repeat until the bands settle to within one output pixel. Calling
    this twice therefore leaves the axes where the first call put it.

    Panels that must share a plane across a composite row do not get that from measurement alone:
    two panels whose tick pads differ measure different bands and their baselines part. Pass those
    panels a common floor, taken from the largest band the row measures.

    ``cell_pt`` is what lets a vector composite use this: many panels share one page, so the bands
    have to come off the rectangle the panel was given rather than off the whole canvas. Omitting it
    measures against the page, which is the standalone panel's own case.

    Call after every artist is placed. The figure is drawn here to measure them.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding the panel.
    ax : matplotlib.axes.Axes
        The panel's primary axes. Twinned axes follow it automatically.
    left_floor_pt, right_floor_pt, top_floor_pt, bottom_floor_pt : float
        Smallest each band may be, in points, for an axes with nothing in that band to measure.
    cell_pt : tuple of (float, float, float, float), optional
        The rectangle this panel occupies as ``(x, y, width, height)`` in points from the page's
        bottom-left. Defaults to the whole page.

    Raises
    ------
    RuntimeError
        If the bands do not settle within ``PANEL_PIN_PASSES`` repositions.
    """
    assert left_floor_pt >= 0, "left floor cannot be negative"
    assert right_floor_pt >= 0, "right floor cannot be negative"
    assert top_floor_pt >= 0, "top floor cannot be negative"
    assert bottom_floor_pt >= 0, "bottom floor cannot be negative"
    fig.set_layout_engine("none")
    fig.canvas.draw()
    page_w_pt, page_h_pt = (dim * 72.0 for dim in fig.get_size_inches())
    cell_x_pt, cell_y_pt, cell_w_pt, cell_h_pt = cell_pt if cell_pt is not None else (0.0, 0.0, page_w_pt, page_h_pt)
    assert cell_w_pt > 0, "a cell with no width holds no panel"
    assert cell_h_pt > 0, "a cell with no height holds no panel"
    assert cell_x_pt >= 0, "a cell starting left of the page cannot be drawn"
    assert cell_y_pt >= 0, "a cell starting below the page cannot be drawn"
    assert cell_x_pt + cell_w_pt <= page_w_pt + PANEL_PIN_TOLERANCE_PT, "cell runs off the right of the page"
    assert cell_y_pt + cell_h_pt <= page_h_pt + PANEL_PIN_TOLERANCE_PT, "cell runs off the top of the page"
    points_per_pixel = 72.0 / fig.dpi
    twins = [
        sibling
        for sibling in fig.axes
        if sibling is not ax and sibling.get_position().bounds == ax.get_position().bounds
    ]
    bands: tuple[float, float, float, float] | None = None
    for _ in range(PANEL_PIN_PASSES):
        renderer = fig.canvas.get_renderer()
        reach = _furniture_reach_pt(fig, ax, twins, renderer)
        measured = (
            max(left_floor_pt, reach["left"] + PANEL_EDGE_CLEARANCE_PT),
            max(right_floor_pt, reach["right"] + PANEL_EDGE_CLEARANCE_PT),
            max(
                top_floor_pt,
                reach["top"] + PANEL_EDGE_CLEARANCE_PT,
                _title_height_pt(ax, renderer, points_per_pixel) + PANEL_TITLE_PAD_PT + PANEL_EDGE_CLEARANCE_PT,
            ),
            max(bottom_floor_pt, reach["bottom"] + PANEL_EDGE_CLEARANCE_PT),
        )
        if bands is not None and all(
            abs(new - old) < PANEL_PIN_TOLERANCE_PT for new, old in zip(measured, bands, strict=True)
        ):
            return
        bands = measured
        left_pt, right_pt, top_pt, bottom_pt = bands
        inner_w = cell_w_pt - left_pt - right_pt
        inner_h = cell_h_pt - top_pt - bottom_pt
        assert inner_w > 0, f"furniture needs {left_pt:.1f} + {right_pt:.1f} pt of a {cell_w_pt:.1f} pt cell"
        assert inner_h > 0, f"furniture needs {top_pt:.1f} + {bottom_pt:.1f} pt of a {cell_h_pt:.1f} pt cell"
        box = [
            (cell_x_pt + left_pt) / page_w_pt,
            (cell_y_pt + bottom_pt) / page_h_pt,
            inner_w / page_w_pt,
            inner_h / page_h_pt,
        ]
        for target in (ax, *twins):
            target.set_position(box)
        fig.canvas.draw()
    assert bands is not None, "PANEL_PIN_PASSES guarantees at least one measuring pass"
    raise RuntimeError(
        f"panel margins did not settle in {PANEL_PIN_PASSES} passes; last measured left "
        f"{bands[0]:.2f}, right {bands[1]:.2f}, top {bands[2]:.2f}, bottom {bands[3]:.2f} pt"
    )


def set_panel_title(
    fig: plt.Figure,
    ax: Axes,
    text: str,
    *,
    pad_pt: float = PANEL_TITLE_PAD_PT,
    cell_left_pt: float = 0.0,
    **title_kwargs,
) -> Text:
    """Place a panel title at the figure-wide title inset, clear of the stamped panel letter.

    ``ax.set_title(loc="left")`` anchors the title to the *axes* left edge, which moves with the
    width of the y tick labels. Across a composite whose letters all sit at one inset that puts
    every title at a different x, and the column of headers reads ragged. This anchors the title's
    left edge to the figure instead: x is taken in figure inches through ``fig.dpi_scale_trans``
    and only y stays in axes coordinates, so the title holds ``PANEL_TITLE_INSET_PT`` from the
    canvas edge whatever the axes box does, and still tracks the axes top when constrained layout
    or `pin_panel_axes` moves it.

    ``cell_left_pt`` moves that anchor to a cell's left edge, which is what a composite needs: the
    inset exists to clear the letter stamped at each placed panel's own corner, so on a shared page
    the relationship is per cell rather than per page. Left at zero the inset is measured from the
    canvas, which is the standalone panel's own case.

    Call after any other title on the same axes: ``Axes.set_title`` rebuilds all three title
    transforms from its ``pad``, so a later flush-right note would drop this one back onto axes
    coordinates. The canvas check below is only as final as the layout at call time, so call this
    once the axes carries the artists that size it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure holding the panel; measured for the canvas bounds and drawn once here.
    ax : matplotlib.axes.Axes
        Axes whose title is being placed.
    text : str
        Title text. Newlines give a multi-line title, whose lines share the inset.
    pad_pt : float
        Gap in points between the axes box top and the title baseline.
    **title_kwargs
        Text properties forwarded to :meth:`matplotlib.axes.Axes.set_title`, such as a
        ``fontsize`` taken from ``plot_settings.font_sizes`` or a ``color``.

    Returns
    -------
    matplotlib.text.Text
        The placed title artist.

    Raises
    ------
    RuntimeError
        If the rendered title runs outside the canvas.
    """
    assert pad_pt >= 0, "title pad cannot be negative"
    assert cell_left_pt >= 0, "a cell cannot start left of the page"
    inset_pt = cell_left_pt + PANEL_TITLE_INSET_PT
    title = ax.set_title(text, loc="left", pad=pad_pt, y=1.0, **title_kwargs)
    title.set_transform(
        blended_transform_factory(fig.dpi_scale_trans, ax.transAxes)
        + ScaledTranslation(0.0, pad_pt / 72.0, fig.dpi_scale_trans)
    )
    title.set_position((inset_pt / 72.0, 1.0))

    fig.canvas.draw()
    points_per_pixel = 72.0 / fig.dpi
    extent = title.get_window_extent(renderer=fig.canvas.get_renderer())
    placed_pt = extent.x0 * points_per_pixel
    assert abs(placed_pt - inset_pt) < 0.5, (
        f"panel title {text!r} rendered at {placed_pt:.2f} pt, not the {inset_pt:.2f} pt inset"
    )
    width_pt, height_pt = (dim * 72.0 for dim in fig.get_size_inches())
    right_pt = extent.x1 * points_per_pixel
    top_pt = extent.y1 * points_per_pixel
    if right_pt > width_pt or top_pt > height_pt:
        raise RuntimeError(
            f"panel title {text!r} leaves the {width_pt:.1f} x {height_pt:.1f} pt canvas: "
            f"its right edge is at {right_pt:.1f} pt and its top at {top_pt:.1f} pt"
        )
    return title


LEGEND_PADDING_PIXELS = 1


def _set_canvas_size_pixels(fig: plt.Figure, width: int, height: int) -> None:
    fig.set_size_inches(
        np.nextafter(width / fig.dpi, np.inf),
        np.nextafter(height / fig.dpi, np.inf),
    )


def _raster_ink_bounds(fig: plt.Figure) -> tuple[int, int, int, int]:
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    ink = np.any(pixels[:, :, :3] < 250, axis=2)
    rows, columns = np.nonzero(ink)
    if rows.size == 0:
        raise ValueError("legend rendered no visible ink")
    return int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())


def _fit_legend_canvas(fig: plt.Figure, ax: Axes, legend: Legend) -> None:
    fig.canvas.draw()
    bbox = legend.get_window_extent(fig.canvas.get_renderer())
    width_mm = bbox.width / fig.dpi * 25.4
    height_mm = bbox.height / fig.dpi * 25.4
    if width_mm > plot_settings.preset_sizes["double"]:
        raise ValueError("legend exceeds the double-column width; use fewer columns")
    if height_mm > plot_settings.max_figure_height_mm:
        raise ValueError("legend exceeds the maximum figure height; use more columns")

    # First reveal the complete raster so the final crop is based on ink rather than a clipped canvas.
    _set_canvas_size_pixels(fig, int(np.ceil(bbox.width)) + 4, int(np.ceil(bbox.height)) + 4)
    left, top, right, bottom = _raster_ink_bounds(fig)
    canvas_width, canvas_height = fig.canvas.get_width_height()
    ink_width = right - left + 1
    ink_height = bottom - top + 1
    ink_centre_x = (left + right + 1) / 2
    ink_centre_y = canvas_height - (top + bottom + 1) / 2
    offset_x = ink_centre_x - canvas_width / 2
    offset_y = ink_centre_y - canvas_height / 2

    bbox = legend.get_window_extent(fig.canvas.get_renderer())
    padding = 2 * LEGEND_PADDING_PIXELS
    target_width = max(ink_width + padding, int(np.ceil(bbox.width)) + padding)
    target_height = max(ink_height + padding, int(np.ceil(bbox.height)) + padding)
    _set_canvas_size_pixels(fig, target_width, target_height)
    canvas_width, canvas_height = fig.canvas.get_width_height()
    anchor_x = canvas_width / 2 - offset_x
    anchor_y = canvas_height / 2 - offset_y
    legend.set_bbox_to_anchor((anchor_x / canvas_width, anchor_y / canvas_height), transform=ax.transAxes)

    for _ in range(3):
        left, top, right, bottom = _raster_ink_bounds(fig)
        ink_centre_x = (left + right + 1) / 2
        ink_centre_y = canvas_height - (top + bottom + 1) / 2
        shift_x = canvas_width / 2 - ink_centre_x
        shift_y = canvas_height / 2 - ink_centre_y
        if abs(shift_x) < 0.25 and abs(shift_y) < 0.25:
            break
        anchor_x += shift_x
        anchor_y += shift_y
        legend.set_bbox_to_anchor((anchor_x / canvas_width, anchor_y / canvas_height), transform=ax.transAxes)

    left, top, right, bottom = _raster_ink_bounds(fig)
    if left == 0 or top == 0 or right == canvas_width - 1 or bottom == canvas_height - 1:
        raise RuntimeError("legend ink reaches the canvas edge")


def draw_legend(ax: Axes, handles: Sequence[Artist], *, ncols: int) -> Legend:
    """Draw a frameless, zero-padded key into an axes and return it.

    The padding values are the panel series' compactness: matplotlib's default ``borderpad`` costs a
    legend-only cell a visible share of its height, which is invisible in the standalone panel and
    becomes a gap once the key is placed under the column it explains. They live here so a key drawn
    into a composite cell and a key emitted as its own panel cannot drift apart.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw into. Its frame is turned off and its box filled.
    handles : collections.abc.Sequence[matplotlib.artist.Artist]
        Labelled artists to place in the key.
    ncols : int
        Number of legend columns.

    Returns
    -------
    matplotlib.legend.Legend
        The drawn key, so a caller that must measure it can.

    Raises
    ------
    ValueError
        If no handle is supplied, or ``ncols`` is not positive.
    """
    if not handles:
        raise ValueError("legend requires at least one handle")
    if ncols < 1:
        raise ValueError("legend ncols must be positive")
    ax.set_axis_off()
    return ax.legend(
        handles=handles,
        loc="center",
        ncols=ncols,
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        handletextpad=0.4,
        handleheight=1.0,
        columnspacing=0.8,
    )


def create_legend_figure(handles: Sequence[Artist], *, ncols: int) -> plt.Figure:
    """Create a standalone legend whose canvas is measured from its artists.

    Parameters
    ----------
    handles : collections.abc.Sequence[matplotlib.artist.Artist]
        Labelled artists to place in the legend.
    ncols : int
        Number of legend columns.

    Returns
    -------
    matplotlib.figure.Figure
        Unlettered legend panel with one raster pixel of padding around visible ink.
    """
    fig, axm = create_figure(figsize=("0.125", "0.125"), subplots_kwargs={"constrained_layout": False})
    try:
        fig.set_dpi(plot_settings.resolution["dpi"])
        legend = draw_legend(axm.next(), handles, ncols=ncols)
        # The standalone key owns its whole canvas, which the crop below then trims to its ink. A
        # key drawn into a composite cell keeps the rectangle the compositor gave it.
        legend.axes.set_position((0, 0, 1, 1))
        _fit_legend_canvas(fig, legend.axes, legend)
    except Exception:
        plt.close(fig)
        raise
    return fig
