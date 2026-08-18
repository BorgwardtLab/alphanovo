"""Figure creation and styling helpers built on alphapepttools."""

from collections.abc import Sequence
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from alphapepttools.pl.figure import AxisManager, label_axes, save_figure, stylize
from alphapepttools.pl.figure import create_figure as _create_figure
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.legend import Legend

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

__all__ = ["AxisManager", "create_figure", "create_legend_figure", "label_axes", "save_figure", "stylize"]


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
    if not handles:
        raise ValueError("legend requires at least one handle")
    if ncols < 1:
        raise ValueError("legend ncols must be positive")

    fig, axm = create_figure(figsize=("0.125", "0.125"), subplots_kwargs={"constrained_layout": False})
    try:
        fig.set_dpi(plot_settings.resolution["dpi"])
        ax = axm.next()
        ax.set_axis_off()
        ax.set_position((0, 0, 1, 1))
        legend = ax.legend(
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
        _fit_legend_canvas(fig, ax, legend)
    except Exception:
        plt.close(fig)
        raise
    return fig
