import string
from collections.abc import Iterator

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.figure import (
    PANEL_TITLE_INSET_PT,
    PANEL_TOP_FLOOR_PT,
    create_figure,
    pin_panel_axes,
    set_panel_title,
)
from experiments.plasma.panels.plasma_composite import LETTER_INSET_MM

POINTS_PER_INCH = 72.0
POINTS_PER_MM = POINTS_PER_INCH / 25.4
# The panels are pasted into the composite at the manuscript resolution, so a pixel there is the
# finest disagreement between two title positions that could ever reach the page.
ONE_OUTPUT_PIXEL_PT = POINTS_PER_INCH / plot_settings.resolution["dpi"]


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _panel(y_labels: list[str]) -> tuple[Figure, Axes]:
    fig, axm = create_figure(figsize=("0.5", "0.25"))
    ax = axm.next()
    positions = np.arange(len(y_labels))
    ax.barh(positions, positions + 1.0)
    ax.set_yticks(positions, y_labels)
    return fig, ax


def _canvas_pt(fig: Figure) -> tuple[float, float]:
    width_inches, height_inches = fig.get_size_inches()
    return width_inches * POINTS_PER_INCH, height_inches * POINTS_PER_INCH


def _rendered_bounds_pt(fig: Figure, artist: Artist) -> tuple[float, float, float]:
    fig.canvas.draw()
    extent = artist.get_window_extent(renderer=fig.canvas.get_renderer())
    points_per_pixel = POINTS_PER_INCH / fig.dpi
    return extent.x0 * points_per_pixel, extent.x1 * points_per_pixel, extent.y1 * points_per_pixel


def _axes_left_pt(fig: Figure, ax: Axes) -> float:
    width_pt, _ = _canvas_pt(fig)
    return ax.get_position().x0 * width_pt


def test_panel_titles_share_a_left_edge_whatever_the_y_tick_labels_measure() -> None:
    narrow_fig, narrow_ax = _panel(["a", "b", "c"])
    wide_fig, wide_ax = _panel(["immunoglobulin heavy", "immunoglobulin light", "unassigned"])

    narrow_title = set_panel_title(narrow_fig, narrow_ax, "Narrow y labels")
    wide_title = set_panel_title(wide_fig, wide_ax, "Wide y labels")

    # The two axes boxes have to start at genuinely different x, or aligned titles prove nothing.
    assert _axes_left_pt(wide_fig, wide_ax) - _axes_left_pt(narrow_fig, narrow_ax) > 20.0

    narrow_left, _, _ = _rendered_bounds_pt(narrow_fig, narrow_title)
    wide_left, _, _ = _rendered_bounds_pt(wide_fig, wide_title)
    assert abs(wide_left - narrow_left) < ONE_OUTPUT_PIXEL_PT
    assert abs(narrow_left - PANEL_TITLE_INSET_PT) < ONE_OUTPUT_PIXEL_PT


def test_panel_title_inset_clears_the_letter_the_composite_stamps() -> None:
    fig, ax = _panel(["a", "b"])

    title = set_panel_title(fig, ax, "Header")
    title_left, _, _ = _rendered_bounds_pt(fig, title)

    letter_font = FontProperties(
        size=plot_settings.panel_label["size"],
        weight=plot_settings.panel_label["weight"],
        style=plot_settings.panel_label["style"],
    )
    renderer = fig.canvas.get_renderer()
    widest_letter_pt = max(
        renderer.get_text_width_height_descent(letter, letter_font, ismath=False)[0]
        for letter in string.ascii_lowercase
    ) * (POINTS_PER_INCH / fig.dpi)
    assert title_left > LETTER_INSET_MM * POINTS_PER_MM + widest_letter_pt


def test_panel_title_holds_the_inset_after_the_axes_is_pinned() -> None:
    fig, ax = _panel(["a", "b", "c"])
    height_pt = _canvas_pt(fig)[1]

    title = set_panel_title(fig, ax, "Pinned over\ntwo lines")
    pin_panel_axes(fig, ax)
    title_left, title_right, title_top = _rendered_bounds_pt(fig, title)

    assert abs(title_left - PANEL_TITLE_INSET_PT) < ONE_OUTPUT_PIXEL_PT
    assert title_right < _canvas_pt(fig)[0]
    assert title_top < height_pt
    # The two-line title is taller than the default top band, so pinning has to have measured the
    # flush-left title and grown the band rather than reading the empty centred one.
    assert height_pt - ax.get_position().y1 * height_pt > PANEL_TOP_FLOOR_PT


def test_set_panel_title_names_the_title_that_leaves_the_canvas() -> None:
    fig, ax = _panel(["a"])
    overlong = "a panel header far longer than any quarter-column canvas can hold " * 3

    with pytest.raises(RuntimeError) as excinfo:
        set_panel_title(fig, ax, overlong)

    assert overlong in str(excinfo.value)
