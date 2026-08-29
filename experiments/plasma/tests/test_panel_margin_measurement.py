"""Hold ``pin_panel_axes`` to margins measured from the artists that occupy them.

Every assertion here compares a reserved band against a *second measurement* of the furniture in
it, never against a number. A band that has quietly gone back to being a constant passes an
equality check against that constant and fails every test in this module, because the panels are
built twice at two type sizes and the band has to move by what the type moved.
"""

from collections.abc import Iterator

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.figure import (
    PANEL_BOTTOM_FLOOR_PT,
    PANEL_EDGE_CLEARANCE_PT,
    PANEL_LEFT_FLOOR_PT,
    PANEL_RIGHT_FLOOR_PT,
    PANEL_TOP_FLOOR_PT,
    create_figure,
    pin_panel_axes,
)

POINTS_PER_INCH = 72.0
# A panel is pasted into the composite at the manuscript resolution, so a pixel there is the finest
# disagreement between a band and its content that could ever reach the page.
ONE_OUTPUT_PIXEL_PT = POINTS_PER_INCH / plot_settings.resolution["dpi"]
TICK_SIZES_PT = (plot_settings.font_sizes["small"], plot_settings.font_sizes["medium"])
COUNTS = (1_200, 3_400, 800, 5_600)


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _canvas_pt(fig: Figure) -> tuple[float, float]:
    width_inches, height_inches = fig.get_size_inches()
    return width_inches * POINTS_PER_INCH, height_inches * POINTS_PER_INCH


def _bands_pt(fig: Figure, ax: Axes) -> dict[str, float]:
    width_pt, height_pt = _canvas_pt(fig)
    box = ax.get_position()
    return {
        "left": box.x0 * width_pt,
        "right": width_pt - box.x1 * width_pt,
        "bottom": box.y0 * height_pt,
        "top": height_pt - box.y1 * height_pt,
    }


def _widest_tick_label_pt(fig: Figure, ax: Axes, axis_name: str) -> float:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axis = ax.xaxis if axis_name == "x" else ax.yaxis
    widths = [label.get_window_extent(renderer).width for label in axis.get_ticklabels() if label.get_text()]
    return max(widths) * POINTS_PER_INCH / fig.dpi


def _tallest_tick_label_pt(fig: Figure, ax: Axes) -> float:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    heights = [label.get_window_extent(renderer).height for label in ax.xaxis.get_ticklabels() if label.get_text()]
    return max(heights) * POINTS_PER_INCH / fig.dpi


def _bar_panel(tick_size_pt: float, *, axis: str) -> tuple[Figure, Axes]:
    """A bar panel whose tick labels on one axis carry the given type size."""
    fig, axm = create_figure(figsize=("0.25", "0.25"))
    ax = axm.next()
    ax.bar(np.arange(len(COUNTS)), COUNTS)
    ax.set_yticks([0, 2_000, 4_000, 6_000])
    ax.set_xticks(np.arange(len(COUNTS)), ["Ind1", "Ind2", "Ind3", "Ind4"])
    ax.set_ylabel("Peptides", fontsize=plot_settings.axes["label_size"])
    ax.set_xlabel("Donor", fontsize=plot_settings.axes["label_size"])
    ax.tick_params(axis=axis, labelsize=tick_size_pt)
    return fig, ax


def _twin_panel(twin_ticks: list[int]) -> tuple[Figure, Axes, Axes]:
    """A bar panel with a twinned right axis whose ticks carry the given values."""
    fig, ax = _bar_panel(plot_settings.font_sizes["small"], axis="both")
    twin = ax.twinx()
    twin.plot(np.arange(len(COUNTS)), np.linspace(0, twin_ticks[-1], len(COUNTS)))
    twin.set_ylim(0, twin_ticks[-1])
    twin.set_yticks(twin_ticks)
    twin.set_ylabel("Public peptides", fontsize=plot_settings.axes["label_size"])
    twin.tick_params(axis="y", labelsize=plot_settings.font_sizes["small"])
    return fig, ax, twin


def test_left_band_moves_with_the_y_tick_label_type_size() -> None:
    small_fig, small_ax = _bar_panel(TICK_SIZES_PT[0], axis="y")
    large_fig, large_ax = _bar_panel(TICK_SIZES_PT[1], axis="y")
    label_growth = _widest_tick_label_pt(large_fig, large_ax, "y") - _widest_tick_label_pt(small_fig, small_ax, "y")

    pin_panel_axes(small_fig, small_ax)
    pin_panel_axes(large_fig, large_ax)
    band_growth = _bands_pt(large_fig, large_ax)["left"] - _bands_pt(small_fig, small_ax)["left"]

    assert label_growth > ONE_OUTPUT_PIXEL_PT, "the two type sizes must render different widths"
    assert abs(band_growth - label_growth) < ONE_OUTPUT_PIXEL_PT


def test_bottom_band_moves_with_the_x_tick_label_type_size() -> None:
    small_fig, small_ax = _bar_panel(TICK_SIZES_PT[0], axis="x")
    large_fig, large_ax = _bar_panel(TICK_SIZES_PT[1], axis="x")
    label_growth = _tallest_tick_label_pt(large_fig, large_ax) - _tallest_tick_label_pt(small_fig, small_ax)

    pin_panel_axes(small_fig, small_ax)
    pin_panel_axes(large_fig, large_ax)
    band_growth = _bands_pt(large_fig, large_ax)["bottom"] - _bands_pt(small_fig, small_ax)["bottom"]

    assert label_growth > ONE_OUTPUT_PIXEL_PT, "the two type sizes must render different heights"
    assert abs(band_growth - label_growth) < ONE_OUTPUT_PIXEL_PT


def test_right_band_measures_a_twin_no_caller_declared() -> None:
    narrow_fig, narrow_ax, narrow_twin = _twin_panel([0, 5, 10])
    wide_fig, wide_ax, wide_twin = _twin_panel([0, 5_000, 10_000])
    label_growth = _widest_tick_label_pt(wide_fig, wide_twin, "y") - _widest_tick_label_pt(narrow_fig, narrow_twin, "y")

    pin_panel_axes(narrow_fig, narrow_ax)
    pin_panel_axes(wide_fig, wide_ax)
    band_growth = _bands_pt(wide_fig, wide_ax)["right"] - _bands_pt(narrow_fig, narrow_ax)["right"]

    assert label_growth > ONE_OUTPUT_PIXEL_PT, "five digits must render wider than two"
    assert abs(band_growth - label_growth) < ONE_OUTPUT_PIXEL_PT
    # The twin follows the primary's box, so measuring it is what keeps its own label on the canvas.
    assert wide_twin.get_position().bounds == wide_ax.get_position().bounds
    wide_fig.canvas.draw()
    furniture = wide_twin.yaxis.get_tightbbox(wide_fig.canvas.get_renderer())
    furniture_right_pt = furniture.x1 * POINTS_PER_INCH / wide_fig.dpi
    assert _canvas_pt(wide_fig)[0] - furniture_right_pt >= PANEL_EDGE_CLEARANCE_PT - ONE_OUTPUT_PIXEL_PT


def test_bands_fall_back_to_their_floors_with_nothing_to_measure() -> None:
    fig, axm = create_figure(figsize=("0.25", "0.25"))
    ax = axm.next()
    ax.bar(np.arange(len(COUNTS)), COUNTS)
    ax.set_xticks([])
    ax.set_yticks([])

    pin_panel_axes(fig, ax)
    bands = _bands_pt(fig, ax)

    assert abs(bands["left"] - PANEL_LEFT_FLOOR_PT) < ONE_OUTPUT_PIXEL_PT
    assert abs(bands["right"] - PANEL_RIGHT_FLOOR_PT) < ONE_OUTPUT_PIXEL_PT
    assert abs(bands["bottom"] - PANEL_BOTTOM_FLOOR_PT) < ONE_OUTPUT_PIXEL_PT
    assert abs(bands["top"] - PANEL_TOP_FLOOR_PT) < ONE_OUTPUT_PIXEL_PT


def test_pinning_twice_moves_nothing_and_resizes_nothing() -> None:
    fig, ax, twin = _twin_panel([0, 5_000, 10_000])
    size_before = tuple(fig.get_size_inches())

    pin_panel_axes(fig, ax)
    once = _bands_pt(fig, ax)
    pin_panel_axes(fig, ax)
    twice = _bands_pt(fig, ax)

    for side, band in once.items():
        assert abs(twice[side] - band) < ONE_OUTPUT_PIXEL_PT, f"{side} band moved on the second pin"
    assert twin.get_position().bounds == ax.get_position().bounds
    assert tuple(fig.get_size_inches()) == size_before
