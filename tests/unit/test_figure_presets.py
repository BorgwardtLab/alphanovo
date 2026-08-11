"""Contract for the figure-size presets in ``alphanovo.utils.figures.defaults``."""

import pytest

from alphanovo.utils.figures.defaults import (
    MAX_FONT_PT,
    MAX_LINEWIDTH_PT,
    MIN_FONT_PT,
    MIN_LINEWIDTH_PT,
    plot_settings,
)


def _fractional_presets() -> dict[str, float]:
    """The fractional rungs only: keys like ``"0.33"``, not the named column widths."""
    return {key: width for key, width in plot_settings.preset_sizes.items() if key.replace(".", "").isdigit()}


def test_presets_expose_the_published_column_widths() -> None:
    assert plot_settings.preset_sizes["single"] == 89.0
    assert plot_settings.preset_sizes["one_and_half"] == 136.0
    assert plot_settings.preset_sizes["double"] == 183.0
    assert plot_settings.page_depth_mm == 247.0
    # A figure has to leave room for its legend on the same page.
    assert plot_settings.max_figure_height_mm == 170.0


def test_every_fractional_key_is_a_true_fraction_of_the_double_measure() -> None:
    """A key whose value drifts from its own name is worse than a missing one.

    A script asking for ``"0.33"`` and silently getting half the page produces an oversized panel, and
    nothing catches it until the panel is placed by hand.
    """
    double = plot_settings.preset_sizes["double"]

    assert plot_settings.preset_sizes["1"] == double
    for key, width in _fractional_presets().items():
        assert width == pytest.approx(float(key) * double)


def test_the_fractional_ladder_is_strictly_decreasing() -> None:
    widths = [width for _, width in sorted(_fractional_presets().items(), key=lambda kv: float(kv[0]), reverse=True)]

    assert widths == sorted(widths, reverse=True)
    assert all(width > 0 for width in widths)


def test_the_ladder_reaches_well_below_a_single_column() -> None:
    """A sparse panel must be authorable under a column, or it ships dead margin.

    The ladder used to stop at 0.5 (91.5 mm) and 0.25 (45.7 mm); everything between was rounded up to a
    column, which is how short text tables came to carry 8-16% dead margin.
    """
    presets = plot_settings.preset_sizes
    below_single = [width for width in _fractional_presets().values() if width < presets["single"]]

    assert len(below_single) >= 4
    assert min(below_single) <= 25.0


def test_the_ladder_stops_at_the_measured_floor() -> None:
    """No rung below 0.125.

    Axis furniture does not shrink below the 5 pt floor, so it costs a fixed ~17 mm whatever the canvas: a
    labelled panel keeps 13.6% of its area for data at 0.125 and 4.0% at 0.1, and below 0.1
    ``tight_layout`` returns an axes wider than the figure without raising.
    """
    assert min(float(key) for key in _fractional_presets()) == 0.125


def test_strokes_and_text_stay_inside_the_printable_bands() -> None:
    assert (MIN_LINEWIDTH_PT, MAX_LINEWIDTH_PT) == (0.25, 1.0)
    assert (MIN_FONT_PT, MAX_FONT_PT) == (5, 7)
    assert all(MIN_LINEWIDTH_PT <= width <= MAX_LINEWIDTH_PT for width in plot_settings.linewidths.values())
    assert all(MIN_FONT_PT <= size <= MAX_FONT_PT for size in plot_settings.font_sizes.values())
    assert all(MIN_FONT_PT <= size <= MAX_FONT_PT for size in plot_settings.axes.values())
