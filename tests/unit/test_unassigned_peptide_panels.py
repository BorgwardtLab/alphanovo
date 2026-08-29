"""Tests for the unassigned-pool panels' shared header placement and reassignment marks."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.figure import PANEL_TITLE_INSET_PT, create_figure, set_panel_title
from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    CHANCE_COLOR,
    IG_PUBLIC_COLOR,
    TEXT_COLOR,
    TITLE_SIZE,
)
from experiments.plasma.panels.unassigned_peptide_panels import (
    CENSUS_TOP,
    CLAIMED_CLASSES,
    _finish_layout,
    draw_claim_marks,
)
from experiments.plasma.unassigned_peptides import REASSIGNMENT_CLASSES

# The protein census' header on the cell the composite gives it, which is where a band that was
# never reserved shows up.
CENSUS_HEADER = f"Top {CENSUS_TOP} of 6,695 proteins misread"
# The reassignment counts of the frozen sequence-match run, observed and on its pseudo-reversed twin. The
# panel is the origin donut's outer ring's only printed control, so the numbers are pinned here.
OBSERVED_CLAIMS = pd.Series([12202, 4802, 9826], index=list(REASSIGNMENT_CLASSES))
NULL_CLAIMS = pd.Series([618, 52, 26160], index=list(REASSIGNMENT_CLASSES))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def census_panel() -> tuple[Figure, Axes]:
    """A third-column by quarter-column panel shaped like the protein census."""
    fig, axes = create_figure(figsize=("0.33", "0.25"))
    ax = axes.next()
    positions = np.arange(CENSUS_TOP)
    ax.barh(positions, positions + 1.0)
    ax.set_yticks(positions, [f"SERPINA{index}" for index in positions])
    ax.set_xlabel("Peptides misreading the protein,\nof 17,582 named near misses (log scale)")
    return fig, ax


@pytest.fixture
def claim_panel() -> tuple[Figure, Axes]:
    """The reassignment-null cell, with the frozen run's claims drawn on it."""
    fig, axes = create_figure(figsize=("0.33", "0.15"))
    ax = axes.next()
    draw_claim_marks(ax, OBSERVED_CLAIMS, NULL_CLAIMS)
    return fig, ax


def _title_bounds_pt(fig: Figure, ax: Axes) -> tuple[float, float]:
    fig.canvas.draw()
    extent = ax._left_title.get_window_extent(renderer=fig.canvas.get_renderer())
    points_per_pixel = 72.0 / fig.dpi
    return extent.x0 * points_per_pixel, extent.y1 * points_per_pixel


def _mark_colors(ax: Axes) -> set[str]:
    return {to_hex(color) for collection in ax.collections for color in collection.get_colors()}


def test_finish_layout_places_the_header_at_the_shared_inset(census_panel: tuple[Figure, Axes]) -> None:
    """Every panel in the series has to start its header where the composite stamps its letter."""
    fig, ax = census_panel

    _finish_layout(fig, ax, CENSUS_HEADER, pad=0.3)

    left_pt, top_pt = _title_bounds_pt(fig, ax)
    assert left_pt == pytest.approx(PANEL_TITLE_INSET_PT, abs=0.5)
    assert top_pt < fig.get_size_inches()[1] * 72.0


def test_finish_layout_renders_the_header_at_the_shared_title_size(census_panel: tuple[Figure, Axes]) -> None:
    """Every header in the series goes through this helper, and the composite renders nothing at 7 pt."""
    fig, ax = census_panel

    _finish_layout(fig, ax, CENSUS_HEADER, pad=0.3)

    assert ax._left_title.get_fontsize() == TITLE_SIZE
    assert plot_settings.font_sizes["large"] > TITLE_SIZE


def test_finish_layout_reserves_the_band_that_a_bare_layout_does_not(census_panel: tuple[Figure, Axes]) -> None:
    """The helper exists because the layout only reserves a band for a title already set."""
    fig, ax = census_panel

    fig.tight_layout(pad=0.3)

    with pytest.raises(RuntimeError, match="leaves the"):
        set_panel_title(fig, ax, CENSUS_HEADER)


def test_claim_marks_draw_every_claim_in_the_ring_s_own_colours(claim_panel: tuple[Figure, Axes]) -> None:
    """The panel is the ring's control: a dropped claim leaves a wedge with nothing behind it."""
    _, ax = claim_panel

    bars = {to_hex(patch.get_facecolor()): patch.get_width() for patch in ax.patches}

    assert len(ax.patches) == len(CLAIMED_CLASSES)
    assert bars == {to_hex(CANONICAL_COLOR): 12202.0, to_hex(IG_PUBLIC_COLOR): 4802.0}


def test_claim_marks_never_draw_the_null_in_the_chance_colour(claim_panel: tuple[Figure, Axes]) -> None:
    """``misread-family`` spends the magenta on invented residues in the same figure."""
    _, ax = claim_panel

    inked = (
        {to_hex(patch.get_facecolor()) for patch in ax.patches}
        | _mark_colors(ax)
        | {to_hex(text.get_color()) for text in ax.texts}
    )

    assert to_hex(CHANCE_COLOR) not in inked
    assert _mark_colors(ax) == {to_hex(TEXT_COLOR)}


def test_claim_marks_put_one_mark_per_claim_at_its_null_count(claim_panel: tuple[Figure, Axes]) -> None:
    """A mark that misses its count would assert an enrichment the run does not carry."""
    _, ax = claim_panel

    marks = sorted(segment[0][0] for collection in ax.collections for segment in collection.get_segments())

    assert marks == [52.0, 618.0]


def test_claim_marks_print_both_counts_and_the_enrichment(claim_panel: tuple[Figure, Axes]) -> None:
    """The log scale trades absolute magnitude away, so every number stays printed on its row."""
    _, ax = claim_panel

    printed = [text.get_text() for text in ax.texts]

    assert printed == [
        "12,202   20\u00d7",
        "618 in the pseudo-reversed null",
        "4,802   92\u00d7",
        "52",
    ]
