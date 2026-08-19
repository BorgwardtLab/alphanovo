"""Contracts of the lettered composite sheets.

The rendered panels are not committed, so these tests exercise the layout
arithmetic and the envelope check rather than the assembled PDFs.
"""

from itertools import pairwise

import matplotlib.pyplot as plt
import pytest

from alphanovo.utils.figures.defaults import COLUMN_WIDTHS_MM, MAX_FIGURE_HEIGHT_MM, plot_settings
from figures.dark_immunopeptidome.composite import (
    COLUMN_GAP_MM,
    MM_PER_INCH,
    ROW_GAP_MM,
    SHEETS,
    letter_band_mm,
    sheet_layout,
)
from figures.dark_immunopeptidome.panels import PANEL_SIZES_MM

# Placements accumulate float subtraction down the sheet, so an edge that should
# land on zero can arrive a few femtometres past it.
EDGE_TOLERANCE_MM = 1e-6

SUBMISSION_SHEETS = [name for name, sheet in SHEETS.items() if sheet.submission]


@pytest.fixture(autouse=True)
def _headless_backend():
    """Measuring the letter band renders text: window backends change its metrics."""
    plt.switch_backend("Agg")
    yield
    plt.close("all")


@pytest.mark.parametrize("name", SUBMISSION_SHEETS)
def test_submission_sheet_fits_the_artwork_envelope(name: str) -> None:
    """The two manuscript figures must stay inside the double column and height ceiling."""
    width_mm, height_mm = sheet_layout(SHEETS[name].rows).size_mm
    assert 0 < width_mm <= COLUMN_WIDTHS_MM["double"], name
    assert 0 < height_mm <= MAX_FIGURE_HEIGHT_MM, name


def test_review_sheet_is_excluded_from_the_envelope_check() -> None:
    """Every panel on one sheet exceeds the height ceiling, which is why it is review-only."""
    sheet = SHEETS["figure_hl_all"]
    assert not sheet.submission
    assert sheet_layout(sheet.rows).size_mm[1] > MAX_FIGURE_HEIGHT_MM


@pytest.mark.parametrize("name", list(SHEETS))
def test_sheet_places_every_panel_inside_its_bounds(name: str) -> None:
    """A panel running off the sheet would be silently cropped by the PDF media box."""
    layout = sheet_layout(SHEETS[name].rows)
    width_mm, height_mm = layout.size_mm
    for panel, (left_mm, bottom_mm) in layout.placements.items():
        panel_width_mm, panel_height_mm = PANEL_SIZES_MM[panel]
        assert left_mm >= -EDGE_TOLERANCE_MM, panel
        assert left_mm + panel_width_mm <= width_mm + EDGE_TOLERANCE_MM, panel
        assert bottom_mm >= -EDGE_TOLERANCE_MM, panel
        assert bottom_mm + panel_height_mm <= height_mm + EDGE_TOLERANCE_MM, panel


@pytest.mark.parametrize("name", list(SHEETS))
def test_panels_in_a_row_do_not_overlap(name: str) -> None:
    """Adjacent panels are separated by exactly the declared gutter."""
    layout = sheet_layout(SHEETS[name].rows)
    for row in layout.rows:
        for left_panel, right_panel in pairwise(row):
            left_edge = layout.placements[left_panel][0] + PANEL_SIZES_MM[left_panel][0]
            assert layout.placements[right_panel][0] - left_edge == pytest.approx(COLUMN_GAP_MM)


@pytest.mark.parametrize("name", list(SHEETS))
def test_rows_are_separated_by_the_gap_and_the_next_letter_band(name: str) -> None:
    """The space under a row must clear the following row's letter, not just the gap."""
    layout = sheet_layout(SHEETS[name].rows)
    expected = ROW_GAP_MM + letter_band_mm()
    for upper, lower in pairwise(layout.rows):
        upper_bottom = min(layout.placements[panel][1] for panel in upper)
        lower_top = max(layout.placements[panel][1] + PANEL_SIZES_MM[panel][1] for panel in lower)
        assert upper_bottom - lower_top == pytest.approx(expected)


@pytest.mark.parametrize("name", list(SHEETS))
def test_letters_are_unique_within_a_sheet(name: str) -> None:
    """A letter used twice on one sheet cannot address a single panel in the caption."""
    letters = list(SHEETS[name].letters.values())
    assert len(letters) == len(set(letters))


@pytest.mark.parametrize("name", list(SHEETS))
def test_letters_only_label_panels_the_sheet_places(name: str) -> None:
    """A letter for an absent panel would be drawn at a placement that does not exist."""
    sheet = SHEETS[name]
    placed = {panel for row in sheet.rows for panel in row}
    assert set(sheet.letters) <= placed


def test_every_panel_appears_on_exactly_one_manuscript_sheet() -> None:
    """The two figures must together place the full panel set, with none placed twice."""
    placed = [panel for name in SUBMISSION_SHEETS for row in SHEETS[name].rows for panel in row]
    assert sorted(placed) == sorted(PANEL_SIZES_MM)


def test_letter_band_clears_the_letter_it_holds() -> None:
    """A band shorter than its letter would run the letter into the panel above."""
    figure = plt.figure(figsize=(1.0, 1.0))
    text = figure.text(0.0, 0.0, "b", fontsize=plot_settings.panel_label["size"])
    letter_mm = text.get_window_extent(figure.canvas.get_renderer()).height / figure.dpi * MM_PER_INCH
    assert letter_band_mm() > letter_mm
