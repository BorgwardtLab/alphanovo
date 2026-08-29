"""Tests for the one self-contained HTML report covering both plasma analyses."""

import re
from pathlib import Path

import numpy as np
import pytest
from matplotlib import image as mpimg

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.panel_style import FIGURE_STEM as COMPOSITE_STEM
from experiments.plasma.panels.panel_style import PANEL_SIZES_MM
from experiments.plasma.panels.plasma_figure_narrative import ORDER
from experiments.plasma.panels.plasma_figure_narrative import PANELS as STANDARD_PANELS
from experiments.plasma.panels.unassigned_peptide_layout import panel_cells
from experiments.plasma.panels.unassigned_peptide_report import (
    COMPOSITE_DIR,
    COMPOSITES,
    MAIN,
    build,
)


@pytest.fixture
def panel_dir(tmp_path: Path) -> Path:
    """The unassigned-pool panel rasters, sized to the cells the layout proposal measures them in."""
    directory = tmp_path / "pool_panels"
    directory.mkdir()
    for _, cell in panel_cells():
        pixels = {
            side: int(PANEL_SIZES_MM[side_preset] / 25.4 * plot_settings.resolution["dpi"])
            for side, side_preset in (("width", cell.cell.width), ("height", cell.cell.height))
        }
        raster = np.full((pixels["height"], pixels["width"], 3), 0.5, dtype=np.float32)
        mpimg.imsave(directory / f"{cell.cell.stem}.png", raster)
    return directory


@pytest.fixture
def standard_panel_dir(tmp_path: Path) -> Path:
    """The standard analysis' composite and panel rasters, which the narrative sections embed."""
    directory = tmp_path / "standard_panels"
    directory.mkdir()
    for stem in (COMPOSITE_STEM, *(note.stem for note in STANDARD_PANELS)):
        mpimg.imsave(directory / f"{stem}.png", np.full((20, 40, 3), 0.5, dtype=np.float32))
    return directory


@pytest.fixture
def composite_dir(tmp_path: Path) -> Path:
    """The composites this repository emits, one raster per figure declared against that directory.

    The standard composite is declared against the standard panel directory instead, so it is
    written by :func:`standard_panel_dir` and must not appear here.
    """
    directory = tmp_path / "composites"
    directory.mkdir()
    for stem, _, _, source, _ in COMPOSITES:
        if source == COMPOSITE_DIR:
            mpimg.imsave(directory / f"{stem}.png", np.full((30, 60, 3), 0.5, dtype=np.float32))
    return directory


def test_the_build_refuses_to_drop_a_panel(tmp_path: Path, standard_panel_dir: Path, composite_dir: Path) -> None:
    """Every declared panel must be rendered, or the report silently omits a figure."""
    empty = tmp_path / "no_panels"
    empty.mkdir()

    with pytest.raises(FileNotFoundError, match="render it before building"):
        build(empty, standard_panel_dir, composite_dir, tmp_path / "out.html")


@pytest.fixture
def document(tmp_path: Path, panel_dir: Path, standard_panel_dir: Path, composite_dir: Path) -> str:
    """The one built document, assembled from rendered panels alone."""
    output = tmp_path / "out.html"

    build(panel_dir, standard_panel_dir, composite_dir, output)
    return output.read_text(encoding="utf-8")


def test_the_build_produces_one_self_contained_document(document: str) -> None:
    assert document.startswith("<!doctype html>")
    # One plate per note: the note is what makes a panel readable, so a plate without one is a panel
    # the reader has to guess at.
    assert document.count('class="plate"') == len(STANDARD_PANELS)
    assert f"{len(STANDARD_PANELS)} panels" in document
    assert 'href="#the-figure-panel-by-panel"' in document
    assert document.count("<img") == document.count('src="data:image/png;base64,')


def test_nothing_in_the_document_points_outside_it(document: str) -> None:
    """A reference that is not an anchor or a data URI is a file the reader has to have too."""
    references = re.findall(r'(?:src|href)="([^"]*)"', document)

    assert references
    assert [reference for reference in references if not reference.startswith(("#", "data:"))] == []


def test_every_data_panel_is_explained_in_full(document: str) -> None:
    """Four fields per panel, or the document is back to captions for some panels and prose for others."""
    for note in STANDARD_PANELS:
        assert f'alt="{note.stem}"' in document
        assert note.encoding
        assert note.numbers
        assert note.support
        assert note.caveat


def test_the_lettered_panels_come_first_in_composite_order(document: str) -> None:
    """The figure is read a to i, so the document that explains it is too."""
    lettered = ORDER[0][1]
    positions = [document.index(f'alt="{stem}"') for stem in lettered]

    assert positions == sorted(positions)
    assert max(positions) < min(document.index(f'alt="{stem}"') for _, stems in ORDER[1:] for stem in stems)


def test_a_rendered_panel_with_no_note_stops_the_build(
    tmp_path: Path, panel_dir: Path, standard_panel_dir: Path, composite_dir: Path
) -> None:
    """A panel nobody wrote a note for must fail the build by name, not slip out of the document."""
    mpimg.imsave(standard_panel_dir / "plasma_forgotten_panel.png", np.full((20, 40, 3), 0.5, dtype=np.float32))

    with pytest.raises(ValueError, match="plasma_forgotten_panel"):
        build(panel_dir, standard_panel_dir, composite_dir, tmp_path / "out.html")


def test_a_pool_panel_nothing_shows_stops_the_build(
    tmp_path: Path, panel_dir: Path, standard_panel_dir: Path, composite_dir: Path
) -> None:
    """A rendered pool panel the document never reaches is a panel the reader never sees.

    A note is enough to carry one, because the narrative embeds and explains every noted stem.
    A panel with neither a note nor a figure has nowhere to appear, and that is what must fail.
    """
    orphan = "unassigned_orphan_panel"
    mpimg.imsave(panel_dir / f"{orphan}.png", np.full((20, 40, 3), 0.5, dtype=np.float32))

    with pytest.raises(ValueError, match=orphan):
        build(panel_dir, standard_panel_dir, composite_dir, tmp_path / "out.html")


def test_both_analyses_reach_the_one_document(document: str) -> None:
    """One document for both analyses, or the standard half is a second file again."""
    assert document.count('<section class="narrative">') == 1
    assert document.count('<section class="layout">') == 1
    assert f'alt="{COMPOSITE_STEM}"' in document
    for _, cell in panel_cells():
        assert f'alt="{cell.cell.stem}"' in document


def test_every_emitted_figure_is_shown_as_artwork(document: str) -> None:
    """The document showed the panels and named the composites in prose but never showed them.

    A reader looking for the figure the panels assemble into found a composite from the previous
    render and no joint figure at all, so each one is embedded and each one is checked.
    """
    assert document.count('<figure class="artwork">') == len(COMPOSITES)
    for stem, letters, _, _, _ in COMPOSITES:
        assert f'alt="{stem}"' in document
        for panel, letter in letters.items():
            assert f"<b>{letter}</b> {panel}" in document


def test_the_paper_leads_with_exactly_one_composite(document: str) -> None:
    """One main figure, or the paper is split across composites again and the reader joins them."""
    main = [entry for entry in COMPOSITES if entry[2] == MAIN]

    assert len(main) == 1
    assert document.count('<h2 id="the-main-paper-figure">') == 1
    # Compared on the images, not the headings: every heading also appears in the contents list, so a
    # position taken from the heading text is the nav entry rather than the section.
    lead = document.index(f'alt="{main[0][0]}"')
    assert all(lead < document.index(f'alt="{stem}"') for stem, _, role, _, _ in COMPOSITES if role != MAIN)


def test_a_missing_composite_is_refused(
    tmp_path: Path, panel_dir: Path, standard_panel_dir: Path, composite_dir: Path
) -> None:
    """A figure that was never composed must stop the build, not quietly leave a gap in the page."""
    stem, _, _, source, _ = COMPOSITES[0]
    # Each composite declares the directory it is read from, and the standard one is emitted beside
    # its own panels rather than into the composites directory.
    (composite_dir if source == COMPOSITE_DIR else standard_panel_dir).joinpath(f"{stem}.png").unlink()

    with pytest.raises(FileNotFoundError, match=f"{stem}.png"):
        build(panel_dir, standard_panel_dir, composite_dir, tmp_path / "out.html")


def test_the_standard_analysis_comes_first(document: str) -> None:
    """The origin assignment has to be established before the block it could not assign."""
    assert document.index('<section class="narrative">') < document.index('<section class="layout">')


def test_every_panel_group_is_navigable_from_the_contents(document: str) -> None:
    """Thirty-four panels need a contents list, so every group heading has an id and a nav entry."""
    headings = ["the-plasma-personal-proteome", "putting-these-panels-on-a-page"]
    headings += [re.sub(r"[^a-z0-9]+", "-", heading.casefold()).strip("-") for heading, _ in ORDER]
    for identifier in headings:
        assert f'<h2 id="{identifier}">' in document
        assert f'<li><a href="#{identifier}">' in document


def test_the_narrative_styling_does_not_leak_into_the_report(document: str) -> None:
    """Both merged stylesheets are scoped, so the report's own table header stays sticky."""
    style = document[document.index("<style>") : document.index("</style>")]

    assert "th { color: var(--heading); background: var(--raised); position: sticky; top: 0; }" in style
    assert ".narrative {" in style
    assert style.index("th { color: var(--heading)") < style.index(".narrative {")
    assert style.count("\n:root {") == 1, "only the report declares the palette"
