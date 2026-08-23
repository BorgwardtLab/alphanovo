"""Tests for the one self-contained HTML report covering both plasma analyses."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib import image as mpimg

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.plasma_composite import OUTPUT_STEM as COMPOSITE_STEM
from experiments.plasma.panels.plasma_figure_narrative import PANELS as STANDARD_PANELS
from experiments.plasma.panels.unknown_pool_layout import panel_cells
from experiments.plasma.panels.unknown_pool_report import (
    COMPOSITE_DIR,
    COMPOSITES,
    MAIN,
    PANEL_TITLES,
    build,
)

PANEL_HTML = (
    "<!doctype html><html><head><title>p</title></head><body>"
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="4" height="4"/></svg>'
    "</body></html>"
)


@pytest.fixture
def panel_dir(tmp_path: Path) -> Path:
    """One standalone panel per declared stem, as both the SVG and the raster the report needs.

    The narrative inlines each panel's ``.html`` SVG; the layout section measures each panel's
    ``.png`` against its target cell, so a fixture carrying only one of the two builds nothing.
    """
    directory = tmp_path / "panels"
    directory.mkdir()
    for stem in PANEL_TITLES:
        (directory / f"{stem}.html").write_text(PANEL_HTML, encoding="utf-8")
    for _, cell in panel_cells():
        pixels = {
            side: int(plot_settings.preset_sizes[side_preset] / 25.4 * plot_settings.resolution["dpi"])
            for side, side_preset in (("width", cell.cell.width), ("height", cell.cell.height))
        }
        raster = np.full((pixels["height"], pixels["width"], 3), 0.5, dtype=np.float32)
        mpimg.imsave(directory / f"{cell.cell.stem}.png", raster)
    return directory


@pytest.fixture
def standard_panel_dir(tmp_path: Path) -> Path:
    """The standard analysis' composite and panel rasters, which the narrative sections embed."""
    directory = tmp_path / "panels_gated"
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


@pytest.fixture
def diagram_dir(tmp_path: Path) -> Path:
    """A directory holding one rendered diagram."""
    directory = tmp_path / "diagrams"
    directory.mkdir()
    (directory / "example.svg").write_text('<svg viewBox="0 0 4 4"></svg>', encoding="utf-8")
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
    # Pool panels arrive as plates now that the findings live in the manuscript, so the count to
    # hold is one plate per declared panel rather than one embedded Markdown figure.
    assert document.count('class="plate"') >= len(PANEL_TITLES)
    assert 'href="#panels"' in document
    # The unexplained-pool panels are inlined as SVG, so no panel survives as an <img> of a file. The
    # layout and narrative sections do use <img>, but only with the raster embedded, so the rule that
    # matters is that nothing in the document reaches outside it.
    assert 'src="../' not in document
    assert 'src="runs/' not in document
    assert 'src="http' not in document
    assert document.count("<img") == document.count('src="data:image/png;base64,')


def test_both_analyses_reach_the_one_document(document: str) -> None:
    """One document for both analyses, or the standard half is a second file again."""
    assert document.count('<section class="narrative">') == 1
    assert document.count('<section class="layout">') == 1
    assert f'alt="{COMPOSITE_STEM}"' in document
    for note in STANDARD_PANELS:
        assert f'alt="{note.stem}"' in document
    for stem in PANEL_TITLES:
        assert f'alt="{stem}"' in document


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
    (composite_dir / f"{COMPOSITES[0][0]}.png").unlink()

    with pytest.raises(FileNotFoundError, match=f"{COMPOSITES[0][0]}.png"):
        build(panel_dir, standard_panel_dir, composite_dir, tmp_path / "out.html")


def test_the_standard_analysis_comes_first(document: str) -> None:
    """The origin assignment has to be established before the block it could not assign."""
    assert document.index('<section class="narrative">') < document.index('<section class="layout">')


def test_every_heading_of_all_three_groups_is_in_the_contents(document: str) -> None:
    for identifier in ("the-plasma-personal-proteome", "panels", "putting-these-panels-on-a-page"):
        assert f'<li><a href="#{identifier}">' in document or f'<h2 id="{identifier}">' in document
        assert f'<h2 id="{identifier}">' in document


def test_the_narrative_styling_does_not_leak_into_the_report(document: str) -> None:
    """Both merged stylesheets are scoped, so the report's own table header stays sticky."""
    style = document[document.index("<style>") : document.index("</style>")]

    assert "th { color: var(--heading); background: var(--raised); position: sticky; top: 0; }" in style
    assert ".narrative {" in style
    assert style.index("th { color: var(--heading)") < style.index(".narrative {")
    assert style.count("\n:root {") == 1, "only the report declares the palette"
