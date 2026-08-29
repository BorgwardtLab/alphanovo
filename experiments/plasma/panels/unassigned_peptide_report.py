"""Build one self-contained HTML report for both plasma analyses.

The report combines the standard personal-proteome analysis, the unassigned-pool analysis, their
panel notes, and their composites. It refuses to build when a rendered panel lacks a note or a
place in the report.
"""

import re
from html import escape, unescape
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.panel_style import DEFAULT_OUT_DIR
from experiments.plasma.panels.panel_style import FIGURE_STEM as STANDARD_STEM
from experiments.plasma.panels.plasma_composite import PANEL_LETTERS as STANDARD_LETTERS
from experiments.plasma.panels.plasma_figure_narrative import (
    NOTES,
    data_panels,
    missing_panel_notes,
    narrative_sections,
)
from experiments.plasma.panels.plasma_figure_narrative import STYLE as NARRATIVE_STYLE
from experiments.plasma.panels.unassigned_peptide_composite import OUTPUT_STEM as POOL_STEM
from experiments.plasma.panels.unassigned_peptide_composite import PANEL_LETTERS as POOL_LETTERS
from experiments.plasma.panels.unassigned_peptide_layout import STYLE as LAYOUT_STYLE
from experiments.plasma.panels.unassigned_peptide_layout import embed_panel, layout_sections, load_plates

app = typer.Typer(add_completion=False)

DEFAULT_PANEL_DIR = DEFAULT_OUT_DIR / "unassigned"
DEFAULT_STANDARD_PANEL_DIR = DEFAULT_OUT_DIR
DEFAULT_OUTPUT = Path("runs/plasma/unassigned_peptides/plasma_unassigned_peptide_report.html")
TITLE = "The plasma personal proteome and its unassigned peptides"
# The bridging section between the two analyses: the standard analysis has just finished assigning an
# origin to every confirmed peptide, and the sections after this point take the block it could not
# assign. The two arms label that block with different numbers because they stand at different
# acceptance stages, and a reader who meets 24,344 in the flow and 26,830 forty millimetres later
# will otherwise read them as two measurements of one thing. The nesting stated here was verified by
# intersecting the confirmed set from peptide_confirmations.tsv with the unassigned set from
# personal_origins/peptide_origins.tsv.
BRIDGE_SECTION = (
    '<section class="bridge">\n'
    "<h2>The block the origin assignment could not explain</h2>\n"
    "<p>The flow above ends in a block it calls <b>Unassigned, 24,344</b>. Everything after this "
    "point is that block, and it is labelled <b>26,830</b> throughout, so the two numbers need "
    "reconciling before either is quoted.</p>\n"
    "<p>They are the same block at two acceptance stages, and the smaller is a strict subset of the "
    "larger. Both arms read one origin table, <code>personal_origins/peptide_origins.tsv</code>, "
    "which assigns 48,995 accepted peptides and leaves 26,830 unassigned. The flow panel draws only "
    "AlphaNovo sequences that a paired DIA run independently confirmed at <code>Q &le; 0.01</code>, "
    "40,537 of 102,598, so its terminal block is the confirmed part of that pool: 24,344, or 90.7% "
    "of it. The remaining <b>2,486</b> are unassigned peptides no paired DIA run confirmed as an "
    "AlphaNovo sequence. Intersecting the two tables returns exactly those counts.</p>\n"
    "<p>So the analysis below is not restricted to the confirmed subset: it was frozen on the full "
    "26,830. Its conclusion &mdash; that the pool is de novo error rather than novel protein &mdash; "
    "is not a claim about the 2,486 either way. What the difference does forbid is a figure that "
    "places the flow beside these panels without saying which stage each one stands at.</p>\n"
    "</section>\n"
)
# Every composite these panels assemble into, and which one the paper leads with. The figure is the
# standard composite; the pool composite stays reachable as a supplement for the case where the
# unassigned-pool analysis is carried by its own figure. `source` selects the directory a raster is
# read from, because the standard composite is emitted beside its own panels.
MAIN, SUPPLEMENT = "main", "supplement"
COMPOSITE_DIR, STANDARD_DIR = "composites", "standard"
COMPOSITES: tuple[tuple[str, dict[str, str], str, str, str], ...] = (
    (
        STANDARD_STEM,
        STANDARD_LETTERS,
        MAIN,
        STANDARD_DIR,
        "The figure: what the search bought, the origins it could name, how the antibody signal "
        "splits across donors, and the antibody-domain coverage of what it retained.",
    ),
    (
        POOL_STEM,
        POOL_LETTERS,
        SUPPLEMENT,
        COMPOSITE_DIR,
        "The unassigned pool on its own, for the case where that half is carried by its own figure.",
    ),
)
DEFAULT_COMPOSITE_DIR = Path("runs/plasma/composites")


STYLE = """
:root {
  color-scheme: dark;
  --page: #2e3440;
  --card: #3b4252;
  --raised: #434c5e;
  --border: #4c566a;
  --body: #d8dee9;
  --heading: #eceff4;
  --accent: #88c0d0;
  --good: #a3be8c;
  --warn: #ebcb8b;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; background: var(--page); }
body {
  margin: 0;
  background: var(--page);
  color: var(--body);
  font: 16px/1.6 "Arimo", "Helvetica Neue", Arial, sans-serif;
}
main, header { width: min(calc(100% - 2rem), 62rem); margin-inline: auto; }
header { padding-block: 2.5rem 1rem; border-bottom: 1px solid var(--border); }
h1, h2, h3, h4 { color: var(--heading); line-height: 1.25; }
h1 { font-size: 1.9rem; margin: 0 0 0.5rem; }
h2 { font-size: 1.4rem; margin: 2.5rem 0 0.75rem; padding-top: 0.5rem; border-top: 1px solid var(--border); }
h3 { font-size: 1.12rem; margin: 1.75rem 0 0.5rem; color: var(--accent); }
p, li { margin: 0.6rem 0; }
a { color: var(--accent); }
strong { color: var(--heading); }
code {
  background: var(--raised);
  padding: 0.1rem 0.32rem;
  border-radius: 4px;
  font: 0.86em/1.4 ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
pre {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.9rem 1.1rem;
  overflow-x: auto;
}
pre code { background: none; padding: 0; font-size: 0.82rem; }
table { width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 0.9rem; }
th, td { padding: 0.4rem 0.6rem; border-bottom: 1px solid var(--border); text-align: left; }
th { color: var(--heading); background: var(--raised); position: sticky; top: 0; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
tbody tr:hover { background: #364756; }
blockquote { margin: 1rem 0; padding: 0.6rem 1rem; border-left: 3px solid var(--warn); background: var(--card); }
nav ul { list-style: none; padding: 0; display: flex; flex-wrap: wrap; gap: 0.45rem; }
nav a {
  display: inline-block;
  padding: 0.28rem 0.6rem;
  border: 1px solid var(--border);
  border-radius: 999px;
  background: var(--card);
  text-decoration: none;
  font-size: 0.86rem;
}
nav a:hover, nav a:focus-visible { border-color: var(--accent); }
/* Spans, not figures: Markdown puts a standalone image inside a paragraph, where a block element
   is invalid and gets reparented. These carry the block behaviour instead. */
.figure {
  display: block;
  margin: 1.25rem 0;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: var(--card);
}
.figcaption {
  display: block;
  padding: 0.5rem 0.9rem;
  background: var(--raised);
  color: var(--heading);
  font-size: 0.86rem;
  font-weight: 600;
}
.plate { display: block; background: #ffffff; padding: 0.9rem; overflow-x: auto; text-align: center; }
/* Panels are authored at manuscript width, a few hundred points. Scaling the vector up for
   screen reading costs nothing and does not touch the emitted panel files. */
.plate > svg { display: inline-block; width: min(100%, 52rem); height: auto; }
.claim { display: block; padding: 0.6rem 0.9rem 0.3rem; border-top: 1px solid var(--border); font-size: 0.86rem; }
.claim b { color: var(--good); }
.reading { display: block; padding: 0 0.9rem 0.6rem; font-size: 0.86rem; opacity: 0.92; }
.reading b { color: var(--accent); }
.summary { color: #8fbcbb; margin: 0.25rem 0 1rem; font-size: 0.94rem; }
/* The join between the two analyses. Marked because it is the one place a reader crosses from one
   arm to the other, and the numbers on either side differ. */
.bridge { border-left: 3px solid var(--accent); background: var(--card); border-radius: 0 8px 8px 0;
          padding: 0.2rem 1.1rem 0.8rem; margin: 2.5rem 0; }
/* Emitted composites, drawn at true millimetre scale: the width is set inline in mm, so a page that
   is 183 mm wide is 183 mm wide here. max-width keeps a narrow viewport from overflowing. Named
   `artwork` and not `plate`: the narrative already uses `.plate` for its own panel frames, and one
   class with two meanings in one stylesheet puts a border around nine panels that never asked. */
.artwork { margin: 1.5rem 0; }
.artwork img { display: block; max-width: 100%; height: auto; background: #ffffff;
               border: 1px solid var(--border); }
.artwork figcaption { margin-top: 0.4rem; font-size: 0.86rem; color: var(--body); max-width: 80ch; }
.artwork figcaption b { color: var(--accent); }
.artwork .spec { display: block; margin-top: 0.2rem; color: #97a1b0; font-size: 0.78rem;
                 font-variant-numeric: tabular-nums; }
@media print {
  :root { color-scheme: light; }
  html, body { background: white; color: #2e3440; }
  h1, h2, h3, h4, strong, th { color: #2e3440; }
  figure, pre, table { break-inside: avoid; }
  figure { background: white; }
  nav { display: none; }
}
""".strip()


def composite_sections(composite_dir: Path, standard_dir: Path) -> str:
    """Render the main-paper figure and the supplementary composites at true millimetre scale.

    The layout sections show these same cells as an annotated specification. This shows the pages the
    compositor actually produced, which is what goes to assembly, so a figure whose panels have been
    re-rendered since it was composed is visible here rather than only on disk.

    Parameters
    ----------
    composite_dir : pathlib.Path
        Directory holding the composites this repository emits for the paper.
    standard_dir : pathlib.Path
        Directory holding the standard analysis' own composite, beside its panels.

    Returns
    -------
    str
        HTML fragment opening at ``<h2>``, with every composite inlined as a ``data:`` URI. Exactly
        one figure sits under the main heading; the rest are grouped beneath it as supplements.

    Raises
    ------
    FileNotFoundError
        If a declared composite has not been rendered.
    ValueError
        If the declarations do not name exactly one main figure.
    """
    directories = {COMPOSITE_DIR: composite_dir, STANDARD_DIR: standard_dir}
    main = [entry for entry in COMPOSITES if entry[2] == MAIN]
    if len(main) != 1:
        raise ValueError(f"the paper takes exactly one main figure, not {len(main)}")
    blocks: dict[str, list[str]] = {MAIN: [], SUPPLEMENT: []}
    for stem, letters, role, source, purpose in COMPOSITES:
        plate = embed_panel(directories[source] / f"{stem}.png")
        order = " &middot; ".join(f"<b>{letter}</b> {escape(panel)}" for panel, letter in letters.items())
        blocks[role].append(
            f'<figure class="artwork"><img alt="{escape(stem)}" src="{plate.uri}" '
            f'style="width:{plate.width_mm:.3f}mm">'
            f"<figcaption><b>{escape(stem)}</b> &mdash; {purpose}"
            f'<span class="spec">{plate.width_mm:.1f} &times; {plate.height_mm:.1f} mm at '
            f"{plot_settings.resolution['dpi']} dpi &middot; {order}</span></figcaption></figure>"
        )
    return (
        '<section class="plates">\n<h2>The main-paper figure</h2>\n'
        '<p class="lede">One composite carries the paper. Both analyses reach it, because the block '
        "the origin assignment could not explain is the subject of the second half and a reader should "
        "not have to join two figures to see that. Drawn at true millimetre scale, so what is legible "
        "here is what is legible on the page; panel letters are stamped during composition and nowhere "
        "else, which is why the standalone panels carry none.</p>\n"
        f"{blocks[MAIN][0]}\n"
        "<h2>Superseded composites</h2>\n"
        '<p class="lede">Earlier cuts of the same panels, kept because each still carries something '
        "the main figure has no room for.</p>\n" + "\n".join(blocks[SUPPLEMENT]) + "\n</section>\n"
    )


def _write_atomic_text(output: Path, document: str) -> None:
    """Replace ``output`` with ``document`` in one step, so a failed build leaves the old report intact."""
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(document)
        temporary.chmod(output.stat().st_mode & 0o777 if output.exists() else 0o644)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def add_heading_anchors(html: str) -> tuple[str, list[tuple[str, str]]]:
    """Give every second-level heading an id and return the contents list in document order."""
    contents: list[tuple[str, str]] = []
    used: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        text = match.group(1)
        # The right-aligned size/fill metric on a layout heading is decoration; the contents list
        # reads the heading, not the badge. Entities are resolved because the contents entry is
        # re-escaped when it is written, and `&mdash;` escaped twice reaches the reader verbatim.
        stripped = re.sub(r"<[^>]+>", "", re.sub(r'<span class="metric">.*?</span>', "", text, flags=re.DOTALL))
        plain = unescape(stripped)
        identifier = re.sub(r"[^a-z0-9]+", "-", plain.casefold()).strip("-")
        while identifier in used:
            identifier += "-x"
        used.add(identifier)
        contents.append((identifier, plain))
        return f'<h2 id="{identifier}">{text}</h2>'

    return re.sub(r"<h2>(.*?)</h2>", replace, html, flags=re.DOTALL), contents


def build(
    panel_dir: Path,
    standard_panel_dir: Path,
    composite_dir: Path,
    output: Path,
) -> Path:
    """Render both plasma analyses into one self-contained HTML document.

    Parameters
    ----------
    report : pathlib.Path
        Unassigned-pool findings Markdown.
    figure_index : pathlib.Path
        Unassigned-pool figure-index Markdown.
    panel_dir : pathlib.Path
        Directory of standalone unassigned-pool panel HTML and PNG.
    standard_panel_dir : pathlib.Path
        Directory holding the standard analysis' composite and panel PNGs.
    composite_dir : pathlib.Path
        Directory holding the emitted composite PNGs.
    output : pathlib.Path
        Destination HTML.

    Returns
    -------
    pathlib.Path
        The document written.
    """
    # The unassigned-pool findings live in the manuscript, not in a Markdown file beside this
    # builder: two copies of the same prose drifted every time a threshold moved. What remains here
    # is what a Markdown document could not carry -- the panels themselves, each with the note that
    # says what it encodes, what it prints and what it does not show -- so the pool half is assembled
    # from plates rather than parsed.
    #
    # Both guards run before anything is embedded: their job is to refuse the build, not to audit a
    # document that has already been written.
    rendered = data_panels((panel_dir, standard_panel_dir))
    missing_note_stems = missing_panel_notes(rendered)
    if missing_note_stems:
        raise ValueError(
            "these rendered panels have no note in plasma_figure_narrative.PANELS, so the document "
            f"would carry them unassigned or drop them silently: {list(missing_note_stems)}"
        )
    plates = load_plates(panel_dir)
    body = "\n".join(
        section
        for section in (
            narrative_sections(standard_panel_dir),
            BRIDGE_SECTION,
            composite_sections(composite_dir, standard_panel_dir),
            layout_sections(plates),
        )
        if section
    )
    body, contents = add_heading_anchors(body)
    embedded = set(plates)
    # A pool panel is lost only when nothing shows it. A composite that places it is one way; the
    # narrative section that embeds and explains it is another, and the figure cut left three
    # panels in the second case only. What must still fail is a rendered panel this document never
    # reaches at all.
    carried = set(STANDARD_LETTERS) | set(NOTES)
    unplaced = sorted(set(data_panels((panel_dir,))) - embedded - carried)
    if unplaced:
        raise ValueError(f"these rendered pool panels are shown by nothing, so they would be lost: {unplaced}")
    panels = len(rendered)
    navigation = "\n".join(f'<li><a href="#{identifier}">{escape(text)}</a></li>' for identifier, text in contents)
    document = (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(TITLE)}</title>\n"
        f"<style>\n{STYLE}\n{LAYOUT_STYLE}\n{NARRATIVE_STYLE}\n</style>\n</head>\n<body>\n"
        f'<header id="top">\n<h1>{escape(TITLE)}</h1>\n'
        f'<p class="summary">{panels} panels and the standard composite embedded &middot; '
        "one self-contained file &middot; no network required</p>\n"
        f'<nav aria-label="Contents"><ul>\n{navigation}\n</ul></nav>\n</header>\n'
        f"<main>\n{body}\n</main>\n</body>\n</html>\n"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic_text(output, document)
    logger.info("Wrote {} ({:.1f} MB, {} panels, {} sections)", output, len(document) / 1e6, panels, len(contents))
    return output


@app.command()
def render(
    panel_dir: Annotated[Path, typer.Option(help="Directory of standalone panel HTML.")] = DEFAULT_PANEL_DIR,
    standard_panel_dir: Annotated[
        Path, typer.Option(help="Directory of standard composite and panel PNGs.")
    ] = DEFAULT_STANDARD_PANEL_DIR,
    composite_dir: Annotated[Path, typer.Option(help="Directory of emitted composite PNGs.")] = DEFAULT_COMPOSITE_DIR,
    output: Annotated[Path, typer.Option(help="Destination HTML.")] = DEFAULT_OUTPUT,
) -> None:
    """Build the one self-contained HTML report covering both plasma analyses."""
    build(panel_dir, standard_panel_dir, composite_dir, output)


if __name__ == "__main__":
    app()
