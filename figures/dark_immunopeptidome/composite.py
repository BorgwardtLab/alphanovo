"""Assemble the rendered dark-immunopeptidome panels into lettered figure sheets.

:mod:`figures.dark_immunopeptidome.panels` emits one unlettered panel per file,
which is what gets placed in the final artwork. This module performs the
assembly step on those files: it lays the panel PDFs out on a sheet at 100 %,
stamps the panel letters, and writes the result as a single vector PDF. The
panels themselves are never modified, so the sheet is a convenience for review
and a starting point for Illustrator, not a replacement for either.

Letters are drawn only here. A letter baked into a panel file has to be removed
before that panel can be re-placed or re-ordered, which is why the panel
renderer leaves them out.

``figure_hl1`` and ``figure_hl2`` are the two manuscript figures and are checked
against the artwork envelope. ``figure_hl_all`` stacks every panel on one sheet
for review only: four rows of panels stand 189 mm tall, past the 170 mm ceiling,
so it is not submittable and is not checked.

Usage
-----
``uv run python -m figures.dark_immunopeptidome.composite``

Reads the panels from and writes the sheets to
``/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dark_immunopeptidome``.
Override with ``--panel-dir`` and ``--output-dir`` to work off the share.

See ``experiments/dark_immunopeptidome/README.md`` for the layout of the share and
the gaps in the reproduction.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import typer
from loguru import logger
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation

from alphanovo.utils.figures.defaults import COLUMN_WIDTHS_MM, MAX_FIGURE_HEIGHT_MM, plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font
from figures.dark_immunopeptidome import data
from figures.dark_immunopeptidome.panels import PANEL_SIZES_MM

MM_PER_INCH = 25.4
POINTS_PER_MM = 72.0 / MM_PER_INCH

# The gutter the panel widths were sized against: each row of PANEL_SIZES_MM sums
# to a double column less its gutters.
COLUMN_GAP_MM = 3.0

# Panels carry their own titles inside their box, so the space between rows holds
# nothing but the next row's letter band and has only to read as a gap.
ROW_GAP_MM = 3.0

# Clearance between the letter's baseline and the top of the panel it labels.
LETTER_PADDING_MM = 1.0

Row = tuple[str, ...]

_HL1_ROWS: tuple[Row, ...] = (
    ("hl1_a", "hl1_b", "hl1_c", "hl1_d", "hl1_e"),
    ("hl1_f", "hl1_g", "hl1_h"),
)
_HL2_ROWS: tuple[Row, ...] = (
    ("hl2_c", "hl2_d"),
    ("hl2_e_9mer", "hl2_e_10mer", "hl2_e_11mer"),
)

# A panel missing from a letter map carries no letter: the three HL2e motif logos
# are one lettered panel of the published figure, so only the first is labelled.
_HL1_LETTERS = {
    "hl1_a": "a",
    "hl1_b": "b",
    "hl1_c": "c",
    "hl1_d": "d",
    "hl1_e": "e",
    "hl1_f": "f",
    "hl1_g": "g",
    "hl1_h": "h",
}
_HL2_LETTERS = {"hl2_c": "c", "hl2_d": "d", "hl2_e_9mer": "e"}


@dataclass(frozen=True)
class Sheet:
    """One assembled sheet: which panels, in what order, under what letters.

    Attributes
    ----------
    rows : tuple
        Rows of panel names, laid out left to right and top to bottom.
    letters : dict of str to str
        Letter per panel. Panels absent from the map are drawn unlabelled.
    submission : bool
        Whether the sheet is manuscript artwork and must fit the artwork
        envelope. The all-panel review sheet is knowingly over the height
        ceiling and sets this false.
    """

    rows: tuple[Row, ...]
    letters: dict[str, str]
    submission: bool


SHEETS: dict[str, Sheet] = {
    "figure_hl1": Sheet(_HL1_ROWS, _HL1_LETTERS, submission=True),
    "figure_hl2": Sheet(_HL2_ROWS, _HL2_LETTERS, submission=True),
    # Both figures on one sheet: HL1 and HL2 each run through e, so plain letters
    # would label two different panels c, two d and two e.
    "figure_hl_all": Sheet(
        _HL1_ROWS + _HL2_ROWS,
        {
            **{panel: f"HL1{letter}" for panel, letter in _HL1_LETTERS.items()},
            **{panel: f"HL2{letter}" for panel, letter in _HL2_LETTERS.items()},
        },
        submission=False,
    ),
}


@dataclass(frozen=True)
class Layout:
    """Resolved geometry of one sheet.

    Attributes
    ----------
    rows : tuple
        Rows of panel names, top to bottom.
    size_mm : tuple of float
        Sheet width and height in mm.
    placements : dict of str to tuple of float
        Bottom-left corner of each panel in mm, measured from the sheet's
        bottom-left, matching the PDF coordinate origin.
    """

    rows: tuple[Row, ...]
    size_mm: tuple[float, float]
    placements: dict[str, tuple[float, float]]


def letter_band_mm() -> float:
    """Height reserved above each row for its panel letter.

    Measured from a rendered letter rather than assumed, so the band tracks
    :data:`~alphanovo.utils.figures.defaults.plot_settings` if the letter size
    changes.

    Returns
    -------
    float
        Band height in mm, letter plus :data:`LETTER_PADDING_MM` of clearance.

    Example
    -------
    >>> from figures.dark_immunopeptidome.composite import letter_band_mm
    >>> round(letter_band_mm(), 1)
    3.1
    """
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    assert_manuscript_font()
    figure = plt.figure(figsize=(1.0, 1.0))
    text = figure.text(0.0, 0.0, "b", fontsize=plot_settings.panel_label["size"])
    extent = text.get_window_extent(figure.canvas.get_renderer())
    plt.close(figure)
    return extent.height / figure.dpi * MM_PER_INCH + LETTER_PADDING_MM


def sheet_layout(rows: tuple[Row, ...]) -> Layout:
    """Place every panel of a sheet, measuring from the panels' declared sizes.

    Panels are laid out left to right and top to bottom, each row left-aligned
    and its panels sharing a top edge.

    Parameters
    ----------
    rows : tuple
        Rows of panel names.

    Returns
    -------
    Layout
        Sheet size and panel placements.

    Example
    -------
    >>> from figures.dark_immunopeptidome.composite import SHEETS, sheet_layout
    >>> layout = sheet_layout(SHEETS["figure_hl2"].rows)
    >>> [round(value) for value in layout.size_mm]
    [144, 84]
    >>> sorted(layout.placements)
    ['hl2_c', 'hl2_d', 'hl2_e_10mer', 'hl2_e_11mer', 'hl2_e_9mer']
    """
    band_mm = letter_band_mm()
    row_widths = [sum(PANEL_SIZES_MM[name][0] for name in row) + COLUMN_GAP_MM * (len(row) - 1) for row in rows]
    row_heights = [max(PANEL_SIZES_MM[name][1] for name in row) for row in rows]
    width_mm = max(row_widths)
    height_mm = sum(row_heights) + band_mm * len(rows) + ROW_GAP_MM * (len(rows) - 1)

    placements: dict[str, tuple[float, float]] = {}
    top_mm = height_mm
    for row, row_height_mm in zip(rows, row_heights, strict=True):
        top_mm -= band_mm
        left_mm = 0.0
        for name in row:
            panel_width_mm, panel_height_mm = PANEL_SIZES_MM[name]
            placements[name] = (left_mm, top_mm - panel_height_mm)
            left_mm += panel_width_mm + COLUMN_GAP_MM
        top_mm -= row_height_mm + ROW_GAP_MM
    return Layout(rows=rows, size_mm=(width_mm, height_mm), placements=placements)


def _letter_overlay(layout: Layout, letters: dict[str, str]) -> plt.Figure:
    """Draw the sheet's panel letters on a transparent canvas of the sheet's size.

    Only ``plot_settings.panel_label["size"]`` is applied. Arimo is installed as a
    variable font, and matplotlib registers a variable font as a single weight-400
    face without instancing its weight axis, so passing the settings' ``"bold"``
    renders byte-identical regular text while claiming otherwise. Letters are
    bolded during assembly, or by installing the static Arimo faces.
    """
    width_mm, height_mm = layout.size_mm
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    assert_manuscript_font()
    figure = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH))
    figure.patch.set_alpha(0.0)
    for row in layout.rows:
        for name in row:
            if name not in letters:
                continue
            left_mm, bottom_mm = layout.placements[name]
            top_mm = bottom_mm + PANEL_SIZES_MM[name][1] + LETTER_PADDING_MM
            figure.text(
                left_mm / width_mm,
                top_mm / height_mm,
                letters[name],
                fontsize=plot_settings.panel_label["size"],
                ha="left",
                va="bottom",
            )
    return figure


def _compose_pdf(layout: Layout, panel_dir: Path, overlay_path: Path, output_path: Path) -> None:
    """Stamp the panel PDFs and the letter overlay onto one page, keeping text vector."""
    width_mm, height_mm = layout.size_mm
    writer = PdfWriter()
    sheet: PageObject = writer.add_blank_page(width_mm * POINTS_PER_MM, height_mm * POINTS_PER_MM)
    for row in layout.rows:
        for name in row:
            left_mm, bottom_mm = layout.placements[name]
            panel = PdfReader(panel_dir / f"{name}.pdf").pages[0]
            sheet.merge_transformed_page(
                panel, Transformation().translate(left_mm * POINTS_PER_MM, bottom_mm * POINTS_PER_MM)
            )
    sheet.merge_page(PdfReader(overlay_path).pages[0])
    with output_path.open("wb") as handle:
        writer.write(handle)


def _compose_png(layout: Layout, panel_dir: Path, overlay_path: Path, output_path: Path) -> None:
    """Build the raster proof from the panel PNGs at the same geometry."""
    width_mm, height_mm = layout.size_mm
    dpi = plot_settings.resolution["dpi"]
    to_px = dpi / MM_PER_INCH
    sheet = Image.new("RGBA", (round(width_mm * to_px), round(height_mm * to_px)), (255, 255, 255, 255))
    for row in layout.rows:
        for name in row:
            left_mm, bottom_mm = layout.placements[name]
            panel = Image.open(panel_dir / f"{name}.png").convert("RGBA")
            top_mm = height_mm - bottom_mm - PANEL_SIZES_MM[name][1]
            sheet.alpha_composite(panel, (round(left_mm * to_px), round(top_mm * to_px)))
    overlay = Image.open(overlay_path).convert("RGBA").resize(sheet.size)
    sheet.alpha_composite(overlay)
    sheet.convert("RGB").save(output_path, dpi=(dpi, dpi))


def assemble(name: str, panel_dir: Path, output_dir: Path) -> tuple[float, float]:
    """Assemble one lettered sheet as a vector PDF plus a PNG proof.

    Parameters
    ----------
    name : str
        Sheet name, a key of :data:`SHEETS`.
    panel_dir : pathlib.Path
        Directory holding the rendered panel PDFs and PNGs.
    output_dir : pathlib.Path
        Directory for the assembled sheet.

    Returns
    -------
    tuple of float
        Sheet width and height in mm.

    Raises
    ------
    ValueError
        If a sheet meant for submission exceeds the artwork envelope.
    """
    sheet = SHEETS[name]
    layout = sheet_layout(sheet.rows)
    width_mm, height_mm = layout.size_mm
    if sheet.submission and (width_mm > COLUMN_WIDTHS_MM["double"] or height_mm > MAX_FIGURE_HEIGHT_MM):
        raise ValueError(
            f"{name} is {width_mm:.1f} x {height_mm:.1f} mm, outside the "
            f"{COLUMN_WIDTHS_MM['double']:g} x {MAX_FIGURE_HEIGHT_MM:g} mm artwork envelope"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay = _letter_overlay(layout, sheet.letters)
    overlay_pdf = output_dir / f"{name}_letters.pdf"
    overlay_png = output_dir / f"{name}_letters.png"
    overlay.savefig(overlay_pdf, transparent=True)
    overlay.savefig(overlay_png, transparent=True, dpi=plot_settings.resolution["dpi"])
    plt.close(overlay)
    _compose_pdf(layout, panel_dir, overlay_pdf, output_dir / f"{name}.pdf")
    _compose_png(layout, panel_dir, overlay_png, output_dir / f"{name}.png")
    overlay_pdf.unlink()
    overlay_png.unlink()
    return layout.size_mm


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    panel_dir: Path = typer.Option(data.ARTIFACTS_DIR, "--panel-dir", help="Directory holding the rendered panels."),
    output_dir: Path = typer.Option(data.ARTIFACTS_DIR, "--output-dir", help="Directory for the assembled sheets."),
) -> None:
    """Assemble the two manuscript figures and the all-panel review sheet."""
    plt.switch_backend("Agg")
    for name in SHEETS:
        width_mm, height_mm = assemble(name, panel_dir, output_dir)
        logger.info(f"wrote {output_dir / name}.pdf ({width_mm:.1f} x {height_mm:.1f} mm)")


if __name__ == "__main__":
    app()
