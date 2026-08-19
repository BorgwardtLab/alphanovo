"""Assemble the rendered dark-immunopeptidome panels into lettered figure sheets.

:mod:`experiments.dark_immunopeptidome.panels` writes one unlettered panel per file, and
those files go into the final artwork. This module assembles them. It lays the panel
PDFs onto a sheet at 100 %, stamps the panel letters and writes one vector PDF,
without modifying the panels. Illustrator work still starts from the panel files.

Only this module draws letters. A letter baked into a panel file would have to come
out again before that panel could move or change order, so the panel renderer leaves
letters off.

``figure_hl1`` and ``figure_hl2`` are the two manuscript figures, and :func:`assemble`
checks both against the artwork envelope. ``figure_hl_all`` puts every panel on one
sheet for review. Four rows of panels stand 189 mm tall against a 170 mm ceiling, so
that sheet cannot be artwork and skips the check.

Usage
-----
``uv run python -m experiments.dark_immunopeptidome.composite``

Reads the panels from and writes the sheets to
``/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dark_immunopeptidome``.
Override with ``--panel-dir`` and ``--output-dir``.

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
from experiments.dark_immunopeptidome import data
from experiments.dark_immunopeptidome.panels import PANEL_SIZES_MM

MM_PER_INCH = 25.4
POINTS_PER_MM = 72.0 / MM_PER_INCH

# Each row of PANEL_SIZES_MM sums to a double column minus its gutters, so 3 mm is the
# gutter those widths already assume.
COLUMN_GAP_MM = 3.0

# Panels carry their own titles inside their box, so the space between rows only has to
# hold the next row's letter band.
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

# A panel missing from a letter map gets no letter. The three HL2e motif logos are one
# panel of the published figure, so only the first one carries the letter.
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
        Rows of panel names, running left to right and top to bottom.
    letters : dict of str to str
        Letter per panel. A panel absent from the map gets no letter.
    submission : bool
        Whether the sheet is manuscript artwork and must fit the artwork
        envelope. The all-panel review sheet sits over the height ceiling by
        design and sets this false.
    """

    rows: tuple[Row, ...]
    letters: dict[str, str]
    submission: bool


SHEETS: dict[str, Sheet] = {
    "figure_hl1": Sheet(_HL1_ROWS, _HL1_LETTERS, submission=True),
    "figure_hl2": Sheet(_HL2_ROWS, _HL2_LETTERS, submission=True),
    # HL1 and HL2 each letter through e, so plain letters would label two different
    # panels c, two d and two e.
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
        Bottom-left corner of each panel in mm, from the sheet's bottom-left.
        That corner is the PDF coordinate origin.
    """

    rows: tuple[Row, ...]
    size_mm: tuple[float, float]
    placements: dict[str, tuple[float, float]]


def letter_band_mm() -> float:
    """Height reserved above each row for its panel letter.

    This renders a letter and measures it, so the band follows
    :data:`~alphanovo.utils.figures.defaults.plot_settings` when the letter size
    changes.

    Returns
    -------
    float
        Band height in mm, letter plus :data:`LETTER_PADDING_MM` of clearance.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.composite import LETTER_PADDING_MM, letter_band_mm
    >>> letter_band_mm() > LETTER_PADDING_MM
    True
    """
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    assert_manuscript_font()
    figure = plt.figure(figsize=(1.0, 1.0))
    text = figure.text(0.0, 0.0, "b", fontsize=plot_settings.panel_label["size"])
    extent = text.get_window_extent(figure.canvas.get_renderer())
    plt.close(figure)
    return float(extent.height / figure.dpi * MM_PER_INCH + LETTER_PADDING_MM)


def sheet_layout(rows: tuple[Row, ...]) -> Layout:
    """Place every panel of a sheet, measuring from the panels' declared sizes.

    Rows run top to bottom, panels left to right. Each row starts at the left edge
    and its panels share a top edge.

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
    >>> from experiments.dark_immunopeptidome.composite import SHEETS, sheet_layout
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

    This applies only the size from ``plot_settings.panel_label``. Arimo is installed
    as a variable font, and matplotlib treats a variable font as one weight-400 face
    without reaching its weight axis. Asking for the settings' ``"bold"`` gives back
    regular text, byte for byte. Bold the letters during assembly, or install the
    static Arimo faces.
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
    """Stamp the panel PDFs and the letter overlay onto one page. Text stays vector."""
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
