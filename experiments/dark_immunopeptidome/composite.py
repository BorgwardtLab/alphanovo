"""Assemble the dark-immunopeptidome panels into lettered figure sheets.

The sheet is one matplotlib figure. Panels are re-drawn into it through the same
:func:`~experiments.dark_immunopeptidome.panels.panel_renderers` callables that
:mod:`experiments.dark_immunopeptidome.panels` uses for the standalone tiles, so a
panel on the sheet and its own file are the same drawing, not a copy that can drift.
Each panel gets a subfigure sized to its entry in ``PANEL_SIZES_MM``, and constrained
layout fits the axes plus its labels, title and legend inside that box exactly as it
does on a tile of the same size.

This follows the benchmark figure's approach in
``experiments/benchmark/compositing/render_fig2.py``: one figure, geometry in points,
panel letters stamped by a ``draw_panel_label`` helper and tagged with a GID, then a
battery of validators run after ``fig.canvas.draw()`` and raise rather than emit a
sheet that breaks the artwork rules. The helpers there live in
``alphanovo/utils/figures/{layout,bands}.py`` on the benchmark branch, which is not
merged; the equivalents below are deliberately named and behave the same so the two
can be reconciled mechanically once it lands.

Panel files stay unlettered. Letters exist only here, because only the assembly step
knows the final order, and a letter baked into a panel file would have to come out
again before that panel could move.

``figure_hl1`` and ``figure_hl2`` are the two manuscript figures, and :func:`assemble`
checks both against the artwork envelope. ``figure_hl_all`` puts every panel on one
sheet for review. Four rows of panels stand past the 170 mm ceiling, so that sheet
cannot be artwork and skips the check.

Usage
-----
``uv run python -m experiments.dark_immunopeptidome.composite``

Reads the workbook from and writes the sheets to
``/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dark_immunopeptidome``.
Override with ``--source-data`` and ``--output-dir``.

See ``experiments/dark_immunopeptidome/README.md`` for the layout of the share and
the gaps in the reproduction.
"""

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import typer
from loguru import logger
from matplotlib.figure import Figure, FigureBase
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import (
    COLUMN_WIDTHS_MM,
    MAX_FIGURE_HEIGHT_MM,
    MAX_FONT_PT,
    MIN_FONT_PT,
    plot_settings,
)
from alphanovo.utils.figures.figure import save_figure
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font
from experiments.dark_immunopeptidome import data
from experiments.dark_immunopeptidome.panels import (
    LAYOUT_PAD_IN,
    PANEL_SIZES_MM,
    draw_panel_on,
    panel_renderers,
)

MM_PER_INCH = 25.4

# The gutter the panel widths were sized against: each row of PANEL_SIZES_MM sums to a
# double column minus its gutters.
COLUMN_GAP_MM = 3.0

# Panels carry their own titles inside their box, so the space between rows only has to
# hold the next row's letter band.
ROW_GAP_MM = 3.0

# Clearance between the bottom of a letter and the top of the panel it labels.
LETTER_PADDING_MM = 1.0

# Tagging letters lets the validators hold them to the panel-label size while holding
# every other text to the 5-7 pt band.
PANEL_LABEL_GID_PREFIX = "panel-label-"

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
        Whether the sheet is manuscript artwork and must fit the artwork envelope.
        The all-panel review sheet sits over the height ceiling by design and sets
        this false.
    """

    rows: tuple[Row, ...]
    letters: dict[str, str]
    submission: bool


SHEETS: dict[str, Sheet] = {
    "figure_hl1": Sheet(_HL1_ROWS, _HL1_LETTERS, submission=True),
    "figure_hl2": Sheet(_HL2_ROWS, _HL2_LETTERS, submission=True),
    # Both figures on one sheet: HL1 and HL2 each letter through e, so plain letters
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
    """Resolved geometry of one sheet, in mm.

    The same arithmetic feeds the subfigure grid and the letter positions, so a
    letter cannot drift away from the panel it labels.

    Attributes
    ----------
    rows : tuple
        Rows of panel names, top to bottom.
    size_mm : tuple of float
        Sheet width and height.
    band_mm : float
        Height reserved above every row for its letters.
    outer_heights_mm : tuple of float
        Heights of the outer grid's rows, top to bottom. Letter bands and row gaps
        are rows of their own, so the grid holds the spacing rather than a pad.
    panel_grid_rows : tuple of int
        Outer-grid row index of each panel row, in the order of ``rows``.
    row_widths_mm : tuple of tuple of float
        Per panel row, the widths of its columns, gutters and trailing spacer.
    row_panel_columns : tuple of tuple of int
        Per panel row, the column index each of its panels occupies.
    boxes_mm : dict
        Panel name to ``(left, bottom, width, height)`` measured from the sheet's
        bottom-left, which is the PDF coordinate origin.
    label_anchors_mm : dict
        Panel name to the ``(x, y)`` top-left corner of its letter, same origin.
    """

    rows: tuple[Row, ...]
    size_mm: tuple[float, float]
    band_mm: float
    outer_heights_mm: tuple[float, ...]
    panel_grid_rows: tuple[int, ...]
    row_widths_mm: tuple[tuple[float, ...], ...]
    row_panel_columns: tuple[tuple[int, ...], ...]
    boxes_mm: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    label_anchors_mm: dict[str, tuple[float, float]] = field(default_factory=dict)


def letter_band_mm() -> float:
    """Height reserved above each row for its panel letter.

    Measured from a rendered letter rather than assumed, so the band follows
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
    _apply_style()
    figure = plt.figure(figsize=(1.0, 1.0))
    text = figure.text(0.0, 0.0, "b", fontsize=plot_settings.panel_label["size"])
    extent = text.get_window_extent(figure.canvas.get_renderer())
    plt.close(figure)
    return float(extent.height / figure.dpi * MM_PER_INCH + LETTER_PADDING_MM)


def _apply_style() -> None:
    """Install the manuscript typography, refusing matplotlib's silent font fallback."""
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    assert_manuscript_font()


def sheet_layout(rows: tuple[Row, ...]) -> Layout:
    """Resolve a sheet's geometry from the panels' declared sizes.

    Rows run top to bottom and panels left to right. Each row starts at the left edge,
    its panels share a top edge, and a row narrower than the sheet leaves the slack on
    the right rather than stretching its panels.

    Parameters
    ----------
    rows : tuple
        Rows of panel names.

    Returns
    -------
    Layout
        Sheet size, grid spans, panel boxes and letter anchors.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.composite import SHEETS, sheet_layout
    >>> layout = sheet_layout(SHEETS["figure_hl2"].rows)
    >>> [round(value) for value in layout.size_mm]
    [144, 84]
    >>> sorted(layout.boxes_mm)
    ['hl2_c', 'hl2_d', 'hl2_e_10mer', 'hl2_e_11mer', 'hl2_e_9mer']
    """
    band_mm = letter_band_mm()
    row_heights = [max(PANEL_SIZES_MM[name][1] for name in row) for row in rows]
    row_spans = [sum(PANEL_SIZES_MM[name][0] for name in row) + COLUMN_GAP_MM * (len(row) - 1) for row in rows]
    width_mm = max(row_spans)
    height_mm = sum(row_heights) + band_mm * len(rows) + ROW_GAP_MM * (len(rows) - 1)

    outer_heights: list[float] = []
    panel_grid_rows: list[int] = []
    row_widths: list[tuple[float, ...]] = []
    row_panel_columns: list[tuple[int, ...]] = []
    boxes: dict[str, tuple[float, float, float, float]] = {}
    label_anchors: dict[str, tuple[float, float]] = {}

    top_mm = 0.0
    for index, (row, row_height_mm, row_span_mm) in enumerate(zip(rows, row_heights, row_spans, strict=True)):
        outer_heights.append(band_mm)
        band_top_mm = top_mm
        top_mm += band_mm

        panel_grid_rows.append(len(outer_heights))
        outer_heights.append(row_height_mm)

        widths: list[float] = []
        columns: list[int] = []
        left_mm = 0.0
        for position, name in enumerate(row):
            panel_width_mm, panel_height_mm = PANEL_SIZES_MM[name]
            if position:
                widths.append(COLUMN_GAP_MM)
                left_mm += COLUMN_GAP_MM
            columns.append(len(widths))
            widths.append(panel_width_mm)
            boxes[name] = (left_mm, height_mm - top_mm - panel_height_mm, panel_width_mm, panel_height_mm)
            label_anchors[name] = (left_mm, height_mm - band_top_mm)
            left_mm += panel_width_mm
        if width_mm - row_span_mm > 0:
            widths.append(width_mm - row_span_mm)
        row_widths.append(tuple(widths))
        row_panel_columns.append(tuple(columns))

        top_mm += row_height_mm
        if index != len(rows) - 1:
            outer_heights.append(ROW_GAP_MM)
            top_mm += ROW_GAP_MM

    return Layout(
        rows=rows,
        size_mm=(width_mm, height_mm),
        band_mm=band_mm,
        outer_heights_mm=tuple(outer_heights),
        panel_grid_rows=tuple(panel_grid_rows),
        row_widths_mm=tuple(row_widths),
        row_panel_columns=tuple(row_panel_columns),
        boxes_mm=boxes,
        label_anchors_mm=label_anchors,
    )


def draw_panel_label(fig: Figure, label: str, x_mm: float, y_mm: float, *, gid: str | None = None) -> Text:
    """Stamp one panel letter, in the panel-label style, from the sheet's bottom-left.

    Panel letters are the one element allowed above the 7 pt ceiling, and the size
    comes from :data:`~alphanovo.utils.figures.defaults.plot_settings` so every
    lettered figure letters the same way. Unlike the benchmark's helper this does not
    request a weight: the installed Arimo is a variable font, and matplotlib treats a
    variable font as one weight-400 face without reaching its weight axis, so asking
    for the settings' ``"bold"`` returns regular text byte for byte.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Sheet to draw on.
    label : str
        Letter text.
    x_mm, y_mm : float
        Top-left corner of the letter, in mm from the sheet's bottom-left.
    gid : str, optional
        Artist GID, so a validator can find the letter again after drawing.

    Returns
    -------
    matplotlib.text.Text
        The letter.
    """
    width_mm, height_mm = (size * MM_PER_INCH for size in fig.get_size_inches())
    text = fig.text(
        x_mm / width_mm,
        y_mm / height_mm,
        label,
        ha="left",
        va="top",
        fontsize=plot_settings.panel_label["size"],
    )
    if gid is not None:
        text.set_gid(gid)
    return text


def validate_text_sizes(texts: list[Text], *, panel_label_gid_prefix: str | None = None) -> None:
    """Raise unless every text sits in the manuscript 5-7 pt band.

    Panel letters are the one element allowed above the ceiling, so texts tagged with
    ``panel_label_gid_prefix`` are held to the panel-label size exactly instead.

    Parameters
    ----------
    texts : list of matplotlib.text.Text
        Texts to check.
    panel_label_gid_prefix : str, optional
        GID prefix marking panel letters. Without it every text is held to 5-7 pt,
        which a lettered sheet fails.

    Raises
    ------
    AssertionError
        If any text falls outside the band it is held to.
    """
    bad_sizes = []
    for text in texts:
        if not text.get_text():
            continue
        font_size = float(text.get_fontsize())
        gid = text.get_gid()
        is_label = bool(panel_label_gid_prefix and gid and gid.startswith(panel_label_gid_prefix))
        valid = (
            np.isclose(font_size, plot_settings.panel_label["size"])
            if is_label
            else MIN_FONT_PT <= font_size <= MAX_FONT_PT
        )
        if not valid:
            bad_sizes.append((text.get_text(), font_size))
    if bad_sizes:
        raise AssertionError(f"text outside the manuscript size rules: {bad_sizes[:10]}")


def _sheet_texts(fig: FigureBase) -> list[Text]:
    """Every visible text on a sheet, including the ones inside its panel subfigures.

    Recursion runs over ``subfigs`` rather than filtering ``get_children()`` on
    :class:`~matplotlib.figure.Figure`: a subfigure is a
    :class:`~matplotlib.figure.FigureBase` but not a ``Figure``, so an isinstance
    check against ``Figure`` silently matches nothing and the panels' own legends,
    which :func:`panels._outside_legend` attaches to the subfigure, go unchecked.
    """
    texts = list(fig.texts)
    for legend in fig.legends:
        texts.extend(legend.get_texts())
    for subfigure in fig.subfigs:
        texts.extend(_sheet_texts(subfigure))
    for ax in fig.get_axes():
        texts.extend(ax.texts)
        texts.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
        for axis in (ax.xaxis, ax.yaxis):
            for minor in (False, True):
                texts.extend(axis.get_ticklabels(minor=minor))
        legend = ax.get_legend()
        if legend is not None:
            texts.extend(legend.get_texts())
    return [text for text in texts if text.get_visible()]


def _validate_letters_clear_panels(fig: Figure, layout: Layout, letters: dict[str, str]) -> None:
    """Raise unless each letter sits in its band, clear of the panel it labels.

    A letter that reaches into its panel is drawn over the data; one that reaches
    above the band leaves the page on the sheet's top row.
    """
    renderer = fig.canvas.get_renderer()
    height_mm = layout.size_mm[1]
    points_per_mm = fig.dpi / MM_PER_INCH
    for name, letter in letters.items():
        label = next(text for text in fig.texts if text.get_gid() == f"{PANEL_LABEL_GID_PREFIX}{letter}")
        extent = label.get_window_extent(renderer)
        _, bottom_mm, _, panel_height_mm = layout.boxes_mm[name]
        panel_top_mm = bottom_mm + panel_height_mm
        label_bottom_mm = extent.y0 / points_per_mm
        label_top_mm = extent.y1 / points_per_mm
        if label_bottom_mm < panel_top_mm - 1e-6:
            raise AssertionError(f"letter {letter!r} overlaps panel {name}")
        if label_top_mm > height_mm + 1e-6:
            raise AssertionError(f"letter {letter!r} leaves the top of the sheet")


def render_sheet(name: str, renderers: dict[str, object]) -> Figure:
    """Draw one sheet: every panel re-rendered into it, then lettered and validated.

    Parameters
    ----------
    name : str
        Sheet name, a key of :data:`SHEETS`.
    renderers : dict
        Output of :func:`~experiments.dark_immunopeptidome.panels.panel_renderers`.

    Returns
    -------
    matplotlib.figure.Figure
        The assembled sheet.

    Raises
    ------
    ValueError
        If a sheet meant for submission exceeds the artwork envelope.
    AssertionError
        If a text breaks the size band or a letter does not clear its panel.
    """
    sheet = SHEETS[name]
    layout = sheet_layout(sheet.rows)
    width_mm, height_mm = layout.size_mm
    if sheet.submission and (width_mm > COLUMN_WIDTHS_MM["double"] or height_mm > MAX_FIGURE_HEIGHT_MM):
        raise ValueError(
            f"{name} is {width_mm:.1f} x {height_mm:.1f} mm, outside the "
            f"{COLUMN_WIDTHS_MM['double']:g} x {MAX_FIGURE_HEIGHT_MM:g} mm artwork envelope"
        )

    _apply_style()
    fig = plt.figure(figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH), layout="constrained")
    fig.get_layout_engine().set(w_pad=LAYOUT_PAD_IN, h_pad=LAYOUT_PAD_IN, wspace=0.0, hspace=0.0)
    grid = fig.add_gridspec(len(layout.outer_heights_mm), 1, height_ratios=layout.outer_heights_mm)

    for row, grid_row, widths, columns in zip(
        layout.rows, layout.panel_grid_rows, layout.row_widths_mm, layout.row_panel_columns, strict=True
    ):
        row_figure = fig.add_subfigure(grid[grid_row, 0])
        row_grid = row_figure.add_gridspec(1, len(widths), width_ratios=widths)
        for panel, column in zip(row, columns, strict=True):
            panel_figure = row_figure.add_subfigure(row_grid[0, column])
            draw_panel_on(panel_figure.add_subplot(), renderers[panel])

    for panel, letter in sheet.letters.items():
        x_mm, y_mm = layout.label_anchors_mm[panel]
        draw_panel_label(fig, letter, x_mm, y_mm, gid=f"{PANEL_LABEL_GID_PREFIX}{letter}")

    fig.canvas.draw()
    validate_text_sizes(_sheet_texts(fig), panel_label_gid_prefix=PANEL_LABEL_GID_PREFIX)
    _validate_letters_clear_panels(fig, layout, sheet.letters)
    return fig


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    source_data: Path = typer.Option(
        data.SOURCE_DATA_PATH, "--source-data", help="Path to the published Source Data workbook (.xlsx)."
    ),
    output_dir: Path = typer.Option(data.ARTIFACTS_DIR, "--output-dir", help="Directory for the assembled sheets."),
) -> None:
    """Assemble the two manuscript figures and the all-panel review sheet."""
    plt.switch_backend("Agg")
    output_dir.mkdir(parents=True, exist_ok=True)
    renderers = panel_renderers(data.SourceData(source_data))
    for name in SHEETS:
        figure = render_sheet(name, renderers)
        for suffix in ("pdf", "png"):
            save_figure(figure, f"{name}.{suffix}", str(output_dir))
        width_mm, height_mm = (size * MM_PER_INCH for size in figure.get_size_inches())
        plt.close(figure)
        logger.info(f"wrote {output_dir / name}.pdf ({width_mm:.1f} x {height_mm:.1f} mm)")


if __name__ == "__main__":
    app()
