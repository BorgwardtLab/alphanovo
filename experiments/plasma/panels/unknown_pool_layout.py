"""Propose the composite geometry for the eleven unexplained-pool panels, drawn at true scale.

The panels are authored one per file and none of them can be rescaled once rendered: their text is
baked in at a physical point size, so a panel dropped into a cell of a different size leaves the
journal's 5-7 pt band. Composing them is therefore not a scaling problem but a re-rendering
problem, and the only way to see which panels have to be re-rendered is to draw every cell at its
exact millimetre size and hold the raster on disk against it.

This builds that comparison as a section of the single unexplained-pool report. Each proposed figure
is a block exactly as wide as the double column, each cell is a box at its exact target size in CSS
``mm`` units, and each cell carries its current native size beside its target, so the re-render list
falls out of the picture rather than out of a spreadsheet. Any part of a row band no cell covers is
hatched: an inefficiency that is shaded is one that cannot be argued away.

Every millimetre in the layout tables is derived from ``plot_settings.preset_sizes``; the native
sizes are measured from the panel rasters. The two arguments the document makes about the geometry
-- that the set cannot be one figure, and that these row tilings are the ones the preset ladder
allows -- are computed here rather than asserted, because a hand-carried number in a layout
rationale is a number that stops being true the first time a panel changes size.

Nothing here renders or moves a panel, and nothing here writes a file: ``unknown_pool_report`` owns
the one HTML document and calls :func:`layout_sections` for this part of it. Panels stay unlettered
in their own files; the letters drawn on the cells are a preview of what a composite stamps, at the
8 pt the composite uses. Panels also keep the white background they were authored on: only the page
chrome is Nord.
"""

import base64
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from string import ascii_lowercase

from alphanovo.utils.figures.defaults import COLUMN_WIDTHS_MM, plot_settings
from experiments.plasma.panels.plasma_composite import LETTER_POINT_SIZE
from experiments.plasma.panels.plasma_figure_narrative import _read_panel

PAGE_WIDTH_MM = plot_settings.preset_sizes["double"]
HEIGHT_CEILING_MM = plot_settings.max_figure_height_mm
# Panels are rasterised on a shared pixel grid, so a preset asked for 91.5 mm arrives as the 91.44 mm
# that 1080 px at 300 dpi measures. One pixel is the finest difference a re-render could remove.
RASTER_PIXEL_MM = 25.4 / plot_settings.resolution["dpi"]
# The fractional ladder: everything in preset_sizes that is a fraction of the double column rather
# than a named journal column.
LADDER: tuple[str, ...] = tuple(key for key in plot_settings.preset_sizes if key not in COLUMN_WIDTHS_MM)
# The smallest band that still holds a data panel with its axis furniture at 5-7 pt.
MIN_DATA_BAND = "0.25"
# A4 minus a 25 mm margin top and bottom: the height a figure would have if it were handed a whole
# printed page rather than the journal's artwork ceiling.
A4_TEXT_HEIGHT_MM = 297.0 - 2 * 25.0
# AGENTS.md asks a panel's ink to fill 92% of both axes; the same bar applies to a composite's cells
# covering the block they are printed in.
FILL_TARGET = 0.92


@dataclass(frozen=True, slots=True)
class Cell:
    """One tile of a proposed composite.

    Parameters
    ----------
    stem : str
        Panel stem, matching ``<stem>.png`` in the panel directory.
    width : str
        Key into ``plot_settings.preset_sizes`` giving the cell's width.
    height : str
        Key into ``plot_settings.preset_sizes`` giving the cell's height.
    reserved : bool
        The cell holds space for an artifact that does not exist yet.
    """

    stem: str
    width: str
    height: str
    reserved: bool = False


@dataclass(frozen=True, slots=True)
class FigureSpec:
    """One proposed figure as rows of cells in reading order.

    Parameters
    ----------
    key : str
        Short figure identifier used in headings and tables.
    title : str
        Figure title.
    role : str
        What the figure is for, in one sentence.
    rows : tuple of tuple of Cell
        Rows top to bottom, cells left to right.
    """

    key: str
    title: str
    role: str
    rows: tuple[tuple[Cell, ...], ...]


# Two panels of this series were promoted into the main plasma composite -- `unknown_misread_family`
# and `unknown_protein_census` -- so they are not placed here: the main figure owns their size, and a
# proposal that still tiled them would report a re-render note against the size the composite needs.
# What is left is the pool's own evidence, and the two panels the origin donut's outer ring replaced
# in the main figure lead it, because the ring's admissibility rule is the argument they make.
FIGURES: tuple[FigureSpec, ...] = (
    FigureSpec(
        key="U1",
        title="What the unassigned pool is",
        role=(
            "The main pool figure: how far the explanation ladder reaches, where the null stops being "
            "able to follow an anchor, which databases account for the reach, and what the residual is "
            "made of."
        ),
        rows=(
            (
                Cell("unknown_explanation_ladder", "0.5", "0.25"),
                Cell("unknown_anchor_threshold", "0.5", "0.25"),
            ),
            (
                Cell("unknown_source_reach", "0.5", "0.33"),
                Cell("unknown_anchor_families", "0.5", "0.33"),
            ),
            (
                Cell("unknown_mass_shift", "0.5", "0.25"),
                Cell("unknown_composition", "0.5", "0.25"),
            ),
        ),
    ),
    FigureSpec(
        key="U2",
        title="Supporting evidence for the unassigned pool",
        role=(
            "The supplementary figure: the distance structure the null has to reproduce, and whether "
            "anyone else has ever published the same sequence."
        ),
        rows=(
            (
                Cell("unknown_distance_profile", "0.58", "0.33"),
                Cell("unknown_observed_null_legend", "0.4", "0.33", reserved=True),
            ),
            (Cell("unknown_public_evidence", "0.4", "0.25"),),
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class PlacedCell:
    """A cell resolved to millimetres and given its composite letter.

    Parameters
    ----------
    cell : Cell
        The declared cell.
    letter : str
        Composite letter, restarting at ``a`` in every figure.
    width_mm : float
        Target width.
    height_mm : float
        Target height.
    """

    cell: Cell
    letter: str
    width_mm: float
    height_mm: float

    @property
    def presets(self) -> str:
        """Return the target's preset pair, as written in ``create_figure``."""
        return f'("{self.cell.width}", "{self.cell.height}")'


@dataclass(frozen=True, slots=True)
class PlacedRow:
    """One row band of a resolved figure.

    Parameters
    ----------
    cells : tuple of PlacedCell
        Cells left to right.
    band_mm : float
        Band height, equal to every cell's height.
    used_mm : float
        Summed cell width.
    dead_mm : float
        Width of the band no cell covers.
    """

    cells: tuple[PlacedCell, ...]
    band_mm: float
    used_mm: float
    dead_mm: float


@dataclass(frozen=True, slots=True)
class PlacedFigure:
    """A figure resolved to millimetres.

    Parameters
    ----------
    spec : FigureSpec
        The declared figure.
    rows : tuple of PlacedRow
        Rows top to bottom.
    height_mm : float
        Summed band heights.
    covered_mm2 : float
        Area the cells cover.
    """

    spec: FigureSpec
    rows: tuple[PlacedRow, ...]
    height_mm: float
    covered_mm2: float

    @property
    def page_mm2(self) -> float:
        """Return the area of the figure's bounding block."""
        return PAGE_WIDTH_MM * self.height_mm

    @property
    def fill(self) -> float:
        """Return the fraction of the bounding block the cells cover."""
        return self.covered_mm2 / self.page_mm2

    @property
    def cells(self) -> tuple[PlacedCell, ...]:
        """Return every cell of the figure in reading order."""
        return tuple(cell for row in self.rows for cell in row.cells)


@dataclass(frozen=True, slots=True)
class Plate:
    """One panel raster, embedded and measured.

    Parameters
    ----------
    uri : str
        ``data:`` URI carrying the PNG.
    width_mm : float
        Native width at the shared resolution.
    height_mm : float
        Native height at the shared resolution.
    """

    uri: str
    width_mm: float
    height_mm: float


def place_figure(spec: FigureSpec) -> PlacedFigure:
    """Resolve a figure's presets to millimetres and check it against the artwork limits.

    Parameters
    ----------
    spec : FigureSpec
        The declared figure.

    Returns
    -------
    PlacedFigure
        The figure with every cell, row and total resolved.

    Raises
    ------
    ValueError
        A row is wider than the double column, a row band is not flush with its cells, or the
        figure is taller than the height ceiling.
    """
    letters = iter(ascii_lowercase)
    rows: list[PlacedRow] = []
    for index, row in enumerate(spec.rows, start=1):
        cells = tuple(
            PlacedCell(
                cell=cell,
                letter=next(letters),
                width_mm=plot_settings.preset_sizes[cell.width],
                height_mm=plot_settings.preset_sizes[cell.height],
            )
            for cell in row
        )
        band_mm = max(cell.height_mm for cell in cells)
        ragged = [cell for cell in cells if band_mm - cell.height_mm > RASTER_PIXEL_MM]
        if ragged:
            raise ValueError(
                f"{spec.key} row {index} is not flush: "
                + ", ".join(
                    f"{cell.cell.stem} is {cell.height_mm:.1f} mm in a {band_mm:.1f} mm band" for cell in ragged
                )
            )
        used_mm = sum(cell.width_mm for cell in cells)
        if used_mm - PAGE_WIDTH_MM > RASTER_PIXEL_MM:
            raise ValueError(
                f"{spec.key} row {index} is {used_mm:.1f} mm wide, over the {PAGE_WIDTH_MM:.1f} mm double column"
            )
        rows.append(PlacedRow(cells=cells, band_mm=band_mm, used_mm=used_mm, dead_mm=PAGE_WIDTH_MM - used_mm))
    height_mm = sum(row.band_mm for row in rows)
    if height_mm - HEIGHT_CEILING_MM > RASTER_PIXEL_MM:
        raise ValueError(f"{spec.key} is {height_mm:.1f} mm tall, over the {HEIGHT_CEILING_MM:.1f} mm ceiling")
    covered_mm2 = sum(cell.width_mm * row.band_mm for row in rows for cell in row.cells)
    return PlacedFigure(spec=spec, rows=tuple(rows), height_mm=height_mm, covered_mm2=covered_mm2)


LAYOUT: tuple[PlacedFigure, ...] = tuple(place_figure(spec) for spec in FIGURES)
SET_FILL = sum(figure.covered_mm2 for figure in LAYOUT) / sum(figure.page_mm2 for figure in LAYOUT)


def panel_cells() -> tuple[tuple[PlacedFigure, PlacedCell], ...]:
    """Return every cell that holds a rendered panel, with the figure it belongs to.

    Returns
    -------
    tuple of tuple of (PlacedFigure, PlacedCell)
        Cells in reading order, reserved cells excluded.
    """
    return tuple((figure, cell) for figure in LAYOUT for cell in figure.cells if not cell.cell.reserved)


def embed_panel(path: Path) -> Plate:
    """Read one panel raster, measure it and embed it as a ``data:`` URI.

    Parameters
    ----------
    path : pathlib.Path
        Panel PNG.

    Returns
    -------
    Plate
        The embedded raster and its size in millimetres at the shared resolution.

    Raises
    ------
    FileNotFoundError
        The panel has not been rendered.
    ValueError
        The file is not a PNG.
    """
    raster, width_px = _read_panel(path)
    # IHDR carries width then height as big-endian uint32; _read_panel returns the first of the pair.
    height_px = int.from_bytes(raster[20:24], "big")
    uri = "data:image/png;base64," + base64.b64encode(raster).decode("ascii")
    return Plate(uri=uri, width_mm=width_px * RASTER_PIXEL_MM, height_mm=height_px * RASTER_PIXEL_MM)


def load_plates(panel_dir: Path) -> dict[str, Plate]:
    """Embed and measure every panel the layout places.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory holding the standalone panel PNGs.

    Returns
    -------
    dict of str to Plate
        One entry per placed panel, keyed by stem.
    """
    return {cell.cell.stem: embed_panel(panel_dir / f"{cell.cell.stem}.png") for _, cell in panel_cells()}


def rerender_notes(cell: PlacedCell, plate: Plate) -> tuple[str, ...]:
    """Return what has to change for a panel to arrive at its target cell size.

    Parameters
    ----------
    cell : PlacedCell
        The target cell.
    plate : Plate
        The panel as rendered.

    Returns
    -------
    tuple of str
        One phrase per dimension that differs by more than a raster pixel; empty when the panel
        already matches its cell.
    """
    notes: list[str] = []
    if abs(plate.width_mm - cell.width_mm) > RASTER_PIXEL_MM:
        direction = "wider" if cell.width_mm > plate.width_mm else "narrower"
        notes.append(f"width {plate.width_mm:.1f} → {cell.width_mm:.1f} mm ({direction})")
    if abs(plate.height_mm - cell.height_mm) > RASTER_PIXEL_MM:
        direction = "taller" if cell.height_mm > plate.height_mm else "shorter"
        notes.append(f"height {plate.height_mm:.1f} → {cell.height_mm:.1f} mm ({direction})")
    return tuple(notes)


def panel_command(stem: str) -> str:
    """Return the ``unknown_pool_panels`` subcommand that renders a panel.

    Parameters
    ----------
    stem : str
        Panel stem.

    Returns
    -------
    str
        Typer subcommand name.

    Example
    -------
    >>> from experiments.plasma.panels.unknown_pool_layout import panel_command
    >>> panel_command("unknown_explanation_ladder")
    'explanation-ladder'
    """
    return stem.removeprefix("unknown_").replace("_", "-")


def smallest_shelf_stack(
    panels: Sequence[tuple[str, float, float]], width_mm: float
) -> tuple[tuple[tuple[str, ...], ...], float]:
    """Return the shortest packing of panels into rows no wider than ``width_mm``.

    Parameters
    ----------
    panels : collections.abc.Sequence of tuple of (str, float, float)
        Name, width and height in millimetres.
    width_mm : float
        Row width the shelves must not exceed.

    Returns
    -------
    tuple of tuple of str
        Shelves in stacking order, each a tuple of panel names.
    float
        Total height: the sum of each shelf's tallest panel.

    Raises
    ------
    ValueError
        No shelf can hold one of the panels.

    Notes
    -----
    Exact, not greedy. A greedy shelf packer's answer depends on the order it is fed, so it cannot
    support a claim about what a panel set costs. This enumerates every partition into shelves by
    dynamic programming over subsets, which is ``3 ** n`` work: negligible at eleven panels, and it
    turns "the best arrangement I found" into "the best arrangement there is".

    Example
    -------
    >>> from experiments.plasma.panels.unknown_pool_layout import smallest_shelf_stack
    >>> shelves, height = smallest_shelf_stack([("a", 60.0, 30.0), ("b", 60.0, 20.0)], 183.0)
    >>> shelves
    (('a', 'b'),)
    >>> height
    30.0
    """
    count = len(panels)
    if count == 0:
        raise ValueError("a shelf packing needs at least one panel")
    states = 1 << count
    fits = [False] * states
    band = [0.0] * states
    for mask in range(1, states):
        members = [index for index in range(count) if mask >> index & 1]
        fits[mask] = sum(panels[index][1] for index in members) - width_mm <= RASTER_PIXEL_MM
        band[mask] = max(panels[index][2] for index in members)
    best = [math.inf] * states
    shelf = [0] * states
    best[0] = 0.0
    for mask in range(1, states):
        # Pinning the lowest-numbered panel to the shelf under consideration visits each partition once.
        pinned = mask & -mask
        submask = mask
        while submask:
            if submask & pinned and fits[submask]:
                candidate = band[submask] + best[mask ^ submask]
                if candidate < best[mask]:
                    best[mask] = candidate
                    shelf[mask] = submask
            submask = (submask - 1) & mask
    remaining = states - 1
    if math.isinf(best[remaining]):
        raise ValueError(f"a panel is wider than the {width_mm:.1f} mm row")
    shelves: list[tuple[str, ...]] = []
    while remaining:
        chosen = shelf[remaining]
        shelves.append(tuple(panels[index][0] for index in range(count) if chosen >> index & 1))
        remaining ^= chosen
    return tuple(shelves), best[states - 1]


def exact_row_tilings() -> tuple[tuple[str, str], ...]:
    """Return every pair of ladder presets whose widths tile the double column exactly.

    Returns
    -------
    tuple of tuple of (str, str)
        Preset pairs, wider member first.

    Example
    -------
    >>> from experiments.plasma.panels.unknown_pool_layout import exact_row_tilings
    >>> exact_row_tilings()
    (('0.75', '0.25'), ('0.5', '0.5'))
    """
    return tuple(
        pair
        for pair in itertools.combinations_with_replacement(LADDER, 2)
        if abs(sum(plot_settings.preset_sizes[key] for key in pair) - PAGE_WIDTH_MM) <= RASTER_PIXEL_MM
    )


def tallest_stack(bands: int, floor: str) -> tuple[tuple[str, ...], float]:
    """Return the tallest stack of preset bands that stays under the height ceiling.

    Parameters
    ----------
    bands : int
        Number of rows.
    floor : str
        Preset key giving the shortest band the stack may use.

    Returns
    -------
    tuple of str
        Preset keys, tallest band first.
    float
        Stack height in millimetres.

    Example
    -------
    >>> from experiments.plasma.panels.unknown_pool_layout import tallest_stack
    >>> presets, height = tallest_stack(3, "0.25")
    >>> presets
    ('0.33', '0.33', '0.25')
    >>> round(height, 2)
    166.53
    """
    shortest = plot_settings.preset_sizes[floor]
    usable = [key for key in LADDER if plot_settings.preset_sizes[key] >= shortest]
    stacks = [
        (combination, sum(plot_settings.preset_sizes[key] for key in combination))
        for combination in itertools.combinations_with_replacement(usable, bands)
    ]
    allowed = [stack for stack in stacks if stack[1] - HEIGHT_CEILING_MM <= RASTER_PIXEL_MM]
    if not allowed:
        raise ValueError(f"no stack of {bands} bands of at least {shortest:.1f} mm fits the ceiling")
    return max(allowed, key=lambda stack: stack[1])


# Scoped under `.layout` with CSS nesting, because these rules live inside the report's own
# stylesheet: a bare `table` or `h2` rule here would restyle the whole document. The report's
# palette is the same Nord set under different variable names, so the aliases below let every rule
# beneath keep the names it was written with.
STYLE = """
.layout {
  --line: var(--border); --text: var(--body); --head: var(--heading);
  --muted: #97a1b0; --bad: #bf616a;

  *, *::before, *::after { box-sizing: border-box; }
  h2 { display: flex; flex-wrap: wrap; gap: .5rem 1.25rem;
       align-items: baseline; justify-content: space-between; }
  h2 .metric { font-size: .78rem; font-weight: 600; letter-spacing: .04em; color: var(--muted);
               font-variant-numeric: tabular-nums; text-transform: uppercase; }
  h2 .metric b { color: var(--good); font-weight: 700; }
  h2 .metric b.short { color: var(--warn); }
  p { max-width: 80ch; }
  p.lede { color: var(--muted); }
  .cards { display: flex; flex-wrap: wrap; gap: .55rem; margin: 1.4rem 0 0; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 6px;
          padding: .5rem .85rem; min-width: 8.5rem; }
  .card b { display: block; color: var(--accent); font-size: 1.15rem; font-variant-numeric: tabular-nums; }
  .card span { color: var(--muted); font-size: .7rem; letter-spacing: .06em; text-transform: uppercase; }
  .card.good b { color: var(--good); }
  .card.warn b { color: var(--warn); }
  .ruler { height: 5mm; margin-top: .4rem;
           background: repeating-linear-gradient(to right, var(--accent) 0 .25mm, transparent .25mm 10mm);
           border-bottom: 1px solid var(--accent); }
  .ruler-note { color: var(--muted); font-size: .8rem; margin: .35rem 0 0; }
  .sheet { background: var(--card); box-shadow: 0 0 0 1px var(--line); margin: 0 0 1rem; }
  .band { display: flex; align-items: stretch; }
  .cell { position: relative; flex: 0 0 auto; overflow: hidden; background: #ffffff; }
  .cell img { display: block; width: 100%; height: 100%; object-fit: contain; }
  .cell::after { content: ""; position: absolute; inset: 0; pointer-events: none;
                 border: 1px solid var(--line); }
  .cell.good::after { border-color: var(--good); }
  .cell.warn::after { border: 1.5px solid var(--warn); }
  .cell.reserved { background: var(--raised); }
  .cell.reserved::after { border: 1.5px dashed var(--accent); }
  .letter { position: absolute; top: 0; left: 0; z-index: 2; display: block;
            padding: .5mm 1.1mm; background: var(--accent); color: #2e3440;
            font-weight: 700; line-height: 1; }
  .tag { position: absolute; left: 0; right: 0; bottom: 0; z-index: 2; padding: .6mm 1.1mm .8mm;
         background: rgba(46, 52, 64, .93); border-top: 1px solid var(--line);
         font-size: 5.5pt; line-height: 1.4; }
  .tag .top { display: flex; justify-content: space-between; gap: 1.5mm; }
  .tag .who { color: var(--accent); font-weight: 700; }
  .tag .state { letter-spacing: .07em; text-transform: uppercase; white-space: nowrap; }
  .tag.good .state { color: var(--good); }
  .tag.warn .state { color: var(--warn); }
  .tag .spec { display: block; color: var(--text); font-variant-numeric: tabular-nums; }
  .tag .fix { display: block; color: var(--warn); font-variant-numeric: tabular-nums; }
  .hold { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center;
          justify-content: center; gap: .8mm; padding: 2mm; text-align: center;
          color: var(--muted); font-size: 6pt; line-height: 1.4; }
  .hold b { color: var(--accent); font-size: 7pt; letter-spacing: .1em; text-transform: uppercase; }
  .hold .spec { font-variant-numeric: tabular-nums; }
  .dead { position: relative; flex: 0 0 auto; display: flex; align-items: center; justify-content: center;
          border: 1px solid var(--bad);
          background: repeating-linear-gradient(135deg, rgba(191, 97, 106, .38) 0 3px,
                      rgba(46, 52, 64, .92) 3px 8px); }
  .dead span { writing-mode: vertical-rl; white-space: nowrap; font-size: 5.5pt; color: var(--head);
               letter-spacing: .06em; }
  table { width: 100%; border-collapse: collapse; font-size: .85rem; margin: 0 0 1.5rem; }
  th, td { text-align: left; padding: .42rem .6rem; border-bottom: 1px solid var(--line);
           vertical-align: top; background: none; position: static; }
  th { color: var(--muted); font-size: .68rem; letter-spacing: .08em; text-transform: uppercase;
       font-weight: 600; }
  td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
  td.stem { color: var(--head); white-space: nowrap; }
  tr.rerender { background: rgba(235, 203, 139, .07); }
  tr.rerender td.change { color: var(--warn); }
  tr.held td { color: var(--muted); }
  .chip { display: inline-block; min-width: 1.3rem; padding: 0 .3rem; border-radius: 3px;
          background: var(--accent); color: #2e3440; font-weight: 700; text-align: center; }
  .chip.held { background: var(--line); color: var(--head); }
  ul.flags { list-style: none; margin: 0 0 1.5rem; padding: 0; display: grid; gap: .5rem; }
  ul.flags li { background: var(--card); border-left: 3px solid var(--warn); border-radius: 0 5px 5px 0;
                padding: .6rem .9rem; }
  ul.flags li.clear { border-left-color: var(--good); }
  .flags .who { color: var(--head); font-weight: 600; }
  .flags .how { display: block; color: var(--text); font-variant-numeric: tabular-nums; font-size: .87rem; }
  .flags .fixcmd { display: block; margin-top: .25rem; color: var(--muted); font-size: .8rem; }
}
""".strip()


def _cell_box(cell: PlacedCell, plate: Plate | None) -> str:
    style = f"width:{cell.width_mm:.3f}mm;height:{cell.height_mm:.3f}mm"
    target = f"target {cell.width_mm:.1f} \u00d7 {cell.height_mm:.1f} mm {cell.presets}"
    letter = f'<span class="letter" style="font-size:{LETTER_POINT_SIZE:g}pt">{cell.letter}</span>'
    if plate is None:
        return (
            f'<div class="cell reserved" style="{style}">{letter}'
            f'<div class="hold"><b>reserved</b>'
            f'<span class="who">{escape(cell.cell.stem)}</span>'
            f'<span class="spec">{escape(target)}</span>'
            "<span>shared observed/null legend &mdash; not rendered yet. "
            "create_legend_figure measures its own canvas, so this is the space budget for it.</span>"
            "</div></div>"
        )
    notes = rerender_notes(cell, plate)
    state = "warn" if notes else "good"
    native = f"native {plate.width_mm:.1f} \u00d7 {plate.height_mm:.1f} mm"
    fix = f'<span class="fix">re-render: {escape("; ".join(notes))}</span>' if notes else ""
    return (
        f'<div class="cell {state}" style="{style}">{letter}'
        f'<img alt="{escape(cell.cell.stem)}" src="{plate.uri}">'
        f'<div class="tag {state}">'
        f'<span class="top"><span class="who">{escape(cell.cell.stem)}</span>'
        f'<span class="state">{"re-render" if notes else "fits"}</span></span>'
        f'<span class="spec">{escape(target)} · {escape(native)}</span>{fix}'
        "</div></div>"
    )


def _dead_box(width_mm: float, band_mm: float) -> str:
    return (
        f'<div class="dead" style="width:{width_mm:.3f}mm;height:{band_mm:.3f}mm">'
        f"<span>{width_mm:.1f} \u00d7 {band_mm:.1f} mm dead</span></div>"
    )


def _sheet(figure: PlacedFigure, plates: Mapping[str, Plate]) -> str:
    bands = []
    for row in figure.rows:
        boxes = [_cell_box(cell, None if cell.cell.reserved else plates[cell.cell.stem]) for cell in row.cells]
        if row.dead_mm > RASTER_PIXEL_MM:
            boxes.append(_dead_box(row.dead_mm, row.band_mm))
        bands.append(f'<div class="band" style="height:{row.band_mm:.3f}mm">{"".join(boxes)}</div>')
    return f'<div class="sheet" style="width:{PAGE_WIDTH_MM:.3f}mm">{"".join(bands)}</div>'


def _row_table(figure: PlacedFigure) -> str:
    rows = []
    for index, row in enumerate(figure.rows, start=1):
        cells = " + ".join(f"{cell.letter} {cell.width_mm:.1f}" for cell in row.cells)
        dead = "&mdash;" if row.dead_mm <= RASTER_PIXEL_MM else f"{row.dead_mm:.1f} mm"
        rows.append(
            f"<tr><td class='num'>{index}</td><td class='num'>{row.band_mm:.1f} mm</td>"
            f"<td class='num'>{escape(cells)}</td><td class='num'>{row.used_mm:.1f} mm</td>"
            f"<td class='num'>{dead}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Row</th><th>Band</th><th>Cell widths (mm)</th>"
        f"<th>Tiled</th><th>Dead</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _figure_section(figure: PlacedFigure, plates: Mapping[str, Plate]) -> str:
    reach = "full" if figure.fill >= FILL_TARGET else "short"
    return (
        f"<h2>{escape(figure.spec.key)} &mdash; {escape(figure.spec.title)}"
        f'<span class="metric">{PAGE_WIDTH_MM:.1f} \u00d7 {figure.height_mm:.1f} mm &middot; '
        f'<b class="{reach}">{figure.fill:.1%} filled</b></span></h2>\n'
        f'<p class="lede">{escape(figure.spec.role)}</p>\n'
        f"{_sheet(figure, plates)}\n{_row_table(figure)}"
    )


def _flags(plates: Mapping[str, Plate]) -> str:
    items = []
    for figure, cell in panel_cells():
        notes = rerender_notes(cell, plates[cell.cell.stem])
        if not notes:
            continue
        command = panel_command(cell.cell.stem)
        items.append(
            f"<li><span class='who'><span class='chip'>{cell.letter}</span> "
            f"{escape(figure.spec.key)} &middot; {escape(cell.cell.stem)}</span>"
            f"<span class='how'>{escape('; '.join(notes))}</span>"
            f"<span class='fixcmd'>create_figure(figsize={escape(cell.presets)}) in "
            f"<code>unknown_pool_panels {escape(command)}</code></span></li>"
        )
    if not items:
        return (
            "<ul class='flags'><li class='clear'><span class='who'>Nothing to re-render</span>"
            "<span class='how'>every placed panel already measures its target cell to within one "
            "raster pixel</span></li></ul>"
        )
    return f"<ul class='flags'>{''.join(items)}</ul>"


def _geometry_table(plates: Mapping[str, Plate]) -> str:
    rows = []
    for figure in LAYOUT:
        for cell in figure.cells:
            target = f"{cell.width_mm:.1f} \u00d7 {cell.height_mm:.1f}"
            if cell.cell.reserved:
                rows.append(
                    f"<tr class='held'><td class='num'>{escape(figure.spec.key)}</td>"
                    f"<td><span class='chip held'>{cell.letter}</span></td>"
                    f"<td class='stem'>{escape(cell.cell.stem)}</td>"
                    f"<td class='num'>&mdash;</td><td class='num'>{target}</td>"
                    f"<td class='num'>{escape(cell.presets)}</td>"
                    "<td class='change'>reserved &mdash; nothing rendered yet</td></tr>"
                )
                continue
            plate = plates[cell.cell.stem]
            notes = rerender_notes(cell, plate)
            change = escape("; ".join(notes)) if notes else "matches its cell"
            opening = "<tr class='rerender'>" if notes else "<tr>"
            rows.append(
                f"{opening}<td class='num'>{escape(figure.spec.key)}</td>"
                f"<td><span class='chip'>{cell.letter}</span></td>"
                f"<td class='stem'>{escape(cell.cell.stem)}</td>"
                f"<td class='num'>{plate.width_mm:.1f} \u00d7 {plate.height_mm:.1f}</td>"
                f"<td class='num'>{target}</td><td class='num'>{escape(cell.presets)}</td>"
                f"<td class='change'>{change}</td></tr>"
            )
    return (
        "<table><thead><tr><th>Figure</th><th>Letter</th><th>Panel</th><th>Native (mm)</th>"
        "<th>Target (mm)</th><th>Presets</th><th>Change</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _shelf_waste(shelf: Sequence[str], sizes: Mapping[str, tuple[float, float]]) -> tuple[float, float]:
    """Return one shelf's dead area in mm², split into the part the row's width leaves and the part its band does."""
    band = max(sizes[stem][1] for stem in shelf)
    tiled = sum(sizes[stem][0] for stem in shelf)
    return (PAGE_WIDTH_MM - tiled) * band, sum(sizes[stem][0] * (band - sizes[stem][1]) for stem in shelf)


def _worst_shelf_cause(shelf: Sequence[str], sizes: Mapping[str, tuple[float, float]]) -> str:
    """Explain the larger of a shelf's two sources of dead space."""
    from_width, from_band = _shelf_waste(shelf, sizes)
    if from_width >= from_band:
        widest = max(shelf, key=lambda stem: sizes[stem][0])
        tiled = sum(sizes[stem][0] for stem in shelf)
        return (
            f"<code>{escape(widest)}</code> is {sizes[widest][0]:.1f} mm wide and nothing left over is narrow "
            f"enough to sit beside it, so its row tiles {tiled:.1f} of {PAGE_WIDTH_MM:.0f} mm and gives up "
            f"{PAGE_WIDTH_MM - tiled:.1f} mm of column"
        )
    tallest = max(shelf, key=lambda stem: sizes[stem][1])
    return (
        f"<code>{escape(tallest)}</code> is {sizes[tallest][1]:.1f} mm tall, so its whole row is, and every "
        "shorter panel beside it is charged for a band it does not fill"
    )


def _why_two_figures(plates: Mapping[str, Plate]) -> str:
    panels = [(stem, plate.width_mm, plate.height_mm) for stem, plate in plates.items()]
    ink_mm2 = sum(width * height for _, width, height in panels)
    floor_mm = ink_mm2 / PAGE_WIDTH_MM
    shelves, stack_mm = smallest_shelf_stack(panels, PAGE_WIDTH_MM)
    sizes = {stem: (width, height) for stem, width, height in panels}
    stack_fill = ink_mm2 / (PAGE_WIDTH_MM * stack_mm)
    worst = max(shelves, key=lambda shelf: sum(_shelf_waste(shelf, sizes)))
    shelf_rows = "".join(
        f"<tr><td class='num'>{index}</td><td class='stem'>{escape(' + '.join(shelf))}</td>"
        f"<td class='num'>{sum(sizes[stem][0] for stem in shelf):.1f} mm</td>"
        f"<td class='num'>{max(sizes[stem][1] for stem in shelf):.1f} mm</td>"
        f"<td class='num'>{sum(_shelf_waste(shelf, sizes)) / 100:.1f} cm²</td></tr>"
        for index, shelf in enumerate(shelves, start=1)
    )
    return (
        f"<p>The {len(panels)} rendered panels carry {ink_mm2 / 100:,.0f} cm² of artwork between them. Spread "
        f"over the {PAGE_WIDTH_MM:.0f} mm double column with no gaps and no waste at all, that is "
        f"<b>{floor_mm:.1f} mm</b> of height: {floor_mm / HEIGHT_CEILING_MM:.2f}\u00d7 the "
        f"{HEIGHT_CEILING_MM:.0f} mm ceiling, and still {floor_mm / A4_TEXT_HEIGHT_MM:.2f}\u00d7 the height of a "
        "printed page. That is an area floor, so no arrangement beats it and no clever packing argues it "
        "away. One figure was never on the table; the only question was where to cut.</p>\n"
        "<p>The floor is also unreachable, because panels are rectangles that have to sit in rows. The "
        f"shortest packing of the panels at the sizes they are rendered at today into {PAGE_WIDTH_MM:.0f} mm "
        f"rows is <b>{stack_mm:.1f} mm</b> at {stack_fill:.0%} fill, found by enumerating every partition "
        "into rows rather than by a greedy pass, so it is the best that exists and not the best that turned "
        "up:</p>\n"
        "<table><thead><tr><th>Row</th><th>Panels as rendered</th><th>Tiled</th><th>Band</th>"
        f"<th>Dead</th></tr></thead><tbody>{shelf_rows}</tbody></table>\n"
        f"<p>The missing {1 - stack_fill:.0%} is concentrated in one row: {_worst_shelf_cause(worst, sizes)}. "
        "That waste comes from letting rendered panels decide the grid. The layout below inverts that: the "
        "grid is tiled from the preset ladder first, every band is set to its cells' own height, and any "
        "panel that does not measure its cell is re-rendered into it — which is why U1 and U2 reach "
        f"{LAYOUT[0].fill:.0%} and {LAYOUT[1].fill:.0%} fill instead of {stack_fill:.0%}.</p>"
    )


def _loose_rows() -> tuple[tuple[PlacedFigure, int, PlacedRow], ...]:
    """Return the rows the preset ladder cannot tile exactly, with their position in their figure."""
    return tuple(
        (figure, index, row)
        for figure in LAYOUT
        for index, row in enumerate(figure.rows, start=1)
        if row.dead_mm > RASTER_PIXEL_MM
    )


def _why_these_tilings() -> str:
    tilings = exact_row_tilings()
    exact = ", ".join(
        f"{first} + {second} = {plot_settings.preset_sizes[first] + plot_settings.preset_sizes[second]:.1f} mm"
        for first, second in tilings
    )
    half = plot_settings.preset_sizes["0.5"]
    rows = [row for figure in LAYOUT for row in figure.rows]
    halved = [row for row in rows if all(cell.cell.width == "0.5" for cell in row.cells)]
    oversize = [cell for figure in LAYOUT for cell in figure.cells if cell.width_mm > half + RASTER_PIXEL_MM]
    presets, height = tallest_stack(len(LAYOUT[0].rows), MIN_DATA_BAND)
    stack = " + ".join(f"{plot_settings.preset_sizes[key]:.1f}" for key in presets)
    data_band = plot_settings.preset_sizes[presets[0]]
    floor_mm = plot_settings.preset_sizes[MIN_DATA_BAND]
    return (
        "<p><b>Rows.</b> Only two pairs on the fractional ladder tile the double column exactly: "
        f"{escape(exact)}. {len(halved)} of the {len(rows)} rows are {half:.1f} + {half:.1f} = {2 * half:.1f} mm, "
        f"which is that tiling and leaves nothing over. {_loose_row_note(tilings, oversize)}</p>\n"
        f"<p><b>Heights.</b> {floor_mm:.1f} mm is the shortest band on the ladder that still holds a data panel "
        f"with its axis furniture at 5-7 pt. Under that floor, {escape(stack)} = {height:.1f} mm is the tallest "
        f"{len(presets)}-row stack the ladder can build inside the {HEIGHT_CEILING_MM:.0f} mm ceiling &mdash; the "
        f"next step up on any band overshoots it. Both figures use it, so each spends "
        f"{height / HEIGHT_CEILING_MM:.1%} of the height it is allowed and the {presets.count(presets[0])} data "
        f"rows keep the full {data_band:.1f} mm instead of being trimmed to make an unusable third row fit.</p>\n"
        "<p><b>Bands.</b> Every cell in a row is declared at the same height preset, so a band is exactly as tall "
        f"as its cells and neither figure carries a dead strip along a row. {_shaded_note()}</p>"
    )


def _loose_row_note(tilings: Sequence[tuple[str, str]], oversize: Sequence[PlacedCell]) -> str:
    """Explain the row that the ladder cannot tile exactly, and what the exact alternative would cost."""
    loose = _loose_rows()
    if not loose:
        return "No row is left over."
    figure, index, row = loose[0]
    widest = max(row.cells, key=lambda cell: cell.width_mm)
    narrowest = min(row.cells, key=lambda cell: cell.width_mm)
    standing = (
        "the only cell in either figure wider than half the column"
        if len(oversize) == 1
        else f"one of the {len(oversize)} cells wider than half the column"
    )
    spare = plot_settings.preset_sizes[tilings[0][1]]
    others = "" if len(loose) == 1 else f" The other {len(loose) - 1} are left over the same way."
    return (
        f"The exception is {escape(figure.spec.key)} row {index}, where "
        f"<code>{escape(widest.cell.stem)}</code> is placed at {widest.cell.width} &mdash; {standing} &mdash; so "
        f"the row tiles {widest.cell.width} + {narrowest.cell.width} = {row.used_mm:.1f} mm and leaves "
        f"{row.dead_mm:.1f} mm over, {row.dead_mm / PAGE_WIDTH_MM:.1%} of it. The exact alternative, "
        f"{tilings[0][0]} + {tilings[0][1]}, would hand the second cell {spare:.1f} mm, "
        f"{spare / narrowest.width_mm:.0%} of the {narrowest.width_mm:.1f} mm "
        f"<code>{escape(narrowest.cell.stem)}</code> is given here. Paying "
        f"{row.dead_mm / PAGE_WIDTH_MM:.0%} of one row beats taking {1 - spare / narrowest.width_mm:.0%} off a "
        f"panel.{others}"
    )


def _shaded_note() -> str:
    """Name the shaded remainders a reader will find in the figures above."""
    loose = _loose_rows()
    if not loose:
        return "Nothing in either figure is shaded."
    blocks = ", ".join(f"{row.dead_mm:.1f} mm in {escape(figure.spec.key)} row {index}" for figure, index, row in loose)
    lead = "The only shaded block in either figure is" if len(loose) == 1 else "The shaded blocks are"
    return f"{lead} {blocks}."


def layout_sections(plates: Mapping[str, Plate]) -> str:
    """Render the layout proposal as report sections.

    Parameters
    ----------
    plates : collections.abc.Mapping of str to Plate
        Every placed panel's embedded raster, keyed by stem, as returned by :func:`load_plates`.

    Returns
    -------
    str
        HTML fragment opening at ``<h2>``, with every raster inlined as a ``data:`` URI, wrapped in
        the ``layout`` class :data:`STYLE` is scoped to. Headings stay at second level so the
        report's contents list picks them up.
    """
    pending = [cell for _, cell in panel_cells() if rerender_notes(cell, plates[cell.cell.stem])]
    reserved = [cell for figure in LAYOUT for cell in figure.cells if cell.cell.reserved]
    cards = "".join(
        f'<div class="card {kind}"><b>{value}</b><span>{label}</span></div>'
        for value, label, kind in (
            (f"{PAGE_WIDTH_MM:.0f} mm", "double column", ""),
            (f"{HEIGHT_CEILING_MM:.0f} mm", "height ceiling", ""),
            (
                f"{LAYOUT[0].fill:.0%}",
                f"{LAYOUT[0].spec.key} fill",
                "good" if LAYOUT[0].fill >= FILL_TARGET else "warn",
            ),
            (
                f"{LAYOUT[1].fill:.0%}",
                f"{LAYOUT[1].spec.key} fill",
                "good" if LAYOUT[1].fill >= FILL_TARGET else "warn",
            ),
            (f"{SET_FILL:.1%}", "both figures", "good" if SET_FILL >= FILL_TARGET else "warn"),
            (str(len(pending)), "panels to re-render", "warn" if pending else "good"),
            (str(len(reserved)), "cells reserved", ""),
        )
    )
    figures = "\n".join(_figure_section(figure, plates) for figure in LAYOUT)
    return (
        '<section class="layout">\n'
        "<h2>Putting these panels on a page</h2>\n"
        '<p class="lede">Every panel above, placed in a print-valid composite and drawn at true '
        "millimetre scale. Cells are boxes at their exact target size; each one carries the panel "
        "rendered on disk today, so a cell whose panel does not measure its box says so on its face. "
        "Nothing here re-renders anything: a rendered panel is never rescaled, because its text is "
        "baked in at a physical point size, so the fix for a mismatch is always a new "
        "<code>create_figure(figsize=...)</code> and never a transform.</p>\n"
        f'<div class="cards">{cards}</div>\n'
        "<h2>What has to be re-rendered</h2>\n"
        f"{_flags(plates)}\n"
        "<h2>The two figures, at true scale</h2>\n"
        "<p>The blocks below are drawn in real millimetres. At 100% browser zoom the bar is exactly "
        f"{PAGE_WIDTH_MM:.0f} mm wide with a tick every 10 mm; hold a ruler against it before trusting the "
        "cells underneath. The caption bar across the foot of every cell is document furniture and not part "
        "of the artwork. Sizes are printed to 0.1 mm, and a panel counts as matching its cell when both "
        f"dimensions land within one raster pixel of it &mdash; {RASTER_PIXEL_MM:.2f} mm at "
        f"{plot_settings.resolution['dpi']} dpi &mdash; because a cell asking for "
        f"{plot_settings.preset_sizes['0.5']:.1f} mm arrives as the "
        f"{int(plot_settings.preset_sizes['0.5'] / RASTER_PIXEL_MM):,} px that measure "
        f"{int(plot_settings.preset_sizes['0.5'] / RASTER_PIXEL_MM) * RASTER_PIXEL_MM:.2f} mm, and no "
        "re-render closes a gap finer than the grid it is drawn on.</p>\n"
        f'<div class="ruler" style="width:{PAGE_WIDTH_MM:.3f}mm"></div>\n'
        f'<p class="ruler-note">0 &rarr; {PAGE_WIDTH_MM:.0f} mm, ticks every 10 mm.</p>\n'
        f"{figures}\n"
        "<h2>Geometry</h2>\n"
        f"{_geometry_table(plates)}\n"
        "<h2>Why the set does not fit one figure</h2>\n"
        f"{_why_two_figures(plates)}\n"
        "<h2>Why these tilings</h2>\n"
        f"{_why_these_tilings()}\n"
        "</section>\n"
    )
