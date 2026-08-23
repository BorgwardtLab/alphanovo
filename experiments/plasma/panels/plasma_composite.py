"""Assemble the plasma personal-proteome composite from rendered panel PNGs.

Panels are pasted at their native pixel size. Any rescale here would change the
printed point size of text baked into a panel at 5-7 pt, so a row that does not
fit is an error in the panel's authored width rather than something to shrink:
the panel scripts own width, this module only places.

Panel letters are stamped here and nowhere else. The panel scripts stay unlettered so
they can be re-ordered or dropped, and assembly is the only place that knows the reading
order; letters are 8 pt bold, the one text size the artwork spec exempts from the 5-7 pt
band (paper/figures/FIGURE_LAYOUT_SPEC.md, sections 4 and 5).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import typer
from loguru import logger
from matplotlib import image as mpimg
from matplotlib import pyplot as plt

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font
from experiments.plasma.panels.panel_style import GATED_PANEL_DIR

app = typer.Typer(add_completion=False)

OUTPUT_STEM = "plasma_personal_proteome_composite"

# One tuple per composite block, in reading order; inside a block, one tuple per column, top to
# bottom. Panels are pasted at their native pixel size, so a block's columns are authored to reach
# the same height and its widths to tile the double column, give or take the gutter `compose`
# distributes. A plain row is the degenerate case of this: a block whose every column holds one
# panel.
#
# The figure reads left to right around its hinge, and every block keeps the same two sides: what
# the search bought and how the IG signal splits on the left, the origin donut in the middle, and
# what the block it could not assign turns out to be made of on the right. That is the arrangement
# the donut's own rotation states -- its unassigned wedge faces right, under the outer ring that
# takes it apart, and its searched strata face left, towards the panels that measure those.
#
# The donut sits at 73.2 mm rather than the 91.5 mm it first took. Its labels are absolute-sized, so
# the wider cell bought no ring: it went to the four corners the leaders left empty. Stepping the
# cell down is what makes room for two more rows inside the height ceiling.
BLOCKS: tuple[tuple[tuple[str, ...], ...], ...] = (
    (
        ("plasma_search_yield", "plasma_search_yield_legend"),
        ("plasma_origin_strata_pie",),
        ("unknown_protein_census", "unknown_reassignment_null"),
    ),
    (
        ("ig_donor_spread",),
        ("plasma_ig_by_donor",),
        ("unknown_misread_family",),
    ),
    (
        ("plasma_bcr_imgt_coverage",),
        ("unknown_explanation_ladder",),
    ),
)

# Stems that carry a colour key rather than data. They are placed but never lettered -- a key is
# not a panel and numbering it would renumber everything after it -- and they align to the left
# edge of the block above instead of to the page centre, because a key belongs under the column it
# explains rather than floating in the middle of the figure.
LEGEND_STEMS: frozenset[str] = frozenset({"plasma_search_yield_legend", "unknown_pool_legend"})

PANEL_LETTERS: dict[str, str] = {
    stem: chr(ord("a") + index)
    for index, stem in enumerate(
        stem for block in BLOCKS for column in block for stem in column if stem not in LEGEND_STEMS
    )
}

LETTER_POINT_SIZE = 8.0
LETTER_INSET_MM = 1.0


@dataclass(frozen=True, slots=True)
class Placement:
    """Where one panel landed on the canvas.

    Attributes
    ----------
    stem : str
        Panel filename stem.
    letter : str
        Panel letter for this position in the reading order.
    x : int
        Left edge of the panel, in canvas pixels.
    y : int
        Top edge of the panel, in canvas pixels.
    """

    stem: str
    letter: str
    x: int
    y: int


def _millimetres_to_pixels(millimetres: float) -> int:
    return round(millimetres / 25.4 * plot_settings.resolution["dpi"])


# create_figure truncates inches times dpi to size its canvas while _millimetres_to_pixels rounds,
# so a panel at the right preset can still land one pixel off its nominal cell.
CELL_PIXEL_TOLERANCE = 1


def cell_pixels(width: str, height: str) -> tuple[int, int]:
    """Return the pixel height and width a pair of size presets asks for.

    Parameters
    ----------
    width : str
        ``plot_settings.preset_sizes`` key giving the cell width.
    height : str
        ``plot_settings.preset_sizes`` key giving the cell height.

    Returns
    -------
    tuple[int, int]
        Height and width in pixels, ordered to compare against an image shape.
    """
    return (
        _millimetres_to_pixels(plot_settings.preset_sizes[height]),
        _millimetres_to_pixels(plot_settings.preset_sizes[width]),
    )


def check_cell_size(stem: str, image: np.ndarray, width: str, height: str) -> None:
    """Raise when a rendered panel is not the size its cell declares.

    A panel left at an older preset tiles a row that no longer fills the page, and centring hides
    that as a gutter rather than raising, so the mismatch is checked before placement.

    Parameters
    ----------
    stem : str
        Panel filename stem, for the message.
    image : numpy.ndarray
        Panel raster, indexed height first.
    width : str
        ``plot_settings.preset_sizes`` key the panel must be rendered at.
    height : str
        ``plot_settings.preset_sizes`` key the panel must be rendered at.

    Raises
    ------
    ValueError
        If either side is off by more than :data:`CELL_PIXEL_TOLERANCE`.
    """
    expected = cell_pixels(width, height)
    drift = [abs(actual - want) for actual, want in zip(image.shape[:2], expected, strict=True)]
    if max(drift) > CELL_PIXEL_TOLERANCE:
        raise ValueError(
            f"{stem} is {image.shape[1]}x{image.shape[0]} px, not the {expected[1]}x{expected[0]} px "
            f"its cell declares; re-render it at figsize=({width!r}, {height!r})"
        )


Panel = tuple[str, np.ndarray]
Column = tuple[Panel, ...]
Block = tuple[Column, ...]


def load_blocks(panel_dir: Path) -> tuple[Block, ...]:
    """Read every panel PNG named in :data:`BLOCKS`.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory holding one ``<stem>.png`` per panel.

    Returns
    -------
    tuple[Block, ...]
        Block-major, then column-major ``(stem, RGB array)`` pairs, alpha dropped.

    Raises
    ------
    FileNotFoundError
        If a panel named in :data:`BLOCKS` has not been rendered.
    """
    blocks = []
    for block in BLOCKS:
        columns = []
        for column in block:
            panels = []
            for stem in column:
                path = panel_dir / f"{stem}.png"
                if not path.is_file():
                    raise FileNotFoundError(f"missing panel {path}; render it before composing")
                panels.append((stem, mpimg.imread(path)[..., :3]))
            columns.append(tuple(panels))
        blocks.append(tuple(columns))
    return tuple(blocks)


def compose(
    blocks: Sequence[Sequence[Sequence[Panel]]],
    *,
    height_ceiling_mm: float = plot_settings.max_figure_height_mm,
) -> tuple[np.ndarray, tuple[Placement, ...]]:
    """Paste panel blocks onto one double-column canvas at native resolution.

    A block is a set of columns placed side by side, each column a vertical stack. A plain row of
    panels is the degenerate case, one panel per column, and behaves exactly as it did when this
    function only knew about rows.

    Every block starts at the canvas's left edge and every panel sits at the top of its own slot, so
    the letters land on one baseline per column start and the first letter of each block shares an x.
    Centring a block on its own width, or a panel inside its band, moved a letter whenever a
    neighbour was a different size: a 36.6 mm panel in a 45.7 mm band took its letter 4.6 mm below
    its row-mates. Blocks stack flush; a block narrower than the page leaves its slack on the right
    rather than splitting it into two margins.

    Letters run down a column before moving to the next, which is how a reader takes a figure whose
    columns are its argument rather than its rows.

    Parameters
    ----------
    blocks : Sequence[Sequence[Sequence[Panel]]]
        Block-major, then column-major ``(stem, RGB array)`` pairs as returned by
        :func:`load_blocks`.
    height_ceiling_mm : float, optional
        Height the stack may not exceed. Defaults to the artwork ceiling, which is the value every
        figure meant for submission uses. A draft that is still being cut down can raise it, and has
        to say so at its own callsite: the point of the check is that a figure never grows past the
        page by accident, not that it can never be taller while it is being worked on.

    Returns
    -------
    tuple[numpy.ndarray, tuple[Placement, ...]]
        RGB canvas of the composed figure, and where each panel landed on it.

    Raises
    ------
    ValueError
        If the stack is taller than the ceiling, or a block wider than the canvas.
    """
    canvas_width = _millimetres_to_pixels(plot_settings.preset_sizes["double"])
    block_heights = [max(sum(image.shape[0] for _, image in column) for column in block) for block in blocks]
    canvas_height = sum(block_heights)
    height_ceiling = _millimetres_to_pixels(height_ceiling_mm)
    if canvas_height > height_ceiling:
        raise ValueError(f"composite is {canvas_height} px tall, over the {height_ceiling} px ceiling")

    canvas = np.ones((canvas_height, canvas_width, 3), dtype=np.float32)
    placements: list[Placement] = []
    lettered = sum(1 for block in blocks for column in block for stem, _ in column if stem not in LEGEND_STEMS)
    letters = iter(chr(ord("a") + index) for index in range(lettered))
    top = 0
    for block, height in zip(blocks, block_heights, strict=True):
        block_width = sum(max(image.shape[1] for _, image in column) for column in block)
        if block_width > canvas_width:
            stems = tuple(stem for column in block for stem, _ in column)
            raise ValueError(
                f"block {stems} is {block_width} px wide, over the {canvas_width} px canvas; "
                "re-author a panel at a narrower preset instead of scaling it here"
            )
        # A block whose columns do not tile the page exactly spends the remainder on equal gutters
        # between them, not on its right edge. Left over on the right, the slack shows as one block
        # ending short of the others, which is the ragged edge a reader sees before anything else;
        # between columns that share no axis it holds nothing and only has to read as a gap. A block
        gutter = (canvas_width - block_width) // (len(block) - 1) if len(block) > 1 else 0
        left = 0
        for column in block:
            offset = top
            for stem, image in column:
                canvas[offset : offset + image.shape[0], left : left + image.shape[1]] = image
                letter = "" if stem in LEGEND_STEMS else next(letters)
                placements.append(Placement(stem=stem, letter=letter, x=left, y=offset))
                offset += image.shape[0]
            left += max(image.shape[1] for _, image in column) + gutter
        top += height
    return canvas, tuple(placements)


def stamp_letters(canvas: np.ndarray, placements: Sequence[Placement]) -> np.ndarray:
    """Draw the panel letter at the top-left corner of every placed panel.

    Parameters
    ----------
    canvas : numpy.ndarray
        RGB canvas from :func:`compose`.
    placements : Sequence[Placement]
        Panel positions from :func:`compose`.

    Returns
    -------
    numpy.ndarray
        RGB canvas of the same shape, with the letters rasterized into it.
    """
    dpi = plot_settings.resolution["dpi"]
    inset = _millimetres_to_pixels(LETTER_INSET_MM)
    height, width = canvas.shape[:2]
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    assert_manuscript_font()
    figure = plt.figure(dpi=dpi)
    try:
        # nextafter keeps the canvas from rounding down a pixel, which would crop the
        # right and bottom edges of the pasted panels.
        figure.set_size_inches(np.nextafter(width / dpi, np.inf), np.nextafter(height / dpi, np.inf))
        figure.figimage(canvas, 0, 0, origin="upper")
        for placement in placements:
            # Legend strips are placed without a letter; see LEGEND_STEMS.
            if not placement.letter:
                continue
            figure.text(
                (placement.x + inset) / width,
                1 - (placement.y + inset) / height,
                placement.letter,
                fontsize=LETTER_POINT_SIZE,
                fontweight="bold",
                ha="left",
                va="top",
                color="black",
            )
        figure.canvas.draw()
        lettered = np.asarray(figure.canvas.buffer_rgba())[..., :3].astype(np.float32) / 255.0
    finally:
        plt.close(figure)
    if lettered.shape != canvas.shape:
        raise RuntimeError(f"lettered canvas is {lettered.shape}, expected {canvas.shape}")
    return lettered


@app.command()
def render(
    panel_dir: Path = typer.Option(GATED_PANEL_DIR, help="Directory holding the rendered panel PNGs."),
    output: Path | None = typer.Option(None, help=f"Composite path. Defaults to PANEL_DIR/{OUTPUT_STEM}.png."),
) -> None:
    """Compose the plasma personal-proteome panels into one PNG.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory holding one ``<stem>.png`` per panel in :data:`BLOCKS`.
    output : pathlib.Path | None
        Composite destination. Defaults to ``panel_dir/<OUTPUT_STEM>.png``.
    """
    destination = output if output is not None else panel_dir / f"{OUTPUT_STEM}.png"
    canvas, placements = compose(load_blocks(panel_dir))
    lettered = stamp_letters(canvas, placements)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mpimg.imsave(destination, lettered, dpi=plot_settings.resolution["dpi"])
    millimetres = tuple(
        side / plot_settings.resolution["dpi"] * 25.4 for side in (lettered.shape[1], lettered.shape[0])
    )
    logger.info(
        "Wrote {} at {}x{} px ({:.1f} x {:.1f} mm, {} dpi); letters {}",
        destination,
        lettered.shape[1],
        lettered.shape[0],
        *millimetres,
        plot_settings.resolution["dpi"],
        " ".join(f"{placement.letter}={placement.stem}" for placement in placements),
    )


if __name__ == "__main__":
    app()
