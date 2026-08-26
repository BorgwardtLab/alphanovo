"""Draw the plasma personal-proteome figure as one vector page.

The panel-PNG composite in :mod:`experiments.plasma.panels.plasma_composite` pastes rasters, so the
PDF it writes is one flattened image: every axis label in it is pixels, and only the stamped letters
survive as text. This module draws the same layout by calling each panel's own ``draw_*`` function
into an axes on a single figure, so one ``savefig`` emits a PDF whose panel text stays selectable and
editable. The layout is the composite's: blocks stack flush from the top, columns abut left to right
with the block's slack spent as equal gutters between them, and panels sit at the top of their slot,
so the letters land where they did.

Cells declare their size rather than inheriting it from a rendered image. That is what makes the
geometry checkable before anything is drawn, and it is why a panel re-authored at a different preset
has to say so here.

Each cell's axes is pinned inside its own rectangle, so the bands holding a panel's tick labels, axis
labels and title are measured against the cell rather than the page -- the same relationship the
standalone panel has with its own canvas. A panel title is re-anchored to its cell's inset for the
same reason: the inset exists to clear the letter stamped at that cell's corner, so anchoring it to
the axes would slide it under the letter on a panel whose axes reaches its cell edge, and push it far
right on a panel with wide y labels.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import typer
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, draw_legend, pin_panel_axes, set_panel_title
from alphanovo.utils.figures.layout import POINTS_PER_INCH, add_axes_pt, draw_panel_label
from experiments.plasma.panels import ig_panels, plasma_bcr_panels, plasma_origin_donut, plasma_sample_panels
from experiments.plasma.panels import unknown_pool_panels as pool
from experiments.plasma.panels.panel_style import GATED_PANEL_DIR, LADDER_DIR
from experiments.plasma.panels.plasma_bcr_panels import DEFAULT_BCR_POOLS_DIR, DEFAULT_BCR_RESULTS_DIR
from experiments.plasma.panels.plasma_composite import LEGEND_STEMS, OUTPUT_STEM
from experiments.plasma.panels.plasma_panel_data import DEFAULT_DATA_ROOT

app = typer.Typer(add_completion=False)

MM_PER_INCH = 25.4
LETTER_INSET_MM = 1.0
LEGEND_COLUMNS = 1


def millimetres_to_points(millimetres: float) -> float:
    """Convert millimetres to points."""
    return millimetres / MM_PER_INCH * POINTS_PER_INCH


@dataclass(frozen=True, slots=True)
class Cell:
    """One panel's place and the call that fills it.

    Attributes
    ----------
    stem : str
        Panel stem, used for the letter order and for messages.
    width : str
        ``plot_settings.preset_sizes`` key the panel is authored at.
    height : str
        ``plot_settings.preset_sizes`` key the panel is authored at.
    draw : Callable[[Axes], list[Text]]
        Draws the panel into the axes and returns the artists that can only be fitted once the
        layout has settled, which is empty for a panel that has none.
    pin : bool
        Whether the axes is pinned inside its cell. A panel whose labels sit inside its axes rather
        than in furniture bands fills its cell instead, so pinning would only shrink its content.
    """

    stem: str
    width: str
    height: str
    draw: Callable[[Axes], list[Text]]
    pin: bool = True


def cell_size_pt(cell: Cell, legend_height_pt: float) -> tuple[float, float]:
    """Return one cell's width and height in points.

    The key's height is measured from the key rather than declared, so the cell that holds it cannot
    drift from what it contains.
    """
    width = millimetres_to_points(plot_settings.preset_sizes[cell.width])
    if cell.stem in LEGEND_STEMS:
        return width, legend_height_pt
    return width, millimetres_to_points(plot_settings.preset_sizes[cell.height])


def page_height_pt(blocks: Sequence[Sequence[Sequence[Cell]]], legend_height_pt: float) -> float:
    """Return the page height that holds every block, in points.

    A block is as tall as its tallest column and blocks stack flush, so the page is their sum.
    """
    return sum(
        max(sum(cell_size_pt(cell, legend_height_pt)[1] for cell in column) for column in block) for block in blocks
    )


def place_cells(
    fig: Figure,
    blocks: Sequence[Sequence[Sequence[Cell]]],
    legend_height_pt: float,
) -> list[tuple[Cell, Axes, tuple[float, float, float, float]]]:
    """Add one axes per cell at its place on the page, top-down then left-to-right.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Page to add the axes to, already at its final size.
    blocks : Sequence[Sequence[Sequence[Cell]]]
        Block-major then column-major cells, in reading order.
    legend_height_pt : float
        Height of the measured key.

    Returns
    -------
    list of (Cell, matplotlib.axes.Axes, tuple)
        Each cell, its axes, and its rectangle in points from the page's bottom-left, which is the
        frame both :func:`pin_panel_axes` and :func:`draw_panel_label` work in.

    Raises
    ------
    ValueError
        If a block is wider than the page.
    """
    page_w_pt, page_h_pt = (side * POINTS_PER_INCH for side in fig.get_size_inches())
    assert page_w_pt > 0, "a page with no width holds no cell"
    assert page_h_pt > 0, "a page with no height holds no cell"
    placed: list[tuple[Cell, Axes, tuple[float, float, float, float]]] = []
    top_pt = 0.0
    for block in blocks:
        widths = [max(cell_size_pt(cell, legend_height_pt)[0] for cell in column) for column in block]
        block_w_pt = sum(widths)
        if block_w_pt > page_w_pt + 0.5:
            stems = tuple(cell.stem for column in block for cell in column)
            raise ValueError(
                f"block {stems} is {block_w_pt:.1f} pt wide, over the {page_w_pt:.1f} pt page; "
                "re-author a panel at a narrower preset instead of scaling it here"
            )
        # Slack spent between the columns rather than left on the right edge, where it would read as
        # one block ending short of the others.
        gutter = (page_w_pt - block_w_pt) / (len(block) - 1) if len(block) > 1 else 0.0
        left_pt = 0.0
        stacked = []
        for column, column_w in zip(block, widths, strict=True):
            offset_pt = top_pt
            for cell in column:
                width_pt, height_pt = cell_size_pt(cell, legend_height_pt)
                rect = (left_pt, page_h_pt - offset_pt - height_pt, width_pt, height_pt)
                placed.append((cell, add_axes_pt(fig, *rect), rect))
                offset_pt += height_pt
            stacked.append(offset_pt - top_pt)
            left_pt += column_w + gutter
        top_pt += max(stacked)
    assert placed, "no cell was placed"
    return placed


def _no_trailing(draw: Callable[[Axes], None]) -> Callable[[Axes], list[Text]]:
    """Adapt a draw function with no post-layout artists to the cell contract."""

    def call(ax: Axes) -> list[Text]:
        draw(ax)
        return []

    return call


def blocks_for(
    data_root: Path,
    ladder_dir: Path,
    results_dir: Path,
    pools_dir: Path,
) -> tuple[tuple[tuple[Cell, ...], ...], ...]:
    """Bind every cell to its loaded data, in the composite's reading order.

    Loading happens here rather than inside the draw calls so a missing input fails before the page
    is built, and so every panel is drawn from the same tables its standalone command reads.

    Parameters
    ----------
    data_root : pathlib.Path
        Matched-search figure-data directory behind the origin, IG and search-yield panels.
    ladder_dir : pathlib.Path
        Directory holding the unexplained-pool ladder behind the pool panels.
    results_dir : pathlib.Path
        DIA-confirmed BCR result directory behind the antibody-domain coverage panel.
    pools_dir : pathlib.Path
        Full-depth AIRR metadata directory that panel reads with it.

    Returns
    -------
    tuple
        Block-major then column-major cells.
    """
    counts = plasma_sample_panels.load_search_yield(data_root)
    strata = plasma_origin_donut.load_origin_strata(data_root, ladder_dir)
    census = pool.load_protein_census(ladder_dir)
    claims = pool.load_reassignment_null(ladder_dir)
    spread = ig_panels.load_ig_donor_spread(data_root)
    by_donor = ig_panels.load_ig_by_donor(data_root)
    misread = pool.load_misread_family(ladder_dir)
    coverage = plasma_bcr_panels._load_imgt_coverage(results_dir, pools_dir)
    ladder = pool.load_explanation_ladder(ladder_dir)

    return (
        (
            (
                Cell(
                    "plasma_search_yield",
                    "0.25",
                    "0.33",
                    _no_trailing(lambda ax: plasma_sample_panels.draw_search_yield(ax, counts)),
                ),
                Cell(
                    "plasma_search_yield_legend",
                    "0.15",
                    "0.125",
                    _no_trailing(plasma_sample_panels.draw_search_yield_legend),
                    pin=False,
                ),
            ),
            (
                Cell(
                    "plasma_origin_strata_pie",
                    "0.4",
                    "0.4",
                    _no_trailing(
                        lambda ax: plasma_origin_donut.draw_reassigned_origin_donut(
                            ax, strata.searched, strata.reassigned, strata.bracket_label
                        )
                    ),
                    pin=False,
                ),
            ),
            (
                Cell(
                    "unknown_protein_census",
                    "0.33",
                    "0.25",
                    lambda ax: pool.draw_protein_census(ax, census.counts, census.named_total, census.protein_total),
                ),
                Cell(
                    "unknown_reassignment_null",
                    "0.33",
                    "0.15",
                    lambda ax: pool.draw_reassignment_null(ax, claims.counts, claims.nulls, claims.total),
                ),
            ),
        ),
        (
            (
                Cell(
                    "ig_donor_spread",
                    "0.25",
                    "0.25",
                    _no_trailing(lambda ax: ig_panels.draw_donor_spread(ax, spread)),
                ),
            ),
            (
                Cell(
                    "plasma_ig_by_donor",
                    "0.25",
                    "0.25",
                    _no_trailing(lambda ax: ig_panels.draw_ig_by_donor(ax, by_donor)),
                ),
            ),
            (
                Cell(
                    "unknown_misread_family",
                    "0.5",
                    "0.25",
                    _no_trailing(
                        lambda ax: pool.draw_misread_family(
                            ax, misread.family, misread.peptides, misread.evidence, misread.text
                        )
                    ),
                ),
            ),
        ),
        (
            (
                Cell(
                    "plasma_bcr_imgt_coverage",
                    "0.5",
                    "0.25",
                    _no_trailing(lambda ax: plasma_bcr_panels.draw_imgt_coverage(ax, coverage)),
                ),
            ),
            (
                Cell(
                    "unknown_explanation_ladder",
                    "0.5",
                    "0.25",
                    _no_trailing(
                        lambda ax: pool.draw_explanation_ladder(ax, ladder.counts, ladder.nulls, ladder.total)
                    ),
                ),
            ),
        ),
    )


def measure_legend_height_pt(fig: Figure) -> float:
    """Return the height the search-yield key needs, in points, measured on the page itself.

    Measured rather than declared so the cell holding the key cannot drift from what the key
    contains. It is measured on this page rather than through ``create_legend_figure`` because that
    helper crops a throwaway canvas to the key's ink, and its crop is unreliable for the first figure
    built in a process -- the metrics it measures against are only established once some figure has
    been drawn. Drawing into the page that already exists avoids the question entirely.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Page to measure on. A scratch axes is added and removed, leaving it unchanged.

    Returns
    -------
    float
        The key's height in points.
    """
    scratch = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    try:
        legend = draw_legend(scratch, plasma_sample_panels._search_yield_legend_handles(), ncols=LEGEND_COLUMNS)
        fig.canvas.draw()
        height = legend.get_window_extent(fig.canvas.get_renderer()).height * POINTS_PER_INCH / fig.dpi
    finally:
        scratch.remove()
    assert height > 0, "the key measured no height"
    return height


def reanchor_title(fig: Figure, ax: Axes, cell_left_pt: float) -> None:
    """Re-place a panel's own axes title at its cell's inset.

    The text and size are read back off the axes so this module never restates a panel's title, and
    the size is passed explicitly because ``Axes.set_title`` re-applies the rcParam default on every
    call and a bare re-place would silently shrink it.
    """
    text = ax.get_title(loc="left")
    if not text:
        return
    set_panel_title(fig, ax, text, cell_left_pt=cell_left_pt, fontsize=ax.title.get_fontsize())


@app.command()
def render(
    data_root: Path = typer.Option(DEFAULT_DATA_ROOT, help="Matched-search figure-data directory."),
    ladder_dir: Path = typer.Option(LADDER_DIR, help="Directory holding the unexplained-pool ladder."),
    results_dir: Path = typer.Option(DEFAULT_BCR_RESULTS_DIR, help="DIA-confirmed BCR result directory."),
    pools_dir: Path = typer.Option(DEFAULT_BCR_POOLS_DIR, help="Full-depth AIRR metadata directory."),
    out_dir: Path = typer.Option(GATED_PANEL_DIR, help="Destination directory."),
) -> None:
    """Draw the figure as one vector page and write it as PDF and PNG."""
    blocks = blocks_for(data_root, ladder_dir, results_dir, pools_dir)
    page_w_pt = millimetres_to_points(plot_settings.preset_sizes["double"])
    ceiling_pt = millimetres_to_points(plot_settings.max_figure_height_mm)

    # Opened at the ceiling so the key can be measured on a real page, then cut to the height the
    # blocks actually need. Sizing first would mean measuring the key on a throwaway canvas.
    figure, _ = create_figure(figsize=(page_w_pt / POINTS_PER_INCH, ceiling_pt / POINTS_PER_INCH))
    figure.set_layout_engine("none")
    # The factory hands back a grid axes this page does not place. Left on the figure it draws its
    # own spines and its default 0-1 ticks across the panels.
    for unplaced in list(figure.axes):
        unplaced.remove()
    legend_height_pt = measure_legend_height_pt(figure)
    page_h_pt = page_height_pt(blocks, legend_height_pt)
    if page_h_pt > ceiling_pt:
        plt.close(figure)
        raise ValueError(
            f"the page is {page_h_pt / POINTS_PER_INCH * MM_PER_INCH:.1f} mm tall, over the "
            f"{plot_settings.max_figure_height_mm:.0f} mm artwork ceiling; cut a row rather than scaling"
        )
    figure.set_size_inches(page_w_pt / POINTS_PER_INCH, page_h_pt / POINTS_PER_INCH)
    placed = place_cells(figure, blocks, legend_height_pt)

    trailing: list[tuple[Axes, list[Text]]] = []
    for cell, ax, _ in placed:
        artists = cell.draw(ax)
        if artists:
            trailing.append((ax, artists))

    letters = iter(
        chr(ord("a") + index) for index in range(sum(1 for cell, _, _ in placed if cell.stem not in LEGEND_STEMS))
    )
    for cell, ax, rect in placed:
        if cell.pin:
            pin_panel_axes(figure, ax, cell_pt=rect)
        reanchor_title(figure, ax, rect[0])
        if cell.stem not in LEGEND_STEMS:
            draw_panel_label(
                figure,
                next(letters),
                rect[0] + millimetres_to_points(LETTER_INSET_MM),
                rect[1] + rect[3] - millimetres_to_points(LETTER_INSET_MM),
                gid=f"panel-label-{cell.stem}",
            )
    for ax, artists in trailing:
        pool._fit_trailing_labels(figure, ax, artists)

    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / f"{OUTPUT_STEM}.{suffix}" for suffix in ("pdf", "png")]
    try:
        for path in written:
            figure.savefig(path, dpi=plot_settings.resolution["dpi"], bbox_inches=None, pad_inches=0)
    finally:
        plt.close(figure)
    logger.info(
        "Wrote {} at {:.1f} x {:.1f} mm; panel text is vector",
        ", ".join(str(path) for path in written),
        page_w_pt / POINTS_PER_INCH * MM_PER_INCH,
        page_h_pt / POINTS_PER_INCH * MM_PER_INCH,
    )


if __name__ == "__main__":
    app()
