"""Assemble the joint plasma figure: the origin flow and the block it could not explain.

The two analyses do not stand apart. The origin flow ends in an ``Unassigned`` block, and the
unexplained-pool panels are that block taken to pieces, so this figure places the hinge and what
hangs off it: what AlphaNovo adds to the search, where those peptides land, how reproducible a
plasma preparation is, and what the unassigned residue turns out to be made of.

Cells are drawn from two directories because the two analyses render to their own: the standard
panels to ``runs/plasma/panels_gated``, this series to ``runs/plasma/panels/unknown``. Placement,
the double-column guard, the height ceiling and the cell-size check all come from
``plasma_composite``, so a panel left at an older preset raises here instead of tiling a short row
that centring would hide as a gutter.

Only PNG is emitted. A PDF of this paste-up would carry every panel as raster and lose the editable
vector text the artwork spec requires; the per-panel PDFs beside each PNG stay the artifact used for
real assembly.

One caveat travels with this figure. Panel b's terminal block counts 24,344 unassigned peptides and
panels c-f are drawn on 26,830: the same block at two acceptance stages, the smaller being the
DIA-confirmed part of the larger. Placing them side by side without saying so invites a reader to
fuse them, so the flow's label has to carry its stage before this figure is published.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import typer
from loguru import logger
from matplotlib import image as mpimg

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.panel_style import GATED_PANEL_DIR
from experiments.plasma.panels.plasma_composite import check_cell_size, compose, stamp_letters
from experiments.plasma.panels.unknown_pool_panels import DEFAULT_OUT_DIR as DEFAULT_POOL_DIR

app = typer.Typer(add_completion=False)

OUTPUT_STEM = "plasma_joint_figure"
DEFAULT_OUTPUT_DIR = Path("runs/plasma/composites")

STANDARD = "standard"
POOL = "pool"


@dataclass(frozen=True, slots=True)
class Cell:
    """One panel's place in the figure.

    Attributes
    ----------
    stem : str
        Panel filename stem, without suffix.
    source : str
        Which series renders the panel, :data:`STANDARD` or :data:`POOL`. It selects the directory
        the raster is read from.
    width : str
        ``plot_settings.preset_sizes`` key the panel is rendered at.
    height : str
        ``plot_settings.preset_sizes`` key the panel is rendered at.
    """

    stem: str
    source: str
    width: str
    height: str


# One tuple per composite row, in reading order: the search and how it splits, then the arm the
# origin assignment could name, then the block it could not. Every row tiles the double column.
# Each cell declares the preset its panel is actually authored at, so the last two rows pair a
# 45.75 mm panel with a 60.4 mm one and carry 14.6 mm of white under the shorter cell until the
# taller panel is re-authored at "0.25".
#
# This stack is DELIBERATELY over the artwork height ceiling. It is a draft that carries every panel
# worth considering so the cut can be made by looking rather than by guessing, which is why
# `DRAFT_CEILING_MM` is passed to `compose` explicitly and why `render` warns on every build. Cutting
# it back under `plot_settings.max_figure_height_mm` is the last step before submission, not an
# optional tidy.
DRAFT_CEILING_MM = 320.0

ROWS: tuple[tuple[Cell, ...], ...] = (
    (
        Cell("plasma_search_yield", STANDARD, "0.4", "0.25"),
        Cell("plasma_alphanovo_origin_flow", STANDARD, "0.58", "0.25"),
    ),
    (
        Cell("plasma_bcr_imgt_coverage", STANDARD, "single", "0.25"),
        Cell("plasma_bcr_retained_by_donor", STANDARD, "single", "0.25"),
    ),
    (
        Cell("ig_donor_spread", STANDARD, "0.25", "0.25"),
        Cell("plasma_private_ig_owner_heatmap", STANDARD, "0.25", "0.25"),
        Cell("plasma_bcr_validation_funnel", STANDARD, "single", "0.25"),
    ),
    (
        Cell("unknown_explanation_ladder", POOL, "0.5", "0.25"),
        Cell("unknown_misread_family", POOL, "0.5", "0.25"),
    ),
    (
        Cell("unknown_anchor_families", POOL, "0.5", "0.33"),
        Cell("plasma_prep_replication", STANDARD, "0.5", "0.33"),
    ),
)

PANEL_LETTERS: dict[str, str] = {
    cell.stem: chr(ord("a") + index) for index, cell in enumerate(cell for row in ROWS for cell in row)
}


def load_blocks(standard_dir: Path, pool_dir: Path) -> tuple[tuple[tuple[tuple[str, np.ndarray], ...], ...], ...]:
    """Read every panel PNG named in :data:`ROWS` and check it against its cell.

    Every row of this draft is a plain row, so each panel is handed to ``compose`` as a column of
    its own: the block layout's degenerate case.

    Parameters
    ----------
    standard_dir : pathlib.Path
        Directory holding the standard analysis panels.
    pool_dir : pathlib.Path
        Directory holding the unexplained-pool panels.

    Returns
    -------
    tuple[tuple[tuple[str, numpy.ndarray], ...], ...]
        Row-major ``(stem, RGB array)`` pairs, alpha dropped.

    Raises
    ------
    FileNotFoundError
        If a panel named in :data:`ROWS` has not been rendered.
    ValueError
        If a cell names an unknown source, or a panel is not the size its cell declares.
    """
    directories = {STANDARD: standard_dir, POOL: pool_dir}
    rows = []
    for row in ROWS:
        panels = []
        for cell in row:
            if cell.source not in directories:
                raise ValueError(f"{cell.stem} names source {cell.source!r}, not one of {sorted(directories)}")
            path = directories[cell.source] / f"{cell.stem}.png"
            if not path.is_file():
                raise FileNotFoundError(f"missing panel {path}; render it before composing")
            image = mpimg.imread(path)[..., :3]
            check_cell_size(cell.stem, image, cell.width, cell.height)
            panels.append((cell.stem, image))
        rows.append(tuple((panel,) for panel in panels))
    return tuple(rows)


@app.command()
def render(
    standard_dir: Path = typer.Option(GATED_PANEL_DIR, help="Directory of standard analysis panel PNGs."),
    pool_dir: Path = typer.Option(DEFAULT_POOL_DIR, help="Directory of unexplained-pool panel PNGs."),
    output_dir: Path = typer.Option(DEFAULT_OUTPUT_DIR, help="Composite destination directory."),
) -> None:
    """Compose the joint plasma figure.

    Parameters
    ----------
    standard_dir : pathlib.Path
        Directory holding the standard analysis panels.
    pool_dir : pathlib.Path
        Directory holding the unexplained-pool panels.
    output_dir : pathlib.Path
        Directory the composite is written to.
    """
    canvas, placements = compose(load_blocks(standard_dir, pool_dir), height_ceiling_mm=DRAFT_CEILING_MM)
    lettered = stamp_letters(canvas, placements)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{OUTPUT_STEM}.png"
    mpimg.imsave(destination, lettered, dpi=plot_settings.resolution["dpi"])
    dpi = plot_settings.resolution["dpi"]
    logger.info(
        "Wrote {} at {}x{} px ({:.1f} x {:.1f} mm, {} dpi); letters {}",
        destination,
        lettered.shape[1],
        lettered.shape[0],
        lettered.shape[1] / dpi * 25.4,
        lettered.shape[0] / dpi * 25.4,
        dpi,
        " ".join(f"{placement.letter}={placement.stem}" for placement in placements),
    )
    height_mm = lettered.shape[0] / dpi * 25.4
    if height_mm > plot_settings.max_figure_height_mm:
        logger.warning(
            "Draft: {:.1f} mm is {:.2f}x the {:.0f} mm artwork ceiling, so this cannot be submitted as "
            "one page yet. {} cells; cut rows until it fits.",
            height_mm,
            height_mm / plot_settings.max_figure_height_mm,
            plot_settings.max_figure_height_mm,
            len(placements),
        )


if __name__ == "__main__":
    app()
