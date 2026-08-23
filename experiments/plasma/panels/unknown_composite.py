"""Assemble figure U1, the unexplained-pool composite, from rendered panel PNGs.

Placement, the double-column width guard and the height ceiling all come from
``plasma_composite``: panels are pasted at native pixel size, so a row that does not fit is an
error in the panel's authored width rather than something to scale away here. Each cell also
declares the preset its panel must be rendered at, which catches the one failure this figure
already hit once - a panel re-rendered at its old preset tiles a row that no longer fills the
page, and centring hides it as a gutter instead of raising.

Only PNG is emitted. A PDF of this paste-up would carry every panel as raster and lose the
editable vector text the artwork spec requires; the per-panel PDFs that ``unknown_pool_panels``
already writes beside each PNG stay the artifact used for real assembly.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import typer
from loguru import logger
from matplotlib import image as mpimg

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.plasma_composite import check_cell_size, compose, stamp_letters
from experiments.plasma.panels.unknown_pool_panels import DEFAULT_OUT_DIR as DEFAULT_PANEL_DIR

app = typer.Typer(add_completion=False)

OUTPUT_STEM = "unknown_pool_figure"
DEFAULT_OUTPUT_DIR = Path("runs/plasma/composites")


@dataclass(frozen=True, slots=True)
class Cell:
    """One panel's place in the figure.

    Attributes
    ----------
    stem : str
        Panel filename stem, without suffix.
    width : str
        ``plot_settings.preset_sizes`` key the panel is rendered at.
    height : str
        ``plot_settings.preset_sizes`` key the panel is rendered at.
    """

    stem: str
    width: str
    height: str


# One tuple per composite row, in reading order. Every row tiles the full double-column width and
# every row band is the height of its own cells, so the stack carries no dead band. Rows pair panels
# of equal authored height for that reason: a 45.75 mm panel beside a 60.4 mm one leaves 14.6 mm of
# white under the shorter cell, which nothing on a pinned grid absorbs.
ROWS: tuple[tuple[Cell, ...], ...] = (
    (Cell("unknown_explanation_ladder", "0.5", "0.25"), Cell("unknown_misread_family", "0.5", "0.25")),
    (Cell("unknown_source_reach", "0.5", "0.33"), Cell("unknown_anchor_families", "0.5", "0.33")),
    (Cell("unknown_mass_shift", "0.5", "0.25"), Cell("unknown_composition", "0.5", "0.25")),
)

PANEL_LETTERS: dict[str, str] = {
    cell.stem: chr(ord("a") + index) for index, cell in enumerate(cell for row in ROWS for cell in row)
}


def load_blocks(panel_dir: Path) -> tuple[tuple[tuple[tuple[str, np.ndarray], ...], ...], ...]:
    """Read every panel PNG named in :data:`ROWS` and check it against its cell.

    Every row of this figure is a plain row, so each panel is handed to ``compose`` as a column of
    its own: the block layout's degenerate case.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory holding one ``<stem>.png`` per panel.

    Returns
    -------
    tuple[tuple[tuple[str, numpy.ndarray], ...], ...]
        Row-major ``(stem, RGB array)`` pairs, alpha dropped.

    Raises
    ------
    FileNotFoundError
        If a panel named in :data:`ROWS` has not been rendered.
    ValueError
        If a panel is not the size its cell declares.
    """
    rows = []
    for row in ROWS:
        panels = []
        for cell in row:
            path = panel_dir / f"{cell.stem}.png"
            if not path.is_file():
                raise FileNotFoundError(f"missing panel {path}; render it before composing")
            image = mpimg.imread(path)[..., :3]
            check_cell_size(cell.stem, image, cell.width, cell.height)
            panels.append((cell.stem, image))
        rows.append(tuple((panel,) for panel in panels))
    return tuple(rows)


@app.command()
def render(
    panel_dir: Path = typer.Option(DEFAULT_PANEL_DIR, help="Directory holding the rendered unknown-pool panel PNGs."),
    output: Path | None = typer.Option(
        None, help=f"Composite path. Defaults to {DEFAULT_OUTPUT_DIR}/{OUTPUT_STEM}.png."
    ),
) -> None:
    """Compose the unexplained-pool panels into figure U1.

    Parameters
    ----------
    panel_dir : pathlib.Path
        Directory holding one ``<stem>.png`` per panel in :data:`ROWS`.
    output : pathlib.Path | None
        Composite destination. Defaults to ``DEFAULT_OUTPUT_DIR/<OUTPUT_STEM>.png``.
    """
    destination = output if output is not None else DEFAULT_OUTPUT_DIR / f"{OUTPUT_STEM}.png"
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
