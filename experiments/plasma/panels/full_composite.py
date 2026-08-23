"""Compose every rendered plasma panel into one contact sheet.

This is the opposite of the manuscript composite. `plasma_composite` selects eight panels, pins
them to a 183 mm grid and refuses to exceed the journal's 170 mm height ceiling, because that is
what a figure has to satisfy. This one takes whatever is in the panel directory and lays all of it
out with no ceiling at all, so nothing is invisible: a panel that was demoted to a supplement, or
built and never placed, still appears here.

It is a review artifact, not a submission artifact. Panels keep their authored widths and are
packed greedily into 183 mm rows, so the row heights are ragged and the letters are positional
rather than meaningful.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from experiments.plasma.panels.panel_style import GATED_PANEL_DIR

app = typer.Typer(add_completion=False)

OUTPUT_STEM = "plasma_all_panels"
# The composite itself is a panel file in the same directory, and including it would nest the
# figure inside its own contact sheet.
EXCLUDED = frozenset({"plasma_personal_proteome_composite", OUTPUT_STEM})
ROW_WIDTH_MM = plot_settings.preset_sizes["double"]
GUTTER_MM = 2.0


def _millimetres_to_pixels(millimetres: float) -> int:
    return round(millimetres / 25.4 * plot_settings.resolution["dpi"])


def load_panels(panel_dir: Path) -> list[tuple[str, np.ndarray]]:
    """Read every panel PNG in a directory, widest first.

    Parameters
    ----------
    panel_dir : Path
        Directory holding rendered panel PNGs.

    Returns
    -------
    list[tuple[str, numpy.ndarray]]
        ``(stem, RGB array)`` pairs, widest first so greedy packing wastes less.
    """
    panels = [
        (path.stem, mpimg.imread(path)[..., :3])
        for path in sorted(panel_dir.glob("*.png"))
        if path.stem not in EXCLUDED
    ]
    if not panels:
        raise FileNotFoundError(f"no panel PNGs in {panel_dir}")
    return sorted(panels, key=lambda item: -item[1].shape[1])


def pack_rows(
    panels: Sequence[tuple[str, np.ndarray]], row_width: int, gutter: int
) -> list[list[tuple[str, np.ndarray]]]:
    """Greedily pack panels into rows no wider than ``row_width``.

    Parameters
    ----------
    panels : Sequence[tuple[str, numpy.ndarray]]
        Panels, widest first.
    row_width : int
        Row width in pixels.
    gutter : int
        Horizontal gap between panels, in pixels.

    Returns
    -------
    list[list[tuple[str, numpy.ndarray]]]
        Rows of panels.
    """
    rows: list[list[tuple[str, np.ndarray]]] = []
    used: list[int] = []
    for stem, image in panels:
        width = image.shape[1]
        if width > row_width:
            raise ValueError(f"panel {stem} is {width} px wide, over the {row_width} px row")
        for index, taken in enumerate(used):
            if taken + gutter + width <= row_width:
                rows[index].append((stem, image))
                used[index] = taken + gutter + width
                break
        else:
            rows.append([(stem, image)])
            used.append(width)
    return rows


def compose(rows: Sequence[Sequence[tuple[str, np.ndarray]]], row_width: int, gutter: int) -> np.ndarray:
    """Paste packed rows onto one canvas of unbounded height.

    Parameters
    ----------
    rows : Sequence[Sequence[tuple[str, numpy.ndarray]]]
        Rows of ``(stem, RGB array)`` pairs.
    row_width : int
        Canvas width in pixels.
    gutter : int
        Gap between panels and between rows, in pixels.

    Returns
    -------
    numpy.ndarray
        RGB canvas holding every panel.
    """
    heights = [max(image.shape[0] for _, image in row) for row in rows]
    canvas = np.ones((sum(heights) + gutter * (len(rows) - 1), row_width, 3), dtype=np.float32)
    top = 0
    for row, height in zip(rows, heights, strict=True):
        left = 0
        for _stem, image in row:
            canvas[top : top + image.shape[0], left : left + image.shape[1]] = image
            left += image.shape[1] + gutter
        top += height + gutter
    return canvas


@app.command()
def render(
    panel_dir: Path = typer.Option(GATED_PANEL_DIR, help="Directory holding rendered panel PNGs."),
    output: Path | None = typer.Option(None, help=f"Destination. Defaults to <panel-dir>/{OUTPUT_STEM}.png"),
) -> None:
    """Compose every panel in a directory into one unbounded contact sheet."""
    panels = load_panels(panel_dir)
    row_width = _millimetres_to_pixels(ROW_WIDTH_MM)
    gutter = _millimetres_to_pixels(GUTTER_MM)
    rows = pack_rows(panels, row_width, gutter)
    canvas = compose(rows, row_width, gutter)
    destination = output or panel_dir / f"{OUTPUT_STEM}.png"
    mpimg.imsave(destination, np.clip(canvas, 0.0, 1.0))
    height_mm = canvas.shape[0] / plot_settings.resolution["dpi"] * 25.4
    logger.info(
        "Wrote {} with {} panels in {} rows at {:.0f} x {:.0f} mm ({} px tall, no ceiling applied)",
        destination,
        len(panels),
        len(rows),
        ROW_WIDTH_MM,
        height_mm,
        canvas.shape[0],
    )


if __name__ == "__main__":
    app()
