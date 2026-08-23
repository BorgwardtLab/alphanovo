"""Shared fixed-canvas output helpers for the plasma panel series.

Panels emit raster and vector files only. Each one used to write a self-contained HTML document
with its SVG inline, which existed to feed a browsable gallery; the one report that survives embeds
measured plates instead, so the per-panel documents had no reader and 234 of them were on disk.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import save_figure


def save_panel(
    fig: Figure,
    out_dir: Path,
    stem: str,
    formats: Sequence[str] = ("pdf", "png"),
) -> None:
    """Write a fixed-canvas panel and close it, including after export errors.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save and close.
    out_dir : Path
        Destination directory.
    stem : str
        Shared filename stem for every format.
    formats : Sequence[str]
        File suffixes to write, each passed to the shared vector/raster writer.
    """
    try:
        if not formats:
            raise ValueError("at least one output format is required")
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        ink = np.any(pixels < 250, axis=2)
        if not ink.any():
            raise RuntimeError("panel has no visible ink")
        if any((ink[0].any(), ink[-1].any(), ink[:, 0].any(), ink[:, -1].any())):
            raise RuntimeError("panel ink reaches the canvas edge")
        del pixels, ink
        for suffix in formats:
            save_figure(
                fig,
                f"{stem}.{suffix}",
                str(out_dir),
                formats=(suffix,),
                dpi=plot_settings.resolution["dpi"],
            )
    finally:
        plt.close(fig)
    logger.info("Wrote {}/{} in {}", out_dir, stem, ", ".join(formats))
