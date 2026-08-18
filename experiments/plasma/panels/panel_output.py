"""Shared fixed-canvas output helpers for the plasma panel series."""

from collections.abc import Sequence
from html import escape
from io import StringIO
from pathlib import Path

import numpy as np
from loguru import logger
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import save_figure


def _write_svg_html(fig: Figure, output: Path) -> None:
    """Write a self-contained HTML document with the panel SVG inline."""
    svg_buffer = StringIO()
    fig.savefig(
        svg_buffer,
        format="svg",
        dpi=plot_settings.resolution["dpi"],
        transparent=False,
        metadata={"Date": None},
    )
    svg = svg_buffer.getvalue()
    svg_start = svg.find("<svg ")
    if svg_start < 0:
        raise RuntimeError("Matplotlib SVG export produced no svg element")
    title = escape(output.stem.replace("_", " "))
    document = (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        "<style>html,body{margin:0;padding:0;background:#fff}svg{display:block}</style>\n"
        "</head>\n"
        "<body>\n"
        f"{svg[svg_start:].strip()}\n"
        "</body>\n"
        "</html>\n"
    )
    output.write_text(document, encoding="utf-8", newline="\n")


def save_panel(
    fig: Figure,
    out_dir: Path,
    stem: str,
    formats: Sequence[str] = ("pdf", "png", "html"),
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
        File suffixes to write. HTML embeds the Matplotlib SVG without external assets.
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
            if suffix == "html":
                _write_svg_html(fig, out_dir / f"{stem}.html")
            else:
                save_figure(
                    fig,
                    f"{stem}.{suffix}",
                    str(out_dir),
                    dpi=plot_settings.resolution["dpi"],
                    transparent=False,
                )
    finally:
        plt.close(fig)
    logger.info("Wrote {}/{} in {}", out_dir, stem, ", ".join(formats))
