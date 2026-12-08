"""Measure and export manuscript panels at their authored canvas size."""

from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from alphanovo.utils.figures.defaults import (
    MAX_FONT_PT,
    MAX_LINEWIDTH_PT,
    MIN_FONT_PT,
    MIN_LINEWIDTH_PT,
    plot_settings,
)
from alphanovo.utils.figures.figure import save_figure
from alphanovo.utils.figures.units import MM_PER_INCH, PT_PER_INCH

EXPORT_FORMATS = ("pdf", "png")


def text_size(fig: Figure, text: str, fontsize: float) -> tuple[float, float]:
    """Measure rendered text in physical points.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure carrying the active manuscript style.
    text : str
        Text, including any explicit line breaks.
    fontsize : float
        Font size in points.

    Returns
    -------
    tuple of float
        Width and height in points.
    """
    artist = fig.text(0, 0, text, fontsize=fontsize)
    fig.canvas.draw()
    bounds = artist.get_window_extent(fig.canvas.get_renderer())
    artist.remove()
    return bounds.width * PT_PER_INCH / fig.dpi, bounds.height * PT_PER_INCH / fig.dpi


def wrap_text(fig: Figure, text: str, fontsize: float, width: float) -> str:
    """Wrap text to a measured physical width without splitting words.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure carrying the active manuscript style.
    text : str
        Text with optional explicit paragraph breaks.
    fontsize : float
        Font size in points.
    width : float
        Available width in points.

    Returns
    -------
    str
        Text with measured line breaks.
    """
    lines = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        line = ""
        for word in words:
            if text_size(fig, word, fontsize)[0] > width:
                raise ValueError(f"Text cannot fit a manuscript panel: {word!r}.")
            candidate = f"{line} {word}".strip()
            if line and text_size(fig, candidate, fontsize)[0] > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return "\n".join(lines)


def _validate_artists(fig: Figure) -> None:
    """Reject overflowing text or visible strokes outside the artwork bands."""
    renderer = fig.canvas.get_renderer()
    bounds = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
    if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height:
        raise ValueError("Panel content overflows its authored canvas.")
    for artist in fig.findobj():
        if not artist.get_visible():
            continue
        if (
            isinstance(artist, Text)
            and artist.get_text()
            and not MIN_FONT_PT <= float(artist.get_fontsize()) <= MAX_FONT_PT
        ):
            raise ValueError(f"Text outside manuscript type band: {artist.get_text()!r}.")
        widths = []
        if isinstance(artist, Line2D):
            if artist.get_linestyle() not in {None, "None", "none", "", " "}:
                widths.append(artist.get_linewidth())
            if artist.get_marker() not in {None, "None", "none", "", " "}:
                widths.append(artist.get_markeredgewidth())
        if isinstance(artist, Patch) and to_rgba(artist.get_edgecolor())[-1] > 0:
            widths.append(artist.get_linewidth())
        if any(width > 0 and not MIN_LINEWIDTH_PT <= width <= MAX_LINEWIDTH_PT for width in widths):
            raise ValueError("Panel stroke outside manuscript linewidth band.")


def ink_coverage(path: Path) -> dict[str, float | int]:
    """Measure emitted PNG ink bounds against the authored canvas.

    Parameters
    ----------
    path : pathlib.Path
        Rendered PNG with a white background.

    Returns
    -------
    dict
        Canvas dimensions and horizontal/vertical ink bounding-box fractions.
    """
    rgb = mpimg.imread(path)[..., :3]
    ys, xs = np.nonzero(np.min(rgb, axis=2) < 250 / 255)
    if len(xs) == 0:
        raise ValueError("Panel contains no rendered ink.")
    height, width = rgb.shape[:2]
    return {
        "width_px": width,
        "height_px": height,
        "ink_fraction_x": float((xs.max() - xs.min() + 1) / width),
        "ink_fraction_y": float((ys.max() - ys.min() + 1) / height),
    }


def save_tile(fig: Figure, output_root: Path, name: str) -> dict:
    """Save one compact unlettered panel at its authored physical size.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Fully laid out figure; the caller retains the manuscript style context.
    output_root : pathlib.Path
        Configurable local artifact directory.
    name : str
        Filename stem for the PNG and editable PDF.

    Returns
    -------
    dict
        Artifact paths, authored dimensions, and measured ink coverage.
    """
    fig.canvas.draw()
    _validate_artists(fig)
    width, height = np.asarray(fig.get_size_inches()) * MM_PER_INCH
    if width > max(plot_settings.preset_sizes.values()) or height > plot_settings.max_figure_height_mm:
        raise ValueError("Panel exceeds the manuscript physical-size limits.")
    output_root.mkdir(parents=True, exist_ok=True)
    paths = {extension: output_root / f"{name}.{extension}" for extension in EXPORT_FORMATS}
    for path in paths.values():
        save_figure(fig, path.name, output_root, facecolor="white")
    coverage = ink_coverage(paths["png"])
    if min(coverage["ink_fraction_x"], coverage["ink_fraction_y"]) < 0.92:
        raise ValueError(f"Panel has excess blank margin: {coverage}.")
    return {
        "files": {extension: str(path) for extension, path in paths.items()},
        "width_mm": float(width),
        "height_mm": float(height),
        **coverage,
    }
