"""Residue glyphs for sequence logos."""

from collections.abc import Mapping

from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.text import TextPath
from matplotlib.transforms import Affine2D

from alphanovo.utils.figures.colors import RESIDUE_CLASS_HEX

_GLYPH_FONT = FontProperties(family="sans-serif", weight="bold")


def draw_logo_letter(
    ax: Axes, residue: str, rect: tuple[float, float, float, float], residue_classes: Mapping[str, str]
) -> None:
    """Fit an upright residue glyph to a stack segment and colour it by residue class.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target logo axes.
    residue : str
        One-letter amino-acid code.
    rect : tuple of float
        Left edge, bottom edge, width and height in data coordinates.
    residue_classes : mapping of str to str
        Residue-to-class assignment for the shared figure palette.
    """
    x, y, width, height = rect
    assert width > 0
    assert height > 0
    color = RESIDUE_CLASS_HEX[residue_classes[residue]]
    path = TextPath((0, 0), residue, size=1, prop=_GLYPH_FONT)
    bbox = path.get_extents()
    transform = Affine2D().translate(-bbox.x0, -bbox.y0).scale(width / bbox.width, height / bbox.height).translate(x, y)
    ax.add_patch(PathPatch(transform.transform_path(path), facecolor=color, edgecolor="none", linewidth=0))
