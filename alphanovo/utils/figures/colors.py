"""Discrete color palettes for figures.

Ported verbatim (values and logic) from MannLabs ``alphapepttools`` ``pl/colors.py``:
https://github.com/MannLabs/alphapepttools/blob/main/src/alphapepttools/pl/colors.py

Only the discrete-palette machinery used by this project's figures is ported:
the qualitative colorscales, :class:`BaseColors`, and :class:`BasePalettes`. The
upstream continuous-colormap helpers (``BaseColormaps``, ``MappedColormaps``,
``get_color_mapping``, ``clip_colormap``) are intentionally omitted; add them if
a figure needs continuous mapping.
"""

import colorsys
import logging
from typing import ClassVar

import cmcrameri.cm as cmc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mpl_colors

logger = logging.getLogger(__name__)

RGBA_LENGTH = 4


def _adjust_color_lightness(color: tuple, factor: float = 0.5) -> tuple:
    """Adjust the lightness of an RGB(A) color in HLS space.

    Positive ``factor`` lightens toward white, negative darkens toward black.
    The alpha channel is preserved when present.

    Parameters
    ----------
    color : tuple
        RGB or RGBA tuple with values in ``[0, 1]``.
    factor : float, optional
        Lightness adjustment factor.

    Returns
    -------
    tuple
        Adjusted RGB(A) tuple.
    """
    if len(color) == RGBA_LENGTH:
        alpha = color[-1]
        color = color[:3]
    else:
        alpha = None

    r, g, b = color
    h, lightness, s = colorsys.rgb_to_hls(r, g, b)
    lightness = min(1, lightness + factor * (1 - lightness))
    r, g, b = colorsys.hls_to_rgb(h, lightness, s)
    rgb = [r, g, b]

    if alpha is not None:
        rgb += [alpha]
    return tuple(rgb)


def _cycle_palette(palette: list, n: int) -> list:
    """Repeat ``palette`` as needed and return its first ``n`` colors."""
    if n > len(palette):
        palette = palette * (n // len(palette) + 1)
    return palette[:n]


def _get_colors_from_cmap(
    cmap_name: str | mpl.colors.Colormap,
    values: int | np.ndarray,
) -> list | np.ndarray:
    """Sample discrete colors or map continuous values through a colormap."""
    cmap = plt.get_cmap(cmap_name)

    if isinstance(values, int):
        return [tuple(color) for color in cmap(np.linspace(0, 1, values))]

    if not pd.api.types.is_numeric_dtype(values):
        raise TypeError("values must be an integer or a numeric numpy array")

    vmin, vmax = np.nanmin(values), np.nanmax(values)
    values = mpl_colors.Normalize(vmin=vmin, vmax=vmax)(values)
    return cmap(values)


def _base_qualitative_colorscale() -> list:
    """Qualitative colorscale from matplotlib ``Spectral`` (max separability)."""
    colors = _get_colors_from_cmap("Spectral", 12)
    color_indices = [0, 9, 10, 2, 5, 1, 8, 10, 3]
    picked_colors = [colors[i] for i in color_indices]
    picked_colors[-2] = _adjust_color_lightness(picked_colors[-2], 0.3)
    picked_colors[-4] = _adjust_color_lightness(picked_colors[-4], 0.2)
    picked_colors[4] = _adjust_color_lightness(picked_colors[4], -1)
    return picked_colors


def _perceptually_uniform_qualitative_colorscale() -> list:
    """Perceptually uniform qualitative colorscale from cmcrameri ``batlow``."""
    colors = _get_colors_from_cmap(cmc.batlow, 9)
    return [
        colors[0],
        _adjust_color_lightness(colors[3], 0.1),
        colors[6],
        _adjust_color_lightness(colors[1], 0.3),
        _adjust_color_lightness(colors[4], 0.3),
        _adjust_color_lightness(colors[7], -0.3),
        _adjust_color_lightness(colors[2], 0.3),
        _adjust_color_lightness(colors[5], 0.0),
        _adjust_color_lightness(colors[8], 0.0),
    ]


def _base_binary_colorscale() -> list:
    """Two high-contrast colors from cmcrameri ``batlow`` and ``devon``."""
    colors_left = _get_colors_from_cmap("cmc.batlow", 10)
    colors_right = _get_colors_from_cmap("cmc.devon", 10)
    return [colors_left[7], colors_right[3]]


class BaseColors:
    """Named colors derived from the base qualitative colorscale."""

    _colorscale = _base_qualitative_colorscale()
    default_colors: ClassVar[dict] = {
        "red": _colorscale[0],
        "green": _colorscale[1],
        "blue": _colorscale[2],
        "orange": _colorscale[3],
        "yellow": _colorscale[4],
        "lightred": _colorscale[5],
        "lightgreen": _colorscale[6],
        "lightblue": _colorscale[7],
        "lightorange": _colorscale[8],
        "grey": mpl_colors.to_rgba("lightgrey"),
        "black": mpl_colors.to_rgba("black"),
        "white": mpl_colors.to_rgba("white"),
    }

    @classmethod
    def get(cls, color_name: str | tuple, lighten: float | None = None, alpha: float | None = None) -> tuple | str:
        """Retrieve a named/matplotlib/RGBA color with optional lighten and alpha.

        Parameters
        ----------
        color_name : str or tuple
            A key in :attr:`default_colors`, a matplotlib color name, or an RGBA tuple.
        lighten : float, optional
            Lightness adjustment (see :func:`_adjust_color_lightness`).
        alpha : float, optional
            Alpha channel in ``[0, 1]``.

        Returns
        -------
        tuple
            RGBA tuple.

        Example
        -------
        >>> from alphanovo.utils.figures.colors import BaseColors
        >>> len(BaseColors.get("red"))
        4
        """
        if isinstance(color_name, tuple):
            color = color_name
        elif color_name in cls.default_colors:
            color = cls.default_colors[color_name]
        else:
            try:
                color = mpl_colors.to_rgba(color_name)
            except ValueError:
                logger.warning("Unknown color name: %s, cannot parse to RGBA", color_name)
                return color_name

        if lighten is not None:
            color = _adjust_color_lightness(color, lighten)
        if alpha is not None:
            color = (*tuple(color)[:3], alpha)
        return color


class BasePalettes:
    """Discrete color palettes for categorical data."""

    default_palettes: ClassVar[dict] = {
        "qualitative_spectral": _base_qualitative_colorscale(),
        "qualitative": _perceptually_uniform_qualitative_colorscale(),
        "binary": _base_binary_colorscale(),
    }

    @classmethod
    def get(cls, palette_name: str, n: int = 9) -> list:
        """Retrieve a palette by name, cycled to ``n`` colors.

        Parameters
        ----------
        palette_name : str
            A key in :attr:`default_palettes` or a matplotlib colormap name.
        n : int, optional
            Number of colors to return.

        Returns
        -------
        list
            List of ``n`` RGBA tuples.

        Example
        -------
        >>> from alphanovo.utils.figures.colors import BasePalettes
        >>> len(BasePalettes.get("qualitative", n=5))
        5
        """
        palette = cls.default_palettes.get(palette_name)
        if palette is None:
            try:
                palette = _get_colors_from_cmap(palette_name, values=n)
            except ValueError as exc:
                raise ValueError(f"Unknown palette name: {palette_name}") from exc
        return _cycle_palette(palette, n)
