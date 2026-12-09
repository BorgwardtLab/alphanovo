"""Shared figure palettes and fragment colours."""

import numpy as np
from alphapepttools.pl.colors import BaseColors, BasePalettes
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb, to_rgba

__all__ = ["BaseColors", "BasePalettes"]

INK = "#000000"
MUTED = "#8A93A1"
LIGHT_GREY = "#E8EAED"
HIGHLIGHT_COLORS = {"high": "#9ecae1", "low": "#fdae6b", "general": "#5ec962"}
NA_COLOR = to_rgba("lightgrey")
BLUE = "#3682BA"
ORANGE = "#EE6445"
ION_COLORS = {"b": BLUE, "y": ORANGE}
TEAL = "#5CB7AA"
ROSE = "#B07D91"
MAUVE = "#8C85BE"
SLATE = "#8FA9BD"
SAGE = "#9BBEB0"
PALE_GREY = "#D8DADD"
MID_GREY = "#C9C9C9"
DARK_GREY = "#555555"
RED = "#9E0142"
MUTED_CMAP = LinearSegmentedColormap.from_list("muted", ["white", MUTED])
RESIDUE_CLASS_HEX = {
    "acidic": "#e94745",
    "polar uncharged": "#6bbe51",
    "special": "#8c2d91",
    "nonpolar": "#a9aeac",
    "hydrophobic": "#4e554e",
    "basic": "#4276b6",
}
RESIDUE_CLASS_BY_RESIDUE = {
    **dict.fromkeys("DE", "acidic"),
    **dict.fromkeys("NQST", "polar uncharged"),
    **dict.fromkeys("CGP", "special"),
    **dict.fromkeys("AILMV", "nonpolar"),
    **dict.fromkeys("FWY", "hydrophobic"),
    **dict.fromkeys("HKR", "basic"),
}


def xic_colors(count: int) -> list[str]:
    """Sample the blue-to-orange fragment palette in m/z order.

    Parameters
    ----------
    count : int
        Number of fragments.

    Returns
    -------
    list of str
        Hex colours from blue to orange.

    Example
    -------
    >>> from alphanovo.utils.figures.colors import xic_colors
    >>> xic_colors(2)
    ['#5b8cbc', '#df7a5f']
    """
    palette = (
        "#5B8CBC",
        "#64A7BA",
        "#6AB7B0",
        "#6AB496",
        "#6AB27F",
        "#70B25D",
        "#98BB62",
        "#B3C264",
        "#CBC466",
        "#D1AF64",
        "#D89662",
        "#DF7A5F",
    )
    stops = np.array([to_rgb(color) for color in palette])
    positions = np.linspace(0, 1, len(stops))
    channels = [np.interp(np.linspace(0, 1, count), positions, stops[:, channel]) for channel in range(3)]
    return [to_hex(color) for color in np.column_stack(channels)]


def tint(color: str, fraction: float) -> str:
    """Mix a colour toward white without changing its hue family.

    Parameters
    ----------
    color : str
        Matplotlib colour.
    fraction : float
        Share of white, from 0 up to but excluding 1.

    Returns
    -------
    str
        Hex colour.

    Example
    -------
    >>> from alphanovo.utils.figures.colors import tint
    >>> tint("#000000", 0.5)
    '#808080'
    """
    assert 0.0 <= fraction < 1.0
    return to_hex(tuple(channel + (1.0 - channel) * fraction for channel in to_rgb(color)))
