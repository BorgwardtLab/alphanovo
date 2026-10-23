"""Shared figure palettes and fragment colours."""

import numpy as np
from alphapepttools.pl.colors import BaseColors, BasePalettes
from matplotlib.colors import to_hex, to_rgb, to_rgba

__all__ = ["BaseColors", "BasePalettes"]

INK = "#000000"
MUTED = "#8A93A1"
LIGHT_GREY = "#E8EAED"
HIGHLIGHT_COLORS = {"high": "#9ecae1", "low": "#fdae6b", "general": "#5ec962"}
NA_COLOR = to_rgba("lightgrey")
BLUE = "#3682BA"
ORANGE = "#EE6445"
XIC_COLORS = (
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
RESIDUE_CLASS_HEX = {
    "acidic": "#e94745",
    "polar uncharged": "#6bbe51",
    "special": "#8c2d91",
    "nonpolar": "#a9aeac",
    "hydrophobic": "#4e554e",
    "basic": "#4276b6",
}


def xic_colors(count: int) -> list[str]:
    """Sample the blue-to-orange fragment palette in m/z order."""
    stops = np.array([to_rgb(color) for color in XIC_COLORS])
    positions = np.linspace(0, 1, len(stops))
    channels = [np.interp(np.linspace(0, 1, count), positions, stops[:, channel]) for channel in range(3)]
    return [to_hex(color) for color in np.column_stack(channels)]
