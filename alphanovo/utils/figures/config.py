"""Visual configuration for consistent matplotlib styling across figures."""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.colors import to_hex, to_rgb


def setup_fonts() -> None:
    """Set up Roboto fonts for matplotlib."""
    roboto_dir = Path.home() / ".local/share/fonts/Roboto"
    for fname in [
        "Roboto-VariableFont_wdth,wght.ttf",
        "Roboto-Italic-VariableFont_wdth,wght.ttf",
        "Roboto-Regular.ttf",
        "Roboto-Bold.ttf",
    ]:
        p = roboto_dir / fname
        if p.exists():
            font_manager.fontManager.addfont(str(p))


FONT_SIZES = {
    "title": 20,
    "axes_label": 22,
    "tick_label": 14,
    "legend": 20,
    "axes_title": 18,
    "species_label": 20,
    "bar_annotation": 17,
}

RCPARAMS = {
    "font.family": "Roboto",
    "font.sans-serif": ["Roboto", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": "#505153",
    "axes.labelcolor": "#505153",
    "axes.edgecolor": "#505153",
    "axes.titlecolor": "#505153",
    "xtick.color": "#505153",
    "ytick.color": "#505153",
    "grid.color": "#505153",
    "axes.linewidth": 1.5,
    "axes.labelsize": FONT_SIZES["axes_label"],
    "xtick.labelsize": FONT_SIZES["tick_label"],
    "ytick.labelsize": FONT_SIZES["tick_label"],
    "legend.fontsize": FONT_SIZES["legend"],
    "axes.titlesize": FONT_SIZES["title"],
}


def apply_style() -> None:
    """Apply consistent matplotlib rcParams styling."""
    setup_fonts()
    mpl.rcParams.update(RCPARAMS)


def lighten_color(color: str, amount: float = 0.25) -> str:
    """Return a lighter shade of color by blending it with white.

    Parameters
    ----------
    color : str
        A hex color string.
    amount : float, optional
        Blend factor where 0 returns the original color and 1 returns white.

    Returns
    -------
    str
        The lightened color as hex string.
    """
    r, g, b = to_rgb(color)
    r += (1 - r) * amount
    g += (1 - g) * amount
    b += (1 - b) * amount
    return to_hex((r, g, b), keep_alpha=False)


BRIGHT_PALETTE = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]

EDGE_COLORS = {
    "AlphaNovo": "#4477AA",
    "InstaNovo": "#EE6677",
    "CasaNovo": "#66CCEE",
    "PiPrimeNovo": "#AA3377",
    # Unused palette colors for future models: #228833, #CCBB44, #BBBBBB
}

FACE_COLORS = EDGE_COLORS.copy()
