"""Visual configuration for consistent matplotlib styling across figures."""

from pathlib import Path

from matplotlib import font_manager, style
from matplotlib.colors import to_hex, to_rgb

_STYLE_PATH = Path(__file__).parent / "style.mplstyle"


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


def apply_style() -> None:
    """Apply consistent matplotlib styling from the bundled stylesheet."""
    setup_fonts()
    style.use(_STYLE_PATH)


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

# Model identity by marker shape -- a non-colour channel -- so figures that draw amino-acid
# sequence logos keep colour for residue chemistry without the model markers competing. Each
# model's glyph is shared across the HLA-I and HLA-II panels.
MODEL_MARKERS = {
    "AlphaNovo": "o",
    "InstaNovo": "s",
    "InstaNovo+": "^",
    "CasaNovo": "D",
    "Modanovo": "P",
    "PiPrimeNovo": "X",
    "RNovA": "*",
}
MODEL_MARKER_COLOR = "#333333"

# Per-model colours (Paul Tol bright), for panels that colour the model glyph instead of using a
# single neutral marker. Shared across HLA-I/II figures so a model keeps one colour everywhere.
MODEL_COLORS = {
    "AlphaNovo": "#4477AA",
    "InstaNovo": "#EE6677",
    "InstaNovo+": "#EE6677",
    "CasaNovo": "#66CCEE",
    "Modanovo": "#228833",
    "PiPrimeNovo": "#AA3377",
    "RNovA": "#CCBB44",
}
