"""Shared visual language for panel-ready figure tiles (single-column journal, ~89 mm).

One import to make every immunopeptidomics figure look like it belongs in the same panel: a compact,
big-font Arial-metric style (Arimo), one canonical model palette/marker set, and tile output as editable
vector PDF + PNG. Sizes vary with content (a 14-facet grid is wider than a scatter) but the visual
language — font, colour, marks, spines, spacing — is identical everywhere.

    from experiments.immunopeptidomics.shared.panel_style import (
        apply_panel_style, COL_W, DBL_W, MODEL_DISPLAY, model_color, panel_letter, save_tile,
    )
    apply_panel_style()
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.8))
    ...
    save_tile(fig, "pxd6939_length_recall")
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

from alphanovo.utils.figures.config import MODEL_COLORS, MODEL_MARKERS

FONT_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/fonts")
PANELS_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/panels")

COL_W = 3.46  # inches, single journal column (~88 mm)
DBL_W = 7.20  # inches, full page width (~183 mm)
DPI = 300

# Canonical model identity — the ONE place model names/colours/markers are defined.
MODEL_ORDER = ["alphanovo", "instanovoplus", "instanovo", "casanovo", "modanovo", "primenovo", "rnova"]
MODEL_DISPLAY = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "instanovo": "InstaNovo",
    "casanovo": "CasaNovo",
    "modanovo": "Modanovo",
    "primenovo": "π-PrimeNovo",
    "rnova": "RNovA",
}
# Key into the repo's MODEL_COLORS/MODEL_MARKERS dicts, which use ASCII names (PiPrimeNovo, not π-…).
_CONFIG_KEY = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "instanovo": "InstaNovo",
    "casanovo": "CasaNovo",
    "modanovo": "Modanovo",
    "primenovo": "PiPrimeNovo",
    "rnova": "RNovA",
}
GT_COLOR = "#333333"  # ground truth / reference is always neutral dark grey.


def model_color(key: str) -> str:
    """Repo Paul-Tol colour for a model key (or GT grey)."""
    if key in ("GT", "gt"):
        return GT_COLOR
    return MODEL_COLORS[_CONFIG_KEY[key]]


def model_marker(key: str) -> str:
    """Repo marker glyph for a model key."""
    return MODEL_MARKERS[_CONFIG_KEY[key]]


def register_fonts() -> None:
    """Register the vendored Arimo (Arial-metric) variable fonts."""
    for fname in ("Arimo.ttf", "Arimo-Italic.ttf"):
        p = FONT_DIR / fname
        if p.exists():
            font_manager.fontManager.addfont(str(p))


def apply_panel_style() -> None:
    """Set the compact, big-font, Arial-metric rcParams for panel tiles."""
    register_fonts()
    mpl.rcParams.update(
        {
            "font.family": "Arimo",
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "figure.titlesize": 9.0,
            "figure.titleweight": "bold",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 4.0,
            "axes.labelpad": 2.0,
            "lines.linewidth": 1.5,
            "lines.markersize": 5.0,
            "patch.linewidth": 0.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "legend.frameon": False,
            "legend.handlelength": 1.2,
            "legend.handletextpad": 0.5,
            "legend.borderaxespad": 0.3,
            "legend.labelspacing": 0.3,
            "figure.dpi": 200,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,  # embed TrueType so text stays editable in Illustrator.
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_letter(target: plt.Axes | plt.Figure, letter: str, x: float = -0.16, y: float = 1.04) -> None:
    """Bold lower-case panel label (a, b, c…) at the top-left of an axes."""
    ax = target
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right")


def save_tile(fig: plt.Figure, name: str, subdir: str = "") -> Path:
    """Save a tile as vector PDF + PNG under the shared panels directory; return the PNG path."""
    out_dir = PANELS_DIR / subdir if subdir else PANELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    return out_dir / f"{name}.png"
