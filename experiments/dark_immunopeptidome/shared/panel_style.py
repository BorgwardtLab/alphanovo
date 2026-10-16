"""Apply the manuscript's system Arimo typography and fixed-canvas style."""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

INK = "#1E2530"
MUTED = "#8A93A1"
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
TEXT_SIZE = plot_settings.font_sizes["medium"]
AXIS_LABEL_SIZE = plot_settings.font_sizes["large"]
SAMPLE_ID_SIZE = plot_settings.font_sizes["medium"]
FRAGMENT_LABEL_SIZE = plot_settings.font_sizes["large"]
TITLE_SIZE = plot_settings.font_sizes["medium"]
TICK_SIZE = plot_settings.axes["tick_size"]
PANEL_LABEL_SIZE = plot_settings.font_sizes["large"]


def apply_panel_style() -> None:
    """Set the existing manuscript style without font substitution or export resizing."""
    for font_path in font_manager.findSystemFonts():
        if Path(font_path).stem.startswith("Arimo"):
            font_manager.fontManager.addfont(font_path)
    assert_manuscript_font()
    mpl.rcParams.update(MANUSCRIPT_RCPARAMS)
    mpl.rcParams.update(
        {
            "font.size": plot_settings.font_sizes["medium"],
            "axes.titlesize": TITLE_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": plot_settings.legend["font_size"],
            "axes.titleweight": "normal",
            "axes.linewidth": plot_settings.linewidths["medium"],
            "lines.linewidth": plot_settings.linewidths["large"],
            "patch.linewidth": plot_settings.linewidths["medium"],
            "savefig.dpi": plot_settings.resolution["dpi"],
            "savefig.bbox": None,
            "svg.hashsalt": "alphanovo-figure6",
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
