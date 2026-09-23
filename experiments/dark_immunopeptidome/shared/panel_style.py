"""Apply the manuscript's system Arimo typography and fixed-canvas style."""

import matplotlib as mpl

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font


def apply_panel_style() -> None:
    """Set the existing manuscript style without font substitution or export resizing."""
    assert_manuscript_font()
    mpl.rcParams.update(MANUSCRIPT_RCPARAMS)
    mpl.rcParams.update(
        {
            "font.size": plot_settings.font_sizes["medium"],
            "axes.titlesize": plot_settings.font_sizes["small"],
            "axes.titleweight": "normal",
            "axes.linewidth": plot_settings.linewidths["medium"],
            "lines.linewidth": plot_settings.linewidths["large"],
            "patch.linewidth": plot_settings.linewidths["medium"],
            "savefig.dpi": plot_settings.resolution["dpi"],
            "savefig.bbox": None,
            "svg.hashsalt": "alphanovo-figure6",
            "text.color": "#1E2530",
            "axes.edgecolor": "#1E2530",
            "axes.labelcolor": "#1E2530",
            "xtick.color": "#1E2530",
            "ytick.color": "#1E2530",
        }
    )
