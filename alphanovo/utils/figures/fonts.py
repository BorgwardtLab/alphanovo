"""Configure manuscript figures to use system-installed Arimo.

The journal requires consistent sans-serif lettering, preferably Arial or
Helvetica: https://www.nature.com/nature/for-authors/final-submission
Arimo provides Arial-compatible metrics without requiring a licensed face and
must be installed system-wide. PDF embeds it; editable SVG text requires it on
the viewing machine.
"""

from pathlib import Path

from matplotlib import font_manager

from alphanovo.utils.figures.defaults import plot_settings

MANUSCRIPT_FONT_FAMILY = "Arimo"
MANUSCRIPT_FONT_URL = "https://fonts.google.com/specimen/Arimo"

MANUSCRIPT_RCPARAMS = {
    "font.family": "sans-serif",
    # No fallback: missing Arimo must fail instead of silently changing metrics.
    "font.sans-serif": [MANUSCRIPT_FONT_FAMILY],
    # Map every math family to Arimo; stixsans otherwise mixes in STIX/DejaVu faces.
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.cal": "sans:italic",
    "mathtext.sf": "sans",
    "mathtext.tt": "sans",
    "mathtext.default": "regular",
    # Resolve relative sizes from 7 pt instead of matplotlib's 10 pt default.
    "font.size": plot_settings.font_sizes["large"],
    "axes.labelsize": plot_settings.axes["label_size"],
    "axes.titlesize": plot_settings.axes["title_size"],
    "xtick.labelsize": plot_settings.axes["tick_size"],
    "ytick.labelsize": plot_settings.axes["tick_size"],
    "legend.fontsize": plot_settings.legend["font_size"],
    "legend.title_fontsize": plot_settings.legend["title_size"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


def assert_manuscript_font() -> None:
    """Reject matplotlib's silent font fallback when Arimo is unavailable."""
    for font_path in font_manager.findSystemFonts():
        if Path(font_path).stem.startswith(MANUSCRIPT_FONT_FAMILY):
            font_manager.fontManager.addfont(font_path)
    installed = {font.name for font in font_manager.fontManager.ttflist}
    assert MANUSCRIPT_FONT_FAMILY in installed, (
        f"{MANUSCRIPT_FONT_FAMILY} is not installed. Install it system-wide: {MANUSCRIPT_FONT_URL}"
    )
