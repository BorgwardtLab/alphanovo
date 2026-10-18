"""Configure manuscript figures to use Fontconfig-installed Arimo.

The journal requires consistent sans-serif lettering, preferably Arial or
Helvetica: https://www.nature.com/nature/for-authors/final-submission
Arimo provides Arial-compatible metrics without requiring a licensed face and
must resolve through a non-vendored machine-wide or user Fontconfig installation.
PDF embeds it; editable SVG text requires it on the viewing machine.
"""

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
    "figure.titlesize": plot_settings.font_sizes["medium"],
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
    """Raise ``AssertionError`` if Arimo is absent from the matplotlib font registry."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    assert MANUSCRIPT_FONT_FAMILY in installed, (
        f"{MANUSCRIPT_FONT_FAMILY} is not installed. Install it through Fontconfig: {MANUSCRIPT_FONT_URL}"
    )
