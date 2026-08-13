"""Match figure text to the manuscript artwork requirements.

The target journal requires figure lettering in a sans-serif typeface,
preferably Helvetica or Arial, and the same font across every figure in a
paper: https://www.nature.com/nature/for-authors/final-submission

Neither Helvetica nor Arial can be redistributed, so figures are set in Arimo
instead: the Apache-2.0 Arial-metric face, so a figure typeset with it occupies
the same advance widths as Arial. Arimo is not vendored in this repository --
it must be installed system-wide (regular, bold, and italic) on every machine
that renders or opens a figure: https://fonts.google.com/specimen/Arimo

Vector export keeps text as font references rather than outlines, which the
guidelines require and Illustrator needs to keep labels editable. PDF embeds
the font; SVG does not, so rendering an exported SVG needs Arimo installed on
the viewing machine too.
"""

from matplotlib import font_manager

from alphanovo.utils.figures.defaults import plot_settings

MANUSCRIPT_FONT_FAMILY = "Arimo"
MANUSCRIPT_FONT_URL = "https://fonts.google.com/specimen/Arimo"

MANUSCRIPT_RCPARAMS = {
    "font.family": "sans-serif",
    # Exactly one name. Naming Arial or Helvetica as fallbacks would let a licensed host
    # silently render a different face, which is the drift this module exists to prevent;
    # a missing Arimo is a loud failure from `assert_manuscript_font`, not a substitution.
    "font.sans-serif": [MANUSCRIPT_FONT_FAMILY],
    # The stock stixsans set still resolves upright and italic runs to STIX's
    # serif companion, which would set an italic species name in another face.
    # A custom set resolves every family: cal, whose "cursive" default is not
    # installed and falls back to DejaVu Sans with a warning, and tt, whose
    # monospace default silently embedded DejaVu Sans Mono in finished panels.
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.cal": "sans:italic",
    "mathtext.sf": "sans",
    "mathtext.tt": "sans",
    "mathtext.default": "regular",
    # Matplotlib's relative size keywords resolve against a 10 pt default, so an
    # unstyled axis label renders above the 7 pt ceiling.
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
    """Fail loudly if Arimo is not installed system-wide.

    ``font.sans-serif`` in :data:`MANUSCRIPT_RCPARAMS` only *requests* Arimo; matplotlib
    silently substitutes the closest installed font (typically DejaVu Sans) if that
    request can't be met. This checks the request will actually be honoured, so a
    missing font fails here instead of shipping unnoticed in a rendered panel.
    """
    installed = {font.name for font in font_manager.fontManager.ttflist}
    assert MANUSCRIPT_FONT_FAMILY in installed, (
        f"{MANUSCRIPT_FONT_FAMILY} is not installed. Install it system-wide: {MANUSCRIPT_FONT_URL}"
    )
