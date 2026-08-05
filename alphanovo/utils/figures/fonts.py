"""Match figure text to *Nature*'s artwork requirements.

*Nature* requires figure lettering in a sans-serif typeface, preferably
Helvetica or Arial, and the same font across every figure in a paper:
https://www.nature.com/nature/for-authors/final-submission

Neither Helvetica nor Arial can be redistributed, so this module registers TeX
Gyre Heros from a local TeX installation. Heros is the URW Nimbus Sans
derivative of Helvetica and is metrically compatible with it, so a figure
typeset with Heros occupies the same advance widths a Helvetica submission
would. The fallback chain names Helvetica and Arial first, so a machine that
does have them licensed uses them directly.

Vector export keeps text as font references rather than outlines, which Nature
requires and Illustrator needs to keep labels editable. PDF embeds the font;
SVG does not, so rendering an exported SVG needs the font installed.
"""

import shutil
import subprocess

from matplotlib import font_manager

from alphanovo.utils.figures.defaults import plot_settings

_HEROS_FILES = (
    "texgyreheros-regular.otf",
    "texgyreheros-bold.otf",
    "texgyreheros-italic.otf",
    "texgyreheros-bolditalic.otf",
)

MANUSCRIPT_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"],
    # The stock stixsans set still resolves upright and italic runs to STIX's
    # serif companion, which would set an italic species name in another face.
    # A custom set resolves every family, including cal, whose "cursive"
    # default is not installed and falls back to DejaVu Sans with a warning.
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.cal": "sans:italic",
    "mathtext.sf": "sans",
    "mathtext.default": "regular",
    # Matplotlib's relative size keywords resolve against a 10 pt default, so an
    # unstyled axis label renders above Nature's 7 pt ceiling.
    "font.size": plot_settings.font_sizes["large"],
    "axes.labelsize": plot_settings.axes["label_size"],
    "axes.titlesize": plot_settings.axes["title_size"],
    "xtick.labelsize": plot_settings.axes["tick_size"],
    "ytick.labelsize": plot_settings.axes["tick_size"],
    "legend.fontsize": plot_settings.legend["font_size"],
    "legend.title_fontsize": plot_settings.legend["title_size"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def register_manuscript_fonts() -> None:
    """Register TeX Gyre Heros (Helvetica-metric sans) with matplotlib if available.

    Best-effort and idempotent: locates the TeX Gyre Heros OpenType faces via
    ``kpsewhich`` from a local TeX installation and adds them to matplotlib's
    font manager. No-ops when ``kpsewhich`` or the fonts are unavailable (e.g. a
    machine without TeX), leaving the sans-serif fallback chain in
    :data:`MANUSCRIPT_RCPARAMS` to take over.
    """
    if any(f.name == "TeX Gyre Heros" for f in font_manager.fontManager.ttflist):
        return
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return
    for fname in _HEROS_FILES:
        result = subprocess.run([kpsewhich, fname], capture_output=True, text=True, check=False)  # noqa: S603
        path = result.stdout.strip()
        if path:
            font_manager.fontManager.addfont(path)
