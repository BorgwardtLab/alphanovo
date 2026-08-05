"""Match figure text to *Nature*'s artwork requirements.

Lettering is sans-serif, preferably Helvetica or Arial, and one font across
every figure: https://www.nature.com/nature/for-authors/final-submission

Neither is redistributable, so this registers TeX Gyre Heros, the URW Nimbus
Sans derivative of Helvetica, from a local TeX installation. It is metrically
compatible, so advance widths match a Helvetica submission. The fallback chain
names Helvetica and Arial first.

Vector export keeps text as font references, not outlines. PDF embeds the
font; SVG does not.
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
    # stixsans resolves upright and italic runs to STIX's serif companion. A
    # custom set covers every family, including cal, whose "cursive" default is
    # not installed.
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.cal": "sans:italic",
    "mathtext.sf": "sans",
    "mathtext.default": "regular",
    # Relative size keywords resolve against a 10 pt default, so an unstyled
    # axis label would exceed the 7 pt ceiling.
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
    """Register TeX Gyre Heros with matplotlib if a local TeX installation has it.

    Idempotent, and a no-op without ``kpsewhich`` or the fonts, leaving the
    fallback chain in :data:`MANUSCRIPT_RCPARAMS` to take over.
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
