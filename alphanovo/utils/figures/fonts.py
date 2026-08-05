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

The rcParams also request text-preserving vector export
(``svg.fonttype='none'``, ``pdf.fonttype=42``), so exported labels stay editable
text referencing the real font rather than outlined paths or Type-3 glyphs.
*Nature* asks that text never be rasterized or converted to outlines, and this
also keeps labels editable when panels are opened in Illustrator, at the cost of
requiring the font on whatever machine renders the SVG (matplotlib embeds the
font in PDF regardless).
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
    # Route mathtext through the same sans faces. The stock ``stixsans`` set
    # still resolves upright and italic runs to STIX's serif companion, which
    # would put an italic species name in a different typeface from the axis
    # it sits on, and Nature asks for one font across every figure.
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.default": "regular",
    # Pin every text size. Matplotlib's defaults are 10 pt with the relative
    # keywords resolving against it, so an axis label left unstyled renders at
    # 10 pt and breaks Nature's 7 pt ceiling.
    "font.size": plot_settings.font_sizes["large"],
    "axes.labelsize": plot_settings.axes["label_size"],
    "axes.titlesize": plot_settings.axes["title_size"],
    "xtick.labelsize": plot_settings.axes["tick_size"],
    "ytick.labelsize": plot_settings.axes["tick_size"],
    "legend.fontsize": plot_settings.legend["font_size"],
    "legend.title_fontsize": plot_settings.legend["title_size"],
    # Keep text as editable font references on vector export (for Illustrator),
    # not outlined paths (svg) or Type-3 glyphs (pdf).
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
