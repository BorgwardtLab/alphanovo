"""Match figure text to the manuscript's LaTeX font.

The Springer Nature ``sn-jnl`` document class loads no text-font package, so the
template compiles under pdfLaTeX with the LaTeX default Computer Modern / Latin
Modern Roman (serif) for text and Computer Modern for math. This module
registers Latin Modern with matplotlib from a local TeX installation and exposes
rcParams that select a Computer-Modern serif with graceful fallback, so figure
text matches the paper without requiring ``text.usetex``.

The rcParams also request text-preserving vector export
(``svg.fonttype='none'``, ``pdf.fonttype=42``), so exported labels stay editable
text referencing the real font rather than outlined paths or Type-3 glyphs. This
keeps axis labels, ticks, and titles editable when panels are opened in
Illustrator, at the cost of requiring Latin Modern to be installed on whatever
machine renders the SVG (matplotlib embeds the font in PDF regardless).
"""

import shutil
import subprocess

from matplotlib import font_manager

_LATIN_MODERN_FILES = (
    "lmroman10-regular.otf",
    "lmroman10-bold.otf",
    "lmroman10-italic.otf",
    "lmroman10-bolditalic.otf",
)

MANUSCRIPT_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    # Keep text as editable font references on vector export (for Illustrator),
    # not outlined paths (svg) or Type-3 glyphs (pdf).
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def register_manuscript_fonts() -> None:
    """Register Latin Modern (Computer Modern) faces with matplotlib if available.

    Best-effort and idempotent: locates the Latin Modern OpenType faces via
    ``kpsewhich`` from a local TeX installation and adds them to matplotlib's
    font manager. No-ops when ``kpsewhich`` or the fonts are unavailable (e.g. a
    machine without TeX), leaving the serif fallback chain in
    :data:`MANUSCRIPT_RCPARAMS` to take over.
    """
    if any(f.name == "Latin Modern Roman" for f in font_manager.fontManager.ttflist):
        return
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return
    for fname in _LATIN_MODERN_FILES:
        result = subprocess.run([kpsewhich, fname], capture_output=True, text=True, check=False)  # noqa: S603
        path = result.stdout.strip()
        if path:
            font_manager.fontManager.addfont(path)
