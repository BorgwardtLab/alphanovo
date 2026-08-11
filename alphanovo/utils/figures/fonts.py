"""Match figure text to the manuscript artwork requirements.

The target journal requires figure lettering in a sans-serif typeface,
preferably Helvetica or Arial, and the same font across every figure in a
paper: https://www.nature.com/nature/for-authors/final-submission

Neither Helvetica nor Arial can be redistributed, so this module registers
vendored Arimo: the Apache-2.0 Arial-metric face, so a figure typeset with it
occupies the same advance widths as Arial, and one a compositor may install.

Arimo replaced TeX Gyre Heros, which was metrically right but nobody has: every
panel embedded ``TeXGyreHeros-Regular/-Italic/-Bold``, and Illustrator reported
all three missing on open and substituted, which moves the layout. Arimo is
shipped beside the panels in the compositing bundle so installing it is a
one-time step rather than a hunt.

The face must be a **TrueType** ``.ttf``. Matplotlib's ``pdf.fonttype: 42`` path
(``backend_pdf.embedTTFType42``) always writes a ``/Type0`` font wrapping
``/CIDFontType2``, whatever the source, so the PDF carries a CID composite
either way -- but a ``.otf`` source is transcoded, while a ``.ttf`` is embedded
as the file a compositor can install and match by name. The only non-CID
alternative is ``fonttype: 3``, which is outlines and destroys editability.

Vector export keeps text as font references rather than outlines, which the
guidelines require and Illustrator needs to keep labels editable. PDF embeds
the font; SVG does not, so rendering an exported SVG needs the font installed.
"""

import os
from pathlib import Path

from matplotlib import font_manager

from alphanovo.utils.figures.defaults import plot_settings

MANUSCRIPT_FONT_FAMILY = "Arimo"

# Every face the panels ask for. Bold italic is deliberately absent: no panel requests it
# (bold titles carrying an italic species name set that name as mathtext, which resolves
# through `mathtext.it` to the upright-italic face), and vendoring a face nothing selects
# would be a fourth file to keep in step for no rendered glyph.
MANUSCRIPT_FONT_FILES = ("Arimo.ttf", "Arimo-Bold.ttf", "Arimo-Italic.ttf")

# Vendored beside this module rather than resolved from a system font path, and rather than
# from a cluster mount: the faces used to default to /fs/pool/..., so every figure test
# raised on any machine that was not the cluster -- CI included, which is where it was
# caught. The host chain is what let eight published panels render in DejaVu Sans before
# anyone read an embedded font list, and a chain whose winner depends on the machine cannot
# honour the "same font across every figure" rule. ALPHANOVO_FONT_DIR still overrides, for a
# render host that keeps the faces somewhere else.
VENDORED_FONT_DIR = Path(os.environ.get("ALPHANOVO_FONT_DIR", str(Path(__file__).resolve().parent / "fonts")))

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


def register_manuscript_fonts() -> None:
    """Register the vendored Arimo faces with matplotlib, or raise.

    Idempotent. A missing face raises instead of warning: the alternative is a panel that
    renders in DejaVu Sans, looks plausible, and is caught only by whoever audits the
    embedded font list months later.

    Raises
    ------
    FileNotFoundError
        If any face in :data:`MANUSCRIPT_FONT_FILES` is absent from :data:`VENDORED_FONT_DIR`.
    """
    registered = {font.fname for font in font_manager.fontManager.ttflist}
    missing = [VENDORED_FONT_DIR / name for name in MANUSCRIPT_FONT_FILES if not (VENDORED_FONT_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"manuscript font faces are missing: {', '.join(str(path) for path in missing)}. "
            f"Set ALPHANOVO_FONT_DIR to a directory holding {', '.join(MANUSCRIPT_FONT_FILES)}."
        )
    for name in MANUSCRIPT_FONT_FILES:
        path = VENDORED_FONT_DIR / name
        if str(path) not in registered:
            font_manager.fontManager.addfont(str(path))


def assert_manuscript_font() -> Path:
    """Check that the manuscript family actually resolves to the vendored file.

    An rcParam is a request, not a result. ``font.sans-serif`` named a face for months while
    matplotlib resolved something else, and the declaration is what everyone read. This
    resolves the family the way the renderer will and compares the answer.

    Returns
    -------
    pathlib.Path
        The file matplotlib resolved the manuscript family to.

    Raises
    ------
    RuntimeError
        If the family resolves to anything but a face in :data:`VENDORED_FONT_DIR`.
    """
    resolved = Path(font_manager.findfont(font_manager.FontProperties(family=MANUSCRIPT_FONT_FAMILY)))
    # The font dir is reached through a symlinked mount (/fs/pool -> /fs/gpfs41/lv03/...), and
    # matplotlib reports whichever spelling it cached, so both sides are resolved before comparing.
    expected = {(VENDORED_FONT_DIR / name).resolve() for name in MANUSCRIPT_FONT_FILES}
    if resolved.resolve() not in expected:
        raise RuntimeError(
            f"{MANUSCRIPT_FONT_FAMILY} resolved to {resolved}, not a face in {VENDORED_FONT_DIR}. "
            "Panels would embed a substitute font."
        )
    return resolved
