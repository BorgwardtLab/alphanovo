"""Shared visual language for panel-ready figure tiles (single-column journal, ~89 mm).

One import to make every immunopeptidomics figure look like it belongs in the same panel: a compact,
big-font Arial-metric style (Arimo), one canonical model palette/marker set, and tile output as editable
vector PDF + PNG. Sizes vary with content (a 14-facet grid is wider than a scatter) but the visual
language — font, colour, marks, spines, spacing — is identical everywhere.

    from experiments.immunopeptidomics.shared.panel_style import (
        apply_panel_style, COL_W, DBL_W, MODEL_DISPLAY, model_color, panel_letter, save_tile,
    )
    apply_panel_style()
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.8))
    ...
    save_tile(fig, "pxd6939_hla2_length_recall")
"""

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager

from alphanovo.utils.figures.config import MODEL_COLORS, MODEL_MARKERS

FONT_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/fonts")
PANELS_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/panels")

COL_W = 3.46  # inches, single journal column (~88 mm)
DBL_W = 7.20  # inches, full page width (~183 mm)
DPI = 300

# Canonical model identity — the ONE place model names/colours/markers are defined.
MODEL_ORDER = ["alphanovo", "instanovoplus", "instanovo", "casanovo", "modanovo", "primenovo", "rnova"]
MODEL_DISPLAY = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "instanovo": "InstaNovo",
    "casanovo": "CasaNovo",
    "modanovo": "Modanovo",
    "primenovo": "π-PrimeNovo",
    "rnova": "RNovA",
}
# Key into the repo's MODEL_COLORS/MODEL_MARKERS dicts, which use ASCII names (PiPrimeNovo, not π-…).
_CONFIG_KEY = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "instanovo": "InstaNovo",
    "casanovo": "CasaNovo",
    "modanovo": "Modanovo",
    "primenovo": "PiPrimeNovo",
    "rnova": "RNovA",
}
GT_COLOR = "#333333"  # ground truth / reference is always neutral dark grey.
BACKDROP_COLOR = "#e4e4e4"  # pale grey for count backdrops; never collides with a model colour.


def model_color(key: str) -> str:
    """Repo Paul-Tol colour for a model key (or GT grey)."""
    if key in ("GT", "gt"):
        return GT_COLOR
    return MODEL_COLORS[_CONFIG_KEY[key]]


def model_marker(key: str) -> str:
    """Repo marker glyph for a model key."""
    return MODEL_MARKERS[_CONFIG_KEY[key]]


def register_fonts() -> None:
    """Register the vendored Arimo (Arial-metric) variable fonts."""
    for fname in ("Arimo.ttf", "Arimo-Italic.ttf"):
        p = FONT_DIR / fname
        if p.exists():
            font_manager.fontManager.addfont(str(p))


def apply_panel_style() -> None:
    """Set the compact, big-font, Arial-metric rcParams for panel tiles."""
    register_fonts()
    mpl.rcParams.update(
        {
            "font.family": "Arimo",
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "figure.titlesize": 9.0,
            "figure.titleweight": "bold",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 4.0,
            "axes.labelpad": 2.0,
            "lines.linewidth": 1.5,
            "lines.markersize": 5.0,
            "patch.linewidth": 0.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "legend.frameon": False,
            "legend.handlelength": 1.2,
            "legend.handletextpad": 0.5,
            "legend.borderaxespad": 0.3,
            "legend.labelspacing": 0.3,
            "figure.dpi": 200,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,  # embed TrueType so text stays editable in Illustrator.
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_letter(target: plt.Axes | plt.Figure, letter: str, x: float = -0.16, y: float = 1.04) -> None:
    """Bold lower-case panel label (a, b, c…) at the top-left of an axes."""
    ax = target
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right")


def best_grid(n: int) -> tuple[int, int]:
    """(nrow, ncol): fewest empty cells among near-square layouts (columns near sqrt(n)), landscape-preferred.

    Searching all column counts would pick the degenerate 1xn strip for primes (zero empties); restricting
    the column count to a band around sqrt(n) keeps the grid compact while still minimising empty cells.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.panel_style import best_grid
    >>> best_grid(6), best_grid(35)
    ((2, 3), (5, 7))
    """
    root = math.isqrt(n)
    best = None
    for ncol in range(max(2, root - 1), root + 4):
        nrow = math.ceil(n / ncol)
        key = (ncol * nrow - n, abs(ncol - nrow), -ncol)  # fewest empties, then most square, then wider
        if best is None or key < best[0]:
            best = (key, nrow, ncol)
    assert best is not None
    return best[1], best[2]


def draw_order(keys: Iterable[str], last: str = "alphanovo") -> list[str]:
    """Model keys with ``last`` moved to the end so it paints over the baselines.

    Matplotlib layers in call order, so whichever model is plotted first ends up underneath. Where the lines
    bunch together -- and on these panels the top models sit within a couple of points of each other -- that
    decides which one is legible.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.panel_style import draw_order
    >>> draw_order(["alphanovo", "casanovo", "rnova"])
    ['casanovo', 'rnova', 'alphanovo']
    """
    keys = list(keys)
    return [k for k in keys if k != last] + [k for k in keys if k == last]


def model_handles(keys: Iterable[str], display: dict[str, str] | None = None) -> list[plt.Line2D]:
    """Legend proxies in the given order, independent of the order the lines were drawn in.

    Drawing order is a layering decision and legend order is a reading decision; building the proxies keeps
    the two from being forced to match. ``display`` overrides :data:`MODEL_DISPLAY` per key, for figures whose
    font needs a name rendered through mathtext.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.panel_style import model_handles
    >>> [h.get_label() for h in model_handles(["alphanovo", "casanovo"], {"casanovo": "Casa"})]
    ['AlphaNovo', 'Casa']
    """
    display = display or {}
    return [
        plt.Line2D(
            [],
            [],
            color=model_color(k),
            marker=model_marker(k),
            linestyle="-",
            label=display.get(k, MODEL_DISPLAY[k]),
        )
        for k in keys
    ]


def _compact(value: float) -> str:
    """Short bar label: ``183530 -> 184k``, ``27519 -> 27.5k``, ``812 -> 812``."""
    if value >= 10_000:
        return f"{value / 1000:.0f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}"


def count_backdrop(ax: plt.Axes, counts: Sequence[float], *, headroom: float = 1.7, fontsize: float = 5.5) -> plt.Axes:
    """Draw pale count bars behind a metric plot, scaled on a hidden twin axis.

    The bars answer "how much data sits in each bin" without stealing the metric axis: they carry their own
    scale, so the host axes keeps its 0-1 limits and the reader cannot confuse a bar height for a metric.

    Parameters
    ----------
    ax : plt.Axes
        Axes holding the metric series. Bars land on integer positions ``0..len(counts)-1``, so the metric
        series must be plotted against the same integer positions rather than against category labels.
    counts : Sequence[float]
        Bin populations, ordered left to right.
    fontsize : float
        Size of the count labels. Small facets need it below the default or the label dwarfs its bar.
    headroom : float
        Bar-axis top as a multiple of the tallest bar. Above 1 the bars stay in the lower part of the panel
        so they read as context rather than as a plotted series.

    Returns
    -------
    plt.Axes
        The twin axes carrying the bars.

    Example
    -------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> from experiments.immunopeptidomics.shared.panel_style import count_backdrop
    >>> fig, ax = plt.subplots()
    >>> _ = ax.plot(range(3), [0.9, 0.7, 0.5])
    >>> bg = count_backdrop(ax, [100, 400, 250])
    >>> [round(float(p.get_x() + p.get_width() / 2), 3) for p in bg.patches]
    [0.0, 1.0, 2.0]
    >>> tuple(float(v) for v in bg.get_ylim())
    (0.0, 680.0)
    >>> plt.close(fig)
    """
    bg = ax.twinx()
    bg.bar(range(len(counts)), counts, width=0.72, color=BACKDROP_COLOR, edgecolor="none", zorder=0)
    top = max(counts) * headroom
    bg.set_ylim(0, top)
    bg.set_yticks([])
    bg.spines["right"].set_visible(False)
    # Every backdrop is labelled, with no opt-out: a bar chart whose bars have no sample size forces the
    # reader to guess whether a swing sits on 300 spectra or 300,000. Repeated panels sharing a bin
    # population repeat the labels rather than dropping them.
    for x, count in enumerate(counts):
        # Host axes, not bg: a label on the bar layer is buried under the metric lines. y is the bar height
        # expressed as an axes fraction, which is what get_xaxis_transform() expects.
        label = ax.text(
            x,
            count / top,
            _compact(count),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#8a8a8a",
            zorder=4,
        )
        label.set_path_effects([pe.withStroke(linewidth=1.8, foreground="white")])
    # twinx draws above its host, so lift the metric axes and drop its opaque patch to expose the bars.
    ax.set_zorder(bg.get_zorder() + 1)
    ax.patch.set_visible(False)
    return bg


def save_tile(fig: plt.Figure, name: str, subdir: str = "") -> Path:
    """Save a tile as vector PDF + PNG under the shared panels directory; return the PNG path."""
    out_dir = PANELS_DIR / subdir if subdir else PANELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    return out_dir / f"{name}.png"
