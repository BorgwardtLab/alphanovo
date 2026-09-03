"""Shared visual language for panel-ready figure tiles (single-column journal, ~89 mm).

One import to make every immunopeptidomics figure look like it belongs in the same panel: a compact,
manuscript-scale Arial-metric style (Arimo), one canonical model palette/marker set, and tile output as editable
vector PDF + PNG. Sizes vary with content (a 14-facet grid is wider than a scatter) but the visual
language — font, colour, marks, spines, spacing — is identical everywhere.

    from experiments.immunopeptidomics.shared.panel_style import (
        apply_panel_style, COL_W, DBL_W, MODEL_DISPLAY, model_color, save_tile,
    )
    apply_panel_style()
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.8))
    ...
    save_tile(fig, "pxd6939_hla2_length_recall")

Panels carry NO letter labels. Every script emits one panel per file and lettering is applied by hand
during Illustrator compositing, so a script that stamps its own `a`/`b` produces a figure that has to be
taken apart before it can be assembled. There is deliberately no helper for it.
"""

import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

from alphanovo.utils.figures.config import MODEL_COLORS, MODEL_MARKERS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font
from alphanovo.utils.figures.labels import compact_count
from experiments.immunopeptidomics.shared.deleak import variant

PANELS_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/panels")

COL_W = 3.46  # inches, single journal column (~88 mm)
DBL_W = 7.20  # inches, full page width (~183 mm)
DPI = 300

# mkstemp creates 0600; panels live in a group-shared tree whose other artefacts are 0664, and a panel
# only the renderer can read is useless to whoever assembles the figure.
TILE_MODE = 0o664

# Canonical model identity — the ONE place model names/colours/markers are defined.
# The last five ran on PXD006939 only; captan and abelin never had them, and panels drop a key with
# no eval table rather than reserving an empty slot for it.
MODEL_ORDER = [
    "alphanovo",
    "instanovoplus",
    "instanovo",
    "casanovo",
    "modanovo",
    "primenovo",
    "rnova",
    "adanovo",
    "contranovo",
    "refinenovo",
    "helixnovo",
    "helixnovo2",
]
MODEL_DISPLAY = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "instanovo": "InstaNovo",
    "casanovo": "Casanovo",
    "modanovo": "ModaNovo",
    "primenovo": "π-PrimeNovo",
    "rnova": "RNoVA",
    "adanovo": "AdaNovo",
    "contranovo": "ContraNovo",
    "refinenovo": "RefineNovo",
    "helixnovo": "π-HelixNovo",
    "helixnovo2": "π-HelixNovo 2",
}
# Key into the repo's MODEL_COLORS/MODEL_MARKERS dicts, which use ASCII names (PiPrimeNovo, not π-…).
_CONFIG_KEY = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "instanovo": "InstaNovo",
    "casanovo": "Casanovo",
    "modanovo": "ModaNovo",
    "primenovo": "PiPrimeNovo",
    "rnova": "RNoVA",
    "adanovo": "AdaNovo",
    "contranovo": "ContraNovo",
    "refinenovo": "RefineNovo",
    "helixnovo": "PiHelixNovo",
    "helixnovo2": "PiHelixNovo2",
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


def models_with_eval(dataset: str, *, deleaked: bool) -> list[str]:
    """Model keys that have a scored eval table for one benchmark variant, in :data:`MODEL_ORDER`.

    Panels populate themselves from this instead of a hard-coded list. A hard-coded list is what kept
    AdaNovo, ContraNovo, RefineNovo, pi-HelixNovo and pi-HelixNovo 2 out of every HLA panel for the
    whole of the campaign that produced them: their inference finished, their eval tables were
    written, and not one figure showed them because seven scripts each enumerated their own five to
    seven models.

    Parameters
    ----------
    dataset : str
        Benchmark key in :data:`deleak.BENCHMARKS`.
    deleaked : bool
        Select the train/test-deleaked variant rather than the full search truth.

    Returns
    -------
    list[str]
        Model keys in canonical panel order, restricted to those actually scored.
    """
    _, eval_dir, _ = variant(dataset, deleaked=deleaked)
    return [key for key in MODEL_ORDER if Path(f"{eval_dir}/eval_{key}_overall.csv").exists()]


def apply_panel_style() -> None:
    """Apply the manuscript typography, then the compact panel-tile layout on top.

    Typography is taken from the shared figure toolkit rather than restated here, so a panel reads the
    same as the species-benchmark figures it will sit beside in the manuscript: one sans face, mathtext
    resolved into that same face, and every size inside Nature's 5-7 pt window.

    Only layout is set locally -- spines, tick geometry, padding, legend spacing -- because that is what
    genuinely differs between a dense panel tile and a full-width figure. This module used to own a
    parallel typography stack (Arimo at 7.5-9 pt, no mathtext configuration), which is how the composite
    directory ended up carrying four typefaces, eight panels set in DejaVu Sans, and four panels mixing
    two faces inside a single file because ``$\\pi$`` fell out of the text font.
    """
    assert_manuscript_font()
    mpl.rcParams.update(MANUSCRIPT_RCPARAMS)
    mpl.rcParams.update(
        {
            "font.size": plot_settings.font_sizes["medium"],
            "axes.titlesize": plot_settings.font_sizes["small"],
            "axes.titleweight": "normal",
            "figure.titlesize": plot_settings.font_sizes["medium"],
            "figure.titleweight": "bold",
            "axes.linewidth": plot_settings.linewidths["medium"],
            "grid.linewidth": plot_settings.linewidths["small"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 6.0,
            "axes.labelpad": 4.0,
            # Nature caps strokes at 1 pt at final size; anything heavier reads as a rule, not a series.
            "lines.linewidth": plot_settings.linewidths["large"],
            "lines.markersize": 5.0,
            "patch.linewidth": plot_settings.linewidths["medium"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": plot_settings.linewidths["small"],
            "ytick.major.width": plot_settings.linewidths["small"],
            "xtick.major.pad": 3.5,
            "ytick.major.pad": 3.5,
            "legend.frameon": False,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.4,
            "legend.borderaxespad": 0.0,
            "legend.labelspacing": 0.25,
            "figure.dpi": 200,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "ps.fonttype": 42,
        }
    )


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


def height_stacks(items: Sequence[object], per_row_in: float, ncols: int, extra_in: float = 0.0) -> list[list]:
    """Split ``items`` into row-groups that each fit Nature's 170 mm figure-height ceiling.

    A figure taller than the ceiling cannot sit on a page beside its legend, and the fix at assembly time
    is to scale it down -- which drags 6 pt labels under the 5 pt floor. Splitting into stacks keeps every
    piece at final size instead.

    Parameters
    ----------
    items : Sequence[object]
        Facets in reading order, laid out ``ncols`` per row.
    per_row_in : float
        Height of one facet row in inches.
    ncols : int
        Facets per row.
    extra_in : float
        Fixed vertical cost per figure (suptitle, shared axis label, footer).

    Returns
    -------
    list[list]
        One list of items per stack; a single stack when everything already fits.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.panel_style import height_stacks
    >>> [len(s) for s in height_stacks(list(range(14)), per_row_in=1.3, ncols=2, extra_in=0.6)]
    [8, 6]
    """
    ceiling = plot_settings.max_figure_height_mm / 25.4
    rows = max(1, int((ceiling - extra_in) // per_row_in))
    per_stack = rows * ncols
    return [list(items[i : i + per_stack]) for i in range(0, len(items), per_stack)]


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


def model_handles(
    keys: Iterable[str], display: dict[str, str] | None = None, *, markers: bool = False
) -> list[plt.Line2D]:
    """Legend proxies in the given order, independent of the order the lines were drawn in.

    Drawing order is a layering decision and legend order is a reading decision; building the proxies keeps
    the two from being forced to match. ``display`` overrides :data:`MODEL_DISPLAY` per key, for figures whose
    font needs a name rendered through mathtext.

    Parameters
    ----------
    keys : Iterable[str]
        Model keys in legend order.
    display : dict[str, str] | None
        Optional display-name overrides.
    markers : bool
        Include each model's canonical marker when the corresponding panels draw marker-bearing lines.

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
            marker=model_marker(k) if markers else None,
            linestyle="-",
            label=display.get(k, MODEL_DISPLAY[k]),
        )
        for k in keys
    ]


def count_backdrop(
    ax: plt.Axes,
    counts: Sequence[float],
    *,
    headroom: float = 1.7,
    fontsize: float = plot_settings.font_sizes["small"],
    label_rotation: float = 0.0,
) -> plt.Axes:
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
    label_rotation : float
        Count-label rotation in degrees. Dense categorical panels can turn labels vertically rather
        than shrinking them below the artwork's 5 pt floor.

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
            compact_count(count),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=label_rotation,
            color="#8a8a8a",
            zorder=4,
        )
        label.set_path_effects([pe.withStroke(linewidth=plot_settings.linewidths["large"], foreground="white")])
    # twinx draws above its host, so lift the metric axes and drop its opaque patch to expose the bars.
    ax.set_zorder(bg.get_zorder() + 1)
    ax.patch.set_visible(False)
    return bg


def save_figure_formats(
    fig: plt.Figure,
    out_dir: Path,
    name: str,
    *,
    savefig_kwargs: Mapping[str, object] | None = None,
) -> Path:
    """Atomically save one figure as vector PDF and PNG.

    Written through a sibling temp file and renamed. Panels render in parallel and several scripts
    legitimately emit the same shared legend -- the recall and precision passes of the allele grid both
    write ``pxd6939_hla1_allele_length_legend`` -- so two processes can target one path at once. A direct
    save would let a reader, or the other writer, observe a half-written PDF; a rename is atomic within the
    filesystem, so the loser of the race simply overwrites with identical content.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    out_dir : Path
        Destination directory.
    name : str
        Output basename without an extension.
    savefig_kwargs : Mapping[str, object] | None
        Extra keyword arguments passed to :meth:`matplotlib.figure.Figure.savefig`.

    Returns
    -------
    Path
        Written PNG path; a vector PDF is written beside it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = savefig_kwargs or {}
    for ext in ("pdf", "png"):
        final = out_dir / f"{name}.{ext}"
        fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=f".{name}.", suffix=f".{ext}")
        os.close(fd)
        try:
            fig.savefig(tmp, format=ext, **kwargs)
            os.chmod(tmp, TILE_MODE)
            os.replace(tmp, final)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    return out_dir / f"{name}.png"


def save_tile(fig: plt.Figure, name: str, subdir: str = "") -> Path:
    """Save a standalone panel as vector PDF and PNG.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    name : str
        Output basename without an extension.
    subdir : str
        Optional directory beneath the shared panels directory.

    Returns
    -------
    Path
        Written PNG path; a vector PDF is written beside it.
    """
    out_dir = PANELS_DIR / subdir if subdir else PANELS_DIR
    return save_figure_formats(fig, out_dir, name)


def panel_figure(
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] | tuple[str, str] | None = None,
    **kwargs: object,
) -> tuple[plt.Figure, object]:
    """:func:`alphanovo.utils.figures.figure.create_figure` with the panel layout applied on top.

    ``create_figure`` supplies the Nature width presets and the manuscript typography, then this adds
    the panel-tile layout that ``create_figure`` has no opinion about. Both now agree on the typeface,
    so this is a layout pass rather than the typography fight it used to be: it previously existed to
    undo ``create_figure``'s font choice, which is how panels built through it and panels built without
    it ended up in different faces inside one manuscript figure.
    """
    fig, axes = create_figure(nrows=nrows, ncols=ncols, figsize=figsize, **kwargs)  # type: ignore[arg-type]
    apply_panel_style()
    return fig, axes


def save_legend_panel(
    keys: Iterable[str],
    name: str,
    ncol: int = 0,
    subdir: str = "",
    *,
    markers: bool = False,
) -> Path:
    """Render a figure family's shared legend as its own panel file.

    The legend is a separate artifact so it can be moved, resized and re-ordered during assembly without
    touching a data panel. One per figure family rather than one per panel: repeating it on every tile is
    what forces a manual delete pass in Illustrator.

    A legend panel is sized by its own content, so laying twelve entries on one row produced a figure
    8.6 in wide against Nature's 7.2 in double-column measure. Nothing clipped -- the page simply grew,
    which is worse, because the overflow is invisible until the panel is placed and then has to be scaled
    down, and scaling a 6 pt label past 5 pt is the one thing Nature's type rules forbid. When ``ncol`` is
    not pinned, the widest layout that still fits the measure wins, so a large family wraps onto rows.

    Parameters
    ----------
    keys : Iterable[str]
        Model keys, in reading order (canonical order, not draw order).
    name : str
        Output basename.
    ncol : int
        Legend columns. ``0`` fits the widest layout inside the full double-column measure.
    subdir : str
        Optional subdirectory under the shared panels directory.
    markers : bool
        Include canonical model markers in the legend proxies.

    Returns
    -------
    Path
        The written PNG path; a vector PDF is written beside it.
    """
    keys = list(keys)
    # save_tile writes with bbox="tight", which adds pad_inches on each side after this measurement, so
    # the fit has to be judged against the budget minus that padding or the file lands just over.
    budget = DBL_W - 2 * float(mpl.rcParams["savefig.pad_inches"])
    candidates = [ncol] if ncol else list(range(len(keys), 0, -1))
    for columns in candidates:
        handles = model_handles(keys, markers=markers)
        fig = plt.figure(figsize=(COL_W, COL_W))
        # borderpad=0 because the canvas is shrunk onto the legend's own extent below: matplotlib's
        # default 0.4 borderpad sits INSIDE that extent, so `bbox_inches="tight"` cannot reach it and
        # every legend panel shipped ~35% dead height (57 px tall for 37 px of ink). labelspacing and
        # handleheight do the same for the gaps between rows of a wrapped legend.
        legend = fig.legend(
            handles,
            [h.get_label() for h in handles],
            loc="center",
            ncol=columns,
            frameon=False,
            borderpad=0.0,
            labelspacing=0.2,
            handleheight=0.6,
        )
        # Shrink the canvas onto the legend itself. `savefig(bbox_inches="tight")` cannot rescue a
        # figure-level legend that overflows the canvas, and a legend panel with dead margin is a
        # nuisance to place by hand.
        fig.canvas.draw()
        extent = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        if extent.width <= budget or columns == candidates[-1]:
            fig.set_size_inches(extent.width, extent.height)
            legend.set_bbox_to_anchor((0.5, 0.5), transform=fig.transFigure)
            path = save_tile(fig, name, subdir)
            plt.close(fig)
            return path
        plt.close(fig)
    raise AssertionError("unreachable: the single-column layout is always accepted")
