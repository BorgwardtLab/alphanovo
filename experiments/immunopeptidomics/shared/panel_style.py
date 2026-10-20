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
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import PathCollection
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d import Axes3D

from alphanovo.utils.figures.bands import validate_stroke_widths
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
    "instanovop",
    "primenovoptm",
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
    "instanovop": "InstaNovo-P",
    "primenovoptm": "π-PrimeNovo-PTM",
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
    "instanovop": "InstaNovo-P",
    "primenovoptm": "PrimeNovo-PTM",
}
GT_COLOR = "#333333"  # ground truth / reference is always neutral dark grey.
BACKDROP_COLOR = "#e4e4e4"  # pale grey for count backdrops; never collides with a model colour.


def canonical_model_name(key: str) -> str:
    """Return the registry identity for a model's native HLA artifact key.

    Parameters
    ----------
    key : str
        Registered HLA model key.

    Returns
    -------
    str
        Canonical model name used by the shared figure palette and benchmark registry.
    """
    return _CONFIG_KEY[key]


def model_color(key: str) -> str:
    """Repo Paul-Tol colour for a model key (or GT grey)."""
    if key in ("GT", "gt"):
        return GT_COLOR
    return MODEL_COLORS[canonical_model_name(key)]


def model_marker(key: str) -> str:
    """Repo marker glyph for a model key."""
    return MODEL_MARKERS[canonical_model_name(key)]


def models_with_eval(dataset: str, *, deleaked: bool) -> list[str]:
    """Return scored model keys for a benchmark variant in canonical panel order.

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
    """Apply shared Arimo typography and compact panel spacing to Matplotlib.

    Require the manuscript font and use sizes from ``plot_settings``.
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
            "savefig.bbox": None,
            "savefig.pad_inches": 0.02,
            "ps.fonttype": 42,
        }
    )


def best_grid(n: int) -> tuple[int, int]:
    """Return a compact ``(nrows, ncols)`` grid with few empty cells.

    Search column counts near the square root of ``n``; prefer landscape layouts
    when equally compact.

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


def compact_facet_rows(fig: plt.Figure) -> None:
    """Measure facet artists with a physical row clearance and no relative gap.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Facet grid using constrained layout. Titles, tick labels and figure labels
        determine their own bands when the layout engine draws the figure.
    """
    engine = fig.get_layout_engine()
    assert engine is not None, "facet rows require constrained layout"
    for axis in fig.axes:
        specification = axis.get_subplotspec()
        assert specification is not None, "facet axes require a grid specification"
        specification.get_gridspec().update(hspace=0.0)
    engine.set(hspace=0.0, h_pad=plot_settings.linewidths["large"] / 72)


def height_stacks(items: Sequence[object], per_row_in: float, ncols: int, extra_in: float = 0.0) -> list[list]:
    """Split facets into stacks within the configured maximum figure height.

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
    """Move ``last`` to the end of the model list so its lines are drawn on top.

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
    """Build legend handles in the requested order, with optional name overrides.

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
    """Draw labelled bin-population bars behind a metric plot on a separate y scale.

    Parameters
    ----------
    ax : plt.Axes
        Metric axes. Bars and metric points must share integer bin positions
        ``0..len(counts)-1``.
    counts : Sequence[float]
        Bin populations, ordered left to right.
    fontsize : float
        Count-label font size within the manuscript artwork band.
    headroom : float
        Bar-axis maximum as a multiple of the tallest bar.
    label_rotation : float
        Count-label rotation in degrees.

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
        # A white box preserves contrast without outlining the editable text glyphs.
        ax.text(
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
            bbox={"facecolor": "white", "edgecolor": "none", "pad": plot_settings.linewidths["large"] / 2},
        )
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

    Preserve the authored canvas and reject content outside it before writing.
    Write through sibling temp files so readers never see a partial export.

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
    kwargs = dict(savefig_kwargs or {})
    bbox = kwargs.pop("bbox_inches", None)
    if bbox is not None and (isinstance(bbox, str) or not np.allclose(bbox.extents, fig.bbox_inches.extents)):
        raise ValueError("figure exports must preserve the authored canvas")
    original_dpi = fig.dpi
    export_dpi = kwargs.get("dpi", mpl.rcParams["savefig.dpi"])
    if export_dpi == "figure":
        export_dpi = original_dpi
    try:
        fig.set_dpi(export_dpi)
        fig.canvas.draw()
        validate_stroke_widths(fig)
        validate_canvas(fig)
        out_dir.mkdir(parents=True, exist_ok=True)
        with mpl.rc_context({"savefig.bbox": None}):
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
    finally:
        fig.set_dpi(original_dpi)
    return out_dir / f"{name}.png"


def validate_canvas(fig: plt.Figure) -> None:
    """Reject an oversized canvas or rendered content that extends outside it.

    Parameters
    ----------
    fig : plt.Figure
        Drawn figure, at the export resolution. Artist bounds respect their
        clipping paths, so out-of-view data and ticks do not count as overflow.

    Raises
    ------
    AssertionError
        If the canvas exceeds the manuscript limits or visible content escapes
        its bounds beyond raster rounding tolerance.
    """
    width, height = fig.get_size_inches()
    assert width * 25.4 <= plot_settings.preset_sizes["double"] + 1e-6, "figure exceeds maximum width"
    assert height * 25.4 <= plot_settings.max_figure_height_mm + 1e-6, "figure exceeds maximum height"
    renderer = fig.canvas.get_renderer()
    artists = [artist for artist in fig.get_children() if artist is not fig.patch and artist not in fig.axes]
    for ax in fig.axes:
        if ax.get_visible():
            artists.extend(artist for artist in ax.get_children() if artist is not ax.patch)
            if isinstance(ax, Axes3D):
                artists.extend(axis.pane for axis in (ax.xaxis, ax.yaxis, ax.zaxis))
    for artist in artists:
        if not artist.get_visible() or (isinstance(artist, Text) and not artist.get_text()):
            continue
        if isinstance(artist, PathCollection):
            offsets = artist.get_offset_transform().transform(artist.get_offsets())
            if not len(offsets):
                continue
            radius = np.sqrt(artist.get_sizes().max(initial=0)) * fig.dpi / 72 / 2
            bounds = Bbox.from_extents(
                *offsets.min(axis=0) - radius,
                *offsets.max(axis=0) + radius,
            )
            if artist.get_clip_on() and artist.get_clip_box() is not None:
                bounds = Bbox.intersection(bounds, artist.get_clip_box())
        else:
            bounds = artist.get_tightbbox(renderer)
        if bounds is None or not np.isfinite(bounds.extents).all():
            continue
        assert all(
            (
                bounds.x0 >= -0.5,
                bounds.y0 >= -0.5,
                bounds.x1 <= fig.bbox.width + 0.5,
                bounds.y1 <= fig.bbox.height + 0.5,
            )
        ), f"{type(artist).__name__} overflows the {width:.3f} x {height:.3f} in canvas: {bounds.extents / fig.dpi} in"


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
    """Create a figure with shared manuscript typography and compact panel spacing."""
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
    """Save a shared model legend as editable PDF and PNG.

    When ``ncol=0``, choose the widest layout within the configured figure-width limit.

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
    out_dir = PANELS_DIR / subdir if subdir else PANELS_DIR
    return save_legend_handles(model_handles(keys, markers=markers), out_dir, name, ncol=ncol)


def save_legend_handles(handles: Sequence[Artist], out_dir: Path, name: str, *, ncol: int = 0) -> Path:
    """Save a compact standalone key matching the data panels' proxy artists.

    Parameters
    ----------
    handles : Sequence[Artist]
        Labelled legend proxies in reading order.
    out_dir : Path
        Destination directory.
    name : str
        Output basename without an extension.
    ncol : int
        Requested column count; zero selects the widest fitting layout.

    Returns
    -------
    Path
        Written PNG path, accompanied by an editable PDF.
    """
    assert handles, "a standalone legend needs at least one handle"
    assert 0 <= ncol <= len(handles), "legend columns must fit the handle count"
    budget = plot_settings.preset_sizes["double"] / 25.4
    candidates = [ncol] if ncol else list(range(len(handles), 0, -1))
    for columns in candidates:
        fig = plt.figure(figsize=(COL_W, COL_W), dpi=DPI)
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
        fig.canvas.draw()
        extent = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        width = (math.ceil(extent.width * DPI) + 1) / DPI
        if width <= budget:
            fig.set_size_inches(width, (math.ceil(extent.height * DPI) + 1) / DPI)
            legend.set_bbox_to_anchor((0.5, 0.5), transform=fig.transFigure)
            path = save_figure_formats(fig, out_dir, name)
            plt.close(fig)
            return path
        plt.close(fig)
    raise ValueError("legend does not fit the manuscript width")
