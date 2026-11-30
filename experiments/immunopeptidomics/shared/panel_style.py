"""Shared Arimo typography, model colours, markers and editable PDF/PNG exports.

Apply ``alphanovo.utils.figures.figure.apply_panel_style`` before creating figures,
choose sizes from ``plot_settings`` and save with ``save_tile``. Panels omit
lettering for assembly.
"""

import math
import os
import tempfile
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import PathCollection
from matplotlib.text import Text
from matplotlib.transforms import Bbox, offset_copy
from mpl_toolkits.mplot3d import Axes3D

from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.baselines import BASELINE_COLORS, BASELINE_MARKERS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.labels import compact_count
from alphanovo.utils.figures.layout import check_artwork, extent_pt
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

PANELS_DIR = Path(os.environ.get("ALPHANOVO_HLA_OUTPUT_DIR", "outputs/benchmark/hla"))

COL_W = plot_settings.preset_sizes["single"] / 25.4
DBL_W = plot_settings.preset_sizes["double"] / 25.4
DPI = 300

# mkstemp creates 0600; panels live in a group-shared tree whose other artefacts are 0664, and a panel
# only the renderer can read is useless to whoever assembles the figure.
TILE_MODE = 0o664

MODEL_ORDER = [
    "AlphaNovo",
    "InstaNovo+",
    "InstaNovo",
    "Casanovo",
    "ModaNovo",
    "PiPrimeNovo",
    "RNoVA",
    "AdaNovo",
    "ContraNovo",
    "RefineNovo",
    "PiHelixNovo",
    "PiHelixNovo2",
    "XuanjiNovo",
    "InstaNovo-P",
    "PrimeNovo-PTM",
]
MODEL_DISPLAY = {
    "AlphaNovo": "AlphaNovo",
    "InstaNovo+": "InstaNovo+",
    "InstaNovo": "InstaNovo",
    "Casanovo": "Casanovo",
    "ModaNovo": "ModaNovo",
    "PiPrimeNovo": "π-PrimeNovo",
    "RNoVA": "RNoVA",
    "AdaNovo": "AdaNovo",
    "ContraNovo": "ContraNovo",
    "RefineNovo": "RefineNovo",
    "PiHelixNovo": "π-HelixNovo",
    "PiHelixNovo2": "π-HelixNovo 2",
    "XuanjiNovo": "XuanjiNovo",
    "InstaNovo-P": "InstaNovo-P",
    "PrimeNovo-PTM": "π-PrimeNovo-PTM",
}
assert len(MODEL_ORDER) == len(set(MODEL_ORDER))
assert set(MODEL_ORDER) == set(MODEL_DISPLAY) == set(BASELINE_MARKERS)
GT_COLOR = "#333333"
BACKDROP_COLOR = "#e4e4e4"


def model_color(model: str) -> str | tuple:
    """Return the canonical model color, or neutral grey for the reference."""
    return GT_COLOR if model == "GT" else BASELINE_COLORS[model]


def model_marker(model: str) -> str:
    """Return the registered glyph for a canonical model identity."""
    return BASELINE_MARKERS[model]


def models_for_benchmark(dataset: str) -> list[str]:
    """Select configured prediction inputs in the shared HLA/PTM panel order.

    Parameters
    ----------
    dataset : str
        Benchmark key in :data:`deleak.BENCHMARKS`.

    Returns
    -------
    list[str]
        Every configured canonical model identity, ordered for plotting.
    """
    paths = BENCHMARKS[dataset].pred_dirs
    for path in paths.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    models = [model for model in MODEL_ORDER if model in paths]
    assert len(models) == len(paths), "configured models must all appear in the panel order"
    return models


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


def draw_order(keys: Iterable[str], last: str = "AlphaNovo") -> list[str]:
    """Move ``last`` to the end of the model list so its lines are drawn on top.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.panel_style import draw_order
    >>> draw_order(["AlphaNovo", "Casanovo", "RNoVA"])
    ['Casanovo', 'RNoVA', 'AlphaNovo']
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
    >>> [h.get_label() for h in model_handles(["AlphaNovo", "Casanovo"], {"Casanovo": "Casa"})]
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
    label_rotation: float = 0.0,
    inside_label_bins: Collection[int] = (),
) -> plt.Axes:
    """Draw labelled bin-population bars behind a metric plot on a separate y scale.

    Count labels use the small manuscript font size; composites restyle them through ``ax.texts``.

    Parameters
    ----------
    ax : plt.Axes
        Metric axes. Bars and metric points must share integer bin positions
        ``0..len(counts)-1``.
    counts : Sequence[float]
        Bin populations, ordered left to right.
    headroom : float
        Bar-axis maximum as a multiple of the tallest bar.
    label_rotation : float
        Count-label rotation in degrees.
    inside_label_bins : Collection[int]
        Bin positions whose count sits inside the bar base instead of above the bar. Use for bars tall
        enough that an above-bar label would cover the upper metric points.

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
    >>> bg = count_backdrop(ax, [100, 400, 250], inside_label_bins={1})
    >>> [round(float(p.get_x() + p.get_width() / 2), 3) for p in bg.patches]
    [0.0, 1.0, 2.0]
    >>> tuple(float(v) for v in bg.get_ylim())
    (0.0, 680.0)
    >>> [round(float(text.get_position()[1]), 3) for text in ax.texts]
    [0.147, 0.0, 0.368]
    >>> plt.close(fig)
    """
    if not set(inside_label_bins) <= set(range(len(counts))):
        raise ValueError(f"inside-label bins {sorted(inside_label_bins)} fall outside {len(counts)} count bins")
    bg = ax.twinx()
    bg.bar(range(len(counts)), counts, width=0.72, color=BACKDROP_COLOR, edgecolor="none", zorder=0)
    top = max(counts) * headroom
    bg.set_ylim(0, top)
    bg.set_yticks([])
    bg.spines["right"].set_visible(False)
    # Every backdrop is labelled, with no opt-out: a bar chart whose bars have no sample size forces the
    # reader to guess whether a swing sits on 300 spectra or 300,000. Repeated panels sharing a bin
    # population repeat the labels rather than dropping them.
    label_pad_pt = plot_settings.linewidths["large"] / 2
    inside_transform = offset_copy(ax.get_xaxis_transform(), fig=ax.figure, y=label_pad_pt, units="points")
    for x, count in enumerate(counts):
        # Host axes, not bg, so callers styling ax.texts reach every label. y is an axes fraction, which is
        # what get_xaxis_transform() expects. Labels sit over the metric lines in a white box, which
        # preserves contrast without outlining the editable text glyphs.
        inside = x in inside_label_bins
        ax.text(
            x,
            0.0 if inside else count / top,
            compact_count(count),
            transform=inside_transform if inside else ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=plot_settings.font_sizes["small"],
            rotation=label_rotation,
            color="#8a8a8a",
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": label_pad_pt},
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
    """Reject an overwide canvas or rendered content that extends outside it.

    Parameters
    ----------
    fig : plt.Figure
        Drawn figure, at the export resolution. Artist bounds respect their
        clipping paths, so out-of-view data and ticks do not count as overflow.

    Raises
    ------
    AssertionError
        If the canvas exceeds the shared width or visible content escapes
        its bounds beyond raster rounding tolerance.
    """
    width, height = fig.get_size_inches()
    assert width * 25.4 <= plot_settings.preset_sizes["double"] + 1e-6, "figure exceeds maximum width"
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
        ), (
            f"{type(artist).__name__} overflows the {width:.3f} x {height:.3f} in canvas: {np.asarray(bounds.extents) / fig.dpi} in"
        )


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
    """Save a compact standalone key including the proxies' marker and stroke bounds.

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
        box_left, box_top, box_right, box_bottom = extent_pt(fig, [legend])
        ink_left, ink_top, ink_right, ink_bottom = extent_pt(fig, [legend, *legend.legend_handles])
        padding_pt = plot_settings.linewidths["emphasis"] / 2 + 72 / DPI
        width = math.ceil((ink_right - ink_left + 2 * padding_pt) * DPI / 72) / DPI
        if width <= budget:
            height = math.ceil((ink_bottom - ink_top + 2 * padding_pt) * DPI / 72) / DPI
            assert width > 0
            assert height > 0
            fig.set_size_inches(width, height)
            legend.set_bbox_to_anchor(
                (
                    0.5 + (box_left + box_right - ink_left - ink_right) / (2 * width * 72),
                    0.5 - (box_top + box_bottom - ink_top - ink_bottom) / (2 * height * 72),
                ),
                transform=fig.transFigure,
            )
            check_artwork(fig)
            path = save_figure_formats(fig, out_dir, name)
            plt.close(fig)
            return path
        plt.close(fig)
    raise ValueError("legend does not fit the manuscript width")
