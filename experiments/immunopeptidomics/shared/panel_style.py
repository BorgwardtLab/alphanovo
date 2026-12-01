"""Shared model styling and legends for benchmark panels."""

import math
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.transforms import offset_copy

from alphanovo.utils.figures.bands import validate_stroke_widths
from alphanovo.utils.figures.baselines import BASELINE_COLORS, BASELINE_MARKERS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.labels import compact_count
from alphanovo.utils.figures.layout import extent_pt, save_artwork
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

COL_W = plot_settings.preset_sizes["single"] / 25.4
DPI = 300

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
BACKDROP_COLOR = "#e4e4e4"


def model_color(model: str) -> str | tuple:
    """Look up a model's colour in the shared baseline palette.

    Parameters
    ----------
    model : str
        Canonical model name.

    Returns
    -------
    str or tuple
        Matplotlib colour used for the model across benchmark panels.
    """
    return BASELINE_COLORS[model]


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


def model_handles(keys: Iterable[str], *, markers: bool = False) -> list[plt.Line2D]:
    """Build legend handles in the requested order.

    Parameters
    ----------
    keys : Iterable[str]
        Model keys in legend order.
    markers : bool
        Include each model's canonical marker when the corresponding panels draw marker-bearing lines.

    Returns
    -------
    list of matplotlib.lines.Line2D
        Legend proxies labelled with the models' display names.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.panel_style import model_handles
    >>> [h.get_label() for h in model_handles(["AlphaNovo", "PiPrimeNovo"])]
    ['AlphaNovo', 'π-PrimeNovo']
    """
    return [
        plt.Line2D(
            [],
            [],
            color=model_color(k),
            marker=model_marker(k) if markers else None,
            linestyle="-",
            label=MODEL_DISPLAY[k],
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
            pdf = out_dir / f"{name}.pdf"
            try:
                validate_stroke_widths(fig)
                with plt.rc_context({"savefig.bbox": None}):
                    save_artwork(fig, pdf)
            finally:
                plt.close(fig)
            return pdf.with_suffix(".png")
        plt.close(fig)
    raise ValueError("legend does not fit the manuscript width")
