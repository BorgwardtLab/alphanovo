"""PTM populations, bootstrap intervals and artwork shared by the paper figures.

Head-to-head strata have support in multiple fixed decoder vocabularies. In the
capability comparison, AlphaNovo has fixed support and RNoVA uses open discovery.
Each overlapping stratum retains its labelled PSM and backbone counts.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.units import PT_PER_INCH
from experiments.benchmark.plotting import MAIN_FIGURE_EXCLUDED_MODELS
from experiments.benchmark.ptm_holdout_bootstrap import validate_bootstrap_cell
from experiments.benchmark.staging import bench_root
from experiments.immunopeptidomics.shared.panel_style import (
    MODEL_DISPLAY,
    MODEL_ORDER,
    draw_order,
    model_color,
    save_legend_handles,
)

CELL = "ptm_holdout"

DecoderCapability = Literal["fixed", "open", "unsupported", "mass_only"]


#: Residue-, position- and mass-specific capabilities shared by the pinned fixed-vocabulary
#: competitors. These come from their runtime decoder configs, not from whether a score is nonzero.
_COMMON_FIXED_SUPPORT = frozenset(
    {
        "Acetyl@Any_N-term",
        "Ammonia-loss@C^Any_N-term",
        "Carbamidomethyl@C",
        "Gln->pyro-Glu@Q^Any_N-term",
        "Oxidation@M",
    }
)
_PHOSPHO_FIXED_SUPPORT = frozenset({"Phospho@S", "Phospho@T", "Phospho@Y"})
_MODANOVO_EXTRA_SUPPORT = frozenset(
    {
        "Acetyl@K",
        "Deamidated@R",
        "GG@K",
        "Methyl@K",
        "Methyl@R",
    }
)

#: Models whose fixed decoder vocabulary contains every modification in this benchmark cell.
_FULL_FIXED_SUPPORT_MODELS = frozenset({"AlphaNovo"})

#: Models that infer a dataset-specific PTM vocabulary instead of decoding from a fixed list.
_OPEN_DISCOVERY_MODELS = frozenset({"RNoVA"})

#: Exact support of every remaining pinned decoder. The repeated mapping is deliberate: it makes a
#: checkpoint-family change visible at the model entry instead of hiding it behind a name heuristic.
_FIXED_DECODER_SUPPORT: dict[str, frozenset[str]] = {
    "InstaNovo+": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT,
    "InstaNovo": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT,
    "Casanovo": _COMMON_FIXED_SUPPORT,
    "ModaNovo": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT | _MODANOVO_EXTRA_SUPPORT,
    "InstaNovo-P": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT,
    "PrimeNovo-PTM": _COMMON_FIXED_SUPPORT,
    "PiPrimeNovo": _COMMON_FIXED_SUPPORT,
    "AdaNovo": _COMMON_FIXED_SUPPORT,
    "ContraNovo": _COMMON_FIXED_SUPPORT,
    "RefineNovo": _COMMON_FIXED_SUPPORT,
    "PiHelixNovo": _COMMON_FIXED_SUPPORT,
    "PiHelixNovo2": _COMMON_FIXED_SUPPORT,
    "XuanjiNovo": _COMMON_FIXED_SUPPORT,
}

#: Modifications represented by at least two fixed vocabularies: AlphaNovo and one competitor.
HEAD_TO_HEAD: frozenset[str] = frozenset().union(*_FIXED_DECODER_SUPPORT.values())
CAPABILITY_COMPARISON_MODELS = frozenset({"AlphaNovo", "RNoVA"})


def decoder_capability(model_key: str, modification: str) -> DecoderCapability:
    """Return ``fixed``, ``open`` or ``unsupported`` for one model and modification."""
    if not model_key:
        raise ValueError("model key must not be empty")
    if not modification:
        raise ValueError("modification must not be empty")
    if model_key in _FULL_FIXED_SUPPORT_MODELS:
        return "fixed"
    if model_key in _OPEN_DISCOVERY_MODELS:
        return "open"
    if model_key == "PrimeNovo-PTM" and modification in _PHOSPHO_FIXED_SUPPORT:
        return "mass_only"
    support = _FIXED_DECODER_SUPPORT.get(model_key)
    if support is None:
        raise ValueError(f"no decoder capability contract for model {model_key!r}")
    return "fixed" if modification in support else "unsupported"


#: The two reported metrics. Both are score-independent -- the mass precision/recall metrics never
#: consult confidence at all -- so a model with an unusable score column is still scored correctly
#: here. FDR and AUC are deliberately absent -- they are the only metrics that would need a
#: trustworthy per-PSM confidence, and they are not reported.
METRICS: dict[str, tuple[str, str]] = {
    "pep_recall": ("Peptide mass recall", "mass-matched PSMs / reference PSMs"),
    "pep_precision": ("Peptide mass precision", "mass-matched PSMs / emitted predictions"),
}

_METRIC_PREFIX = "test/mass_precision_recall_batched_"

#: Size of modification names and reference PSM counts in points.
TICK_LABEL_PT = plot_settings.font_sizes["small"]


def _text_extents_pt(contents: list[str], fontsize: float, rotation: float) -> list[tuple[float, float]]:
    """Measure each string's rendered width and height in points.

    Reuse one figure for all strings at the current style and rotation.
    """
    probe = plt.figure(figsize=(1.0, 1.0))
    renderer = probe.canvas.get_renderer()
    extents = []
    for content in contents:
        text = probe.text(
            0.0,
            0.0,
            content,
            fontsize=fontsize,
            rotation=rotation,
            rotation_mode="anchor",
            horizontalalignment="right",
        )
        # `Bbox` holds numpy scalars; a caller comparing or formatting these should not have to
        # know that, and a doctest of one reads `np.True_`.
        extent = text.get_window_extent(renderer=renderer)
        scale = PT_PER_INCH / probe.dpi
        extents.append((float(extent.width) * scale, float(extent.height) * scale))
        text.remove()
    plt.close(probe)
    return extents


def measure_title_band_pt(captions: list[str]) -> float:
    """Measure the title height and Matplotlib title padding above an axis."""
    _, height = _text_extents_pt([max(captions, key=len)], plot_settings.axes["title_size"], 0)[0]
    return height + mpl.rcParams["axes.titlepad"]


#: Horizontal gap between the right edge of a horizontal metric axis and its PSM-count column.
COUNT_COLUMN_GAP_PT = 5.0


def measure_name_column_pt(labels: list[str]) -> float:
    """Return the width needed for horizontal y-axis labels, in points.

    Include the widest rendered label, tick length and tick padding.

    Example
    -------
    >>> from experiments.benchmark.ptm_holdout_panels import measure_name_column_pt
    >>> measure_name_column_pt(["GG@K"]) < measure_name_column_pt(["Glc-TA-Succinamide@Any_N-term"])
    True
    """
    widest = max(width for width, _ in _text_extents_pt(labels, TICK_LABEL_PT, 0))
    return widest + mpl.rcParams["ytick.major.pad"] + mpl.rcParams["ytick.major.size"]


def measure_count_column_pt(counts: Sequence[int | float], header: str = "PSMs") -> float:
    """Return the width needed for exact right-aligned PSM counts beside an axis, in points.

    Example
    -------
    >>> from experiments.benchmark.ptm_holdout_panels import measure_count_column_pt
    >>> measure_count_column_pt([5, 500_000]) > measure_count_column_pt([5])
    True
    """
    assert len(counts) > 0, "a PSM count column requires at least one stratum"
    labels = [header, *(f"{round(count):,}" for count in counts)]
    widest = max(width for width, _ in _text_extents_pt(labels, TICK_LABEL_PT, 0))
    return widest + COUNT_COLUMN_GAP_PT


def stratum_labels(frame: pd.DataFrame, strata: list[str]) -> list[str]:
    """Return full modification names in ``strata`` order.

    Append the reference-backbone count and flag counts below 32. Use the same
    labels for layout measurements and the finished plot.
    """
    strata_data = frame.groupby("stratum")[["modification", "n_backbones"]].first().reindex(strata)
    return [
        f"{label} [B=?]" if pd.isna(n) else f"{label} [B={int(n)}{' (low)' if n < 32 else ''}]"
        for label, n in strata_data.itertuples(index=False)
    ]


def filter_main_figure_models(frame: pd.DataFrame) -> pd.DataFrame:
    """Return benchmark metrics for the model generations shown in the species/HLA composite.

    Parameters
    ----------
    frame : pd.DataFrame
        Benchmark rows with a ``model`` column.

    Returns
    -------
    pd.DataFrame
        A copy without superseded model generations.
    """
    if "model" not in frame:
        raise ValueError("benchmark frame has no model column")
    models_unknown = frame.loc[~frame.model.isin(MODEL_ORDER), "model"].drop_duplicates().tolist()
    if models_unknown:
        raise ValueError(f"benchmark models require canonical identities: {models_unknown}")
    return frame.loc[~frame.model.isin(MAIN_FIGURE_EXCLUDED_MODELS)].copy()


#: Display floor only, not an inference eligibility or an independent-sample threshold.
#: The audited materialized inventory contains 75 strata; all must remain in coverage exports.
DEFAULT_MIN_PSMS = 200


def load_panel_data(
    runtag: str, cell_root: Path, min_psms: int = DEFAULT_MIN_PSMS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the per-stratum metrics and their validated bootstrap intervals.

    Parameters
    ----------
    runtag : str
        Suite run tag.
    cell_root : Path
        Prepared benchmark directory holding ``manifest.csv``.
    min_psms : int, optional
        Minimum reference PSM count for displaying a stratum. This filter
        affects rendering only; saved inputs and scores are unchanged.

    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        Tidy per-stratum metrics and the bootstrap estimates used for their intervals.
    """
    master = pd.read_csv(bench_root(runtag) / "master_table.csv")
    frame = master[master.dataset == CELL].copy()
    if frame.empty:
        raise ValueError(f"no {CELL} rows in master_table.csv; has the cell been scored?")
    frame = frame[frame.metric.str.startswith(_METRIC_PREFIX)]
    frame["short_metric"] = frame.metric.str.removeprefix(_METRIC_PREFIX)
    frame = frame[frame.short_metric.isin(METRICS)]
    frame = filter_main_figure_models(frame)

    manifest = pd.read_csv(cell_root / "manifest.csv")
    manifest = manifest[manifest.built]
    thin = manifest[manifest.psms_emitted < min_psms]
    manifest = manifest[manifest.psms_emitted >= min_psms]
    frame = frame.merge(
        manifest[["stratum", "modification", "psms_emitted"]],
        left_on="species",
        right_on="stratum",
        how="inner",
    )
    population = manifest[["stratum", "modification", "psms_emitted"]]
    grid = pd.MultiIndex.from_product(
        [frame.model.unique(), population.stratum, list(METRICS)],
        names=["model", "stratum", "short_metric"],
    ).to_frame(index=False)
    frame = grid.merge(
        frame.drop(columns=["modification", "psms_emitted"]),
        on=["model", "stratum", "short_metric"],
        how="left",
        validate="one_to_one",
    ).merge(population, on="stratum", validate="many_to_one")
    intervals = load_intervals(runtag)
    metadata_columns = [
        "model",
        "stratum",
        "n_psms",
        "n_backbones",
        "resampling_unit",
        "interval_status",
        "pep_recall_backbone_balanced",
        "pep_precision_backbone_balanced",
        "pep_recall_interval_status",
        "pep_precision_interval_status",
    ]
    frame = frame.merge(intervals[metadata_columns], on=["model", "stratum"], how="left", validate="many_to_one")
    population_counts = intervals.groupby("stratum")[["n_psms", "n_backbones"]]
    if not population_counts.agg(lambda values: values.eq(values.iloc[0]).all()).all().all():
        raise ValueError("bootstrap models disagree on the reference population")
    counts = population_counts.first()
    expected_counts = frame.stratum.map(counts.n_psms)
    if ((expected_counts.notna()) & (expected_counts != frame.psms_emitted)).any():
        raise ValueError("bootstrap reference counts disagree with the stratum manifest")
    frame["n_backbones"] = frame.stratum.map(counts.n_backbones)
    frame["interval_status"] = frame.interval_status.fillna("unavailable")
    frame["resampling_unit"] = frame.resampling_unit.fillna("backbone")
    frame["estimand"] = "psm_weighted"
    if len(thin):
        logger.info(
            f"{len(thin)} strata below the {min_psms}-PSM display floor are scored but not drawn: "
            f"{', '.join(sorted(thin.modification)[:6])}{' ...' if len(thin) > 6 else ''}"
        )
    logger.info(f"{len(frame):,} metric rows over {frame.stratum.nunique()} strata and {frame.model.nunique()} models")
    return frame, intervals


def ordered_strata(frame: pd.DataFrame, family: str) -> list[str]:
    """Order one family's strata by decreasing reference PSM count."""
    subset = (
        frame[frame.modification.isin(HEAD_TO_HEAD)]
        if family == "head_to_head"
        else frame[~frame.modification.isin(HEAD_TO_HEAD)]
    )
    sizes = subset.groupby("stratum").psms_emitted.first().sort_values(ascending=False)
    return list(sizes.index)


#: Marker diameter, in points. Held constant across capability states so shape and fill are the
#: only channels that vary, without obscuring capped bootstrap intervals.
MARKER_SIZE = 3.4

#: Half-width of the error-bar cap, in points. Caps exist because the bar itself cannot be made
#: heavier: `linewidths["large"]` (0.83 pt) is already the top of the 0.25-1 pt artwork band. A cap
#: puts visible ink at each interval end, so a short bar still reads behind the marker.
CAP_SIZE = 1.6

#: Unsupported markers draw first so a fixed-vocabulary dot lands on top where glyphs collide.
_CAPABILITY_STYLES: dict[DecoderCapability, tuple[str, bool, str]] = {
    "unsupported": ("x", False, "unsupported"),
    "open": ("D", False, "discovered candidates"),
    "fixed": ("o", True, "fixed support"),
    "mass_only": ("s", False, "mass-only token"),
}
_CAPABILITY_LEGEND_ORDER: tuple[DecoderCapability, ...] = ("fixed", "open", "mass_only", "unsupported")


def ordered_models(keys: Iterable[str]) -> list[str]:
    """Return the included model keys in the shared figure order."""
    included = set(keys)
    return [key for key in MODEL_ORDER if key in included]


def _marker_style(capability: DecoderCapability, color: str | tuple) -> dict[str, str | tuple | float]:
    marker, filled, _ = _CAPABILITY_STYLES[capability]
    return {
        "linestyle": "none",
        "color": color,
        "marker": marker,
        "markerfacecolor": color if filled else "none",
        "markersize": MARKER_SIZE,
        "markeredgewidth": 0.0 if filled else plot_settings.linewidths["small"],
    }


def capability_model_handles(keys: Sequence[str]) -> list[Line2D]:
    """Return marker handles matching each model's fixed-vs-open capability symbol."""
    handles = []
    for key in keys:
        if key in _FULL_FIXED_SUPPORT_MODELS:
            capability: DecoderCapability = "fixed"
        elif key in _OPEN_DISCOVERY_MODELS:
            capability = "open"
        else:
            raise ValueError(f"capability model legend only supports full-fixed or open-discovery models, got {key!r}")
        handles.append(Line2D([], [], **_marker_style(capability, model_color(key))))
    return handles


def capability_legend_entries() -> tuple[list[Line2D], list[str]]:
    """Return neutral legend entries for each decoder-capability state."""
    handles = [Line2D([], [], **_marker_style(capability, "#555555")) for capability in _CAPABILITY_LEGEND_ORDER]
    labels = [_CAPABILITY_STYLES[capability][2] for capability in _CAPABILITY_LEGEND_ORDER]
    return handles, labels


def load_intervals(runtag: str) -> pd.DataFrame:
    """Load the shared-stratum bootstrap product written by public scoring."""
    path = bench_root(runtag) / "metrics" / f"{CELL}_bootstrap.parquet"
    frame = validate_bootstrap_cell(path)
    required = {"n_backbones", "resampling_unit", "interval_status"}
    if not required.issubset(frame):
        raise ValueError(f"bootstrap lacks population metadata: {sorted(required - set(frame))}")
    if not frame.resampling_unit.eq("backbone").all():
        raise ValueError("PTM publication intervals require backbone-cluster resampling")
    return filter_main_figure_models(frame)


def _interval_bounds(
    intervals: pd.DataFrame,
    key: str,
    metric: str,
    strata: list[str],
    values: np.ndarray,
) -> np.ndarray | None:
    """Check the point estimate and return unclipped percentile interval bounds."""
    subset = intervals[intervals.model == key].set_index("stratum")
    if subset.empty:
        return None
    subset = subset.reindex(strata)
    points = subset[metric].to_numpy(dtype=float)
    comparable = np.isfinite(values) & np.isfinite(points)
    if not np.allclose(values[comparable], points[comparable], atol=5e-5, rtol=0):
        raise ValueError(f"stale bootstrap points for {key}/{metric}; regenerate from current scoring")
    low = subset[f"{metric}_lo"].to_numpy(dtype=float)
    high = subset[f"{metric}_hi"].to_numpy(dtype=float)
    return np.vstack([np.where(comparable, low, np.nan), np.where(comparable, high, np.nan)])


def _draw_intervals(ax: plt.Axes, positions: np.ndarray, bounds: np.ndarray | None, color: str | tuple) -> None:
    """Draw horizontal percentile intervals independently of their point estimates."""
    if bounds is None:
        return
    low, high = bounds
    ax.errorbar(
        (low + high) / 2,
        positions,
        xerr=(high - low) / 2,
        fmt="none",
        ecolor=color,
        elinewidth=plot_settings.linewidths["large"],
        capsize=CAP_SIZE,
        capthick=plot_settings.linewidths["large"],
    )


def _capability_series(
    model_key: str,
    modification_names: list[str],
    values: np.ndarray,
) -> list[tuple[DecoderCapability, np.ndarray]]:
    """Split values into the decoder-capability series present for one model."""
    resolved = np.array([decoder_capability(model_key, str(name)) for name in modification_names])
    series = []
    for capability in _CAPABILITY_STYLES:
        mask = resolved == capability
        if mask.any():
            series.append((capability, np.where(mask, values, np.nan)))
    return series


def draw_horizontal_counts(
    ax: plt.Axes,
    counts: Sequence[int | float],
    count_column_w_pt: float,
    *,
    header: str = "PSMs",
) -> None:
    """Draw exact right-aligned PSM counts in a dedicated strip to the right of ``ax``."""
    assert len(counts) > 0, "count column requires at least one stratum"
    assert count_column_w_pt > 0, "count column width must be positive"
    y = np.arange(len(counts))[::-1]
    offset = ScaledTranslation(count_column_w_pt / PT_PER_INCH, 0.0, ax.figure.dpi_scale_trans)
    count_transform = ax.get_yaxis_transform() + offset
    for index, count in enumerate(counts):
        ax.text(
            1.0,
            y[index],
            f"{round(count):,}",
            transform=count_transform,
            ha="right",
            va="center",
            fontsize=TICK_LABEL_PT,
            color="#555555",
            clip_on=False,
        )
    ax.text(
        1.0,
        len(counts) - 0.15,
        header,
        transform=count_transform,
        ha="right",
        va="bottom",
        fontsize=TICK_LABEL_PT,
        color="#555555",
        clip_on=False,
    )


def draw_metric_horizontal(
    ax: plt.Axes,
    frame: pd.DataFrame,
    metric: str,
    strata: list[str],
    intervals: pd.DataFrame,
) -> None:
    """Draw metric values on x against full modification labels on y.

    Show alternating row shading and available bootstrap intervals beside model
    markers. Call :func:`draw_horizontal_counts` on the rightmost metric column
    to place exact reference-PSM counts cleanly outside ``x = 1``.

    Parameters
    ----------
    ax : plt.Axes
        Destination axes.
    frame : pd.DataFrame
        Panel data for the benchmark.
    metric : str
        Short metric name.
    strata : list[str]
        Strata in plotted order; drawn top-to-bottom.
    intervals : pd.DataFrame
        Validated per-model, per-stratum bootstrap estimates.
    """
    assert strata, "horizontal metric panel requires at least one stratum"
    subset = frame[(frame.short_metric == metric) & (frame.stratum.isin(strata))]
    positions = np.arange(len(strata))
    # Top-to-bottom reading order, so the largest stratum is the first row of the figure.
    y = positions[::-1]
    x_pad = 0.015

    stripe_y = y[::2]
    ax.barh(
        stripe_y,
        np.full(len(stripe_y), 1.0 + 2 * x_pad),
        left=-x_pad,
        height=0.86,
        color="#f4f4f4",
        edgecolor="none",
        zorder=0,
    )

    labels = stratum_labels(frame, strata)
    modification_names = list(frame.groupby("stratum").modification.first().reindex(strata))
    series = {key: group.set_index("stratum").value.reindex(strata) for key, group in subset.groupby("model")}
    for key in draw_order(series):
        values = series[key].to_numpy()
        bounds = _interval_bounds(intervals, key, metric, strata, values)
        color = model_color(key)
        _draw_intervals(ax, y, bounds, color)
        for capability, plotted in _capability_series(key, modification_names, values):
            ax.errorbar(
                plotted,
                y,
                **_marker_style(capability, color),
                elinewidth=plot_settings.linewidths["large"],
                capsize=CAP_SIZE,
                capthick=plot_settings.linewidths["large"],
                alpha=1.0,
            )

    ax.set_yticks(y, labels, fontsize=TICK_LABEL_PT)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(strata) - 0.4)
    ax.set_xlim(-x_pad, 1.0 + x_pad)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)


def coverage_labels(
    frame: pd.DataFrame,
    keys: list[str],
    total_strata: int,
) -> list[str]:
    """Return model labels, noting partial stratum coverage when a model misses strata.

    Parameters
    ----------
    frame : pd.DataFrame
        Panel data, one row per (model, stratum, metric).
    keys : list[str]
        `panel_style` model keys, in legend order.
    total_strata : int
        Stratum count of the benchmark, the denominator every model is judged against.

    Returns
    -------
    list[str]
        One label per key, suffixed with partial cohort counts only when incomplete.
    """
    measured = frame[frame.value.notna()]
    covered = measured.groupby("model").stratum.nunique()
    labels = []
    for key in keys:
        count = int(covered.get(key, 0))
        suffix = f" ({count}/{total_strata} strata)" if count < total_strata else ""
        labels.append(f"{MODEL_DISPLAY.get(key, key)}{suffix}")
    return labels


def _model_legend_entries(frame: pd.DataFrame, *, capability_only: bool) -> tuple[list[Line2D | Patch], list[str]]:
    keys = ordered_models(frame.model.unique())
    handles: list[Line2D | Patch] = []
    if capability_only:
        handles.extend(capability_model_handles(keys))
    else:
        handles.extend(Patch(facecolor=model_color(key), edgecolor="none") for key in keys)
    return handles, coverage_labels(frame, keys, frame.stratum.nunique())


def _fit_legend(
    fig: plt.Figure,
    handles: Sequence[Patch | Line2D],
    labels: list[str],
    columns: Sequence[int],
    title: str = "",
) -> Legend:
    """Choose the first supplied column count that fits the figure width."""
    for count in columns:
        legend = fig.legend(
            handles,
            labels,
            loc="lower left",
            bbox_to_anchor=(0, 0),
            ncol=count,
            title=title,
            title_fontsize=plot_settings.legend["title_size"],
            frameon=False,
            borderpad=0.0,
            labelspacing=0.2,
            columnspacing=1.2,
            handleheight=0.6,
        )
        fig.canvas.draw()
        if legend.get_window_extent().width <= fig.bbox.width:
            return legend
        legend.remove()
    raise ValueError("legend does not fit the canvas")


def draw_panel_legends(
    fig: plt.Figure,
    frame: pd.DataFrame,
    *,
    capability_only: bool,
    bottom_pt: float = 0.0,
) -> float:
    """Draw the family's model and support keys and return their height in points."""
    model_handles, model_labels = _model_legend_entries(frame, capability_only=capability_only)
    if capability_only:
        legend = fig.legend(
            model_handles,
            model_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, bottom_pt / (fig.get_figheight() * PT_PER_INCH)),
            frameon=False,
            ncol=len(model_handles),
            borderpad=0.0,
            labelspacing=0.2,
            handleheight=0.6,
        )
        fig.canvas.draw()
        return float(legend.get_window_extent().height) / fig.dpi * PT_PER_INCH

    support_handles, support_labels = capability_legend_entries()
    support = _fit_legend(fig, support_handles, support_labels, (4, 2, 1), title="Support type")
    model = _fit_legend(fig, model_handles, model_labels, range(min(len(model_handles), 6), 0, -1))
    model_box = model.get_window_extent()
    width_pt, height_pt = fig.get_size_inches() * PT_PER_INCH
    gap_pt = plot_settings.font_sizes["small"]
    support_box = support.get_window_extent()
    model_width = float(model_box.width) / fig.dpi * PT_PER_INCH
    model_height = float(model_box.height) / fig.dpi * PT_PER_INCH
    support_width = float(support_box.width) / fig.dpi * PT_PER_INCH
    support_height = float(support_box.height) / fig.dpi * PT_PER_INCH
    if support_width > width_pt:
        raise ValueError("support legend does not fit the canvas")
    if model_width + gap_pt + support_width <= width_pt:
        left_pt = (width_pt - model_width - gap_pt - support_width) / 2
        model.set_bbox_to_anchor((left_pt / width_pt, bottom_pt / height_pt))
        support.set_bbox_to_anchor(((left_pt + model_width + gap_pt) / width_pt, bottom_pt / height_pt))
        return max(model_height, support_height)
    support.set_bbox_to_anchor(((width_pt - support_width) / (2 * width_pt), bottom_pt / height_pt))
    model.set_bbox_to_anchor(
        ((width_pt - model_width) / (2 * width_pt), (bottom_pt + support_height + gap_pt) / height_pt)
    )
    return model_height + support_height + gap_pt


def measure_panel_legend_height_pt(
    width_pt: float,
    frame: pd.DataFrame,
    *,
    capability_only: bool,
) -> float:
    """Measure the model and support legends at the intended figure width.

    Parameters
    ----------
    width_pt : float
        Final figure width in points.
    frame : pd.DataFrame
        Plotted model and modification populations.
    capability_only : bool
        Use the single model key for the capability comparison.

    Returns
    -------
    float
        Required legend height in points.
    """
    probe = plt.figure(figsize=(width_pt / PT_PER_INCH, 1.0))
    try:
        return draw_panel_legends(probe, frame, capability_only=capability_only)
    finally:
        plt.close(probe)


def validate_legend_height(fig: plt.Figure, reserved_height_pt: float) -> None:
    """Reject legend groups that overflow their reserved band or overlap each other."""
    if not fig.legends or reserved_height_pt <= 0:
        raise ValueError("legends and a positive reserved band are required")
    boxes = [legend.get_window_extent(fig.canvas.get_renderer()) for legend in fig.legends]
    height_pt = (max(box.y1 for box in boxes) - min(box.y0 for box in boxes)) / fig.dpi * PT_PER_INCH
    if height_pt > reserved_height_pt + 0.01:
        raise ValueError(f"legends need {height_pt:.1f} pt but only {reserved_height_pt:.1f} pt is reserved")
    for index, box in enumerate(boxes):
        if box.x0 < -0.5 or box.x1 > fig.bbox.width + 0.5:
            raise ValueError("legend leaves the canvas horizontally")
        if any(box.overlaps(other) for other in boxes[index + 1 :]):
            raise ValueError("legend groups overlap")


def save_panel_legend(
    frame: pd.DataFrame,
    out_dir: Path,
    name: str,
    *,
    capability_only: bool,
) -> Path:
    """Export one standalone model/status key for the selected figure family.

    Parameters
    ----------
    frame : pd.DataFrame
        Complete family population across its metrics and pages.
    out_dir : Path
        Destination directory.
    name : str
        Output basename without an extension.
    capability_only : bool
        Encode capability in model markers for the capability comparison.

    Returns
    -------
    Path
        Written PNG path, accompanied by editable PDF.
    """
    handles, labels = _model_legend_entries(frame, capability_only=capability_only)
    if not capability_only:
        support_handles, support_labels = capability_legend_entries()
        handles.extend(support_handles)
        labels.extend(support_labels)
    for handle, label in zip(handles, labels, strict=True):
        handle.set_label(label)
    return save_legend_handles(handles, out_dir, name)


def write_panel_evidence(frame: pd.DataFrame, out_dir: Path) -> None:
    """Export availability, PSM-weighted and backbone-balanced points, and capabilities.

    Mark backbone-balanced intervals as unavailable because they are not computed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "ptm_population_availability.csv", index=False)
    sensitivity = frame.copy()
    sensitivity["estimand"] = "backbone_balanced"
    sensitivity["value"] = [
        row.get(f"{row['short_metric']}_backbone_balanced", np.nan) for row in frame.to_dict("records")
    ]
    sensitivity["interval_status"] = "not_computed_for_balanced_estimand"
    pd.concat([frame, sensitivity], ignore_index=True).to_csv(out_dir / "ptm_estimand_sensitivity.csv", index=False)
    capability = frame[["model", "stratum", "modification"]].drop_duplicates().copy()
    capability["decoder_support"] = [
        decoder_capability(row.model, row.modification) for row in capability.itertuples(index=False)
    ]
    capability["endpoint"] = np.where(
        capability.model.eq("RNoVA"), "discovery_and_sequencing", "supported_modification_sequencing"
    )
    capability.to_csv(out_dir / "ptm_checkpoint_capabilities.csv", index=False)
