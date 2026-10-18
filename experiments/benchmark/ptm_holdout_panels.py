"""Supplementary panels for the per-modification holdout: one unlettered panel per file.

Deliverable is standalone PDF + PNG. The cell is deliberately not registered with
``report.discover_supplementary_records`` or ``publish_panels`` -- see KTD-11 in the plan.

Two panel families, split on a criterion fixed before the numbers were seen:

``head_to_head``
    Modifications represented by more than one fixed decoder vocabulary. The models differ within
    this family, so marker shape states whether each plotted result came from a directly
    representable modification or from an unsupported mass-equivalent sequence.

``capability``
    Modifications represented only by AlphaNovo among the fixed vocabularies. RNoVA remains an
    open-discovery decoder rather than a fixed-vocabulary model.

Reading the x axis: strata OVERLAP. A PSM carrying three modifications is counted in three of them,
which is what a per-modification recall means. The backdrop bar over each stratum is its labelled
spectrum count, so a swing on a 400-spectrum stratum is never mistaken for one on 5,000.

    uv run python -m experiments.benchmark.ptm_holdout_panels --out-dir outputs/supplementary_figures/ptm_holdout_v083
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from alphanovo.utils.figures.bands import validate_stroke_widths, validate_text_sizes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.layout import POINTS_PER_INCH
from experiments.benchmark.crosscheck_novobench import normalize_metric_names
from experiments.benchmark.plotting import MAIN_FIGURE_EXCLUDED_MODEL_KEYS
from experiments.benchmark.ptm_holdout_bootstrap import validate_bootstrap_cell
from experiments.benchmark.registry import CFG, load_models
from experiments.benchmark.staging import bench_root
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    DBL_W,
    MODEL_DISPLAY,
    MODEL_ORDER,
    apply_panel_style,
    count_backdrop,
    draw_order,
    model_color,
    save_figure_formats,
)

app = typer.Typer(add_completion=False, help=__doc__)

CELL = "ptm_holdout"
DEFAULT_OUT = Path("outputs/supplementary_figures/ptm_holdout_v083")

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
_FULL_FIXED_SUPPORT_MODELS = frozenset({"alphanovo"})

#: Models that infer a dataset-specific PTM vocabulary instead of decoding from a fixed list.
_OPEN_DISCOVERY_MODELS = frozenset({"rnova"})

#: Exact support of every remaining pinned decoder. The repeated mapping is deliberate: it makes a
#: checkpoint-family change visible at the model entry instead of hiding it behind a name heuristic.
_FIXED_DECODER_SUPPORT: dict[str, frozenset[str]] = {
    "instanovoplus": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT,
    "instanovo": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT,
    "casanovo": _COMMON_FIXED_SUPPORT,
    "modanovo": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT | _MODANOVO_EXTRA_SUPPORT,
    "instanovop": _COMMON_FIXED_SUPPORT | _PHOSPHO_FIXED_SUPPORT,
    "primenovoptm": _COMMON_FIXED_SUPPORT,
    "primenovo": _COMMON_FIXED_SUPPORT,
    "adanovo": _COMMON_FIXED_SUPPORT,
    "contranovo": _COMMON_FIXED_SUPPORT,
    "refinenovo": _COMMON_FIXED_SUPPORT,
    "helixnovo": _COMMON_FIXED_SUPPORT,
    "helixnovo2": _COMMON_FIXED_SUPPORT,
}

#: Modifications represented by at least two fixed vocabularies: AlphaNovo and one competitor.
HEAD_TO_HEAD: frozenset[str] = frozenset().union(*_FIXED_DECODER_SUPPORT.values())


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
    if model_key == "primenovoptm" and modification in _PHOSPHO_FIXED_SUPPORT:
        return "mass_only"
    support = _FIXED_DECODER_SUPPORT.get(model_key)
    if support is None:
        raise ValueError(f"no decoder capability contract for model {model_key!r}")
    return "fixed" if modification in support else "unsupported"


#: The two published metrics. Both are score-independent -- the mass precision/recall metrics never
#: consult confidence at all -- so a model with an unusable score column is still scored correctly
#: here. FDR and AUC are deliberately absent -- they are the only metrics that would need a
#: trustworthy per-spectrum confidence, and they are not published.
METRICS: dict[str, tuple[str, str]] = {
    "pep_recall": ("Peptide mass recall", "mass-matched peptides / labelled spectra"),
    "pep_precision": ("Peptide mass precision", "mass-matched peptides / predicted spectra"),
}

_FAMILY_TITLE = {
    "head_to_head": "multiple fixed vocabularies",
    "capability": "fixed-vocabulary support unique to AlphaNovo",
}


_METRIC_PREFIX = "test/mass_precision_recall_batched_"

#: Tick-label size for the modification names, in points. 5 pt is the floor of the artwork band,
#: and the names need it: the longest token in this cell is 61 characters, whose 45-degree stack is
#: 107 pt tall at 5 pt and 129 pt at 6. Nothing is abbreviated here -- an ellipsis in a
#: modification name is a chemistry the reader cannot reconstruct -- so the height is paid instead.
TICK_LABEL_PT = plot_settings.font_sizes["small"]

#: Breathing room under the longest tick label, between the label stack and whatever sits below it.
TICK_PAD_PT = 10.0


#: Figure-fraction gap between the legend strip and the axes above which the title sits. Small
#: because the strip itself is measured; this only keeps the two artists from touching.
_LEGEND_GAP = 0.02

#: Bars per panel. Measured, not guessed: 47 strata on a 183 mm canvas ran the `count_backdrop`
#: labels together ("1.16k1.16k1.15k1.14k"), and the fix is fewer bars, never smaller text -- 5 pt
#: is the floor the artwork band allows.
MAX_STRATA_PER_PANEL = 24


def _text_extents_pt(contents: list[str], fontsize: float, rotation: float) -> list[tuple[float, float]]:
    """Return the rendered width and height of each string, in points, at the current figure style.

    One probe figure for the whole batch: the extent depends only on the text, the size and the
    rotation, and a figure per string is the difference between measuring a 47-name axis once and
    creating 47 canvases to ask the same renderer.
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
        scale = POINTS_PER_INCH / probe.dpi
        extents.append((float(extent.width) * scale, float(extent.height) * scale))
        text.remove()
    plt.close(probe)
    return extents


def measure_text_height_pt(content: str, fontsize: float, rotation: float) -> float:
    """Return the rendered height of one string, in points, at the current figure style."""
    return _text_extents_pt([content], fontsize, rotation)[0][1]


def measure_tick_band_pt(labels: list[str]) -> float:
    """Return the band height, in points, that a 45-degree stack of ``labels`` actually needs.

    Sized from the artists rather than guessed. The label set is data-dependent -- a cell whose
    display floor drops gains modifications with longer names -- so a pinned band is a number that
    is wrong the first time the cell changes, and the error leaves the page rather than being
    absorbed. Every label is measured, not the one with the most characters: the face is
    proportional, so `Pro->(2S)-1,3-thiazolidine` and `mTRAQ:13C(6)15N(2)@Any_N-term` do not sort
    the same way by width as by length.

    Example
    -------
    >>> from experiments.benchmark.ptm_holdout_panels import measure_tick_band_pt
    >>> measure_tick_band_pt(["GG@K"]) < measure_tick_band_pt(["Glc-TA-Succinamide@Any_N-term"])
    True
    """
    return max(height for _, height in _text_extents_pt(labels, TICK_LABEL_PT, 45)) + TICK_PAD_PT


def measure_tick_overhang_pt(labels: list[str], axis_w_pt: float) -> float:
    """Return how far, in points, a 45-degree tick stack runs left of the start of its axis.

    The companion to :func:`measure_tick_band_pt`: a label anchored at its tick runs down *and*
    left by the same amount, so a long name on one of the first bars crosses whatever the margin
    holds. `Acetyl@Any_N-term` printed straight through the y-axis label until this was reserved.
    Only the leading bars can offend -- a name at bar 8 spends its run over its own axis -- so the
    answer depends on the bar pitch, and through it on the axis width the reservation decides.

    Example
    -------
    >>> from experiments.benchmark.ptm_holdout_panels import measure_tick_overhang_pt
    >>> measure_tick_overhang_pt(["GG@K"], 400.0)
    0.0
    >>> measure_tick_overhang_pt(["Glc-TA-Succinamide@Any_N-term"], 40.0) > 0.0
    True
    """
    # `draw_metric` sets xlim to (-0.6, n - 0.4), so the axis spans n + 0.2 bar pitches and bar i
    # sits (i + 0.6) pitches in from the left spine.
    pitch_pt = axis_w_pt / (len(labels) + 0.2)
    runs = [width for width, _ in _text_extents_pt(labels, TICK_LABEL_PT, 45)]
    return max(max((run - (index + 0.6) * pitch_pt for index, run in enumerate(runs)), default=0.0), 0.0)


def measure_name_column_pt(labels: list[str]) -> float:
    """Return the width, in points, that ``labels`` need as horizontal y-axis tick text.

    The companion to :func:`measure_tick_band_pt` for the row-per-modification layout, where a name
    costs width instead of height. Measured for the same reason: a reservation pinned to the
    longest name in today's cell clips the first time a longer one is scored, and a clipped
    chemistry name is the defect this layout exists to avoid.

    Example
    -------
    >>> from experiments.benchmark.ptm_holdout_panels import measure_name_column_pt
    >>> measure_name_column_pt(["GG@K"]) < measure_name_column_pt(["Glc-TA-Succinamide@Any_N-term"])
    True
    """
    widest = max(width for width, _ in _text_extents_pt(labels, TICK_LABEL_PT, 0))
    return widest + mpl.rcParams["ytick.major.pad"] + mpl.rcParams["ytick.major.size"]


def stratum_labels(frame: pd.DataFrame, strata: list[str]) -> list[str]:
    """Return the tick labels for ``strata``, in order: the full modification token, never a slug.

    The one place tick text is derived. Nothing is shortened. Fixed-width truncation was tried and
    removed: ``Any_N-term`` alone is 10 characters, so a tight budget printed five different strata
    as an identical ``...@Any_N-term`` and merged two ``Pro->`` isomers. Growing the budget until
    every label was unique fixed the ambiguity but still shipped names like ``Pro->(1R,3S,5R)-2-…``,
    which names no chemistry at all. Height is the cheaper thing to spend, and
    :func:`measure_tick_band_pt` is how a caller finds out how much.

    `strata` are filesystem slugs while the ticks show the modification names, so a caller that
    wants to *measure* the labels before sizing a page has to come through here, or the reserved
    band is sized from strings the figure never draws.
    """
    labels = list(frame.groupby("stratum").modification.first().reindex(strata))
    if "n_backbones" in frame:
        counts = frame.groupby("stratum").n_backbones.first().reindex(strata)
        labels = [
            f"{label} [B=?]" if pd.isna(n) else f"{label} [B={int(n)}{' (low)' if n < 32 else ''}]"
            for label, n in zip(labels, counts, strict=True)
        ]
    return labels


def _decoder_modification_labels(frame: pd.DataFrame, strata: list[str]) -> list[str]:
    """Return the unaliased modification names used to resolve decoder capability."""
    column = "decoder_modification" if "decoder_modification" in frame else "modification"
    return list(frame.groupby("stratum")[column].first().reindex(strata))


def _panel_key(model: str) -> str:
    """Map a registry model name onto its `panel_style` colour/marker key."""
    collapsed = model.lower().replace("-", "").replace("_", "").replace(" ", "")
    aliases = {
        "instanovo+": "instanovoplus",
        "piprimenovo": "primenovo",
        "pihelixnovo": "helixnovo",
        "pihelixnovo2": "helixnovo2",
    }
    return aliases.get(collapsed, collapsed)


def filter_main_figure_models(frame: pd.DataFrame) -> pd.DataFrame:
    """Return rows for the model generations shown in main Figure 2.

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
    panel_keys = frame.model.map(_panel_key)
    return frame.loc[~panel_keys.isin(MAIN_FIGURE_EXCLUDED_MODEL_KEYS)].copy()


#: Display floor only, not an inference eligibility or an independent-sample threshold.
#: The audited materialized inventory contains 75 strata; all must remain in coverage exports.
DEFAULT_MIN_PSMS = 200


def load_panel_data(
    runtag: str, cell_root: Path, min_psms: int = DEFAULT_MIN_PSMS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the tidy per-stratum metric frame and the stratum manifest, joined on the slug.

    Parameters
    ----------
    runtag : str
        Suite run tag.
    cell_root : Path
        Built cell root holding ``manifest.csv``.
    min_psms : int, optional
        Drop strata thinner than this from the FIGURE. The cell is materialized with no floor, so
        every modification carrying any held-out data is scored and sits in the master table; this
        only decides what is drawn. Keeping the threshold here means changing it is a re-render,
        not a re-run of inference.

    Returns
    -------
    tuple of (pd.DataFrame, pd.DataFrame)
        Tidy metric rows and the stratum manifest.
    """
    master = normalize_metric_names(pd.read_csv(bench_root(runtag) / "master_table.csv"))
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
    frame["panel_key"] = frame.model.map(_panel_key)
    intervals = load_intervals(runtag)
    if intervals is None:
        frame["n_spectra"] = frame.psms_emitted
        frame["n_backbones"] = np.nan
        frame["interval_status"] = "unavailable"
        frame["resampling_unit"] = "unknown"
    else:
        metadata_columns = [
            "panel_key",
            "stratum",
            "n_spectra",
            "n_backbones",
            "resampling_unit",
            "interval_status",
            "pep_recall_backbone_balanced",
            "pep_precision_backbone_balanced",
            "pep_recall_interval_status",
            "pep_precision_interval_status",
        ]
        frame = frame.merge(
            intervals[metadata_columns], on=["panel_key", "stratum"], how="left", validate="many_to_one"
        )
        population_counts = intervals.groupby("stratum")[["n_spectra", "n_backbones"]]
        if not population_counts.agg(lambda values: values.eq(values.iloc[0]).all()).all().all():
            raise ValueError("bootstrap models disagree on the reference population")
        counts = population_counts.first()
        expected_counts = frame.stratum.map(counts.n_spectra)
        if ((expected_counts.notna()) & (expected_counts != frame.psms_emitted)).any():
            raise ValueError("bootstrap reference counts disagree with the stratum manifest")
        frame["n_backbones"] = frame.stratum.map(counts.n_backbones)
        frame["interval_status"] = frame.interval_status.fillna("unavailable")
        frame["resampling_unit"] = frame.resampling_unit.fillna("backbone")
    frame["estimand"] = "spectrum_weighted"
    if len(thin):
        logger.info(
            f"{len(thin)} strata below the {min_psms}-PSM display floor are scored but not drawn: "
            f"{', '.join(sorted(thin.modification)[:6])}{' ...' if len(thin) > 6 else ''}"
        )
    logger.info(f"{len(frame):,} metric rows over {frame.stratum.nunique()} strata and {frame.model.nunique()} models")
    return frame, manifest


def ordered_strata(frame: pd.DataFrame, family: str) -> list[str]:
    """Strata of one family, largest first, so the eye reads the best-supported bars first."""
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
_CAPABILITY_GRID_STATES: tuple[DecoderCapability, ...] = ("open", "mass_only", "unsupported")


def model_dot_handles(keys: list[str]) -> list[Patch]:
    """Legend proxies carrying colour and nothing else.

    No glyph, no edge, no line: a plain filled swatch per model. Shape and stroke are not encoding
    anything on these panels, so putting them in the key would invite the reader to look for a
    meaning that is not there.
    """
    return [Patch(facecolor=model_color(key), edgecolor="none") for key in keys]


def capability_legend_entries() -> tuple[list[Line2D], list[str]]:
    """Return neutral legend entries for the three decoder-capability states."""
    color = "#555555"
    handles = []
    labels = []
    for capability in _CAPABILITY_LEGEND_ORDER:
        marker, filled, label = _CAPABILITY_STYLES[capability]
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                color=color,
                marker=marker,
                markerfacecolor=color if filled else "none",
                markersize=MARKER_SIZE,
                markeredgewidth=0.0 if filled else plot_settings.linewidths["small"],
            )
        )
        labels.append(label)
    return handles, labels


def load_intervals(runtag: str, cell: str = "ptm_holdout") -> pd.DataFrame | None:
    """Load the bootstrap parquet, or return None when it has not been built yet."""
    path = bench_root(runtag) / "metrics" / f"{cell}_bootstrap.parquet"
    if not path.exists():
        logger.warning(f"no bootstrap intervals at {path}; drawing point estimates only")
        return None
    frame = validate_bootstrap_cell(path)
    required = {"n_backbones", "resampling_unit", "interval_status"}
    if not required.issubset(frame):
        raise ValueError(f"bootstrap lacks population metadata: {sorted(required - set(frame))}")
    if not frame.resampling_unit.eq("backbone").all():
        raise ValueError("PTM publication intervals require backbone-cluster resampling")
    frame = filter_main_figure_models(frame)
    frame["panel_key"] = frame.model.map(_panel_key)
    return frame


def _interval_bounds(
    intervals: pd.DataFrame | None,
    key: str,
    metric: str,
    strata: list[str],
    values: np.ndarray,
) -> np.ndarray | None:
    """Validate point agreement and return actual percentile endpoints, never clipped arms."""
    if intervals is None:
        return None
    subset = intervals[intervals.panel_key == key].set_index("stratum")
    if subset.empty:
        return None
    if subset.index.has_duplicates:
        raise ValueError(f"duplicate bootstrap strata for {key}")
    subset = subset.reindex(strata)
    points = subset[metric].to_numpy(dtype=float)
    comparable = np.isfinite(values) & np.isfinite(points)
    if not np.allclose(values[comparable], points[comparable], atol=5e-5, rtol=0):
        raise ValueError(f"stale bootstrap points for {key}/{metric}; regenerate from current scoring")
    low = subset[f"{metric}_lo"].to_numpy(dtype=float)
    high = subset[f"{metric}_hi"].to_numpy(dtype=float)
    finite = np.isfinite(low) & np.isfinite(high)
    if np.any(finite & ((low > high) | (low < 0) | (high > 1))):
        raise ValueError(f"invalid bootstrap bounds for {key}/{metric}")
    status_column = f"{metric}_interval_status"
    status = subset[status_column] if status_column in subset else subset["interval_status"]
    estimable = status.eq("estimable").to_numpy()
    if np.any(finite & ~estimable):
        raise ValueError(f"non-estimable bootstrap interval has finite bounds for {key}/{metric}")
    if np.any(estimable & ~finite):
        raise ValueError(f"estimable bootstrap interval has missing bounds for {key}/{metric}")
    visible = finite & comparable
    return np.vstack([np.where(visible, low, np.nan), np.where(visible, high, np.nan)])


def _draw_intervals(
    ax: Axes, positions: Sequence[float], bounds: np.ndarray | None, color: str, *, horizontal: bool = False
) -> None:
    """Draw percentile segments independently of point markers (a percentile may exclude its point)."""
    if bounds is None:
        return
    low, high = bounds
    midpoint = (low + high) / 2
    kwargs = {"xerr" if horizontal else "yerr": (high - low) / 2}
    ax.errorbar(
        midpoint if horizontal else positions,
        positions if horizontal else midpoint,
        fmt="none",
        ecolor=color,
        elinewidth=plot_settings.linewidths["large"],
        capsize=CAP_SIZE,
        capthick=plot_settings.linewidths["large"],
        **kwargs,
    )


#: Height of one availability row, in axis fractions of the host panel. Thin on purpose: the strip
#: is a footnote to the data, not a second chart competing with it.
_STRIP_ROW_FRACTION = 0.055


#: Breathing room between a strip row label and the axis it annotates, in figure fractions.
_STRIP_LABEL_GAP = 0.012


def _strip_label(key: str) -> str:
    """Row caption for the coverage grid."""
    return MODEL_DISPLAY.get(key, key)


def availability_rows(
    frame: pd.DataFrame, strata: list[str], metric: str, *, exceptions_only: bool = False
) -> tuple[list[str], dict[str, set[str]]]:
    """Return the grid's model rows and each model's covered strata.

    A competitor sitting on zero and a competitor that never ran look identical on a scatter --
    both are an absent or floor-level dot -- but they mean opposite things. One is a measured
    failure, the other is no measurement. The grid separates them for every model at once.

    Parameters
    ----------
    frame : pd.DataFrame
        Panel data for the cell.
    strata : list[str]
        Strata on the x axis, in plotted order.
    metric : str
        Metric whose presence defines "produced a result".
    exceptions_only : bool, optional
        Return only models missing at least one stratum. Used by the composite, where three
        stacked grids would not fit the 170 mm artwork ceiling.

    Returns
    -------
    tuple of (list[str], dict[str, set[str]])
        Model keys in legend order, and each model's covered strata.
    """
    subset = frame[frame.short_metric == metric]
    present = {key: set(group.loc[group.value.notna(), "stratum"]) for key, group in subset.groupby("panel_key")}
    rows = [key for key in MODEL_ORDER if key in present]
    if exceptions_only:
        rows = [key for key in rows if not set(strata).issubset(present[key])]
    return rows, present


#: Extra grid-axes height for the capability title, in inches.
_GRID_TITLE_IN = 8.0 / POINTS_PER_INCH

#: Vertical allowance per capability-grid row, in inches. 8.5 pt of band for a 5 pt label: the
#: descenders of a 5 pt line need ~6 pt, and at 7 pt the twelve rows read as one crowded block.
_GRID_ROW_IN = 8.5 / POINTS_PER_INCH


def grid_rows_height_in(row_count: int) -> float:
    """Return the inches the capability grid needs for ``row_count`` model rows."""
    return row_count * _GRID_ROW_IN + _GRID_TITLE_IN if row_count else 0.0


def _capability_positions(
    model_key: str,
    strata: list[str],
    modification_names: list[str],
    covered: set[str],
) -> dict[DecoderCapability, list[int]]:
    """Group result positions by decoder capability."""
    positions = {capability: [] for capability in _CAPABILITY_STYLES}
    for index, (stratum, modification) in enumerate(zip(strata, modification_names, strict=True)):
        if stratum in covered:
            positions[decoder_capability(model_key, str(modification))].append(index)
    return positions


def draw_availability(gax: plt.Axes, frame: pd.DataFrame, strata: list[str], metric: str) -> int:
    """Fill ``gax`` with the coverage grid: one row per model, one cell per stratum.

    The grid gets its own axes, x-shared with the metric panel above it, rather than floating in
    the margin. Twelve rows plus a legend plus a stack of rotated tick labels do not fit a panel
    authored at 2.2 in, so the figure grows a dedicated band instead of squeezing: an earlier
    free-floating version had `tight_layout` silently reject the reservation and drop the grid.

    Absence is drawn as well as presence -- an empty cell on a pale track, not blank paper --
    because "no marker here" is exactly the ambiguity the grid exists to remove.

    Parameters
    ----------
    gax : plt.Axes
        Dedicated grid axes, x-shared with the metric panel.
    frame : pd.DataFrame
        Panel data for the cell.
    strata : list[str]
        Strata in plotted order.
    metric : str
        Metric whose presence defines "produced a result".

    Returns
    -------
    int
        Number of model rows drawn.
    """
    rows, present = availability_rows(frame, strata, metric)
    if not rows:
        return 0
    labels = stratum_labels(frame, strata)
    modification_names = _decoder_modification_labels(frame, strata)
    for row, key in enumerate(rows):
        y = len(rows) - row - 1
        gax.broken_barh([(-0.5, len(strata))], (y + 0.15, 0.7), facecolors="#eeeeee", edgecolors="none", zorder=2)
        positions = _capability_positions(key, strata, modification_names, present[key])
        if positions["fixed"]:
            gax.broken_barh(
                [(index - 0.5, 1.0) for index in positions["fixed"]],
                (y + 0.15, 0.7),
                facecolors=model_color(key),
                edgecolors="none",
                zorder=3,
            )
        for capability in _CAPABILITY_GRID_STATES:
            state_positions = positions[capability]
            if not state_positions:
                continue
            marker, _, _ = _CAPABILITY_STYLES[capability]
            color = model_color(key)
            if capability in {"open", "mass_only"}:
                gax.scatter(
                    state_positions,
                    [y + 0.5] * len(state_positions),
                    marker=marker,
                    s=MARKER_SIZE**2,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=plot_settings.linewidths["small"],
                    zorder=4,
                )
            else:
                gax.scatter(
                    state_positions,
                    [y + 0.5] * len(state_positions),
                    marker=marker,
                    s=MARKER_SIZE**2,
                    color=color,
                    linewidths=plot_settings.linewidths["small"],
                    zorder=4,
                )
    ran = {key: sum(1 for stratum in strata if stratum in present[key]) for key in rows}
    gax.set_yticks(
        [len(rows) - index - 0.5 for index in range(len(rows))],
        [
            _strip_label(key) if ran[key] == len(strata) else f"{_strip_label(key)} ({ran[key]}/{len(strata)})"
            for key in rows
        ],
    )
    for tick, key in zip(gax.get_yticklabels(), rows, strict=True):
        tick.set_color("#333333" if ran[key] == len(strata) else model_color(key))
    gax.set_ylim(0, len(rows))
    gax.tick_params(axis="y", length=0)
    gax.set_title(
        "decoder capability (blank = no result)",
        loc="left",
        fontsize=plot_settings.font_sizes["small"],
        pad=1.0,
    )
    for side in ("top", "right", "left", "bottom"):
        gax.spines[side].set_visible(False)
    # With `sharex`, the bottom axes owns the visible tick labels, so set the rotation here.
    gax.set_xticks(range(len(strata)), labels, rotation=45, fontsize=TICK_LABEL_PT)
    for tick in gax.get_xticklabels():
        tick.set_horizontalalignment("right")
        tick.set_rotation_mode("anchor")
    return len(rows)


def strip_label_width(fig: plt.Figure, rows: list[str]) -> float:
    """Return the figure fraction the strip's row labels need at the left edge.

    Measured from the rendered text rather than assumed: the labels carry model display names, so
    their width changes with the model list. Without the reservation the longest one runs off the
    canvas, which `savefig` clips silently because these panels are saved at a fixed figsize.
    """
    if not rows:
        return 0.0
    widest = max((_strip_label(key) for key in rows), key=len)
    probe = fig.text(0.0, 0.0, widest, fontsize=plot_settings.font_sizes["small"])
    fig.canvas.draw()
    width = probe.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
    probe.remove()
    return width + _STRIP_LABEL_GAP


def _capability_series(
    model_key: str,
    modification_names: list[str],
    values: np.ndarray,
) -> list[tuple[str, bool, np.ndarray, np.ndarray]]:
    """Split values into the decoder-capability series present for one model."""
    resolved = np.array([decoder_capability(model_key, str(name)) for name in modification_names])
    series = []
    for capability, (marker, filled, _) in _CAPABILITY_STYLES.items():
        mask = resolved == capability
        if mask.any():
            series.append((marker, filled, mask, np.where(mask, values, np.nan)))
    return series


def draw_metric(
    ax: plt.Axes,
    frame: pd.DataFrame,
    metric: str,
    strata: list[str],
    intervals: pd.DataFrame | None = None,
) -> list[str]:
    """Draw one metric across the given strata; returns the model keys actually plotted.

    Model colour carries identity. Marker shape and fill carry decoder capability: fixed
    vocabulary, open PTM discovery, or unsupported target modification.
    """
    subset = frame[(frame.short_metric == metric) & (frame.stratum.isin(strata))]
    counts = subset.groupby("stratum").psms_emitted.first().reindex(strata)
    backdrop = count_backdrop(ax, counts.to_numpy(), headroom=3.0, label_rotation=90.0)
    for bar in backdrop.patches:
        bar.set_alpha(0.55)

    positions = range(len(strata))
    labels = stratum_labels(frame, strata)
    modification_names = _decoder_modification_labels(frame, strata)
    series = {key: group.set_index("stratum").value.reindex(strata) for key, group in subset.groupby("panel_key")}
    for key in draw_order(series):
        values = series[key].to_numpy()
        bounds = _interval_bounds(intervals, key, metric, strata, values)
        _draw_intervals(ax, list(positions), bounds, model_color(key))
        # Markers only, no connecting line. The x axis is an unordered set of modifications, not a
        # length or a dose. Shape states whether this decoder can represent the target modification.
        for marker, filled, _mask, plotted in _capability_series(key, modification_names, values):
            ax.errorbar(
                list(positions),
                plotted,
                linestyle="none",
                color=model_color(key),
                marker=marker,
                markerfacecolor=model_color(key) if filled else "none",
                markersize=MARKER_SIZE,
                markeredgewidth=0.0 if filled else plot_settings.linewidths["small"],
                elinewidth=plot_settings.linewidths["large"],
                capsize=CAP_SIZE,
                capthick=plot_settings.linewidths["large"],
                alpha=1.0,
            )

    ax.set_xticks(list(positions), labels, rotation=45, fontsize=TICK_LABEL_PT)
    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment("right")
        tick.set_rotation_mode("anchor")
    ax.set_xlim(-0.6, len(strata) - 0.4)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)
    return list(series)


def draw_metric_performance(
    ax: plt.Axes,
    frame: pd.DataFrame,
    metric: str,
    strata: list[str],
    intervals: pd.DataFrame | None = None,
) -> list[str]:
    """Draw measured values with model colour as the only capability-independent encoding."""
    first_container = len(ax.containers)
    keys = draw_metric(ax, frame, metric, strata, intervals)
    for container in ax.containers[first_container:]:
        if not isinstance(container, ErrorbarContainer):
            continue
        data_line = container.lines[0]
        if data_line is None:
            continue
        data_line.set_marker("o")
        data_line.set_markerfacecolor(data_line.get_color())
        data_line.set_markeredgewidth(0.0)
    return keys


def draw_metric_horizontal(
    ax: plt.Axes,
    frame: pd.DataFrame,
    metric: str,
    strata: list[str],
    intervals: pd.DataFrame | None = None,
) -> list[str]:
    """Draw one metric with modifications on the y axis and the value on x.

    The vertical layout has to rotate the modification names 45 degrees, and a rotated stack costs
    height proportional to the label length -- which is why it truncates. Turned on its side the
    names read horizontally at full length and cost WIDTH, of which a 183 mm page has plenty.
    Nothing is abbreviated here.

    It also makes the comparison literal: with the value on x, recall on the left and precision on
    the right are the same axis read twice, and a modification's row lines up across both columns.

    Parameters
    ----------
    ax : plt.Axes
        Destination axes.
    frame : pd.DataFrame
        Panel data for the cell.
    metric : str
        Short metric name.
    strata : list[str]
        Strata in plotted order; drawn top-to-bottom.
    intervals : pd.DataFrame, optional
        Bootstrap bounds; omitted when the parquet has not been built.

    Returns
    -------
    list[str]
        Model keys actually plotted.
    """
    subset = frame[(frame.short_metric == metric) & (frame.stratum.isin(strata))]
    counts = subset.groupby("stratum").psms_emitted.first().reindex(strata)
    positions = np.arange(len(strata))
    # Top-to-bottom reading order, so the largest stratum is the first row of the figure.
    y = positions[::-1]

    ax.barh(y, np.ones(len(strata)), height=0.72, color="#eeeeee", edgecolor="none", zorder=0)
    for index, count in enumerate(counts.to_numpy()):
        ax.text(
            0.995,
            y[index],
            f"{count / 1000:.2f}k".rstrip("0").rstrip(".") if count >= 1000 else f"{int(count)}",
            ha="right",
            va="center",
            fontsize=plot_settings.font_sizes["small"],
            color="#888888",
            zorder=1,
        )

    labels = stratum_labels(frame, strata)
    modification_names = _decoder_modification_labels(frame, strata)
    series = {key: group.set_index("stratum").value.reindex(strata) for key, group in subset.groupby("panel_key")}
    for key in draw_order(series):
        values = series[key].to_numpy()
        bounds = _interval_bounds(intervals, key, metric, strata, values)
        _draw_intervals(ax, y, bounds, model_color(key), horizontal=True)
        for marker, filled, _mask, plotted in _capability_series(key, modification_names, values):
            ax.errorbar(
                plotted,
                y,
                linestyle="none",
                color=model_color(key),
                marker=marker,
                markerfacecolor=model_color(key) if filled else "none",
                markersize=MARKER_SIZE,
                markeredgewidth=0.0 if filled else plot_settings.linewidths["small"],
                elinewidth=plot_settings.linewidths["large"],
                capsize=CAP_SIZE,
                capthick=plot_settings.linewidths["large"],
                alpha=1.0,
            )

    ax.set_yticks(y, labels, fontsize=TICK_LABEL_PT)
    ax.set_ylim(-0.6, len(strata) - 0.4)
    ax.set_xlim(0, 1)
    ax.grid(axis="x", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)
    return list(series)


def coverage_labels(
    frame: pd.DataFrame,
    keys: list[str],
    total_strata: int,
    intervals: pd.DataFrame | None = None,
) -> list[str]:
    """Return legend labels, stating coverage and interval availability where either is partial.

    A model absent from a stratum simply has no marker there, which is easy to miss on a 58-tick
    axis. Without the count a reader compares a model scored on 13 strata against one scored on 58
    as though they were the same measurement. Models at full coverage are left unannotated so the
    suffix means something when it appears.

    A missing error bar is easier to miss still, and worse: the marker is drawn either way, so a
    model with no interval reads as a model whose interval is too small to see. When bootstrap
    rows are absent, :func:`_interval_bounds` returns None. Saying so in the key distinguishes an
    absent measurement and a precise one.

    Parameters
    ----------
    frame : pd.DataFrame
        Panel data, one row per (model, stratum, metric).
    keys : list[str]
        `panel_style` model keys, in legend order.
    total_strata : int
        Stratum count of the cell, the denominator every model is judged against.
    intervals : pd.DataFrame or None, optional
        Loaded bootstrap status metadata. Missing or non-estimable intervals are always
        disclosed, including when every model lacks uncertainty.

    Returns
    -------
    list[str]
        One label per key, suffixed with partial cohort and unavailable-CI counts.
    """
    measured = frame[frame.value.notna()] if "value" in frame else frame
    covered = measured.groupby("panel_key").stratum.nunique()
    labels = []
    for key in keys:
        count = int(covered.get(key, 0))
        notes = []
        if count < total_strata:
            notes.append(f"{count}/{total_strata} strata")
        selected = (
            None
            if intervals is None
            else intervals[(intervals.panel_key == key) & intervals.stratum.isin(frame.stratum)]
        )
        estimable = 0
        if selected is not None:
            metrics = frame.short_metric.unique() if "short_metric" in frame else []
            status_columns = [f"{metric}_interval_status" for metric in metrics]
            if status_columns and all(column in selected for column in status_columns):
                estimable = int(selected[status_columns].eq("estimable").all(axis=1).sum())
            else:
                estimable = int(selected.interval_status.eq("estimable").sum())
        if estimable < count:
            notes.append(f"CI unavailable: {count - estimable}/{count}")
        suffix = "".join(f" ({note})" for note in notes)
        labels.append(f"{MODEL_DISPLAY.get(key, key)}{suffix}")
    return labels


def panel_legend_entries(
    frame: pd.DataFrame,
    keys: list[str],
    intervals: pd.DataFrame | None = None,
) -> tuple[list[Patch], list[str]]:
    """Return ordered model swatches and coverage labels."""
    ordered = [key for key in MODEL_ORDER if key in set(keys)]
    return model_dot_handles(ordered), coverage_labels(frame, ordered, frame.stratum.nunique(), intervals)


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
    keys: list[str],
    intervals: pd.DataFrame | None = None,
    bottom_pt: float = 0.0,
) -> float:
    """Draw separate model and support keys and return their measured height in points."""
    model_handles, model_labels = panel_legend_entries(frame, keys, intervals)
    support_handles, support_labels = capability_legend_entries()
    support = _fit_legend(fig, support_handles, support_labels, (3, 1), title="Support type")
    model = _fit_legend(fig, model_handles, model_labels, range(min(len(model_handles), 5), 0, -1))
    model_box = model.get_window_extent()
    width_pt, height_pt = fig.get_size_inches() * POINTS_PER_INCH
    gap_pt = plot_settings.font_sizes["small"]
    support_box = support.get_window_extent()
    model_width = float(model_box.width) / fig.dpi * POINTS_PER_INCH
    model_height = float(model_box.height) / fig.dpi * POINTS_PER_INCH
    support_width = float(support_box.width) / fig.dpi * POINTS_PER_INCH
    support_height = float(support_box.height) / fig.dpi * POINTS_PER_INCH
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
    keys: list[str],
    intervals: pd.DataFrame | None = None,
) -> float:
    """Measure the model and support legends at the intended figure width.

    Parameters
    ----------
    width_pt : float
        Final figure width in points.
    frame : pd.DataFrame
        Plotted model and modification populations.
    keys : list[str]
        Model keys included in the figure.
    intervals : pd.DataFrame or None, optional
        Interval availability used in the legend labels.

    Returns
    -------
    float
        Required legend height in points.
    """
    probe = plt.figure(figsize=(width_pt / POINTS_PER_INCH, 1.0))
    try:
        return draw_panel_legends(probe, frame, keys, intervals)
    finally:
        plt.close(probe)


def validate_legend_height(fig: plt.Figure, reserved_height_pt: float) -> None:
    """Reject legend groups that overflow their reserved band or overlap each other."""
    if not fig.legends or reserved_height_pt <= 0:
        raise ValueError("legends and a positive reserved band are required")
    boxes = [legend.get_window_extent(fig.canvas.get_renderer()) for legend in fig.legends]
    height_pt = (max(box.y1 for box in boxes) - min(box.y0 for box in boxes)) / fig.dpi * POINTS_PER_INCH
    if height_pt > reserved_height_pt + 0.01:
        raise ValueError(f"legends need {height_pt:.1f} pt but only {reserved_height_pt:.1f} pt is reserved")
    for index, box in enumerate(boxes):
        if box.x0 < -0.5 or box.x1 > fig.bbox.width + 0.5:
            raise ValueError("legend leaves the canvas horizontally")
        if any(box.overlaps(other) for other in boxes[index + 1 :]):
            raise ValueError("legend groups overlap")


def add_legend(  # noqa: PLR0913 - figure, data, keys, intervals and both reservations are independent
    fig: plt.Figure,
    frame: pd.DataFrame,
    keys: list[str],
    reserve_below: float = 0.0,
    reserve_left: float = 0.0,
    intervals: pd.DataFrame | None = None,
) -> None:
    """Draw the model key inside ``fig`` as a strip below the axes, and reserve room for it.

    Every figure carries its own legend so a panel is readable on its own. Placing it is not
    enough: the strip has to be reserved, or it lands on whatever is already at that edge -- an
    earlier version anchored at the top and printed straight over the axes title. The reservation
    and the legend are computed together here because a hand-tuned `rect` drifts the moment the
    model list changes length or a coverage suffix appears.

    Below the axes the strip has to clear the rotated tick labels and the x label, both of which
    are taller than anything at the top edge, so the measurement matters more here, not less.

    `borderpad=0` matters for the same reason it does elsewhere: matplotlib's default 0.4 padding
    lives inside the artist, where `bbox_inches="tight"` cannot see it.

    Parameters
    ----------
    fig : plt.Figure
        Figure to draw into; its axes should already be populated.
    frame : pd.DataFrame
        Panel data, used to annotate models that are missing strata.
    keys : list[str]
        `panel_style` model keys actually plotted, in any order.
    reserve_below : float, optional
        Extra figure-fraction band to keep clear beneath the axes, for the availability strip.
    reserve_left : float, optional
        Extra figure-fraction band to keep clear at the left, for the strip's row labels.
    intervals : pd.DataFrame or None, optional
        Loaded bootstrap intervals, forwarded to :func:`coverage_labels` so a model drawn
        without whiskers is named as such rather than reading as a precise one.
    """
    height_pt = draw_panel_legends(fig, frame, keys, intervals)
    strip = height_pt / (fig.get_figheight() * POINTS_PER_INCH)
    fig.tight_layout(rect=(reserve_left, strip + _LEGEND_GAP + reserve_below, 1.0, 1.0))


def write_panel_evidence(frame: pd.DataFrame, out_dir: Path) -> None:
    """Export availability and distinct estimands without pretending balanced points have intervals."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "ptm_population_availability.csv", index=False)
    sensitivity = frame.copy()
    sensitivity["estimand"] = "backbone_balanced"
    sensitivity["value"] = [
        row.get(f"{row['short_metric']}_backbone_balanced", np.nan) for row in frame.to_dict("records")
    ]
    sensitivity["interval_status"] = "not_computed_for_balanced_estimand"
    pd.concat([frame, sensitivity], ignore_index=True).to_csv(out_dir / "ptm_estimand_sensitivity.csv", index=False)
    models = load_models(CFG / "models.yaml")
    capability = frame[["model", "panel_key", "stratum", "modification"]].drop_duplicates().copy()
    capability["decoder_support"] = [
        decoder_capability(row.panel_key, row.modification) for row in capability.itertuples(index=False)
    ]
    capability["checkpoint"] = capability.model.map(
        lambda name: dict(models[name].checkpoint_overrides).get(CELL, models[name].checkpoint)
    )
    capability["endpoint"] = np.where(
        capability.panel_key.eq("rnova"), "discovery_and_sequencing", "supported_modification_sequencing"
    )
    capability["evidence"] = "experiments/benchmark/README.md#checkpoint-capability-evidence"
    capability["training_independence"] = "unverified"
    capability.to_csv(out_dir / "ptm_checkpoint_capabilities.csv", index=False)


@app.command()
def render(
    runtag: str = typer.Option("20260628", help="Suite run tag"),
    cell_root: Path = typer.Option(
        Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/curated/ptm_holdout_v083_full"),
        help="Built cell root, for the stratum manifest",
    ),
    out_dir: Path = typer.Option(DEFAULT_OUT, help="Destination for the PDF/PNG pair per panel"),
    min_psms: int = typer.Option(
        DEFAULT_MIN_PSMS, help="Display floor: strata thinner than this are scored but not drawn"
    ),
) -> None:
    """Emit one unlettered panel per (family, metric), each carrying its own legend."""
    apply_panel_style()
    frame, _ = load_panel_data(runtag, cell_root, min_psms)
    intervals = load_intervals(runtag)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_panel_evidence(frame, out_dir)

    plotted: set[str] = set()
    written: list[Path] = []
    for family in ("head_to_head", "capability"):
        family_label = _FAMILY_TITLE[family]
        strata = ordered_strata(frame, family)
        if not strata:
            logger.warning(f"{family}: no strata, skipping")
            continue
        # `count_backdrop` labels every bar and offers no opt-out, by design: an unlabelled bar
        # makes the reader guess whether a point sits on 300 spectra or 5,000. Past ~24 bars on a
        # double-width canvas those labels collide and become unreadable, which defeats the rule as
        # surely as omitting them. Split into chunks rather than shrink the text below the 5 pt floor.
        chunks = [strata[i : i + MAX_STRATA_PER_PANEL] for i in range(0, len(strata), MAX_STRATA_PER_PANEL)]
        for part, chunk in enumerate(chunks, start=1):
            width = COL_W if len(chunk) <= 12 else DBL_W
            explanation = (
                "supported-modification sequencing / discovery; overlapping strata; bars=N spectra; B=backbones"
            )
            single_width, single_height = _text_extents_pt([explanation], plot_settings.axes["label_size"], 0.0)[0]
            if single_width > width * POINTS_PER_INCH:
                explanation = (
                    "supported-modification sequencing / discovery;\noverlapping strata; bars=N spectra; B=backbones"
                )
            explanation_height = measure_text_height_pt(explanation, plot_settings.axes["label_size"], 0.0)
            explanation_extra_in = max(0.0, explanation_height - single_height) / POINTS_PER_INCH
            suffix = "" if len(chunks) == 1 else f"_part{part}"
            # The rotated name stack is the tallest thing on the panel and its height is set by the
            # data, not by the layout: 61 characters of `Pro->` substitution is 107 pt at 5 pt.
            # Measure it and buy the canvas that much more height, so the axes keep the height they
            # were authored at. Left to `tight_layout` inside a fixed figsize, the band comes out of
            # the data area instead, and the panel that shows the longest names is the one squashed.
            band_in = measure_tick_band_pt(stratum_labels(frame, chunk)) / POINTS_PER_INCH
            for metric, (title, ylabel) in METRICS.items():
                # The capability grid is a real axes, so the canvas grows to hold it rather than the
                # panel being squeezed. Its height is the row count plus the grid title.
                grid_rows, _ = availability_rows(frame, chunk, metric)
                grid_h = grid_rows_height_in(len(grid_rows))
                height = COL_W * 0.80 + grid_h + band_in + explanation_extra_in
                if height > plot_settings.max_figure_height_mm / 25.4:
                    raise ValueError(
                        f"{family} {metric}{suffix}: {height * 25.4:.1f} mm exceeds the "
                        f"{plot_settings.max_figure_height_mm:.0f} mm artwork ceiling; the "
                        f"{band_in * POINTS_PER_INCH:.0f} pt name stack does not fit beneath a "
                        f"{COL_W * 0.80 * POINTS_PER_INCH:.0f} pt panel plus a "
                        f"{grid_h * POINTS_PER_INCH:.0f} pt capability grid. Lower "
                        f"MAX_STRATA_PER_PANEL so a chunk excludes the longest names, or move this "
                        f"family to the row-per-modification layout in ptm_holdout_rows."
                    )
                fig, (ax, gax) = plt.subplots(
                    2,
                    1,
                    figsize=(width, height),
                    height_ratios=[COL_W * 0.80, max(grid_h, 1e-3)],
                    sharex=True,
                )
                keys = draw_metric(ax, frame, metric, chunk, intervals=intervals)
                plotted.update(keys)
                span = "" if len(chunks) == 1 else f" ({part} of {len(chunks)})"
                ax.set_title(f"{title} \u2014 {family_label}; {len(chunk)} modifications{span}")
                ax.set_ylabel(ylabel)
                draw_availability(gax, frame, chunk, metric)
                gax.set_xlabel(explanation)
                add_legend(fig, frame[frame.stratum.isin(chunk)], keys, intervals=intervals)
                fig.canvas.draw()
                validate_stroke_widths(fig)
                validate_text_sizes(list(fig.findobj(Text)))
                written.append(
                    save_figure_formats(
                        fig,
                        out_dir,
                        f"ptm_holdout_v083_{family}_{metric}{suffix}",
                        savefig_kwargs={"bbox_inches": fig.bbox_inches},
                    )
                )
                plt.close(fig)

    logger.info(f"wrote {len(written)} panels to {out_dir}")


if __name__ == "__main__":
    app()
