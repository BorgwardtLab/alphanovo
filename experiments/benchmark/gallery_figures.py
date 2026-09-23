"""Pure Matplotlib builders for exhaustive bootstrap gallery figures."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from experiments.benchmark.bootstrap_metrics import RACE_METRICS
from experiments.benchmark.digest_profile import MOD_DELTAS, OTHER
from experiments.benchmark.plotting import (
    ATLAS_CELL_PT,
    ATLAS_MIN_YGAP_PT,
    DISPLAY_LABELS,
    add_shared_model_legend,
    add_status_legend,
    atlas_figsize,
    draw_missing_mark,
    model_legend_handles,
    ordered_models,
    pin_atlas_grid,
    status_legend_handles,
)

POOLED_REGIME = "non_tryptic"

# Axes geometry of the regime stacks, measured from their rendered figures
# (metric panel 2.1220 x 0.8848 in, digest panel 2.2697 x 0.6683 in). Standalone
# panels reuse these so a reader can stack them against the composite without
# rescaling; re-measure both if a stack's row heights or margins change.
REGIME_PANEL_ASPECT = 0.417
REGIME_DIGEST_ROW_RATIO = 0.706
# Horizontal space per model bar, sized so anchored 45-degree model labels stay
# disjoint, plus the axis decoration allowance around a standalone bar panel.
_MODEL_SLOT_IN = 0.185
_BAR_MARGIN_IN = 0.75
_BAR_PANEL_HEIGHT_IN = 2.4
# Rotated atlas labels need one point of clear air normal to each baseline. The legend
# canvas is measured from its rendered artist with the same one-point outer pad.
_BAR_ATLAS_LABEL_ROTATION = 60.0
_BAR_ATLAS_LABEL_GAP_PT = 1.0
_LEGEND_PAD_PT = 1.0
_UNAVAILABLE_ANNOTATION_Y = 0.78
# Width for the standalone model-bar and regime panels. None keeps the historical
# content-driven width; a str keys into plot_settings.preset_sizes; a float is a literal
# width in mm, for fractions the presets do not name (e.g. 183/6 = 30.5 mm for a six-up
# row spanning the double-column figure).
BAR_WIDTH_PRESET: str | float | None = "0.5"
# Print each bar's point estimate beside it in the regime panels. Off restores the
# bare-bar look; the interval caps still carry the uncertainty either way.
REGIME_BAR_VALUE_LABELS = True


def _bar_width_in() -> float | None:
    """Resolve BAR_WIDTH_PRESET to inches, or None when it is unset."""
    if BAR_WIDTH_PRESET is None:
        return None
    mm = plot_settings.preset_sizes[BAR_WIDTH_PRESET] if isinstance(BAR_WIDTH_PRESET, str) else float(BAR_WIDTH_PRESET)
    return mm / 25.4


# Row heights for the cross-species stacks: 5 metric rows reach 168.9 mm and the
# 2 digest rows 91.4 mm, both inside Nature's 170 mm ceiling.
_METRIC_ROW_IN = 1.15
_DIGEST_ROW_IN = 1.35
_STACK_MARGIN_IN = 0.9
_REGIME_METRIC_ROW_IN = 1.1
# Vertical room below the bottom row for the 45-degree model names, which hang past the
# axes. The longest name sets it: ~13 characters at the small size, laid on the diagonal.
_REGIME_NAME_BAND_PT = 30.0
_REGIME_DIGEST_ROW_IN = 0.5
_REGIME_MARGIN_IN = 1.15

_StatusLookup = Mapping[tuple[str, str], str]
_IntervalLookup = Mapping[tuple[str, str], tuple[float, float, float]]
_AA_ORDER = tuple("ACDEFGHIKLMNPQRSTVWY")
_ENRICH_COLOR = "#8199b0"


def _label(value: str) -> str:
    return DISPLAY_LABELS.get(value, value.replace("_", " "))


def _italic(text: str) -> str:
    """Render a single-line label as mathtext italic (for species names)."""
    return "$\\mathit{" + text.replace(" ", r"\ ") + "}$"


def _species_panel_label(species: str) -> str:
    words = _label(species).split()
    if len(words) < 2:
        return words[0] if words else ""
    return f"{words[0][0].upper()}.\n{' '.join(words[1:])}"


def _metric_panel_label(metric: str) -> str:
    """``pep_recall`` -> ``Peptide recall``, on one line.

    The label used to wrap at its midpoint to save width back when the bars ran horizontally
    and the metric sat on x. The bars are vertical now, so the metric is a rotated y label
    and the second line costs width in the one direction the grid cannot spare.
    """
    return _label(metric)


def _require_columns(frame: pd.DataFrame, required: set[str], frame_name: str) -> None:
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {', '.join(missing)}")


def _intervals_from(
    frame: pd.DataFrame, dataset: str, metric: str
) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Index one bootstrap frame's finite, ordered intervals by species and model."""
    _require_columns(
        frame,
        {"dataset", "species", "model", "metric", "point", "ci_low", "ci_high"},
        "Direct bootstrap frame",
    )
    rows = frame[frame["dataset"].eq(dataset) & frame["metric"].eq(metric)]
    intervals: dict[tuple[str, str], tuple[float, float, float]] = {}
    for row in rows[["species", "model", "point", "ci_low", "ci_high"]].itertuples(index=False):
        point, low, high = float(row.point), float(row.ci_low), float(row.ci_high)
        if np.isfinite(low) != np.isfinite(high) or (np.isfinite(low) and not 0 <= low <= high <= 1):
            raise ValueError(f"invalid bootstrap endpoints for {row.species}/{row.model}")
        if np.isfinite(point):
            intervals[(str(row.species), str(row.model))] = (point, low, high)
    return intervals


def _lookups(
    direct: pd.DataFrame,
    table: pd.DataFrame,
    dataset: str,
    metric: str,
) -> tuple[list[str], dict[tuple[str, str], str], dict[tuple[str, str], tuple[float, float, float]]]:
    status_column = f"status_{metric}"
    _require_columns(table, {"dataset", "species", "model", status_column}, "Benchmark table")

    table_rows = table[table["dataset"].eq(dataset)]
    direct_rows = direct[direct["dataset"].eq(dataset) & direct["metric"].eq(metric)]
    models = ordered_models([*table_rows["model"].dropna(), *direct_rows["model"].dropna()])
    statuses = {
        (str(row.species), str(row.model)): str(getattr(row, status_column))
        for row in table_rows[["species", "model", status_column]].itertuples(index=False)
    }
    return models, statuses, _intervals_from(direct, dataset, metric)


def _availability(
    species: str,
    model: str,
    statuses: _StatusLookup,
    intervals: _IntervalLookup,
) -> tuple[str, tuple[float, float, float] | None]:
    status = statuses.get((species, model), "missing")
    if status == "not_evaluated":
        return status, None
    interval = intervals.get((species, model))
    if interval is not None:
        return "observed", interval
    if status != "not_applicable":
        status = "missing"
    return status, None


def _bar_figsize(models: int) -> tuple[float, float]:
    """Size a standalone bar panel so 45-degree model labels never collide.

    With BAR_WIDTH_PRESET unset the width is content-driven: one slot per model plus a
    margin, which is the label budget. Setting the preset pins the panel to a named
    figure width instead, so bar panels tile with the curve atlases. Widening is safe --
    it only grows the per-model slot -- but narrowing below the content-driven width
    will collide the rotated model labels.
    """
    content_width = _MODEL_SLOT_IN * models + _BAR_MARGIN_IN
    width = _bar_width_in()
    if width is None:
        return content_width, _BAR_PANEL_HEIGHT_IN
    if width < content_width:
        logger.warning(
            f"BAR_WIDTH_PRESET={BAR_WIDTH_PRESET} gives {width:.2f} in for {models} models, below the "
            f"{content_width:.2f} in label budget; rotated model labels may collide"
        )
    return width, _BAR_PANEL_HEIGHT_IN


def _draw_bar_panel(
    ax: Axes,
    species: str,
    models: Sequence[str],
    statuses: _StatusLookup,
    intervals: _IntervalLookup,
) -> set[str]:
    points: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    positions: list[int] = []
    represented_statuses: set[str] = set()

    for position, model in enumerate(models):
        status, interval = _availability(species, model, statuses, intervals)
        if interval is None:
            draw_missing_mark(ax, position, _UNAVAILABLE_ANNOTATION_Y, status)
            represented_statuses.add(status)
            continue

        point, low, high = interval
        if not np.isfinite([low, high]).all():
            ax.text(
                position,
                _UNAVAILABLE_ANNOTATION_Y,
                "CI N/A",
                ha="center",
                va="top",
                rotation=90,
                rotation_mode="anchor",
                fontsize=plot_settings.font_sizes["small"],
            )
        ax.bar(
            position,
            point,
            bottom=0,
            color=BASELINE_COLORS.get(model, plot_settings.na_color),
            width=0.58,
            zorder=2,
        )
        points.append(point)
        lows.append(low)
        highs.append(high)
        positions.append(position)

    if points:
        midpoint = (np.asarray(lows) + np.asarray(highs)) / 2
        errors = (np.asarray(highs) - np.asarray(lows)) / 2
        ax.errorbar(
            positions,
            midpoint,
            yerr=errors,
            fmt="none",
            ecolor="#2e3440",
            elinewidth=plot_settings.linewidths["medium"],
            capsize=2,
            capthick=plot_settings.linewidths["medium"],
            zorder=3,
        )

    ax.set_ylim(0, 1)
    ax.set_xticks(range(len(models)), [_label(model) for model in models])
    # Anchored 45-degree labels end at their model's bar instead of drifting
    # left of it, which keeps neighbouring panels readable when composited.
    ax.tick_params(axis="x", labelrotation=45)
    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment("right")
        tick.set_rotation_mode("anchor")
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.grid(axis="y", alpha=0.2, zorder=0)
    return represented_statuses


def plot_model_bars(
    direct: pd.DataFrame,
    table: pd.DataFrame,
    dataset: str,
    species: str,
    metric: str,
) -> Figure:
    """Plot one standalone point-and-percentile-CI bar panel.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated direct bootstrap summaries.
    table : pandas.DataFrame
        Completeness-aware benchmark table.
    dataset : str
        Dataset cell to plot.
    species : str
        Species shown in the panel.
    metric : str
        Bootstrap metric plotted on the fixed zero-to-one axis.

    Returns
    -------
    matplotlib.figure.Figure
        One legend-free panel with the metric on y and models on x.
    """
    models, statuses, intervals = _lookups(direct, table, dataset, metric)
    fig, axm = create_figure(figsize=_bar_figsize(len(models)))
    ax = axm.next()
    _draw_bar_panel(ax, species, models, statuses, intervals)
    ax.set_ylabel(_label(metric))
    ax.set_title(
        f"{_label(dataset).replace(chr(10), ' · ')} · {_italic(_label(species))}",
        fontsize=plot_settings.font_sizes["small"],
    )
    return fig


def _bar_atlas_spectrum_counts(
    direct: pd.DataFrame,
    dataset: str,
    species_order: Sequence[str],
) -> dict[str, int]:
    _require_columns(direct, {"dataset", "species", "n_spectra"}, "Direct bootstrap frame")
    dataset_rows = direct[direct["dataset"].eq(dataset)]
    counts: dict[str, int] = {}
    for species in species_order:
        values = dataset_rows.loc[dataset_rows["species"].eq(species), "n_spectra"].dropna().unique()
        if len(values) != 1:
            raise ValueError(f"{dataset}/{species}: expected one bootstrap spectrum count, found {values.tolist()}")
        count = int(values[0])
        if count <= 0:
            raise ValueError(f"{dataset}/{species}: bootstrap spectrum count must be positive")
        counts[species] = count
    return counts


def _bar_atlas_cell_width(model_count: int) -> float:
    if model_count < 1:
        raise ValueError("model bar atlas must contain at least one model")
    tick_height = plot_settings.axes["tick_size"]
    normal_pitch = tick_height + _BAR_ATLAS_LABEL_GAP_PT
    width = model_count * normal_pitch / np.sin(np.deg2rad(_BAR_ATLAS_LABEL_ROTATION))
    return max(ATLAS_CELL_PT[0], width)


def plot_model_bar_atlas(
    direct: pd.DataFrame,
    table: pd.DataFrame,
    dataset: str,
    species_order: Sequence[str],
    metric: str,
) -> Figure:
    """Plot one all-model bar cell per species on a shared atlas grid.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated direct bootstrap summaries.
    table : pandas.DataFrame
        Completeness-aware benchmark table.
    dataset : str
        Dataset cell represented by the atlas.
    species_order : collections.abc.Sequence[str]
        Species to show once each, in row-major display order.
    metric : str
        Bootstrap metric plotted on the fixed zero-to-one axis.

    Returns
    -------
    matplotlib.figure.Figure
        Unlettered atlas with no embedded legend.
    """
    species = list(species_order)
    if not species:
        raise ValueError("model bar atlas must contain at least one species")
    if len(species) != len(set(species)):
        raise ValueError("species_order contains duplicate species")

    models, statuses, intervals = _lookups(direct, table, dataset, metric)
    counts = _bar_atlas_spectrum_counts(direct, dataset, species)
    ncols = min(3, len(species))
    nrows = (len(species) + ncols - 1) // ncols
    cell_width_pt = _bar_atlas_cell_width(len(models))
    figsize = atlas_figsize(
        nrows,
        ncols,
        extra_bottom_pt=_REGIME_NAME_BAND_PT,
        cell_width_pt=cell_width_pt,
    )
    width_mm = figsize[0] * 25.4
    if width_mm > plot_settings.preset_sizes["double"]:
        raise ValueError(
            f"{len(models)} model labels require a {width_mm:.1f} mm atlas, "
            f"above the {plot_settings.preset_sizes['double']:.0f} mm figure limit"
        )
    fig, axm = create_figure(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        subplots_kwargs={"sharex": True, "sharey": True},
    )
    axes = [axm.next() for _ in range(nrows * ncols)]

    for index, (species_name, ax) in enumerate(zip(species, axes, strict=False)):
        _draw_bar_panel(ax, species_name, models, statuses, intervals)
        species_label = _species_panel_label(species_name).replace("\n", " ")
        ax.set_title(f"{_italic(species_label)}\n$N$ = {counts[species_name]:,} spectra")
        row, col = divmod(index, ncols)
        if row < nrows - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.tick_params(axis="x", labelrotation=_BAR_ATLAS_LABEL_ROTATION)
        if col == 0:
            ax.set_ylabel(_metric_panel_label(metric))
        else:
            ax.tick_params(axis="y", labelleft=False)

    for ax in axes[len(species) :]:
        ax.set_visible(False)
    fig.set_size_inches(*figsize)
    fig.canvas.draw()
    pin_atlas_grid(
        fig,
        axes,
        nrows,
        ncols,
        extra_bottom_pt=_REGIME_NAME_BAND_PT,
        cell_width_pt=cell_width_pt,
    )
    return fig


def bar_legend_statuses(
    direct: pd.DataFrame,
    table: pd.DataFrame,
    dataset: str,
    species_order: Sequence[str],
) -> set[str]:
    """Collect the unavailable-result statuses drawn across one cell's bar panels.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated direct bootstrap summaries.
    table : pandas.DataFrame
        Completeness-aware benchmark table.
    dataset : str
        Dataset cell to inspect.
    species_order : collections.abc.Sequence[str]
        Species whose panels are exported for this cell.

    Returns
    -------
    set[str]
        Statuses that appear as a glyph in at least one panel.
    """
    represented: set[str] = set()
    for metric in RACE_METRICS:
        models, statuses, intervals = _lookups(direct, table, dataset, metric)
        for species in species_order:
            for model in models:
                status, interval = _availability(species, model, statuses, intervals)
                if interval is None:
                    represented.add(status)
    return represented


def plot_bar_legend(models: Sequence[str], statuses: Iterable[str] = ()) -> Figure:
    """Plot the bar panels' shared key as its own rearrangeable figure.

    The key is exported separately so a single column of model and status
    entries can be repositioned in a vector editor without touching a panel.

    Parameters
    ----------
    models : collections.abc.Sequence[str]
        Models represented by the panels this key accompanies.
    statuses : collections.abc.Iterable[str], optional
        Unavailable-result statuses drawn as glyphs in those panels.

    Returns
    -------
    matplotlib.figure.Figure
        An axis-free figure holding one single-column legend.
    """
    handles = [*model_legend_handles(models), *status_legend_handles(statuses)]
    fig, axm = create_figure(figsize=(1.0, 1.0))
    fig.set_dpi(plot_settings.resolution["dpi"])
    axm.next().set_axis_off()
    fig.set_layout_engine("none")
    legend = fig.legend(
        handles=handles,
        loc="center",
        frameon=False,
        ncol=1,
        fontsize=plot_settings.legend["font_size"],
        borderaxespad=0,
        borderpad=0,
    )
    for text in legend.get_texts():
        if text.get_text() == "AlphaNovo":
            text.set_fontweight("bold")

    fig.canvas.draw()
    bounds = legend.get_window_extent(renderer=fig.canvas.get_renderer())
    pad_in = _LEGEND_PAD_PT / 72.0
    fig.set_size_inches(bounds.width / fig.dpi + 2 * pad_in, bounds.height / fig.dpi + 2 * pad_in)
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    ink = np.any(pixels[..., :3] < 250, axis=2)
    rows, columns = np.nonzero(ink)
    if not rows.size:
        raise RuntimeError("bar legend rendered no visible ink")
    fig.set_size_inches(
        (columns.max() - columns.min() + 1) / fig.dpi + 2 * pad_in,
        (rows.max() - rows.min() + 1) / fig.dpi + 2 * pad_in,
    )
    fig.canvas.draw()
    return fig


def _digest_series(digest: pd.DataFrame, species: str, kind: str) -> dict[str, float]:
    rows = digest[digest["species"].eq(species) & digest["kind"].eq(kind)]
    return {str(label): float(fraction) for label, fraction in zip(rows["label"], rows["fraction"], strict=True)}


def _draw_ptm_panel(ax: Axes, values: dict[str, float], order: Sequence[str]) -> None:
    ax.bar(
        range(len(order)),
        [values.get(name, 0.0) for name in order],
        color=_ENRICH_COLOR,
        width=0.7,
        zorder=2,
    )
    ax.set_xticks(
        range(len(order)),
        list(order),
        rotation=60,
        ha="right",
        fontsize=plot_settings.font_sizes["small"],
    )
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.2, zorder=0)


def _draw_cterm_panel(ax: Axes, values: dict[str, float], y_max: float) -> None:
    ax.bar(
        range(len(_AA_ORDER)),
        [values.get(residue, 0.0) for residue in _AA_ORDER],
        color=_ENRICH_COLOR,
        width=0.8,
        zorder=2,
    )
    ax.set_xticks(range(len(_AA_ORDER)), list(_AA_ORDER), fontsize=plot_settings.font_sizes["small"])
    ax.set_ylim(0, y_max)
    ax.grid(axis="y", alpha=0.2, zorder=0)


def plot_five_species_summary(
    direct: pd.DataFrame,
    table: pd.DataFrame,
    digest: pd.DataFrame,
    dataset: str,
    species_order: Sequence[str],
) -> list[Figure]:
    """Plot the per-species benchmark and digest summary for a cross-species cell.

    Columns are species in configured order. The two stacks are exported apart
    because one figure carrying all seven rows stands 237 mm tall, past the
    170 mm ceiling: the metric stack holds the five benchmark metrics as model
    point-and-interval bars, and the digest stack holds the PTM breakdown and
    the C-terminal residue distribution that fingerprints the protease.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated direct bootstrap summaries.
    table : pandas.DataFrame
        Completeness-aware benchmark table.
    digest : pandas.DataFrame
        Long-format per-species PTM and C-terminal digest profile.
    dataset : str
        Dataset cell to summarise.
    species_order : collections.abc.Sequence[str]
        Species displayed left to right.

    Returns
    -------
    list[matplotlib.figure.Figure]
        The metric stack, then the digest-characterisation stack.
    """
    species = list(species_order)
    return [
        _plot_metric_stack(direct, table, dataset, species),
        _plot_digest_stack(digest, dataset, species),
    ]


def _plot_metric_stack(
    direct: pd.DataFrame,
    table: pd.DataFrame,
    dataset: str,
    species: Sequence[str],
) -> Figure:
    metrics = list(RACE_METRICS)
    width = plot_settings.preset_sizes["double"] / 25.4
    fig, axm = create_figure(
        nrows=len(metrics),
        ncols=len(species),
        figsize=(width, _METRIC_ROW_IN * len(metrics) + _STACK_MARGIN_IN),
    )
    axes = [[axm.next() for _ in species] for _ in metrics]

    represented_statuses: set[str] = set()
    drawn_models: set[str] = set()
    for row, metric in enumerate(metrics):
        models, statuses, intervals = _lookups(direct, table, dataset, metric)
        drawn_models.update(models)
        for col, species_name in enumerate(species):
            ax = axes[row][col]
            represented_statuses.update(_draw_bar_panel(ax, species_name, models, statuses, intervals))
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)
            ax.tick_params(axis="y", labelleft=False)
            if col == 0:
                ax.set_ylabel(_metric_panel_label(metric))
            if row == 0:
                ax.set_title(
                    _species_panel_label(species_name), fontsize=plot_settings.font_sizes["small"], style="italic"
                )

    fig.suptitle(_label(dataset).replace("\n", " · "))
    if drawn_models:
        add_shared_model_legend(fig, drawn_models, ncol=max(1, min(6, len(drawn_models))))
    if represented_statuses:
        add_status_legend(fig, represented_statuses, loc="outside upper right")
    return fig


def _plot_digest_stack(digest: pd.DataFrame, dataset: str, species: Sequence[str]) -> Figure:
    ptm_order = [
        name
        for name in (*(mod for mod, _ in MOD_DELTAS), OTHER)
        if (digest["kind"].eq("ptm") & digest["label"].eq(name)).any()
    ]
    cterm_values = digest.loc[digest["kind"].eq("cterm"), "fraction"]
    cterm_max = float(cterm_values.max()) if not cterm_values.empty and cterm_values.max() > 0 else 1.0

    width = plot_settings.preset_sizes["double"] / 25.4
    fig, axm = create_figure(
        nrows=2,
        ncols=len(species),
        figsize=(width, _DIGEST_ROW_IN * 2 + _STACK_MARGIN_IN),
    )
    ptm_row = [axm.next() for _ in species]
    cterm_row = [axm.next() for _ in species]

    for col, species_name in enumerate(species):
        _draw_ptm_panel(ptm_row[col], _digest_series(digest, species_name, "ptm"), ptm_order)
        _draw_cterm_panel(cterm_row[col], _digest_series(digest, species_name, "cterm"), cterm_max)
        ptm_row[col].set_title(
            _species_panel_label(species_name), fontsize=plot_settings.font_sizes["small"], style="italic"
        )
        if col == 0:
            ptm_row[col].set_ylabel("PTM\nfraction")
            cterm_row[col].set_ylabel("C-term\nfraction")
        else:
            ptm_row[col].tick_params(axis="y", labelleft=False)
            cterm_row[col].tick_params(axis="y", labelleft=False)

    fig.suptitle(_label(dataset).replace("\n", " · "))
    return fig


def regime_of(digest: pd.DataFrame, species: str) -> str:
    """Classify one species as phospho, non-tryptic, or tryptic.

    Parameters
    ----------
    digest : pandas.DataFrame
        Per-species PTM and C-terminal digest profile.
    species : str
        Normalized species name to classify.

    Returns
    -------
    str
        Acquisition regime label.
    """
    cterm = _digest_series(digest, species, "cterm")
    ptm = _digest_series(digest, species, "ptm")
    if ptm.get("Phospho", 0.0) >= 0.5:
        return "phospho"
    if cterm.get("K", 0.0) + cterm.get("R", 0.0) < 0.5:
        return "non-tryptic"
    return "tryptic"


def regime_columns(digest: pd.DataFrame, species_order: Sequence[str]) -> list[tuple[str, list[str], bool]]:
    """Group non-tryptic species while retaining other species as columns.

    Parameters
    ----------
    digest : pandas.DataFrame
        Digest-profile rows used to classify each species' acquisition regime.
    species_order : collections.abc.Sequence[str]
        Species in the desired display order.

    Returns
    -------
    list[tuple[str, list[str], bool]]
        Display label, represented species, and whether the column is a single
        species rather than the pooled non-tryptic group.
    """

    # Column titles name the digest regime, not just the species, so a reader does not
    # have to know that N. crassa is the phospho-enriched cell. Wording matches the
    # manuscript: non-tryptic / tryptic and phospho-enriched / tryptic without enrichment.
    def _binomial(key: str) -> str:
        """``chromera_velia`` -> ``C. velia``; the manuscript's abbreviated form."""
        parts = [part for part in key.replace("-", "_").split("_") if part]
        if len(parts) < 2:
            return parts[0].capitalize() if parts else key
        genus, *rest = parts
        return f"{genus[0].upper()}. {' '.join(rest)}"

    non_tryptic = [species for species in species_order if regime_of(digest, species) == "non-tryptic"]
    columns: list[tuple[str, list[str], bool]] = []
    if non_tryptic:
        members = ", ".join(_binomial(name) for name in non_tryptic)
        columns.append((f"Non-tryptic\n({members})", non_tryptic, False))
    for species in species_order:
        regime = regime_of(digest, species)
        if regime == "non-tryptic":
            continue
        descriptor = "Tryptic, phospho-enriched" if regime == "phospho" else "Tryptic, no enrichment"
        columns.append((f"{descriptor}\n({_binomial(species)})", [species], True))
    return columns


def regime_column_key(group_species: Sequence[str], *, is_species: bool) -> str:
    """Return the bootstrap-bundle key identifying one regime column.

    Single-species columns are keyed by their species; the pooled non-tryptic
    column is keyed by :data:`POOLED_REGIME`, which is also the ``species``
    field written by ``bootstrap_pooled_group``.
    """
    return group_species[0] if is_species else POOLED_REGIME


def _pooled_series(digest: pd.DataFrame, group_species: Sequence[str], kind: str) -> dict[str, float]:
    rows = digest[digest["species"].isin(group_species) & digest["kind"].eq(kind)]
    if rows.empty:
        return {}
    total = float(rows.groupby("species")["n_peptides"].first().sum())
    if total <= 0:
        return {}
    counts = rows.groupby("label")["count"].sum()
    return {str(label): float(value) / total for label, value in counts.items()}


def _regime_intervals(
    column: tuple[str, Sequence[str], bool],
    models: Sequence[str],
    statuses: _StatusLookup,
    intervals: _IntervalLookup,
    pooled: _IntervalLookup,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, str]]:
    """Resolve one interval per model for a regime column, plus its fallback status.

    A single-species column reads that species' direct interval; a regime column
    reads the spectrum-pooled interval computed over the concatenated species.
    """
    _label_unused, group_species, is_species = column
    key = regime_column_key(group_species, is_species=is_species)
    source = intervals if is_species else pooled
    resolved: dict[str, tuple[float, float, float]] = {}
    fallbacks: dict[str, str] = {}
    for model in models:
        member_states = {_availability(species, model, statuses, intervals)[0] for species in group_species}
        if member_states == {"not_evaluated"}:
            fallbacks[model] = "not_evaluated"
            continue
        interval = source.get((key, model))
        if interval is not None:
            resolved[model] = interval
            continue
        fallbacks[model] = "not_applicable" if member_states == {"not_applicable"} else "missing"
    return resolved, fallbacks


def _regime_bar_panel(
    ax: Axes,
    models: Sequence[str],
    resolved: Mapping[str, tuple[float, float, float]],
    fallbacks: Mapping[str, str],
) -> set[str]:
    represented: set[str] = set()
    points: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    positions: list[int] = []
    for position, model in enumerate(models):
        interval = resolved.get(model)
        if interval is None:
            status = fallbacks.get(model, "missing")
            draw_missing_mark(ax, position, _UNAVAILABLE_ANNOTATION_Y, status)
            represented.add(status)
            continue
        point, low, high = interval
        if not np.isfinite([low, high]).all():
            ax.text(
                position,
                _UNAVAILABLE_ANNOTATION_Y,
                "CI N/A",
                ha="center",
                va="top",
                rotation=90,
                rotation_mode="anchor",
                fontsize=plot_settings.font_sizes["small"],
            )
        ax.bar(
            position,
            point,
            bottom=0,
            color=BASELINE_COLORS.get(model, plot_settings.na_color),
            width=0.7,
            zorder=2,
        )
        if REGIME_BAR_VALUE_LABELS:
            # Bars are vertical, so the value sits just above the upper CI cap. Near the
            # ceiling there is no room, so the label drops inside the bar instead of
            # overflowing the axes.
            outside = (high if np.isfinite(high) else point) + 0.03
            flip = outside > 0.99
            ax.text(
                position,
                point - 0.03 if flip else outside,
                f"{point:.2f}".lstrip("0") or "0",
                ha="center",
                va="top" if flip else "bottom",
                fontsize=plot_settings.font_sizes["small"],
                color="white" if flip else "#2e3440",
                rotation=90,
                zorder=4,
            )
        points.append(point)
        lows.append(low)
        highs.append(high)
        positions.append(position)

    if points:
        midpoint = (np.asarray(lows) + np.asarray(highs)) / 2
        errors = (np.asarray(highs) - np.asarray(lows)) / 2
        ax.errorbar(
            positions,
            midpoint,
            yerr=errors,
            fmt="none",
            ecolor="#2e3440",
            # The project line scale, not a hardcoded 0.7: at 0.7 the whiskers were four
            # times the weight of every line in the curve atlas beside them.
            elinewidth=plot_settings.linewidths["medium"],
            capsize=2,
            capthick=plot_settings.linewidths["medium"],
            zorder=3,
        )
    ax.set_ylim(0, 1)
    # Name the models here, not at the call site: this panel ships standalone as well as
    # inside the composite, and setting only the ticks left the standalone version reading
    # 0, 1, 2. The composite suppresses the labels on every row but its last.
    ax.set_xticks(
        range(len(models)),
        [DISPLAY_LABELS.get(model, model) for model in models],
        rotation=60,
        ha="right",
        rotation_mode="anchor",
        fontsize=plot_settings.font_sizes["small"],
    )
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.grid(axis="y", alpha=0.2, zorder=0)
    return represented


def _draw_cterm_stacked_bar(ax: Axes, pooled: dict[str, float]) -> None:
    palette = colormaps["tab20"]
    left = 0.0
    for index, residue in enumerate(_AA_ORDER):
        fraction = pooled.get(residue, 0.0)
        if fraction <= 0:
            continue
        ax.barh(0, fraction, left=left, color=palette(index % palette.N), height=0.7, zorder=2)
        if fraction >= 0.08:
            ax.text(
                left + fraction / 2, 0, residue, ha="center", va="center", fontsize=plot_settings.font_sizes["small"]
            )
        left += fraction
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_mod_percent_bar(ax: Axes, pooled: dict[str, float]) -> None:
    modified = max(0.0, 1.0 - pooled.get("Unmodified", 0.0))
    ax.barh(0, modified, color=_ENRICH_COLOR, height=0.7, zorder=2)
    inside = modified >= 0.85
    ax.text(
        modified - 0.03 if inside else modified + 0.03,
        0,
        f"{modified:.0%}",
        ha="right" if inside else "left",
        va="center",
        fontsize=plot_settings.font_sizes["small"],
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_five_species_regime_summary(  # noqa: PLR0913 - direct and pooled evidence are separate inputs
    direct: pd.DataFrame,
    pooled: pd.DataFrame,
    table: pd.DataFrame,
    digest: pd.DataFrame,
    dataset: str,
    species_order: Sequence[str],
) -> list[Figure]:
    """Plot a compact digest-regime summary with non-tryptic species pooled.

    A denser companion to :func:`plot_five_species_summary`: columns collapse the
    species into digest regimes (all non-tryptic species pooled into one column,
    plus one column per phospho-rich / tryptic species). Every metric row shows
    per-model bars with two-sided 95% spectrum-bootstrap percentile intervals: a
    single-species column uses its direct interval, and the pooled column uses a
    spectrum-pooled bootstrap over the concatenated species, so each species
    contributes in proportion to its spectrum count. The two lower rows compress
    the characterisation into a single stacked C-terminal residue bar and a
    single "% modified" bar per column.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated per-species bootstrap summaries.
    pooled : pandas.DataFrame
        Validated spectrum-pooled bootstrap summaries whose ``species`` field
        carries the regime key from :func:`regime_column_key`.
    table : pandas.DataFrame
        Completeness-aware benchmark table.
    digest : pandas.DataFrame
        Long-format per-species PTM and C-terminal digest profile.
    dataset : str
        Dataset cell to summarise.
    species_order : collections.abc.Sequence[str]
        Species considered, grouped into regime columns.

    Returns
    -------
    list[matplotlib.figure.Figure]
        The regime-column metric stack, then the C-terminal and modification
        stack. They ship apart because one figure of both stands 195 mm tall.
    """
    columns = regime_columns(digest, list(species_order))
    return [
        _plot_regime_metric_stack(direct, pooled, table, dataset, columns),
        _plot_regime_digest_stack(digest, dataset, columns),
    ]


def _plot_regime_metric_stack(
    direct: pd.DataFrame,
    pooled: pd.DataFrame,
    table: pd.DataFrame,
    dataset: str,
    columns: Sequence[tuple[str, Sequence[str], bool]],
) -> Figure:
    metrics = list(RACE_METRICS)
    # Same geometry as the curve atlases: a regime bar cell and a regime curve cell are
    # then the same box, so the two figures tile when stacked. Sizing this from a fixed
    # row height instead made a three-column bar stack 241 pt tall against the 151 pt
    # curve figure it sits under.
    width, height = atlas_figsize(len(metrics), len(columns))
    height = min(height, plot_settings.max_figure_height_mm / 25.4)
    fig, axm = create_figure(nrows=len(metrics), ncols=len(columns), figsize=(width, height))
    axes = [[axm.next() for _ in columns] for _ in metrics]

    represented: set[str] = set()
    for row, metric in enumerate(metrics):
        models, statuses, intervals = _lookups(direct, table, dataset, metric)
        pooled_intervals = _intervals_from(pooled, dataset, metric)
        for col, column in enumerate(columns):
            col_label, group, is_species = column
            ax = axes[row][col]
            resolved, fallbacks = _regime_intervals(column, models, statuses, intervals, pooled_intervals)
            represented.update(_regime_bar_panel(ax, models, resolved, fallbacks))
            ax.set_xlabel("")
            if row == len(metrics) - 1:
                # 60 degrees, not 45: twelve names across an 80 pt cell give 6.7 pt of
                # spacing, and at 45 degrees a 5 pt label needs 8.2 pt of it to clear its
                # neighbour. Steeper buys the clearance without widening the cell further.
                ax.set_xticklabels(
                    [DISPLAY_LABELS.get(model, model) for model in models],
                    rotation=60,
                    ha="right",
                    rotation_mode="anchor",
                    fontsize=plot_settings.font_sizes["small"],
                )
            else:
                ax.tick_params(axis="x", labelbottom=False)
            if col == 0:
                ax.set_ylabel(_metric_panel_label(metric))
            else:
                ax.tick_params(axis="y", labelleft=False)
            if row == 0:
                # One title rule for both column kinds, so a single-species column names
                # its digest regime instead of only its species.
                ax.set_title(_regime_column_title(column), fontsize=plot_settings.font_sizes["small"])

    # No suptitle and no legend: the dataset is named in the caption and the model key
    # ships as its own panel, so the composite carries no text a compositor has to delete.
    # The model names stay -- they are the x axis, not a duplicate of the key.
    if represented:
        add_status_legend(fig, represented, loc="outside upper right")
    # Only row 0 is titled here, so the rows close up to the floor instead of reserving a
    # title's worth of gap the way the per-cell-titled atlases have to.
    fig.set_size_inches(
        *atlas_figsize(len(metrics), len(columns), extra_bottom_pt=_REGIME_NAME_BAND_PT, ygap_pt=ATLAS_MIN_YGAP_PT)
    )
    fig.canvas.draw()
    pin_atlas_grid(
        fig,
        [ax for row in axes for ax in row],
        len(metrics),
        len(columns),
        extra_bottom_pt=_REGIME_NAME_BAND_PT,
        ygap_pt=ATLAS_MIN_YGAP_PT,
    )
    return fig


def _plot_regime_digest_stack(
    digest: pd.DataFrame,
    dataset: str,
    columns: Sequence[tuple[str, Sequence[str], bool]],
) -> Figure:
    width = plot_settings.preset_sizes["double"] / 25.4
    fig, axm = create_figure(
        nrows=2,
        ncols=len(columns),
        figsize=(width, _REGIME_DIGEST_ROW_IN * 2 + _STACK_MARGIN_IN),
    )
    cterm_row = [axm.next() for _ in columns]
    mod_row = [axm.next() for _ in columns]

    for col, column in enumerate(columns):
        col_label, group, is_species = column
        _draw_cterm_stacked_bar(cterm_row[col], _pooled_series(digest, group, "cterm"))
        _draw_mod_percent_bar(mod_row[col], _pooled_series(digest, group, "ptm"))
        if is_species:
            cterm_row[col].set_title(
                _species_panel_label(group[0]), fontsize=plot_settings.font_sizes["small"], style="italic"
            )
        else:
            cterm_row[col].set_title(col_label, fontsize=plot_settings.font_sizes["small"])
        if col == 0:
            cterm_row[col].set_ylabel("C-term")
            mod_row[col].set_ylabel("Modified")

    fig.suptitle(_label(dataset).replace("\n", " · "))
    return fig


def _regime_column_title(column: tuple[str, Sequence[str], bool]) -> str:
    """Two-line column title: the digest regime, then its species in italics."""
    label, _group, _is_species = column
    head, _, members = label.partition("\n")
    return f"{head}\n{_italic(members.strip('()'))}" if members else head


def _standalone_panel(aspect: float) -> tuple[Figure, Axes]:
    """Open a single-axes figure whose axes box matches a composite panel.

    Shares BAR_WIDTH_PRESET with the standalone model-bar panels so the regime-grouped
    panels tile with them at exactly the same width. Falls back to the historical
    "single" preset when BAR_WIDTH_PRESET is None.
    """
    width = _bar_width_in() or plot_settings.preset_sizes["single"] / 25.4
    fig, axm = create_figure(figsize=(width, width))
    ax = axm.next()
    ax.set_box_aspect(aspect)
    return fig, ax


def _trim_standalone(fig: Figure) -> Figure:
    """Compact the authored canvas while keeping content inside the fixed page."""
    layout = fig.get_layout_engine()
    if layout is None:
        raise ValueError("standalone panel requires an active layout engine")
    layout.set(w_pad=1 / 72, h_pad=1 / 72)
    target = 0.95
    for _ in range(12):
        fig.canvas.draw()
        content = fig.get_tightbbox(fig.canvas.get_renderer())
        width, height = (float(value) for value in fig.get_size_inches())
        fraction = content.height / height
        if fraction >= target - 0.001:
            break
        fig.set_size_inches(width, height * fraction / target)
    fig.canvas.draw()
    content = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = (float(value) for value in fig.get_size_inches())
    tolerance = 0.5 / plot_settings.resolution["dpi"]
    fractions = content.width / width, content.height / height
    if (
        min(fractions) < 0.92
        or content.x0 < -tolerance
        or content.y0 < -tolerance
        or content.x1 > width + tolerance
        or content.y1 > height + tolerance
    ):
        raise ValueError(f"standalone panel does not fill its canvas without overflow: {fractions}")
    fig.set_layout_engine(None)
    return fig


def plot_regime_metric_panel(  # noqa: PLR0913 - one panel is identified by every axis it spans
    direct: pd.DataFrame,
    pooled: pd.DataFrame,
    table: pd.DataFrame,
    dataset: str,
    column: tuple[str, Sequence[str], bool],
    metric: str,
) -> Figure:
    """Plot one digest-regime column of one metric as a standalone labelled figure.

    The same bars and two-sided 95% percentile intervals as the matching cell of
    :func:`plot_five_species_regime_summary`, but with the model names kept on
    the y axis and the axes box held at :data:`REGIME_PANEL_ASPECT` so separate
    panels stack without rescaling.

    Parameters
    ----------
    direct : pandas.DataFrame
        Validated per-species bootstrap summaries.
    pooled : pandas.DataFrame
        Validated spectrum-pooled regime bootstrap summaries.
    table : pandas.DataFrame
        Completeness-aware benchmark table.
    dataset : str
        Dataset cell to summarise.
    column : tuple[str, collections.abc.Sequence[str], bool]
        One ``(label, species, is_species)`` column from :func:`regime_columns`.
    metric : str
        Benchmark metric drawn on the y axis.

    Returns
    -------
    matplotlib.figure.Figure
        Single-axes panel with model columns, status marks, and a shared 0-1 axis.
    """
    models, statuses, intervals = _lookups(direct, table, dataset, metric)
    resolved, fallbacks = _regime_intervals(
        column, models, statuses, intervals, _intervals_from(pooled, dataset, metric)
    )
    fig, ax = _standalone_panel(REGIME_PANEL_ASPECT)
    represented = _regime_bar_panel(ax, models, resolved, fallbacks)
    # The bars run vertically, so the metric is the y axis and the models are the x axis;
    # _regime_bar_panel already names them.
    ax.set_ylabel(_label(metric))
    ax.set_title(_regime_column_title(column), fontsize=plot_settings.font_sizes["small"])
    if represented:
        add_status_legend(fig, represented)
    return _trim_standalone(fig)


def plot_regime_digest_panel(
    digest: pd.DataFrame,
    column: tuple[str, Sequence[str], bool],
    kind: Literal["cterm", "ptm"],
) -> Figure:
    """Plot one digest-regime column's C-terminal or modified-fraction bar alone.

    Parameters
    ----------
    digest : pandas.DataFrame
        Long-format per-species PTM and C-terminal digest profile.
    column : tuple[str, collections.abc.Sequence[str], bool]
        One ``(label, species, is_species)`` column from :func:`regime_columns`.
    kind : {"cterm", "ptm"}
        ``cterm`` draws the stacked C-terminal residue bar; ``ptm`` draws the
        single modified-fraction bar.

    Returns
    -------
    matplotlib.figure.Figure
        Single-axes panel matching the composite's short digest rows.
    """
    _label_unused, group, _is_species = column
    fig, ax = _standalone_panel(REGIME_PANEL_ASPECT * REGIME_DIGEST_ROW_RATIO)
    series = _pooled_series(digest, group, kind)
    if kind == "cterm":
        _draw_cterm_stacked_bar(ax, series)
        ax.set_ylabel("C-term")
    else:
        _draw_mod_percent_bar(ax, series)
        ax.set_ylabel("Modified")
    ax.set_title(_regime_column_title(column), fontsize=plot_settings.font_sizes["small"])
    return _trim_standalone(fig)
