"""Publication figure builders for the de novo benchmark suite."""

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from experiments.benchmark.plotting import (
    DISPLAY_LABELS,
    add_shared_model_legend,
    atlas_figsize,
    ordered_models,
    pin_atlas_grid,
)
from experiments.benchmark.pr_reporting import (
    pr_curve,
    precision_band,
    precision_coverage_curve,
)

# Atlas geometry lives in plotting.ATLAS_CELL_PT / atlas_figsize / pin_atlas_grid, shared
# between species and regime panels. ATLAS_COLUMNS chooses the number of cells per row.
ATLAS_COLUMNS = 3
ATLAS_MAX_ROWS = 3


def _label(value: str) -> str:
    return DISPLAY_LABELS.get(value, value.replace("_", " "))


def _curve_from_frame(
    frame: pd.DataFrame,
    x_metric: Literal["recall", "coverage"],
) -> tuple[np.ndarray, np.ndarray]:
    if {x_metric, "precision"}.issubset(frame.columns):
        x_values = frame[x_metric].to_numpy(dtype=float)
        precision = frame["precision"].to_numpy(dtype=float)
        if not (np.isfinite(x_values) & np.isfinite(precision)).any():
            return np.array([]), np.array([])
        return x_values, precision

    required = {"is_correct", "score", "emitted"}
    if not required.issubset(frame.columns):
        missing = sorted(required.difference(frame.columns))
        raise ValueError(f"Precision curve frame is missing required columns: {', '.join(missing)}")
    total = int(frame.attrs.get("n_total", len(frame)))
    if x_metric == "recall":
        x_values, precision, _ = pr_curve(frame, total=total)
    else:
        x_values, precision, _ = precision_coverage_curve(frame, total=total)
    return x_values, precision


def _validated_pr_total(cell: str, frames: Mapping[str, pd.DataFrame]) -> int | None:
    totals = {int(frame.attrs["n_total"]) for frame in frames.values() if frame.attrs.get("n_total") is not None}
    if len(totals) > 1:
        raise ValueError(f"{cell}: precision-recall curves have inconsistent spectrum counts: {sorted(totals)}")
    return next(iter(totals)) if totals else None


def _origin_anchored_curve(
    frame: pd.DataFrame,
    x_metric: Literal["recall", "coverage"],
) -> tuple[np.ndarray, np.ndarray]:
    x_values, precision = _curve_from_frame(frame, x_metric)
    finite_indices = np.flatnonzero(np.isfinite(x_values) & np.isfinite(precision))
    if not finite_indices.size:
        return x_values, precision

    first, last = finite_indices[[0, -1]]
    if x_values[first] <= x_values[last]:
        if x_values[first] != 0 or precision[first] != 1:
            return np.concatenate(([0.0], x_values)), np.concatenate(([1.0], precision))
    elif x_values[last] != 0 or precision[last] != 1:
        return np.concatenate((x_values, [0.0])), np.concatenate((precision, [1.0]))
    return x_values, precision


def _origin_anchored_band(
    frame: pd.DataFrame,
    x_metric: Literal["recall", "coverage"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    band = precision_band(frame, x_metric)
    if band is None:
        return None
    x_values, low, high = band
    finite_indices = np.flatnonzero(np.isfinite(x_values) & np.isfinite(low) & np.isfinite(high))
    if not finite_indices.size:
        return None

    first, last = finite_indices[[0, -1]]
    if x_values[first] <= x_values[last]:
        return (
            np.concatenate(([0.0], x_values)),
            np.concatenate(([1.0], low)),
            np.concatenate(([1.0], high)),
        )
    return (
        np.concatenate((x_values, [0.0])),
        np.concatenate((low, [1.0])),
        np.concatenate((high, [1.0])),
    )


def _draw_precision_cell(
    ax: Axes,
    frames: Mapping[str, pd.DataFrame],
    x_metric: Literal["recall", "coverage"],
) -> tuple[set[str], float]:
    drawn_models: set[str] = set()
    max_x = 0.0
    for model in ordered_models(frames):
        x_values, precision = _origin_anchored_curve(frames[model], x_metric)
        finite_x = x_values[np.isfinite(x_values) & np.isfinite(precision)]
        if not finite_x.size:
            continue
        is_alphanovo = model == "AlphaNovo"
        color = BASELINE_COLORS[model]
        band = _origin_anchored_band(frames[model], x_metric)
        if band is not None:
            band_x, band_low, band_high = band
            ax.fill_between(
                band_x,
                band_low,
                band_high,
                color=color,
                alpha=0.12,
                linewidth=0,
                zorder=2,
            )
        ax.plot(
            x_values,
            precision,
            color=color,
            linestyle="-",
            marker="None",
            linewidth=plot_settings.linewidths["emphasis" if is_alphanovo else "large"],
            zorder=4 if is_alphanovo else 3,
        )
        drawn_models.add(model)
        max_x = max(max_x, float(finite_x.max()))
    return drawn_models, max_x


def _scientific_species_label(species: str) -> str:
    words = species.replace("-", "_").split("_")
    if len(words) < 2:
        return _label(species)
    abbreviated = r"\ ".join((f"{words[0][0].upper()}.", *words[1:]))
    return rf"$\it{{{abbreviated}}}$"


def _species_panel_order(
    species_order: Sequence[str],
    species_groups: Sequence[tuple[str, Sequence[str]]] | None,
) -> list[tuple[str | None, str]]:
    ordered = list(species_order)
    if len(ordered) != len(set(ordered)):
        raise ValueError("species_order contains duplicate species")
    if species_groups is None:
        return [(None, species) for species in ordered]

    panels: list[tuple[str | None, str]] = [
        (label, species) for label, species_group in species_groups for species in species_group
    ]
    grouped_species = [species for _, species in panels]
    if len(grouped_species) != len(set(grouped_species)) or set(grouped_species) != set(ordered):
        raise ValueError("species_groups must partition species_order exactly once")
    return panels


def _plot_precision_atlas(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    panels: Sequence[tuple[str, str]],
    x_metric: Literal["recall", "coverage"],
    scope_label: str,
) -> list[Figure]:
    if not panels:
        raise ValueError("precision atlas must contain at least one panel")
    panel_keys = [key for key, _ in panels]
    if len(panel_keys) != len(set(panel_keys)):
        raise ValueError("precision atlas panel keys must be unique")

    missing = [key for key in panel_keys if key not in frames or not frames[key]]
    if missing:
        raise ValueError(f"{dataset}: no precision curves for panels: {missing}")

    ncols = min(ATLAS_COLUMNS, len(panels))
    per_stack = ncols * ATLAS_MAX_ROWS
    stacks = [panels[start : start + per_stack] for start in range(0, len(panels), per_stack)]
    return [_plot_atlas_stack(frames, dataset, stack, x_metric, scope_label, ncols) for stack in stacks]


def _plot_atlas_stack(  # noqa: PLR0913 - one stack needs every axis of its parent atlas
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    panels: Sequence[tuple[str, str]],
    x_metric: Literal["recall", "coverage"],
    scope_label: str,
    ncols: int,
) -> Figure:
    nrows = (len(panels) + ncols - 1) // ncols
    drawn_models = ordered_models({model for key, _title in panels for model in frames[key]})
    legend_columns = min(3, len(drawn_models))
    legend_rows = (len(drawn_models) + legend_columns - 1) // legend_columns
    fig, axm = create_figure(
        nrows=nrows,
        ncols=ncols,
        figsize=atlas_figsize(nrows, ncols, legend_rows=legend_rows),
        subplots_kwargs={"sharex": True, "sharey": True},
    )
    axes = [axm.next() for _ in range(nrows * ncols)]

    for index, ((key, title), ax) in enumerate(zip(panels, axes, strict=False)):
        panel_frames = frames[key]
        total = _validated_pr_total(f"{dataset}/{key}", panel_frames)
        _draw_precision_cell(ax, panel_frames, x_metric)

        title_lines = [title]
        if total is not None:
            title_lines.append(f"$N$ = {total:,} spectra")
        ax.set_title("\n".join(title_lines))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        if index // ncols == nrows - 1:
            ax.set_xlabel(_label("pep_recall") if x_metric == "recall" else _label("coverage"))
        if index % ncols == 0:
            ax.set_ylabel(_label("pep_precision"))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        if index // ncols == nrows - 1:
            endpoint_label = ax.get_xticklabels()[-1]
            if index % ncols < ncols - 1:
                endpoint_label.set_visible(False)
            else:
                endpoint_label.set_horizontalalignment("right")
        ax.grid(alpha=0.2)

    for ax in axes[len(panels) :]:
        ax.set_visible(False)

    legend = add_shared_model_legend(fig, drawn_models, ncol=legend_columns)
    fig.set_size_inches(*atlas_figsize(nrows, ncols, legend_rows=legend_rows))
    fig.canvas.draw()
    pin_atlas_grid(
        fig,
        axes,
        nrows,
        ncols,
        legend=legend,
    )
    return fig


def _plot_species_precision_panel(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    species_order: Sequence[str],
    x_metric: Literal["recall", "coverage"],
    species_groups: Sequence[tuple[str, Sequence[str]]] | None,
) -> list[Figure]:
    panels = []
    for regime, species in _species_panel_order(species_order, species_groups):
        title = _scientific_species_label(species)
        if regime is not None:
            title = f"{regime}\n{title}"
        panels.append((species, title))
    return _plot_precision_atlas(frames, dataset, panels, x_metric, "Species")


def plot_species_precision_recall_panel(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    species_order: Sequence[str],
    species_groups: Sequence[tuple[str, Sequence[str]]] | None = None,
) -> list[Figure]:
    """Plot species-specific peptide precision-recall curves.

    Parameters
    ----------
    frames : mapping
        Species-to-model mappings of validated curve frames.
    dataset : str
        Benchmark dataset represented by the figure.
    species_order : sequence of str
        Species to show in stable display order.
    species_groups : sequence of tuple, optional
        Group label and species members. Groups must partition
        ``species_order`` exactly once.

    Returns
    -------
    list[matplotlib.figure.Figure]
        One three-by-three atlas for nine species; smaller sets use the same grid.
    """
    return _plot_species_precision_panel(frames, dataset, species_order, "recall", species_groups)


def plot_species_precision_coverage_panel(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    species_order: Sequence[str],
    species_groups: Sequence[tuple[str, Sequence[str]]] | None = None,
) -> list[Figure]:
    """Plot species-specific peptide precision against spectrum coverage.

    Parameters
    ----------
    frames : mapping
        Species-to-model mappings of validated curve frames.
    dataset : str
        Benchmark dataset represented by the figure.
    species_order : sequence of str
        Species to show in stable display order.
    species_groups : sequence of tuple, optional
        Group label and species members. Groups must partition
        ``species_order`` exactly once.

    Returns
    -------
    list[matplotlib.figure.Figure]
        One three-by-three atlas for nine species; smaller sets use the same grid.
    """
    return _plot_species_precision_panel(frames, dataset, species_order, "coverage", species_groups)


def _plot_regime_precision_panel(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    regime_groups: Sequence[tuple[str, Sequence[str]]],
    x_metric: Literal["recall", "coverage"],
) -> list[Figure]:
    panels = []
    for label, species in regime_groups:
        if not species:
            raise ValueError(f"{label}: digest regime has no species")
        detail = _scientific_species_label(species[0]) if len(species) == 1 else f"({len(species)} species)"
        panels.append((label, f"{label}\n{detail}"))
    return _plot_precision_atlas(frames, dataset, panels, x_metric, "Digest-regime")


def plot_regime_precision_recall_panel(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    regime_groups: Sequence[tuple[str, Sequence[str]]],
) -> list[Figure]:
    """Plot pooled digest-regime peptide precision-recall curves.

    Parameters
    ----------
    frames : mapping
        Regime-to-model mappings of validated pooled curve frames.
    dataset : str
        Benchmark dataset represented by the figure.
    regime_groups : sequence of tuple
        Ordered regime labels and their member species.

    Returns
    -------
    list[matplotlib.figure.Figure]
        Pooled regime panels on shared zero-to-one percentage axes.
    """
    return _plot_regime_precision_panel(frames, dataset, regime_groups, "recall")


def plot_regime_precision_coverage_panel(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    dataset: str,
    regime_groups: Sequence[tuple[str, Sequence[str]]],
) -> list[Figure]:
    """Plot pooled digest-regime peptide precision against spectrum coverage.

    Parameters
    ----------
    frames : mapping
        Regime-to-model mappings of validated pooled curve frames.
    dataset : str
        Benchmark dataset represented by the figure.
    regime_groups : sequence of tuple
        Ordered regime labels and their member species.

    Returns
    -------
    list[matplotlib.figure.Figure]
        Pooled regime panels on shared zero-to-one percentage axes.
    """
    return _plot_regime_precision_panel(frames, dataset, regime_groups, "coverage")
