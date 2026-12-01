"""Shared bar drawing and digest grouping for benchmark composites."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from experiments.benchmark.plotting import (
    DISPLAY_LABELS,
    draw_missing_mark,
    ordered_models,
)

POOLED_REGIME = "non_tryptic"

_UNAVAILABLE_ANNOTATION_Y = 0.78
# Print each bar's point estimate beside it in the regime panels. Off restores the
# bare-bar look; the interval caps still carry the uncertainty either way.
REGIME_BAR_VALUE_LABELS = True


_StatusLookup = Mapping[tuple[str, str], str]
_IntervalLookup = Mapping[tuple[str, str], tuple[float, float, float]]


def _label(value: str) -> str:
    return DISPLAY_LABELS.get(value, value.replace("_", " "))


def _italic(text: str) -> str:
    """Render a single-line label as mathtext italic (for species names)."""
    return "$\\mathit{" + text.replace(" ", r"\ ") + "}$"


def _metric_panel_label(metric: str) -> str:
    """Format a metric name as a single-line axis label.

    Keep rotated y-axis labels on one line to limit their horizontal width.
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
    interval = intervals.get((species, model))
    if interval is not None:
        return "observed", interval
    if status != "not_applicable":
        status = "missing"
    return status, None


def _digest_series(digest: pd.DataFrame, species: str, kind: str) -> dict[str, float]:
    rows = digest[digest["species"].eq(species) & digest["kind"].eq(kind)]
    return {str(label): float(fraction) for label, fraction in zip(rows["label"], rows["fraction"], strict=True)}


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


def _regime_intervals(
    column: tuple[str, Sequence[str], bool],
    models: Sequence[str],
    statuses: _StatusLookup,
    intervals: _IntervalLookup,
    pooled: _IntervalLookup,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, str]]:
    """Resolve one interval per model for a regime column, plus its fallback status.

    A single-species column reads that species' direct interval; a regime column
    reads the PSM-pooled interval computed over the concatenated species.
    """
    _label_unused, group_species, is_species = column
    key = regime_column_key(group_species, is_species=is_species)
    source = intervals if is_species else pooled
    resolved: dict[str, tuple[float, float, float]] = {}
    fallbacks: dict[str, str] = {}
    for model in models:
        member_states = {_availability(species, model, statuses, intervals)[0] for species in group_species}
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
            color=BASELINE_COLORS[model],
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
    # Composite callers suppress model labels on every row but the last.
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


def regime_groups(digest: pd.DataFrame, species_order: list[str]) -> list[tuple[str, list[str]]]:
    """Group species by digest regime under their display labels, in display order."""
    labels = {"non-tryptic": "Non-tryptic", "phospho": "Phospho-rich", "tryptic": "Tryptic"}
    groups: dict[str, list[str]] = {regime: [] for regime in labels}
    for species in species_order:
        groups[regime_of(digest, species)].append(species)
    return [(label, groups[regime]) for regime, label in labels.items() if groups[regime]]
