"""Publication figure builders for the de novo benchmark suite."""

from collections.abc import Mapping, Sequence
from typing import Literal, cast

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from experiments.benchmark.plotting import (
    DISPLAY_LABELS,
    HEADLINE_CELLS,
    PR_COMPARISON_CELLS,
    PR_COMPARISON_ROWS,
    add_shared_model_legend,
    add_status_legend,
    atlas_figsize,
    draw_missing_mark,
    ordered_models,
    pin_atlas_grid,
)
from experiments.benchmark.pr_reporting import (
    pr_curve,
    precision_band,
    precision_band_label,
    precision_coverage_curve,
)

_FIVE_DELEAKED = "five_deleaked"
_NEUTRAL_EDGE = "#7b818c"
_NEUTRAL_FILL = "#d8dee9"
# Atlas geometry lives in plotting.ATLAS_CELL_PT / atlas_figsize / pin_atlas_grid, shared
# with the regime bar stacks so one cell is the same box as the other. ATLAS_COLUMNS only
# chooses how many cells go in a row; the cell size itself is fixed.
ATLAS_COLUMNS = 3
ATLAS_MAX_ROWS = 3
# Width preset for the per-species "race" panels (race_<metric>_<cell>). These are not on
# the pinned cell grid: a race panel is one tall axes whose height tracks the species
# count, so it has no cell to match. Full width, because the model names sit on the y axis
# and the leader annotations on the right: at "0.5" the labels kept their point size while
# the canvas halved, and ran 5.9 pt off the left edge and 22.7 pt off the right.
RACE_WIDTH_PRESET = "1"
_RACE_ROW_HEIGHT_IN = 0.32
_RACE_FIXED_HEIGHT_IN = 2.0
_RACE_HEADER_LINE_HEIGHT_IN = 0.22
_TEST_SPECIES_CONTEXT_ORDER = (
    "n_crassa",
    "chromera_velia",
    "oryzias_latipes",
    "phaeodactylum_tricornutum",
)


def _label(value: str) -> str:
    return DISPLAY_LABELS.get(value, value.replace("_", " "))


def _italicize_yticks(ax: Axes) -> None:
    for tick in ax.get_yticklabels():
        tick.set_fontstyle("italic")


def _require_metric_columns(table: pd.DataFrame, metric: str) -> None:
    required = {"model", "dataset", "species", metric, f"status_{metric}"}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Benchmark table is missing required columns: {', '.join(missing)}")


def _summarize_metric(
    rows: pd.DataFrame,
    metric: str,
    *,
    require_complete: bool = False,
) -> tuple[float, str, int, int]:
    total = len(rows)
    if total == 0:
        return np.nan, "missing", 0, 0
    observed = rows[rows[f"status_{metric}"].eq("observed") & rows[metric].notna()]
    n_observed = len(observed)
    if n_observed and (not require_complete or n_observed == total):
        return float(observed[metric].mean()), "observed", n_observed, total
    if n_observed:
        return np.nan, "partial", n_observed, total
    statuses = rows[f"status_{metric}"]
    status = "not_applicable" if statuses.eq("not_applicable").all() else "missing"
    return np.nan, status, 0, total


def _model_mark_size(model: str) -> float:
    return 24 if model == "AlphaNovo" else 14


def _draw_recall_summary(  # noqa: PLR0913
    ax: Axes,
    *,
    value: float,
    status: str,
    observed: int,
    total: int,
    x: float,
    y: float,
    model: str,
) -> None:
    if status == "observed":
        ax.scatter(
            value,
            y,
            s=_model_mark_size(model),
            color=BASELINE_COLORS.get(model, plot_settings.na_color),
            edgecolor="black" if model == "AlphaNovo" else "none",
            linewidth=0.4,
            zorder=4 if model == "AlphaNovo" else 3,
        )
    elif status == "partial":
        ax.text(
            x,
            y,
            f"{observed}/{total}",
            ha="center",
            va="center",
            fontsize=plot_settings.font_sizes["small"],
            color=_NEUTRAL_EDGE,
        )
    else:
        draw_missing_mark(ax, x, y, status)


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

    required = {"is_correct", "score"}
    if not required.issubset(frame.columns):
        missing = sorted(required.difference(frame.columns))
        raise ValueError(f"Precision curve frame is missing required columns: {', '.join(missing)}")
    total = int(frame.attrs.get("n_total", len(frame)))
    if x_metric == "recall":
        x_values, precision, _ = pr_curve(frame, total=total)
    else:
        x_values, precision, _ = precision_coverage_curve(frame, total=total)
    return x_values, precision


def plot_benchmark_landscape(table: pd.DataFrame) -> Figure:
    """Plot observed peptide recall for the approved headline datasets.

    Parameters
    ----------
    table : pd.DataFrame
        Real-only benchmark table with ``pep_recall`` and
        ``status_pep_recall`` columns.

    Returns
    -------
    Figure
        Aligned dot panels with shared model rows and no cross-dataset
        aggregate.
    """
    metric = "pep_recall"
    _require_metric_columns(table, metric)
    headline = table[table["dataset"].isin(HEADLINE_CELLS)]
    models = ordered_models(headline["model"])
    width = plot_settings.preset_sizes["double"] / 25.4
    fig, axm = create_figure(
        nrows=1,
        ncols=len(HEADLINE_CELLS),
        figsize=(width, width * 2.57 / 7.0),
        subplots_kwargs={"sharex": True, "sharey": True},
    )
    axes = [axm.next() for _ in HEADLINE_CELLS]
    y_positions = np.arange(len(models))
    represented_statuses: set[str] = set()

    for ax, cell in zip(axes, HEADLINE_CELLS, strict=True):
        cell_rows = headline[headline["dataset"].eq(cell)]
        for y, model in zip(y_positions, models, strict=True):
            value, status, observed, total = _summarize_metric(
                cell_rows[cell_rows["model"].eq(model)],
                metric,
                require_complete=True,
            )
            _draw_recall_summary(
                ax,
                value=value,
                status=status,
                observed=observed,
                total=total,
                x=0.03,
                y=y,
                model=model,
            )
            if status != "observed":
                represented_statuses.add(status)
        ax.set_title(_label(cell))
        ax.set_xlim(0, 1)
        ax.set_xlabel(_label(metric))
        ax.set_yticks(y_positions, [_label(model) for model in models])
        ax.grid(axis="x", alpha=0.2)

    if models:
        axes[0].set_ylim(len(models) - 0.5, -0.5)
    axes[0].set_ylabel("Model")
    add_shared_model_legend(fig, models, ncol=6)
    if represented_statuses:
        add_status_legend(fig, represented_statuses, loc="outside upper right")
    return fig


def availability_header(
    table: pd.DataFrame,
    metric: str,
    cell: str,
) -> tuple[str, set[str]]:
    """Summarize metric availability outside a quantitative plotting area.

    Parameters
    ----------
    table : pd.DataFrame
        Benchmark table containing model, dataset, species, metric, and metric
        status columns.
    metric : str
        Metric whose coverage is summarized.
    cell : str
        Dataset cell to summarize.

    Returns
    -------
    tuple[str, set[str]]
        Header text for partial, missing, policy-excluded, and structurally
        unavailable models, plus the models with at least one observed species
        value.
    """
    _require_metric_columns(table, metric)
    rows = table[table["dataset"].eq(cell)]
    expected_species = set(rows["species"].dropna())
    total = len(expected_species)
    observed_models: set[str] = set()
    partial = []
    missing = []
    not_evaluated = []
    not_applicable = []
    unavailable = {
        "missing": missing,
        "not_evaluated": not_evaluated,
        "not_applicable": not_applicable,
    }

    for model in ordered_models(rows["model"]):
        model_rows = rows[rows["model"].eq(model)]
        observed_species = set(
            model_rows.loc[
                model_rows[f"status_{metric}"].eq("observed") & model_rows[metric].notna(),
                "species",
            ]
        )
        observed = len(observed_species & expected_species)
        if observed:
            observed_models.add(model)
        if total and observed == total:
            continue
        if observed:
            partial.append(f"{_label(model)} {observed}/{total} species")
        else:
            statuses = model_rows[f"status_{metric}"].dropna().unique()
            status = statuses[0] if total and len(statuses) == 1 else "missing"
            unavailable.get(status, missing).append(_label(model))

    lines = []
    if partial:
        lines.append(f"Partial · {', '.join(partial)}")
    if missing:
        lines.append(f"No result · {', '.join(missing)}")
    if not_evaluated:
        lines.append(f"Not evaluated by policy · {', '.join(not_evaluated)}")
    if not_applicable:
        lines.append(f"Not applicable · {', '.join(not_applicable)}")
    return "\n".join(lines), observed_models


def _default_species_race_order(table: pd.DataFrame, cell: str) -> list[str]:
    cell_rows = table[table["dataset"].eq(cell)]
    species = set(cell_rows["species"].dropna())
    if "pep_recall" not in cell_rows:
        return sorted(species)
    alpha = cell_rows[
        cell_rows["model"].eq("AlphaNovo")
        & cell_rows["status_pep_recall"].eq("observed")
        & cell_rows["pep_recall"].notna()
    ].sort_values(["pep_recall", "species"], ascending=[False, True])
    ordered = list(dict.fromkeys(alpha["species"]))
    ordered.extend(sorted(species.difference(ordered)))
    return ordered


def _race_scale() -> float:
    return plot_settings.preset_sizes[RACE_WIDTH_PRESET] / plot_settings.preset_sizes["double"]


def _race_height(n_rows: int, header: str) -> float:
    content_height = (
        _RACE_ROW_HEIGHT_IN * n_rows + _RACE_FIXED_HEIGHT_IN + _RACE_HEADER_LINE_HEIGHT_IN * header.count("\n")
    )
    return max(3.0, content_height) * _race_scale()


def _race_page_capacity(header: str) -> int:
    available = (
        plot_settings.max_figure_height_mm / 25.4 / _race_scale()
        - _RACE_FIXED_HEIGHT_IN
        - _RACE_HEADER_LINE_HEIGHT_IN * header.count("\n")
    )
    capacity = int(np.floor(available / _RACE_ROW_HEIGHT_IN))
    if capacity < 1:
        raise ValueError("species-race header leaves no room below the configured figure-height ceiling")
    return capacity


def _race_axis_label(metric: str) -> str:
    denominators = {
        "pep_recall": "matched peptides / reference spectra",
        "pep_precision": "matched peptides / emitted predictions",
        "aa_recall": "matched amino acids / reference amino acids",
        "aa_precision": "matched amino acids / emitted amino acids",
        "fdr_recall": "matched peptides / reference spectra",
    }
    denominator = denominators.get(metric)
    return _label(metric) if denominator is None else f"{_label(metric)} ({denominator})"


def _race_page_header(  # noqa: PLR0913 - range and page context are independently meaningful
    availability: str,
    cell: str,
    start: int,
    stop: int,
    total: int,
    page: int,
    n_pages: int,
) -> str:
    row_label = "Strata" if cell == "ptm_holdout" else "Species"
    lines = [f"{row_label} {start + 1}-{stop} of {total} · page {page}/{n_pages}"]
    availability_lines = availability.splitlines()
    if cell == "ptm_holdout":
        availability_lines = [line.replace(" species", " strata") for line in availability_lines]
    lines.extend(f"Cell-wide availability · {line}" for line in availability_lines)
    return "\n".join(lines)


def _plot_species_race_page(  # noqa: PLR0913 - every page retains its whole-cell context
    rows: pd.DataFrame,
    metric: str,
    cell: str,
    species: Sequence[str],
    intervals: pd.DataFrame | None,
    header: str,
    models: Sequence[str],
) -> Figure:
    page_rows = rows[rows["species"].isin(species)]
    width = plot_settings.preset_sizes[RACE_WIDTH_PRESET] / 25.4
    fig, axm = create_figure(figsize=(width, _race_height(len(species), header)))
    ax = axm.next()
    y_by_species = {name: index for index, name in enumerate(species)}

    for name in species:
        observed = page_rows[
            page_rows["species"].eq(name) & page_rows[f"status_{metric}"].eq("observed") & page_rows[metric].notna()
        ]
        if observed.empty:
            continue
        values = observed[metric].to_numpy(dtype=float)
        y = y_by_species[name]
        ax.hlines(
            y,
            float(values.min()),
            float(values.max()),
            color=_NEUTRAL_FILL,
            linewidth=plot_settings.linewidths["large"],
            zorder=1,
        )
        best = float(values.max())
        ax.scatter(
            best,
            y,
            s=45,
            facecolor="none",
            edgecolor="#2e3440",
            linewidth=0.6,
            zorder=4,
        )

    if intervals is not None:
        interval_rows = intervals[
            intervals["dataset"].eq(cell) & intervals["metric"].eq(metric) & intervals["species"].isin(species)
        ]
        observed_keys = set(
            page_rows.loc[page_rows[f"status_{metric}"].eq("observed"), ["model", "species"]].itertuples(
                index=False, name=None
            )
        )
        for interval in interval_rows.itertuples(index=False):
            if (interval.model, interval.species) not in observed_keys:
                continue
            ax.hlines(
                y_by_species[interval.species],
                interval.ci_low,
                interval.ci_high,
                color=BASELINE_COLORS.get(interval.model, plot_settings.na_color),
                linewidth=plot_settings.linewidths["medium"],
                zorder=2,
            )

    for model in models:
        observed = page_rows[
            page_rows["model"].eq(model) & page_rows[f"status_{metric}"].eq("observed") & page_rows[metric].notna()
        ]
        ax.scatter(
            observed[metric],
            observed["species"].map(y_by_species),
            s=_model_mark_size(model),
            color=BASELINE_COLORS.get(model, plot_settings.na_color),
            edgecolor="black" if model == "AlphaNovo" else "white",
            linewidth=0.45,
            zorder=5 if model == "AlphaNovo" else 3,
        )

    ax.set_xlim(0, 1)
    ax.set_xlabel(_race_axis_label(metric))
    ax.set_yticks(range(len(species)), [_label(name) for name in species])
    _italicize_yticks(ax)
    ax.set_ylim(len(species) - 0.5, -0.5)
    ax.set_title(_label(cell).replace("\n", " · "), loc="left")
    ax.grid(axis="x", alpha=0.2)
    add_shared_model_legend(fig, models, ncol=max(1, min(5, len(models))))
    if header:
        fig.suptitle(
            header,
            x=0.01,
            ha="left",
            color=_NEUTRAL_EDGE,
            fontsize=plot_settings.font_sizes["small"],
        )
    return fig


def plot_species_race(
    table: pd.DataFrame,
    metric: str,
    cell: str,
    species_order: Sequence[str] | None = None,
    intervals: pd.DataFrame | None = None,
) -> Figure | list[Figure]:
    """Plot a head-to-head model race for every species in one dataset cell.

    Parameters
    ----------
    table : pd.DataFrame
        Real-only benchmark table.
    metric : str
        Metric column to plot on a fixed zero-to-one axis.
    cell : str
        Headline dataset cell represented by the race.
    species_order : Sequence[str], optional
        Fixed top-to-bottom species order. By default, species follow
        descending AlphaNovo peptide recall, then alphabetical order.
    intervals : pd.DataFrame, optional
        Spectrum-bootstrap summary rows with ``dataset``, ``species``,
        ``model``, ``metric``, ``ci_low``, and ``ci_high`` columns.

    Returns
    -------
    Figure or list of Figure
        Species rows with finite observed model marks, leader rings, and a
        neutral header for unavailable or partial model results. Cells that
        exceed the configured journal height are returned as ordered pages.

    Raises
    ------
    ValueError
        If ``species_order`` does not contain exactly the cell's species.
    """
    _require_metric_columns(table, metric)
    rows = table[table["dataset"].eq(cell)]
    expected_species = set(rows["species"].dropna())
    species = list(species_order) if species_order is not None else _default_species_race_order(table, cell)
    if set(species) != expected_species or len(species) != len(expected_species):
        raise ValueError(f"{cell}: species_order must contain each expected species exactly once")

    header, observed_models = availability_header(table, metric, cell)
    models = ordered_models(observed_models)
    if len(species) <= _race_page_capacity(header):
        return _plot_species_race_page(rows, metric, cell, species, intervals, header, models)

    scoped_header = _race_page_header(header, cell, 0, 0, len(species), 0, 0)
    per_page = _race_page_capacity(scoped_header)
    pages = [species[start : start + per_page] for start in range(0, len(species), per_page)]
    figures = []
    for page_index, page_species in enumerate(pages, start=1):
        start = (page_index - 1) * per_page
        page_header = _race_page_header(
            header,
            cell,
            start,
            start + len(page_species),
            len(species),
            page_index,
            len(pages),
        )
        figures.append(_plot_species_race_page(rows, metric, cell, page_species, intervals, page_header, models))
    return figures


def _digest_class(row: pd.Series) -> str | None:
    if "digest_class" in row and pd.notna(row["digest_class"]):
        return str(row["digest_class"])
    if (
        "frac_phospho" not in row
        or "frac_tryptic" not in row
        or pd.isna(row["frac_phospho"])
        or pd.isna(row["frac_tryptic"])
    ):
        return None
    if row["frac_phospho"] >= 0.5:
        return "phospho-rich"
    if row["frac_tryptic"] < 0.5:
        return "non-tryptic"
    return "tryptic"


def plot_challenging_generalization(  # noqa: PLR0915
    table: pd.DataFrame,
    coverage: pd.DataFrame,
) -> Figure:
    """Pair test-species recall with full sequence-coverage distributions.

    Parameters
    ----------
    table : pd.DataFrame
        Real-only benchmark table.
    coverage : pd.DataFrame
        One row per scorable spectrum, with ``sequence_coverage``,
        ``is_tryptic``, and ``is_phospho`` columns.

    Returns
    -------
    Figure
        Aligned recall and horizontal sequence-coverage violin panels.
    """
    metric = "pep_recall"
    _require_metric_columns(table, metric)
    required = {"species", "sequence_coverage", "is_tryptic", "is_phospho"}
    missing = sorted(required.difference(coverage.columns))
    if missing:
        raise ValueError(f"Sequence-coverage table is missing required columns: {', '.join(missing)}")

    recall = table[table["dataset"].eq(_FIVE_DELEAKED)]
    expected_species = recall[["species"]].dropna().drop_duplicates()
    selected = coverage[coverage["species"].isin(expected_species["species"])].copy()
    summary = selected.groupby("species", as_index=False).agg(
        sequence_coverage=("sequence_coverage", "median"),
        frac_tryptic=("is_tryptic", "mean"),
        frac_phospho=("is_phospho", "mean"),
        n_scorable=("sequence_coverage", "size"),
    )
    context = expected_species.merge(summary, on="species", how="left")
    context["digest_class"] = context.apply(_digest_class, axis=1)
    order = {name: index for index, name in enumerate(_TEST_SPECIES_CONTEXT_ORDER)}
    context["context_order"] = context["species"].map(order).fillna(len(order))
    context = context.sort_values(["context_order", "species"]).reset_index(drop=True)
    species = context["species"].tolist()
    availability, observed_models = availability_header(table, metric, _FIVE_DELEAKED)
    models = ordered_models(observed_models)

    fig, axm = create_figure(
        nrows=1,
        ncols=2,
        figsize=("1", "0.75"),
        width_ratios=[1.45, 1.0],
        subplots_kwargs={"sharey": True},
    )
    recall_ax = axm.next()
    context_ax = axm.next()
    base_y = np.arange(len(species), dtype=float)
    offsets = np.linspace(-0.24, 0.24, max(len(models), 1)) if models else np.array([])

    for offset, model in zip(offsets, models, strict=True):
        model_rows = recall[recall["model"].eq(model)]
        for y, name in zip(base_y, species, strict=True):
            observed = model_rows[
                model_rows["species"].eq(name)
                & model_rows[f"status_{metric}"].eq("observed")
                & model_rows[metric].notna()
            ]
            if observed.empty:
                continue
            recall_ax.scatter(
                float(observed[metric].mean()),
                y + offset,
                s=_model_mark_size(model),
                color=BASELINE_COLORS.get(model, plot_settings.na_color),
                edgecolor="black" if model == "AlphaNovo" else "white",
                linewidth=0.45,
                zorder=5 if model == "AlphaNovo" else 3,
            )

    recall_ax.set_xlim(0, 1)
    recall_ax.set_xlabel(_label(metric))
    recall_ax.set_ylabel("Species")
    recall_ax.set_title("Generalization performance")
    recall_ax.set_yticks(base_y, [_label(name) for name in species])
    _italicize_yticks(recall_ax)
    recall_ax.grid(axis="x", alpha=0.2)

    missing_context = []
    for y, row in context.iterrows():
        values = selected.loc[selected["species"].eq(row["species"]), "sequence_coverage"].to_numpy(dtype=float)
        if not len(values):
            missing_context.append(_label(row["species"]))
            continue
        parts = context_ax.violinplot(
            [values],
            positions=[y],
            orientation="horizontal",
            widths=0.62,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        body = cast("list[PolyCollection]", parts["bodies"])[0]
        body.set_facecolor(_NEUTRAL_FILL)
        body.set_edgecolor(_NEUTRAL_EDGE)
        body.set_linewidth(0.4)
        body.set_alpha(1.0)
        body.set_gid("sequence-coverage-violin")
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        iqr = context_ax.hlines(
            y, q1, q3, color=_NEUTRAL_EDGE, linewidth=plot_settings.linewidths["emphasis"], zorder=4
        )
        iqr.set_gid("sequence-coverage-iqr")
        median_mark = context_ax.vlines(
            median,
            y - 0.18,
            y + 0.18,
            color="#2e3440",
            linewidth=plot_settings.linewidths["large"],
            zorder=5,
        )
        median_mark.set_gid("sequence-coverage-median")
        context_ax.text(
            0.03,
            y,
            row["digest_class"],
            color="#2e3440",
            fontsize=plot_settings.font_sizes["small"],
            ha="left",
            va="center",
            zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 1.0},
        )

    context_ax.set_xlim(0, 1)
    context_ax.set_xlabel("Sequence coverage")
    context_ax.set_title("Dataset regime")
    context_ax.grid(axis="x", alpha=0.2)
    if species:
        recall_ax.set_ylim(len(species) - 0.5, -0.5)

    add_shared_model_legend(fig, models, ncol=6)
    header = [availability] if availability else []
    if missing_context:
        header.append(f"No scorable sequence coverage · {', '.join(missing_context)}")
    if header:
        fig.suptitle("\n".join(header), x=0.01, ha="left", color=_NEUTRAL_EDGE)
    return fig


def plot_challenging_generalization_means(table: pd.DataFrame, quality: pd.DataFrame) -> Figure:
    """Pair test-species recall with mean sequence coverage as a supplement.

    Parameters
    ----------
    table : pd.DataFrame
        Real-only benchmark table.
    quality : pd.DataFrame
        Per-species quality data with sequence coverage and either a
        ``digest_class`` column or tryptic/phospho fractions.

    Returns
    -------
    Figure
        Aligned recall and dataset-regime panels for ``five_deleaked`` only.
    """
    metric = "pep_recall"
    _require_metric_columns(table, metric)
    required_quality = {"species", "cleavage_coverage"}
    if "digest_class" not in quality:
        required_quality.update({"frac_tryptic", "frac_phospho"})
    missing = sorted(required_quality.difference(quality.columns))
    if missing:
        raise ValueError(f"Quality table is missing required columns: {', '.join(missing)}")

    recall = table[table["dataset"].eq(_FIVE_DELEAKED)]
    expected_species = recall[["species"]].dropna().drop_duplicates()
    context = expected_species.merge(
        quality[quality["species"].isin(expected_species["species"])].drop_duplicates("species"),
        on="species",
        how="left",
    )
    context["digest_class"] = context.apply(_digest_class, axis=1)
    context = context.sort_values(["cleavage_coverage", "species"], ascending=[True, True]).reset_index(drop=True)
    species = context["species"].tolist()
    availability, observed_models = availability_header(table, metric, _FIVE_DELEAKED)
    models = ordered_models(observed_models)

    fig, axm = create_figure(
        nrows=1,
        ncols=2,
        figsize=("1", "0.75"),
        width_ratios=[1.45, 1.0],
        subplots_kwargs={"sharey": True},
    )
    recall_ax = axm.next()
    context_ax = axm.next()
    base_y = np.arange(len(species), dtype=float)
    offsets = np.linspace(-0.24, 0.24, max(len(models), 1)) if models else np.array([])

    for offset, model in zip(offsets, models, strict=True):
        model_rows = recall[recall["model"].eq(model)]
        for y, name in zip(base_y, species, strict=True):
            observed = model_rows[
                model_rows["species"].eq(name)
                & model_rows[f"status_{metric}"].eq("observed")
                & model_rows[metric].notna()
            ]
            if observed.empty:
                continue
            recall_ax.scatter(
                float(observed[metric].mean()),
                y + offset,
                s=_model_mark_size(model),
                color=BASELINE_COLORS.get(model, plot_settings.na_color),
                edgecolor="black" if model == "AlphaNovo" else "white",
                linewidth=0.45,
                zorder=5 if model == "AlphaNovo" else 3,
            )

    recall_ax.set_xlim(0, 1)
    recall_ax.set_xlabel(_label(metric))
    recall_ax.set_ylabel("Species")
    recall_ax.set_title("Generalization performance")
    recall_ax.set_yticks(base_y, [_label(name) for name in species])
    _italicize_yticks(recall_ax)
    recall_ax.grid(axis="x", alpha=0.2)

    context_available = context["cleavage_coverage"].notna() & context["digest_class"].notna()
    context_ax.barh(
        base_y[context_available],
        context.loc[context_available, "cleavage_coverage"],
        height=0.55,
        color=_NEUTRAL_FILL,
        edgecolor=_NEUTRAL_EDGE,
        linewidth=0.4,
    )
    for y, row in context[context_available].iterrows():
        context_ax.text(
            0.03,
            y,
            row["digest_class"],
            color="#2e3440",
            fontsize=plot_settings.font_sizes["small"],
            ha="left",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 1.0},
        )
    missing_context = [_label(species[index]) for index in np.flatnonzero(~context_available.to_numpy())]
    context_ax.set_xlim(0, 1)
    context_ax.set_xlabel("Sequence coverage")
    context_ax.set_title("Dataset regime")
    context_ax.grid(axis="x", alpha=0.2)
    if species:
        recall_ax.set_ylim(len(species) - 0.5, -0.5)

    add_shared_model_legend(fig, models, ncol=6)
    header = [availability] if availability else []
    if missing_context:
        header.append(f"No acquisition context · {', '.join(missing_context)}")
    if header:
        fig.suptitle("\n".join(header), x=0.01, ha="left", color=_NEUTRAL_EDGE)
    return fig


def _figure_band_label(frames: Mapping[str, Mapping[str, pd.DataFrame]]) -> str | None:
    return precision_band_label(frame for panel_frames in frames.values() for frame in panel_frames.values())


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
        color = BASELINE_COLORS.get(model, plot_settings.na_color)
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


def _plot_precision_panel(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    x_metric: Literal["recall", "coverage"],
) -> list[Figure]:
    """Build one figure per dataset pair; all three rows at once exceed 170 mm."""
    upper = _shared_upper_limit(frames, x_metric)
    return [_plot_precision_row(frames, row, x_metric, upper) for row in PR_COMPARISON_ROWS]


def _shared_upper_limit(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    x_metric: Literal["recall", "coverage"],
) -> float:
    """Hold the x limit common to every row so the split stacks stay comparable."""
    if x_metric == "coverage":
        return 1.0
    max_x = 0.0
    for cell in PR_COMPARISON_CELLS:
        for frame in frames.get(cell, {}).values():
            x_values, _ = _origin_anchored_curve(frame, x_metric)
            finite = x_values[np.isfinite(x_values)]
            if finite.size:
                max_x = max(max_x, float(finite.max()))
    return 1.0 if max_x == 0 else min(1.0, np.ceil((max_x + 1e-12) * 10) / 10)


def _fit_singleton_precision_width(fig: Figure) -> None:
    """Use the smallest manuscript preset that contains a singleton precision row."""
    height = float(fig.get_size_inches()[1])
    minimum = plot_settings.preset_sizes["0.5"]
    maximum = plot_settings.preset_sizes["double"]
    candidates = sorted({value for value in plot_settings.preset_sizes.values() if minimum <= value <= maximum})
    tolerance = 0.1 / 72
    for width_mm in candidates:
        fig.set_size_inches(width_mm / 25.4, height)
        fig.canvas.draw()
        content = fig.get_tightbbox(fig.canvas.get_renderer())
        width = float(fig.get_size_inches()[0])
        if content.width / width >= 0.92 and content.x0 >= -tolerance and content.x1 <= width + tolerance:
            return
    raise ValueError("singleton precision row does not fit any manuscript width preset")


def _plot_precision_row(
    frames: Mapping[str, Mapping[str, pd.DataFrame]],
    row: Sequence[str],
    x_metric: Literal["recall", "coverage"],
    upper: float,
) -> Figure:
    ncols = len(row)
    full_width = plot_settings.preset_sizes["double"] / 25.4
    fig, axm = create_figure(
        nrows=1,
        ncols=ncols,
        figsize=(full_width, full_width * 0.62),
        subplots_kwargs={"sharex": True, "sharey": True},
    )
    axes = [axm.next() for _ in row]
    drawn_models: set[str] = set()

    for index, (ax, cell) in enumerate(zip(axes, row, strict=True)):
        cell_frames = frames.get(cell, {})
        total = _validated_pr_total(cell, cell_frames)
        cell_models, _ = _draw_precision_cell(ax, cell_frames, x_metric)
        drawn_models.update(cell_models)

        ax.set_xlim(0, upper)
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        title = _label(cell)
        if total is not None:
            title = f"{title}\n$N$ = {total:,} spectra"
        ax.set_title(title)
        ax.set_xlabel(_label("pep_recall") if x_metric == "recall" else _label("coverage"))
        if index == 0:
            ax.set_ylabel(_label("pep_precision"))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(alpha=0.2)

    add_shared_model_legend(fig, drawn_models, ncol=max(1, min(6, len(drawn_models))))
    band_label = _figure_band_label(frames)
    if band_label is not None:
        fig.suptitle(band_label, fontsize=plot_settings.font_sizes["medium"])
    if ncols == 1:
        _fit_singleton_precision_width(fig)
    return fig


def plot_precision_recall_panel(frames: Mapping[str, Mapping[str, pd.DataFrame]]) -> list[Figure]:
    """Plot paired source and maximal-de-leaked peptide precision-recall curves.

    Parameters
    ----------
    frames : Mapping[str, Mapping[str, pd.DataFrame]]
        Dataset-to-model mappings of validated curve frames.

    Returns
    -------
    list[Figure]
        One figure per dataset pair, square percentage axes, shared x limit.
    """
    return _plot_precision_panel(frames, "recall")


def plot_precision_coverage_panel(frames: Mapping[str, Mapping[str, pd.DataFrame]]) -> list[Figure]:
    """Plot Casanovo-style peptide precision against spectrum coverage.

    Coverage is the number of finite-confidence predictions retained at each
    threshold divided by all spectra in that panel's test set.

    Parameters
    ----------
    frames : Mapping[str, Mapping[str, pd.DataFrame]]
        Dataset-to-model mappings of validated curve frames.

    Returns
    -------
    list[Figure]
        One figure per dataset pair on shared zero-to-one axes.
    """
    return _plot_precision_panel(frames, "coverage")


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
        legend_rows=legend_rows,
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
        Dataset cell represented by the figure.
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
        Dataset cell represented by the figure.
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
        Dataset cell represented by the figure.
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
        Dataset cell represented by the figure.
    regime_groups : sequence of tuple
        Ordered regime labels and their member species.

    Returns
    -------
    list[matplotlib.figure.Figure]
        Pooled regime panels on shared zero-to-one percentage axes.
    """
    return _plot_regime_precision_panel(frames, dataset, regime_groups, "coverage")


def _availability(rows: pd.DataFrame, metric: str) -> tuple[str, int, int]:
    if rows.empty:
        return "missing", 0, 0
    total = len(rows)
    observed = int((rows[f"status_{metric}"].eq("observed") & rows[metric].notna()).sum())
    if observed == total:
        return "observed", observed, total
    if observed:
        return "partial", observed, total
    if rows[f"status_{metric}"].eq("not_applicable").all():
        return "not_applicable", 0, total
    if rows[f"status_{metric}"].eq("not_evaluated").all():
        return "not_evaluated", 0, total
    return "missing", 0, total


def plot_availability_matrix(table: pd.DataFrame, metric: str = "pep_recall") -> Figure:
    """Plot categorical benchmark result availability by model and dataset.

    Parameters
    ----------
    table : pd.DataFrame
        Real-only benchmark table.
    metric : str, default="pep_recall"
        Metric whose coverage is summarized.

    Returns
    -------
    Figure
        Categorical availability matrix with explicit partial denominators.
    """
    _require_metric_columns(table, metric)
    models = ordered_models(table["model"])
    present_cells = set(table["dataset"])
    cells = [cell for cell in HEADLINE_CELLS if cell in present_cells]
    cells.extend(sorted(present_cells.difference(cells)))
    categories = {"missing": 0, "partial": 1, "observed": 2, "not_evaluated": 3, "not_applicable": 4}
    values = np.zeros((len(models), len(cells)), dtype=int)
    annotations = np.empty((len(models), len(cells)), dtype=object)

    for row_index, model in enumerate(models):
        for column_index, cell in enumerate(cells):
            rows = table[table["model"].eq(model) & table["dataset"].eq(cell)]
            status, observed, total = _availability(rows, metric)
            values[row_index, column_index] = categories[status]
            if status == "partial":
                annotations[row_index, column_index] = f"{observed}/{total}"
            elif status == "observed":
                annotations[row_index, column_index] = ""
            elif status == "not_applicable":
                annotations[row_index, column_index] = "—"
            elif status == "not_evaluated":
                annotations[row_index, column_index] = "\N{LOZENGE}"
            else:
                annotations[row_index, column_index] = "\N{MULTIPLICATION SIGN}"

    cmap = ListedColormap(
        [plot_settings.na_color, "#ebcb8b", "#88c0d0", "#b48ead", "#b8bec9"],
        name="benchmark_availability",
    )
    width = plot_settings.preset_sizes["double"] / 25.4
    height = max(2.0, 0.22 * len(models) + 1.0)
    fig, axm = create_figure(figsize=(width, height))
    ax = axm.next()
    ax.imshow(values, cmap=cmap, vmin=-0.5, vmax=4.5, aspect="auto")
    for row_index in range(len(models)):
        for column_index in range(len(cells)):
            ax.text(
                column_index,
                row_index,
                annotations[row_index, column_index],
                color="#2e3440",
                fontsize=plot_settings.font_sizes["small"],
                ha="center",
                va="center",
            )
    ax.set_xticks(range(len(cells)), [_label(cell) for cell in cells], rotation=30, ha="right")
    ax.set_yticks(range(len(models)), [_label(model) for model in models])
    ax.set_title(f"{_label(metric)} availability")
    handles = [
        Patch(
            facecolor=cmap(categories[status]),
            edgecolor="none",
            label="Not evaluated by policy" if status == "not_evaluated" else _label(status),
        )
        for status in ("observed", "partial", "missing", "not_evaluated", "not_applicable")
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        frameon=False,
        ncol=5,
        fontsize=plot_settings.legend["font_size"],
    )
    return fig
