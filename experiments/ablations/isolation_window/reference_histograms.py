"""Compare raw reference-precursor offsets with per-spectrum decoding boundaries."""

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from alphanovo.utils.figures.baselines import BASELINE_COLORS
from alphanovo.utils.figures.colors import DARK_GREY, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style, create_figure
from alphanovo.utils.figures.layout import save_artwork
from alphanovo.utils.logging import configure_logging

QUANTITIES = (
    "reference_minus_input",
    "window_lower_edge",
    "window_upper_edge",
    "ppm_lower_edge",
    "ppm_upper_edge",
)
SOURCE_COLUMNS = (
    "precursor_mz",
    "precursor_mz_observed",
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)


class HistogramUnit(StrEnum):
    """Explicit coordinate unit for every offset and boundary distribution."""

    th = "th"
    ppm = "ppm"


class HistogramYScale(StrEnum):
    """Display scale for source-spectrum proportions; counts remain unchanged."""

    linear = "linear"
    log = "log"


def reference_offsets(offsets: pd.DataFrame, *, precursor_mass_tol: float, unit: HistogramUnit) -> pd.DataFrame:
    """Express reference mass and raw bounds relative to each model-input m/z.

    Parameters
    ----------
    offsets : pandas.DataFrame
        Dataset names, theoretical ``precursor_mz``, model-input
        ``precursor_mz_observed`` and complete recorded isolation-window metadata.
    precursor_mass_tol : float
        Configured nonnegative ppm half-tolerance, applied to the model input.
    unit : HistogramUnit
        Th, or ppm normalized separately by each spectrum's model-input m/z.

    Returns
    -------
    pandas.DataFrame
        Every source row with signed reference and lower/upper boundary offsets.
        No isotope folding, score gate, correctness filter or tail trimming occurs.
    """
    if not np.isfinite(precursor_mass_tol) or precursor_mass_tol < 0:
        raise ValueError("The precursor ppm tolerance must be finite and nonnegative.")
    theoretical, observed, target, lower, upper = offsets.loc[:, list(SOURCE_COLUMNS)].to_numpy(dtype=float).T
    factor = 1e6 / observed if unit == HistogramUnit.ppm else np.ones(len(offsets))
    tolerance = (
        np.full(len(offsets), precursor_mass_tol) if unit == HistogramUnit.ppm else observed * precursor_mass_tol * 1e-6
    )
    result = pd.DataFrame(
        {
            "dataset": offsets["dataset"].to_numpy(),
            "reference_minus_input": (theoretical - observed) * factor,
            "window_lower_edge": (target - lower - observed) * factor,
            "window_upper_edge": (target + upper - observed) * factor,
            "ppm_lower_edge": -tolerance,
            "ppm_upper_edge": tolerance,
        }
    )
    if not np.isfinite(result.loc[:, list(QUANTITIES)].to_numpy()).all():
        raise ValueError("The selected coordinate conversion produced nonfinite offsets.")
    return result


def _shared_edges(values: pd.DataFrame, bin_width: float) -> np.ndarray:
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("Histogram bin width must be finite and positive.")
    measurements = values.loc[:, list(QUANTITIES)].to_numpy(dtype=float)
    lower, upper = float(measurements.min()), float(measurements.max())
    limits = np.asarray([lower, upper]) / bin_width
    first, last = int(np.floor(limits[0])), int(np.ceil(limits[1]))
    first -= first * bin_width > lower
    last += last * bin_width < upper
    last = max(first + 1, last)
    return np.arange(first, last + 1, dtype=float) * bin_width


def histogram_counts(
    offsets: pd.DataFrame,
    datasets: pd.DataFrame,
    *,
    precursor_mass_tol: float,
    unit: HistogramUnit,
    bin_width: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Count all five distributions on one full-range grid shared by all datasets.

    Parameters
    ----------
    offsets : pandas.DataFrame
        All source spectra and their reference, input and window m/z values.
    datasets : pandas.DataFrame
        Explicit ``dataset`` and ``search_workflow`` columns. Extra rows and
        columns are ignored; spectra are never pooled across source datasets.
    precursor_mass_tol : float
        Configured ppm half-tolerance.
    unit : HistogramUnit
        Explicit Th or input-normalized ppm coordinate for all distributions.
    bin_width : float
        Positive common bin width in the selected coordinate unit.

    Returns
    -------
    tuple[pandas.DataFrame, numpy.ndarray]
        Counts and spectrum-denominated proportions for every bin, dataset and
        quantity, followed by the common bin edges. Empty bins are retained.
    """
    values = reference_offsets(offsets, precursor_mass_tol=precursor_mass_tol, unit=unit)
    workflows = datasets.loc[datasets["dataset"].isin(values["dataset"]), ["dataset", "search_workflow"]]
    if workflows["dataset"].duplicated().any() or set(workflows["dataset"]) != set(values["dataset"]):
        raise ValueError("Every source dataset requires exactly one explicit search workflow.")
    edges = _shared_edges(values, bin_width)
    frames = []
    for dataset, workflow in workflows.itertuples(index=False, name=None):
        rows = values.loc[values["dataset"] == dataset]
        for quantity in QUANTITIES:
            counts, _ = np.histogram(rows[quantity].to_numpy(), bins=edges)
            frames.append(
                pd.DataFrame(
                    {
                        "dataset": dataset,
                        "search_workflow": workflow,
                        "quantity": quantity,
                        "bin_left": edges[:-1],
                        "bin_right": edges[1:],
                        "n_spectra": len(rows),
                        "count": counts,
                        "proportion": counts / len(rows),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True), edges


def _boundary_styles(precursor_mass_tol: float) -> dict[str, dict]:
    styles = {
        "window_lower_edge": ("Window lower edge", MUTED, "--"),
        "window_upper_edge": ("Window upper edge", MUTED, "-"),
        "ppm_lower_edge": (f"{precursor_mass_tol:g} ppm lower edge", DARK_GREY, ":"),
        "ppm_upper_edge": (f"{precursor_mass_tol:g} ppm upper edge", DARK_GREY, "-."),
    }
    return {
        quantity: {"label": label, "color": color, "linestyle": line}
        for quantity, (label, color, line) in styles.items()
    }


def _ticks(ax: Axes, edges: np.ndarray, settings: dict) -> None:
    ax.set_xlim(edges[0], edges[-1])
    if settings["y_scale"] == HistogramYScale.log:
        ax.set_yscale("log", nonpositive="mask")
        ax.set_ylim(settings["minimum_positive"] / 1.5, settings["maximum"] * 1.02)
        exponents = np.arange(np.ceil(np.log10(ax.get_ylim()[0])), np.floor(np.log10(ax.get_ylim()[1])) + 1)
        step = max(1, int(np.ceil(len(exponents) / 5)))
        ticks = np.power(10.0, exponents[::step])
        ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.minorticks_off()
    else:
        ax.set_ylim(0, settings["maximum"] * 1.02)
    for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        if axis is ax.yaxis and settings["y_scale"] == HistogramYScale.log:
            continue
        ticks = np.asarray(MaxNLocator(nbins=3, min_n_ticks=2).tick_values(*limits), dtype=float)
        ticks = ticks[(ticks >= limits[0]) & (ticks <= limits[1])]
        if axis is ax.xaxis:
            ticks = np.unique(np.r_[limits[0], ticks, limits[1]])
        axis.set_ticks(ticks, [f"{tick:g}".replace("-", "\N{MINUS SIGN}") for tick in ticks])


def _histogram(ax: Axes, heights: np.ndarray, edges: np.ndarray, *, settings: dict, style: dict) -> None:
    logarithmic = settings["y_scale"] == HistogramYScale.log
    values = np.where(heights > 0, heights, np.nan) if logarithmic else heights
    # The viewport floor closes positive runs without assigning a value to zero bins.
    baseline = settings["minimum_positive"] / 1.5 if logarithmic else 0
    ax.stairs(values, edges, baseline=baseline, **style)


def _panel(counts: pd.DataFrame, edges: np.ndarray, output_root: Path, *, settings: dict, order: int) -> dict:
    dataset, workflow = counts[["dataset", "search_workflow"]].iloc[0]
    n_spectra = int(counts["n_spectra"].iloc[0])
    unit_label = "Th" if settings["unit"] == HistogramUnit.th else "ppm of model-input m/z"
    fig, axes = create_figure(figsize=(plot_settings.preset_sizes["single"] / 25.4, 2.4))
    ax = axes[0, 0]
    color = to_hex(BASELINE_COLORS["AlphaNovo"])
    reference = counts.loc[counts["quantity"] == "reference_minus_input", "proportion"].to_numpy()
    logarithmic = settings["y_scale"] == HistogramYScale.log
    _histogram(
        ax,
        reference,
        edges,
        settings=settings,
        style={"fill": True, "color": color, "alpha": 0.25, "linewidth": 0},
    )
    _histogram(
        ax,
        reference,
        edges,
        settings=settings,
        style={"color": color, "linewidth": plot_settings.linewidths["large"]},
    )
    for quantity, style in _boundary_styles(settings["precursor_mass_tol"]).items():
        heights = counts.loc[counts["quantity"] == quantity, "proportion"].to_numpy()
        _histogram(
            ax,
            heights,
            edges,
            settings=settings,
            style={**style, "linewidth": plot_settings.linewidths["medium"]},
        )
    ax.set_xlabel(f"Signed offset from model input ({unit_label})", fontsize=plot_settings.axes["label_size"])
    ylabel = "Fraction of source spectra per bin" + ("\n(log scale)" if logarithmic else "")
    ax.set_ylabel(ylabel, fontsize=plot_settings.axes["label_size"])
    _ticks(ax, edges, settings)
    ax.set_title(f"{str(dataset).replace('_', ' ')}\n{workflow}\nn = {n_spectra:,} source spectra")
    stem = re.sub(r"[^a-z0-9]+", "_", str(dataset).lower()).strip("_")
    pdf_path = output_root / f"{order:02d}_{stem}_reference_histogram.pdf"
    save_artwork(fig, pdf_path)
    plt.close(fig)
    return {
        "dataset": dataset,
        "search_workflow": workflow,
        "n_spectra": n_spectra,
        "pdf": str(pdf_path),
    }


def _legend_handles(precursor_mass_tol: float, y_scale: HistogramYScale) -> list[Line2D | Patch]:
    color = to_hex(BASELINE_COLORS["AlphaNovo"])
    label = "Reference \N{MINUS SIGN} model input"
    reference = (
        Line2D([], [], color=color, label=label, linewidth=plot_settings.linewidths["large"])
        if y_scale == HistogramYScale.log
        else Patch(facecolor=color, alpha=0.25, label=label)
    )
    handles = [reference]
    handles.extend(
        Line2D([], [], **style, linewidth=plot_settings.linewidths["medium"])
        for style in _boundary_styles(precursor_mass_tol).values()
    )
    return handles


def run(  # noqa: PLR0913
    offsets: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="All-spectrum source offsets CSV.")],
    datasets: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="CSV with dataset and search_workflow.")],
    precursor_mass_tol: Annotated[float, typer.Option(help="Configured ppm half-tolerance.")],
    bin_width: Annotated[float, typer.Option(help="Common bin width in the explicitly selected unit.")],
    unit: Annotated[HistogramUnit, typer.Option(help="Th, or ppm relative to each model-input m/z.")],
    y_scale: Annotated[HistogramYScale, typer.Option(help="Display scale; preserves all histogram counts.")] = (
        HistogramYScale.linear
    ),
    output_root: Annotated[Path, typer.Option()] = Path("logs/ablations/isolation_window/reference_histograms"),
) -> None:
    """Render full-range reference and per-spectrum boundary distributions."""
    output_root.mkdir(parents=True, exist_ok=True)
    configure_logging(output_root / "reference_histograms.log")
    counts, edges = histogram_counts(
        pd.read_csv(offsets, float_precision="round_trip"),
        pd.read_csv(datasets),
        precursor_mass_tol=precursor_mass_tol,
        unit=unit,
        bin_width=bin_width,
    )
    rendering = {
        "precursor_mass_tol": precursor_mass_tol,
        "unit": unit,
        "y_scale": y_scale,
    }
    report = {
        **rendering,
        "bin_width": bin_width,
        "bin_edges": edges.tolist(),
        "population": "every source spectrum; no score gate, correctness filter or species pooling",
        "denominator": "source spectra in the corresponding dataset, separately for each distribution",
        "reference": "precursor_mz - precursor_mz_observed",
        "window_lower_edge": "isolation_window_target_mz - isolation_window_lower_offset - precursor_mz_observed",
        "window_upper_edge": "isolation_window_target_mz + isolation_window_upper_offset - precursor_mz_observed",
        "ppm_edges": "±precursor_mz_observed * precursor_mass_tol * 1e-6",
        "ppm_normalization": "all offsets multiplied by 1e6 / precursor_mz_observed when unit=ppm",
        "boundary_scope": "raw unshifted k=0 edges; actual decoding separately retains configured isotope shifts",
        "tails": "complete range on common bins; no clipping, trimming or isotope folding",
        "zero_bins": "retained in counts CSV; omitted only from log-axis drawing without pseudocounts",
        "log_histogram_baseline": "positive bins close at the log viewport floor; zero bins remain gaps",
        "panels": [],
    }
    with mpl.rc_context():
        apply_panel_style()
        rendering["maximum"] = float(counts.proportion.max())
        rendering["minimum_positive"] = float(counts.loc[counts.proportion > 0, "proportion"].min())
        report["display_minimum_positive_bin"] = rendering["minimum_positive"]
        for order, (_, group) in enumerate(counts.groupby("dataset", sort=False), start=1):
            report["panels"].append(_panel(group, edges, output_root, settings=rendering, order=order))
        legend = plt.figure(figsize=(plot_settings.preset_sizes["single"] / 25.4, 0.5))
        legend.legend(handles=_legend_handles(precursor_mass_tol, y_scale), loc="center", ncols=3, frameon=False)
        save_artwork(legend, output_root / "reference_histogram_legend.pdf")
        plt.close(legend)
    counts.to_csv(output_root / "reference_histogram_bins.csv", index=False)
    (output_root / "reference_histogram_layout.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Rendered {} reference-offset datasets to {}", len(report["panels"]), output_root)
