"""Count source precursor offsets and per-spectrum decoding boundaries.

Arithmetic and bin construction are adapted from AlphaNovo's
``reference_histograms`` at
https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/experiments/ablations/isolation_window/reference_histograms.py.
This module exports data and definitions for composite figures without drawing.
"""

import json
import shutil
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging

app = typer.Typer(no_args_is_help=True)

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
MAX_BINS = 1_000_000


class HistogramUnit(StrEnum):
    """Coordinate unit for every offset and boundary distribution."""

    th = "th"
    ppm = "ppm"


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
        Every spectrum metadata entry with signed reference and lower/upper
        boundary offsets. No isotope folding, score gate, correctness filter
        or tail trimming occurs.
    """
    if not np.isfinite(precursor_mass_tol) or precursor_mass_tol < 0:
        raise ValueError("The precursor ppm tolerance must be finite and nonnegative.")
    unit = HistogramUnit(unit)
    missing = {"dataset", *SOURCE_COLUMNS}.difference(offsets.columns)
    if missing:
        raise ValueError(f"Source metadata lacks required fields: {sorted(missing)}")
    if offsets.empty or not offsets["dataset"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Source metadata requires spectra with explicit dataset identities.")
    masses = offsets.loc[:, list(SOURCE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(masses).all():
        raise ValueError("Reference, input and complete recorded-window values must be finite.")
    if (masses[:, :3] <= 0).any() or (masses[:, 3:] < 0).any():
        raise ValueError("Precursor m/z values must be positive and window offsets nonnegative.")
    theoretical, observed, target, lower, upper = masses.T
    if (target - lower <= 0).any():
        raise ValueError("Recorded isolation-window lower edges must be positive.")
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
    assert len(result) == len(offsets)
    return result


def _shared_edges(values: pd.DataFrame, bin_width: float) -> np.ndarray:
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("Histogram bin width must be finite and positive.")
    measurements = values.loc[:, list(QUANTITIES)].to_numpy(dtype=float)
    lower, upper = float(measurements.min()), float(measurements.max())
    limits = np.asarray([lower, upper]) / bin_width
    if not np.isfinite(limits).all():
        raise ValueError("The bin width is too small for the complete observed range.")
    first, last = int(np.floor(limits[0])), int(np.ceil(limits[1]))
    first -= first * bin_width > lower
    last += last * bin_width < upper
    last = max(first + 1, last)
    if last - first > MAX_BINS:
        raise ValueError(f"The complete range needs more than {MAX_BINS} bins; choose a larger bin width.")
    edges = np.arange(first, last + 1, dtype=float) * bin_width
    if not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
        raise ValueError("The bin width cannot resolve distinct finite bin edges across the complete range.")
    assert edges[0] <= lower
    assert edges[-1] >= upper
    return edges


def histogram_counts(
    offsets: pd.DataFrame,
    datasets: pd.DataFrame,
    *,
    precursor_mass_tol: float,
    unit: HistogramUnit,
    bin_width: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Count all distributions on one full-range grid shared by all datasets.

    Parameters
    ----------
    offsets : pandas.DataFrame
        All source spectrum metadata entries and their reference, input and
        window m/z values, including repeated acquisitions.
    datasets : pandas.DataFrame
        Explicit ``dataset`` and ``search_workflow`` columns. Extra datasets and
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
        Counts and proportions for every bin, dataset and quantity, followed
        by common bin edges. ``n_spectra`` counts source spectrum metadata
        entries in that dataset; empty bins and repeated acquisitions remain.
    """
    values = reference_offsets(offsets, precursor_mass_tol=precursor_mass_tol, unit=unit)
    missing = {"dataset", "search_workflow"}.difference(datasets.columns)
    if missing:
        raise ValueError(f"Dataset definitions lack required fields: {sorted(missing)}")
    workflows = datasets.loc[datasets["dataset"].isin(values["dataset"]), ["dataset", "search_workflow"]]
    if (
        workflows["dataset"].duplicated().any()
        or set(workflows["dataset"]) != set(values["dataset"])
        or not workflows["search_workflow"].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
    ):
        raise ValueError("Every source dataset requires exactly one explicit search workflow.")
    edges = _shared_edges(values, bin_width)
    frames = []
    for dataset, workflow in workflows.itertuples(index=False, name=None):
        spectra = values.loc[values["dataset"] == dataset]
        for quantity in QUANTITIES:
            counts, _ = np.histogram(spectra[quantity].to_numpy(), bins=edges)
            assert counts.sum() == len(spectra)
            frames.append(
                pd.DataFrame(
                    {
                        "dataset": dataset,
                        "search_workflow": workflow,
                        "quantity": quantity,
                        "bin_left": edges[:-1],
                        "bin_right": edges[1:],
                        "n_spectra": len(spectra),
                        "count": counts,
                        "proportion": counts / len(spectra),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True), edges


def export_histograms(  # noqa: PLR0913
    offsets: Path,
    datasets: Path,
    *,
    precursor_mass_tol: float,
    unit: HistogramUnit,
    bin_width: float,
    output_root: Path,
) -> dict:
    """Export full-range histogram counts and definitions without drawing.

    Parameters
    ----------
    offsets : pathlib.Path
        CSV of complete source spectrum metadata, as exported by
        ``precursor_inputs.export_metadata``.
    datasets : pathlib.Path
        CSV mapping dataset identities to explicit search workflows.
    precursor_mass_tol : float
        Configured ppm half-tolerance.
    unit : HistogramUnit
        Th, or ppm relative to each spectrum's model-input m/z.
    bin_width : float
        Positive common bin width in the selected coordinate unit.
    output_root : pathlib.Path
        Explicit directory that must not already exist.

    Returns
    -------
    dict
        Saved definitions, including exact edges and spectrum denominators.
    """
    unit = HistogramUnit(unit)
    sources = {"offsets": str(offsets.resolve()), "datasets": str(datasets.resolve())}
    metadata = pd.read_csv(offsets, float_precision="round_trip")
    counts, edges = histogram_counts(
        metadata,
        pd.read_csv(datasets),
        precursor_mass_tol=precursor_mass_tol,
        unit=unit,
        bin_width=bin_width,
    )
    midpoint = (
        metadata.isolation_window_target_mz
        + (metadata.isolation_window_upper_offset - metadata.isolation_window_lower_offset) / 2
    )
    midpoint_difference = (
        metadata.assign(difference=np.abs(metadata.precursor_mz_observed - midpoint))
        .groupby("dataset")
        .difference.max()
    )
    report = {
        "precursor_mass_tol": precursor_mass_tol,
        "unit": unit,
        "bin_width": bin_width,
        "bin_edges": edges.tolist(),
        "population": "every source spectrum metadata entry, including repeated acquisitions; no filtering or pooling",
        "denominator": "source spectrum metadata entries in the corresponding dataset, separately for each distribution",
        "reference": "precursor_mz - precursor_mz_observed",
        "coordinate": "historical model-input m/z",
        "maximum_input_to_window_midpoint_th": midpoint_difference.to_dict(),
        "window_lower_edge": "isolation_window_target_mz - isolation_window_lower_offset - precursor_mz_observed",
        "window_upper_edge": "isolation_window_target_mz + isolation_window_upper_offset - precursor_mz_observed",
        "ppm_edges": "±precursor_mz_observed * precursor_mass_tol * 1e-6",
        "ppm_normalization": "all offsets multiplied by 1e6 / precursor_mz_observed when unit=ppm",
        "boundary_scope": "raw unshifted k=0 edges; actual decoding separately retains configured isotope shifts",
        "tails": "complete range on common bins; no clipping, trimming or isotope folding",
        "zero_bins": "retained in counts CSV without pseudocounts",
        "datasets": counts[["dataset", "search_workflow", "n_spectra"]].drop_duplicates().to_dict(orient="records"),
    }
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "reference_histograms.log")
    try:
        output = output_root / "reference_histogram_bins.csv"
        counts.to_csv(output, index=False)
        (output_root / "reference_histogram_definitions.json").write_text(json.dumps(report, indent=2) + "\n")
        description = {"sources": sources, "output": str(output.resolve())}
        (output_root / "source.json").write_text(json.dumps(description, indent=2) + "\n")
    except Exception:
        shutil.rmtree(output_root)
        raise
    logger.info("Exported precursor histograms for {} datasets to {}", len(report["datasets"]), output_root)
    return report


@app.command()
def run(  # noqa: PLR0913
    offsets: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Complete source precursor metadata CSV.")],
    datasets: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="CSV with dataset and search_workflow.")],
    precursor_mass_tol: Annotated[float, typer.Option(help="Configured ppm half-tolerance.")],
    bin_width: Annotated[float, typer.Option(help="Common bin width in the explicitly selected unit.")],
    unit: Annotated[HistogramUnit, typer.Option(help="Th, or ppm relative to each model-input m/z.")],
    output_root: Annotated[Path, typer.Option(help="Fresh directory for histogram counts and definitions.")],
) -> None:
    """Export full-range reference and per-spectrum boundary distributions."""
    export_histograms(
        offsets,
        datasets,
        precursor_mass_tol=precursor_mass_tol,
        unit=unit,
        bin_width=bin_width,
        output_root=output_root,
    )


if __name__ == "__main__":
    app()
