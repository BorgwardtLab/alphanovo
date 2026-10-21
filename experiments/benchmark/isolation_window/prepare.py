"""Prepare every source table consumed by the isolation-window composite."""

import json
import shutil
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.isolation_window.analyze import analyze
from experiments.benchmark.isolation_window.inference_inputs import load_inputs, validate_output_root
from experiments.benchmark.isolation_window.precursor_inputs import export_metadata
from experiments.benchmark.isolation_window.reference_histograms import HistogramUnit, export_histograms
from experiments.benchmark.isolation_window.transitions import COHORTS, export_transitions


def _write_preparation(manifest: Path, datasets: Path, output_root: Path) -> None:
    description = {
        "manifest": str(manifest.resolve()),
        "datasets": str(datasets.resolve()),
        "tables": [str(path.relative_to(output_root)) for path in sorted(output_root.rglob("*.csv"))],
        "new_inference": False,
        "standalone_data_panels": False,
    }
    assert (output_root / "analysis/analysis.json").is_file()
    assert (output_root / "reference_ppm/reference_histogram_bins.csv").is_file()
    (output_root / "preparation.json").write_text(json.dumps(description, indent=2) + "\n")


def prepare(
    manifest: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
    datasets: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
) -> None:
    """Build paired analyses, precursor metadata and both histogram coordinates.

    Parameters
    ----------
    manifest : pathlib.Path
        Explicit source, checkpoint, inference configuration and prediction paths
        for both precursor modes.
    datasets : pathlib.Path
        Explicit dataset, species and reference-label search workflow CSV.
    output_root : pathlib.Path
        Fresh source-table directory to pass to the composite's ``--input-root``.
    """
    record = load_inputs(manifest)
    metadata = pd.read_csv(datasets)
    required = {"dataset", "species", "search_workflow"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Dataset metadata requires columns {sorted(required)}")
    if metadata.dataset.duplicated().any() or set(metadata.dataset) != set(COHORTS):
        raise ValueError("Declare each isolation-window comparison cohort exactly once.")
    if set(metadata.dataset) != {dataset["name"] for dataset in record["datasets"]}:
        raise ValueError("Dataset metadata and paired inference manifest cover different cohorts.")
    output_root = validate_output_root(output_root, record["datasets"])
    output_root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(datasets, output_root / "datasets.csv")
    analysis_root = output_root / "analysis"
    analyze(manifest, analysis_root)
    analysis = json.loads((analysis_root / "analysis.json").read_text())
    if any(dataset["settings"]["inference"]["precursor_mass_tol"] != 50 for dataset in analysis["datasets"]):
        raise ValueError("This composite requires the declared 50 ppm comparison rule.")
    export_transitions(analysis_root, output_root / "paired_effects")
    export_metadata(manifest, output_root / "precursor_metadata")
    offsets = output_root / "precursor_metadata/precursors.csv"
    for unit, width in ((HistogramUnit.th, 0.01), (HistogramUnit.ppm, 10.0)):
        export_histograms(
            offsets,
            output_root / "datasets.csv",
            precursor_mass_tol=50.0,
            unit=unit,
            bin_width=width,
            output_root=output_root / f"reference_{unit}",
        )
    _write_preparation(manifest, datasets, output_root)
    logger.info("Prepared source tables for {} comparison cohorts: {}", len(metadata), output_root)
