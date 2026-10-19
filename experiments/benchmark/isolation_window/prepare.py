"""Prepare every source table consumed by the isolation-window composite."""

import json
import shutil
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.isolation_window.analysis import sha256
from experiments.benchmark.isolation_window.analyze import analyze
from experiments.benchmark.isolation_window.inference_evidence import validate_output_root, verify_input_identity
from experiments.benchmark.isolation_window.precursor_inputs import export_metadata
from experiments.benchmark.isolation_window.reference_histograms import HistogramUnit, export_histograms
from experiments.benchmark.isolation_window.transitions import COHORTS, export_transitions


def _write_preparation_receipt(manifest: Path, datasets: Path, output_root: Path, record: dict, hashes: dict) -> None:
    if hashes != {"manifest": sha256(manifest), "datasets": sha256(datasets)}:
        raise ValueError("Inference manifest or dataset definitions changed during data preparation.")
    for job in record["jobs"]:
        if job["variant"] == "baseline" and job["profile"] in {"metadata_ppm", "metadata_window"}:
            verify_input_identity(record, job)
    receipt = {
        "manifest": {"path": str(manifest.resolve()), "sha256": hashes["manifest"]},
        "datasets": {"path": str(datasets.resolve()), "sha256": hashes["datasets"]},
        "table_sha256": {
            str(path.relative_to(output_root)): sha256(path) for path in sorted(output_root.rglob("*.csv"))
        },
        "producer_sha256": {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "new_inference": False,
        "standalone_data_panels": False,
    }
    assert (output_root / "analysis/pairing_audit.json").is_file()
    assert (output_root / "reference_ppm/reference_histogram_bins.csv").is_file()
    (output_root / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")


def prepare(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    datasets: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option()],
    acquisition_audit: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Build paired analyses, precursor metadata and both histogram coordinates.

    Parameters
    ----------
    manifest : pathlib.Path
        Completed paired inference manifest, including input, checkpoint and
        native prediction identities for the two precursor modes.
    datasets : pathlib.Path
        Explicit dataset, species and reference-label search workflow CSV.
    output_root : pathlib.Path
        Fresh source-table directory to pass to the composite's ``--input-root``.
    acquisition_audit : pathlib.Path, optional
        Acquisition verification receipt for the declared inference inputs.
    """
    source_hashes = {"manifest": sha256(manifest), "datasets": sha256(datasets)}
    record = json.loads(manifest.read_text())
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
    analyze(manifest, analysis_root, acquisition_audit)
    audit = json.loads((analysis_root / "pairing_audit.json").read_text())
    if any(dataset["settings"]["inference"]["precursor_mass_tol"] != 50 for dataset in audit["datasets"]):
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
    _write_preparation_receipt(manifest, datasets, output_root, record, source_hashes)
    logger.info("Prepared source tables for {} comparison cohorts: {}", len(metadata), output_root)
