"""Bind a Figure 4 generation to every material plasma-pipeline input."""

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import typer
from loguru import logger

MANIFEST_NAME = "joint_figure_inputs.json"
MAX_INPUT_FILES = 100_000

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class FigureInputs:
    """Material inputs that define one Figure 4 generation."""

    combined: Path
    predictions: Path
    cohort: Path
    reference_fasta: Path
    ig_manifest: Path
    wgs_fasta_dir: Path
    distance_sources: tuple[Path, ...]


def _file_identity(path: Path) -> dict[str, int | str]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"figure input is not a file: {resolved}")
    stat = resolved.stat()
    if stat.st_size <= 0:
        raise ValueError(f"figure input is empty: {resolved}")
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _files_identity(paths: Iterable[Path], label: str) -> list[dict[str, int | str]]:
    files = sorted({path.resolve(strict=True) for path in paths})
    if not files:
        raise ValueError(f"{label} has no material files")
    if len(files) > MAX_INPUT_FILES:
        raise ValueError(f"{label} has {len(files)} files, above limit {MAX_INPUT_FILES}")
    return [_file_identity(path) for path in files]


def _recorded_path(value: str, manifest: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else manifest.parent / path


def _cohort_identities(cohort: Path) -> list[dict[str, int | str]]:
    paths = [cohort / "cohort_manifest.tsv"]
    paths.extend(cohort.glob("Ind*/extended.fasta"))
    paths.extend(cohort.glob("Ind*/search_dia_files_diann/report.parquet"))
    confirmation = cohort / "peptide_confirmations" / "generation.json"
    if confirmation.exists():
        paths.append(confirmation)
    return _files_identity(paths, "DIA cohort")


def _ig_identities(ig_manifest: Path) -> list[dict[str, int | str]]:
    table = pd.read_csv(ig_manifest, sep="\t", usecols=["donor", "ig_fasta"])
    if table.empty or not table["donor"].is_unique:
        raise ValueError(f"{ig_manifest} must list one repertoire FASTA per donor")
    paths = [ig_manifest, ig_manifest.parent / "generation.json"]
    for value in table["ig_fasta"]:
        fasta = _recorded_path(str(value), ig_manifest)
        paths.extend((fasta, fasta.with_suffix(".records.parquet"), fasta.with_suffix(".selection.json")))
    return _files_identity(paths, "immunoglobulin inputs")


def input_record(inputs: FigureInputs) -> dict[str, Any]:
    """Describe every material cohort, reference, repertoire, WGS, and distance input."""
    combined = inputs.combined.resolve(strict=True)
    predictions = inputs.predictions.resolve(strict=True)
    cohort = inputs.cohort.resolve(strict=True)
    wgs_fasta_dir = inputs.wgs_fasta_dir.resolve(strict=True)
    for label, path in (("combined search", combined), ("predictions", predictions), ("cohort", cohort)):
        if not path.is_dir():
            raise ValueError(f"{label} input is not a directory: {path}")
    prediction_files = _files_identity(predictions.rglob("*_predictions.csv"), "prediction input")
    wgs_files = _files_identity(wgs_fasta_dir.glob("*_mutated_peptide_sequences.fasta"), "WGS proteomes")
    return {
        "schema": 3,
        "combined_report": _file_identity(combined / "report.parquet"),
        "prediction_files": prediction_files,
        "cohort_files": _cohort_identities(cohort),
        "reference_fasta": _file_identity(inputs.reference_fasta),
        "ig_files": _ig_identities(inputs.ig_manifest),
        "wgs_files": wgs_files,
        "distance_sources": _files_identity(inputs.distance_sources, "distance sources"),
    }


def record_text(record: dict[str, Any]) -> str:
    """Return the stable JSON representation of one figure input record."""
    return json.dumps(record, indent=2, sort_keys=True) + "\n"


def record_digest(record: dict[str, Any]) -> str:
    """Return the SHA-256 digest of one figure input record."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read figure input manifest {path}: {error}") from error
    if not isinstance(value, dict):
        raise TypeError(f"figure input manifest is not a JSON object: {path}")
    return value


def _write_manifest(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(record_text(record))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _bind_manifest(path: Path, record: dict[str, Any], *, derived_exist: bool) -> None:
    if path.exists():
        if _read_manifest(path) != record:
            raise RuntimeError(f"{path.parent} contains outputs for a different material input generation")
        return
    if derived_exist:
        raise RuntimeError(f"{path.parent} contains derived outputs but no {MANIFEST_NAME}")
    _write_manifest(path, record)


def _bind_combined_link(cohort: Path, combined: Path) -> None:
    link = cohort / "combined_search_diann"
    desired = combined.resolve(strict=True)
    if os.path.lexists(link):
        if not link.is_symlink():
            raise RuntimeError(f"combined_search_diann exists and is not a symbolic link: {link}")
        if link.resolve(strict=True) != desired:
            raise RuntimeError(f"combined_search_diann points to {link.resolve()}, expected {desired}")
        return
    temporary = cohort / f".combined_search_diann.{os.getpid()}"
    try:
        temporary.symlink_to(desired, target_is_directory=True)
        temporary.replace(link)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_run(inputs: FigureInputs, run_root: Path, results_dir: Path) -> str:
    """Bind cohort, BCR, and Figure 4 outputs to one complete input record."""
    record = input_record(inputs)
    _bind_combined_link(inputs.cohort, inputs.combined)
    bindings = (
        (
            inputs.cohort,
            any((inputs.cohort / name).exists() for name in ("personal_origins", "cohort_division.tsv")),
        ),
        (results_dir, results_dir.exists() and any(results_dir.iterdir())),
        (run_root, run_root.exists() and any(run_root.iterdir())),
    )
    for root, derived_exist in bindings:
        root.mkdir(parents=True, exist_ok=True)
        _bind_manifest(root / MANIFEST_NAME, record, derived_exist=derived_exist)
    return record_digest(record)


def assert_matching_generations(data_root: Path, results_dir: Path) -> dict[str, Any]:
    """Return the shared generation record or reject absent and mismatched inputs."""
    cohort_record = _read_manifest(data_root / MANIFEST_NAME)
    results_record = _read_manifest(results_dir / MANIFEST_NAME)
    if cohort_record != results_record:
        raise RuntimeError(f"Figure 4 inputs come from mismatched generations: {data_root} and {results_dir}")
    return cohort_record


# Each option names an independent provenance source; packing them would hide the Typer CLI contract.
@app.command()
def identity(  # noqa: PLR0913
    combined: Path = typer.Option(...),
    predictions: Path = typer.Option(...),
    cohort: Path = typer.Option(...),
    reference_fasta: Path = typer.Option(...),
    ig_manifest: Path = typer.Option(...),
    wgs_fasta_dir: Path = typer.Option(...),
    distance_source: list[Path] = typer.Option(..., "--distance-source"),
) -> None:
    """Write the stable identity of every selected pipeline input."""
    inputs = FigureInputs(
        combined=combined,
        predictions=predictions,
        cohort=cohort,
        reference_fasta=reference_fasta,
        ig_manifest=ig_manifest,
        wgs_fasta_dir=wgs_fasta_dir,
        distance_sources=tuple(distance_source),
    )
    typer.echo(record_digest(input_record(inputs)))


# Each option names an independent provenance source; packing them would hide the Typer CLI contract.
@app.command()
def prepare(  # noqa: PLR0913
    combined: Path = typer.Option(...),
    predictions: Path = typer.Option(...),
    cohort: Path = typer.Option(...),
    run_root: Path = typer.Option(..., "--run-root"),
    results_dir: Path = typer.Option(...),
    reference_fasta: Path = typer.Option(...),
    ig_manifest: Path = typer.Option(...),
    wgs_fasta_dir: Path = typer.Option(...),
    distance_source: list[Path] = typer.Option(..., "--distance-source"),
) -> None:
    """Bind every published output root to the selected input generation."""
    inputs = FigureInputs(
        combined=combined,
        predictions=predictions,
        cohort=cohort,
        reference_fasta=reference_fasta,
        ig_manifest=ig_manifest,
        wgs_fasta_dir=wgs_fasta_dir,
        distance_sources=tuple(distance_source),
    )
    digest = prepare_run(inputs, run_root, results_dir)
    logger.info("bound {}, {}, and {} to input {}", cohort, results_dir, run_root, digest)
    typer.echo(digest)


if __name__ == "__main__":
    app()
