"""Predict the frozen EpiScan encodings without filtering binding predictions."""

import csv
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import typer
from loguru import logger

ALLELE = "HLA-A02:01"
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAX_ROWS = 10_000
MAX_TOOL_FILES = 30_000
MAX_FILE_BYTES = 512 * 1024 * 1024
FIELDS = ("peptide", "allele", "score_el", "rank_el_percent")
app = typer.Typer(add_completion=False)


def file_record(path: Path) -> dict:
    """Record a bounded file's resolved identity and content digest."""
    size = path.stat().st_size
    assert path.is_file(), path
    assert size <= MAX_FILE_BYTES, f"File exceeds the bounded hashing size: {path}"
    return {
        "path": str(path.resolve()),
        "size_bytes": size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def read_screen(path: Path) -> tuple[str, ...]:
    """Read unique assay spellings and reject accidental sequence normalization."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "The frozen screen is empty"
    assert len(rows) <= MAX_ROWS, "The screen exceeds the bounded batch size"
    peptides = tuple(row["peptide"] for row in rows)
    if len(set(peptides)) != len(peptides):
        raise ValueError("Duplicate screened peptide spellings")
    for row, peptide in zip(rows, peptides, strict=True):
        if not peptide or not set(peptide).issubset(AMINO_ACIDS):
            raise ValueError(f"Invalid assay-encoded sequence: {peptide!r}")
        if int(row["length"]) != len(peptide):
            raise ValueError(f"Recorded sequence length disagrees for {peptide}")
    return peptides


def read_fasta(path: Path) -> tuple[str, ...]:
    """Read wrapped FASTA sequences while preserving isoleucine and leucine."""
    sequences = []
    current = []
    lines = path.read_text().splitlines()
    assert lines, f"Empty FASTA: {path}"
    assert len(lines) <= MAX_ROWS * 100, f"FASTA exceeds the bounded input size: {path}"
    for line in lines:
        if not line.strip():
            continue
        if line.startswith(">"):
            if current:
                sequences.append("".join(current))
            current = []
        else:
            current.append(line.strip())
    if current:
        sequences.append("".join(current))
    if not sequences:
        raise ValueError(f"No encoded sequences in {path}")
    return tuple(sequences)


def validate_input_hashes(input_dir: Path) -> dict:
    """Check the complete frozen input manifest before reading scientific tables."""
    manifest = json.loads((input_dir / "manifest.json").read_text())
    files = manifest["files"]
    assert files, "Input manifest has no files"
    assert len(files) <= MAX_ROWS, "Input manifest exceeds its bounded size"
    for name, record in files.items():
        if Path(name).name != name:
            raise ValueError(f"Input manifest contains a nonlocal filename: {name}")
        observed = file_record(input_dir / name)
        if observed["sha256"] != record["sha256"]:
            raise ValueError(f"Frozen input digest changed: {name}")
    return manifest


def validate_inputs(input_dir: Path) -> tuple[tuple[str, ...], dict]:
    """Verify Figure 6 generation and exact encoded-library correspondence."""
    manifest = validate_input_hashes(input_dir)
    files = manifest["files"]
    assert "screen_reidentified.csv" in files
    assert "figure6_build.json" in files
    screen_path = input_dir / "screen_reidentified.csv"
    peptides = read_screen(screen_path)
    build = json.loads((input_dir / "figure6_build.json").read_text())
    for source_name, frozen_name in (
        ("screen_reidentified.csv", "screen_reidentified.csv"),
        ("libHL003_mpnst.fa", "libHL003_mpnst.fa"),
    ):
        hashes = [digest for name, digest in build["inputs"].items() if Path(name).name == source_name]
        if hashes != [files[frozen_name]["sha256"]]:
            raise ValueError(f"Input does not match the recorded Figure 6 generation: {source_name}")
    if build["screen_tested"] != len(peptides):
        raise ValueError("Figure 6 screen denominator differs from the frozen table")
    if read_fasta(input_dir / "tested_assay_encoded.fa") != peptides:
        raise ValueError("Figure 6 encoded FASTA differs from the screen spellings or order")
    missing = set(peptides) - set(read_fasta(input_dir / "libHL003_mpnst.fa"))
    if missing:
        raise ValueError(f"Screened sequences absent from the encoded library: {sorted(missing)}")
    for name in ("screened_identity.csv", "screened_to_DIA_crosswalk.csv"):
        with (input_dir / name).open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if {row["screened_peptide"] for row in rows} != set(peptides):
            raise ValueError(f"Identity audit sequence population differs: {name}")
    return peptides, manifest


def prediction_record(values: list[str], header: list[str], allele: str) -> dict:
    """Read one EL row under the declared NetMHCpan output schema."""
    assert (
        len(values) >= header.index("%Rank") + 1 if "%Rank" in header else len(values) >= header.index("%Rank_EL") + 1
    )
    assert header[:3] == ["Pos", "MHC", "Peptide"]
    score_key = "Score_EL" if "Score_EL" in header else "Score"
    rank_key = "%Rank_EL" if "%Rank_EL" in header else "%Rank"
    peptide = values[header.index("Peptide")]
    predicted_allele = values[header.index("MHC")].replace("*", "")
    if predicted_allele != allele:
        raise ValueError(f"Unexpected predicted allele: {predicted_allele}")
    score = float(values[header.index(score_key)])
    rank = float(values[header.index(rank_key)])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid EL score for {peptide}: {score}")
    if not math.isfinite(rank) or not 0 <= rank <= 100:
        raise ValueError(f"Invalid EL percentile rank for {peptide}: {rank}")
    return {"peptide": peptide, "allele": allele, "score_el": score, "rank_el_percent": rank}


def parse_predictions(text: str, peptides: tuple[str, ...], allele: str = ALLELE) -> list[dict]:
    """Parse every EL prediction and require a bijection to exact input spellings."""
    assert peptides, "Expected peptides are empty"
    assert len(set(peptides)) == len(peptides), "Expected peptides contain duplicates"
    if "# Prediction Mode: EL\n" not in text:
        raise ValueError("NetMHCpan did not report the requested EL prediction mode")
    header = None
    predictions = {}
    lines = text.splitlines()
    if len(lines) > MAX_ROWS * 100:
        raise ValueError("NetMHCpan output exceeds the bounded parser size")
    for line in lines:
        values = line.split()
        if values[:3] == ["Pos", "MHC", "Peptide"]:
            header = values
            continue
        if not values or not values[0].isdigit():
            continue
        if header is None:
            raise ValueError("Prediction row precedes the NetMHCpan table header")
        record = prediction_record(values, header, allele)
        peptide = record["peptide"]
        if peptide in predictions:
            raise ValueError(f"Duplicate prediction for {peptide}")
        predictions[peptide] = record
    missing = set(peptides) - predictions.keys()
    extra = predictions.keys() - set(peptides)
    if missing or extra:
        raise ValueError(f"Prediction sequence mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    assert len(predictions) == len(peptides)
    return [predictions[peptide] for peptide in peptides]


def freeze_tool(home: Path, archive_dir: Path) -> dict:
    """Archive exact model executables and data in one shared immutable input."""
    assert home.is_dir(), home
    assert not archive_dir.exists(), f"Model archive already exists: {archive_dir}"
    archive_dir.mkdir(parents=True, mode=0o750, exist_ok=False)
    source_files = sorted(
        [
            (path, Path("data") / path.relative_to(home / "data"))
            for path in (home / "data").rglob("*")
            if path.is_file()
        ]
        + [
            (path, Path("Linux_x86_64/bin") / path.relative_to(home / "Linux_x86_64/bin"))
            for path in (home / "Linux_x86_64/bin").rglob("*")
            if path.is_file()
        ]
        + [(home / name, Path(name)) for name in ("netMHCpan", "netMHCpan-4.2.readme", "netMHCpan.1")]
    )
    if not source_files or len(source_files) > MAX_TOOL_FILES:
        raise ValueError("Unexpected model snapshot file count")
    records = []
    archive_path = archive_dir / "netMHCpan-4.2.tar"
    with tarfile.open(archive_path, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for source, relative in source_files:
            record = file_record(source)
            archive.add(source, arcname=str(relative), recursive=False)
            records.append({"source": str(source.resolve()), "snapshot": str(relative), **record})
    manifest = {
        "source_home": str(home.resolve()),
        "archive": file_record(archive_path),
        "files": records,
    }
    (archive_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_tool_snapshot(tool_dir: Path, manifest: dict) -> None:
    """Verify that inference did not alter its frozen model or calibration files."""
    files = manifest["files"]
    assert files, "Model provenance is empty"
    assert len(files) <= MAX_TOOL_FILES, "Model manifest exceeds its bounded size"
    for record in files:
        if file_record(tool_dir / record["snapshot"])["sha256"] != record["sha256"]:
            raise ValueError(f"Frozen model file changed: {record['snapshot']}")


def predict_archived(peptides: tuple[str, ...], manifest: dict, output_dir: Path, timeout_seconds: int) -> list[dict]:
    """Extract verified model bytes to short paths required by the legacy binary."""
    archive_path = Path(manifest["archive"]["path"])
    assert archive_path.is_file()
    assert file_record(archive_path)["sha256"] == manifest["archive"]["sha256"]
    with tempfile.TemporaryDirectory(prefix="epi_", dir="/tmp") as directory:
        tool_dir = Path(directory) / "nm"
        tool_dir.mkdir(mode=0o700)
        assert len(str(tool_dir)) < 64, "NetMHCpan requires short runtime paths"
        with tarfile.open(archive_path, mode="r") as archive:
            archive.extractall(tool_dir, filter="data")
        (tool_dir / "Linux_x86_64/data").symlink_to("../data", target_is_directory=True)
        validate_tool_snapshot(tool_dir, manifest)
        predictions = predict(peptides, tool_dir, output_dir, timeout_seconds)
        validate_tool_snapshot(tool_dir, manifest)
    return predictions


def prepare_peptide_input(peptides: tuple[str, ...], tool_dir: Path, output_dir: Path) -> Path:
    """Copy exact input spellings to the binary's short runtime path."""
    assert peptides
    assert tool_dir.is_dir()
    peptide_input = output_dir / "inputs/peptides.pep"
    peptide_input.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    peptide_text = "\n".join(peptides) + "\n"
    if peptide_input.exists():
        assert peptide_input.read_text() == peptide_text
    else:
        peptide_input.write_text(peptide_text)
    local_input = tool_dir / "peptides.pep"
    local_input.write_text(peptide_text)
    assert file_record(local_input)["sha256"] == file_record(peptide_input)["sha256"]
    return local_input


def predict(peptides: tuple[str, ...], tool_dir: Path, output_dir: Path, timeout_seconds: int) -> list[dict]:
    """Run one complete EL batch and retain both successful and unsuccessful ranks."""
    assert 0 < timeout_seconds <= 1_050
    assert len(peptides) <= MAX_ROWS
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(mode=0o750, exist_ok=False)
    temporary = tool_dir.parent / "tmp"
    temporary.mkdir(mode=0o700, exist_ok=False)
    local_input = prepare_peptide_input(peptides, tool_dir, output_dir)
    platform = tool_dir / "Linux_x86_64"
    binary = platform / "bin/netMHCpan-4.2"
    command = [
        str(binary),
        "-rdir",
        str(platform),
        "-p",
        "-f",
        str(local_input),
        "-a",
        ALLELE,
        "-mode",
        "0",
        "-t",
        "-99.9",
    ]
    environment = {
        **os.environ,
        "NMHOME": str(tool_dir),
        "NETMHCpan": str(platform),
        "TMPDIR": str(temporary),
        "OMP_NUM_THREADS": "1",
        "PWD": str(tool_dir),
    }
    layout = {
        "cwd": str(tool_dir),
        "NETMHCpan": str(platform),
        "NMHOME": str(tool_dir),
        "TMPDIR": str(temporary),
        "runtime_peptide_input": file_record(local_input),
        "authoritative_peptide_input": file_record(output_dir / "inputs/peptides.pep"),
        "model_layout": "node-local extraction from the shared hashed archive",
    }
    (raw_dir / "runtime_layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    (raw_dir / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (raw_dir / "netmhcpan.stdout.txt").open("w") as stdout, (raw_dir / "netmhcpan.stderr.txt").open("w") as stderr:
        # The executable is a frozen copy of the explicitly configured installation.
        subprocess.run(  # noqa: S603
            command, stdout=stdout, stderr=stderr, env=environment, cwd=tool_dir, check=True, timeout=timeout_seconds
        )
    return parse_predictions((raw_dir / "netmhcpan.stdout.txt").read_text(), peptides)


def write_predictions(predictions: list[dict], destination: Path) -> None:
    """Write the complete prediction set in the original screen order."""
    assert predictions, "No predictions to export"
    assert len({row["peptide"] for row in predictions}) == len(predictions)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(predictions)


@app.command()
def main(
    input_dir: Path = typer.Option(..., exists=True, file_okay=False, help="Frozen inputs with manifest.json."),
    netmhcpan_home: Path = typer.Option(..., exists=True, file_okay=False, help="Installed NetMHCpan 4.2 directory."),
    output_dir: Path = typer.Option(Path("results/episcan_binding"), file_okay=False, help="Fresh run directory."),
    timeout_seconds: int = typer.Option(900, min=1, max=1_050, help="Maximum NetMHCpan runtime."),
) -> None:
    """Predict HLA-A02:01 EL scores without changing screen membership or positivity."""
    started = datetime.now(UTC)
    timer = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o750)
    destination = output_dir / "binding_predictions.csv"
    assert not destination.exists(), f"Prediction export already exists: {destination}"
    assert not (output_dir / "receipt.json").exists(), "Completed run cannot be overwritten"
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "prediction.log")
    peptides, input_manifest = validate_inputs(input_dir)
    logger.info("Validated {} exact assay-encoded sequences", len(peptides))
    archive_dir = output_dir / "tool_archive"
    model_manifest = freeze_tool(netmhcpan_home, archive_dir)
    frozen_at = time.perf_counter()
    predictions = predict_archived(peptides, model_manifest, output_dir, timeout_seconds)
    predicted_at = time.perf_counter()
    write_predictions(predictions, destination)
    receipt = {
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "command": sys.argv,
        "python": {"executable": sys.executable, "version": sys.version},
        "dependencies": {name: version(name) for name in ("typer", "loguru")},
        "producer": file_record(Path(__file__)),
        "input_manifest": file_record(input_dir / "manifest.json"),
        "input_sources": input_manifest,
        "model_manifest": file_record(output_dir / "tool_archive/data_manifest.json"),
        "allele": ALLELE,
        "mode": "EL antigen presentation; mode 0; no context",
        "sequence_normalization": "none; exact assay spelling including I and L",
        "prediction_filter": "none; NetMHCpan -t -99.9 prints every prediction",
        "assay_membership_and_positivity": "frozen input table retained byte-for-byte",
        "input_sequence_count": len(peptides),
        "prediction_sequence_count": len(predictions),
        "missing_sequences": [],
        "extra_sequences": [],
        "duplicate_sequences": [],
        "artifacts": {
            name: file_record(output_dir / name)
            for name in (
                "binding_predictions.csv",
                "raw/netmhcpan.stdout.txt",
                "raw/netmhcpan.stderr.txt",
                "raw/command.json",
                "raw/runtime_layout.json",
                "inputs/peptides.pep",
            )
        },
        "timing_seconds": {
            "validate_and_freeze": frozen_at - timer,
            "extract_validate_and_infer": predicted_at - frozen_at,
            "verify_and_export": time.perf_counter() - predicted_at,
        },
    }
    (output_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Exported all {} predictions to {}", len(predictions), destination)


if __name__ == "__main__":
    app()
