"""Build, validate, and finalize batch-aligned InstaNovo inference chunks."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import typer

from experiments.benchmark.registry import load_models

app = typer.Typer(add_completion=False, help="Manage resumable batch-aligned InstaNovo chunks.")
SCHEMA_VERSION = 3
MANIFEST_FIELDS = [
    "model",
    "accelerator_profile",
    "cell",
    "species",
    "source_mgf",
    "source_sha256",
    "source_spectra",
    "chunk_index",
    "chunk_count",
    "start_byte",
    "end_byte",
    "chunk_spectra",
    "padding_spectra",
    "chunk_sha256",
    "chunk_output",
    "final_output",
    "batch_size",
    "seed",
    "runtime_key",
]
IDENTIFIER_COLUMNS = ("experiment_name", "prediction_id", "spectrum_id", "scan_number")


@dataclass(frozen=True)
class ChunkRecord:
    """One independently executable InstaNovo chunk."""

    accelerator_profile: str
    model: str
    cell: str
    species: str
    source_mgf: str
    source_sha256: str
    source_spectra: int
    chunk_index: int
    chunk_count: int
    start_byte: int
    end_byte: int
    chunk_spectra: int
    padding_spectra: int
    chunk_sha256: str
    chunk_output: str
    final_output: str
    batch_size: int
    seed: int
    runtime_key: str

    @classmethod
    def from_row(cls, row: dict[str, str]) -> ChunkRecord:
        """Parse one TSV row.

        Parameters
        ----------
        row : dict[str, str]
            Raw manifest row.

        Returns
        -------
        ChunkRecord
            Typed chunk record.
        """
        integer_fields = {
            "source_spectra",
            "chunk_index",
            "chunk_count",
            "start_byte",
            "end_byte",
            "chunk_spectra",
            "padding_spectra",
            "batch_size",
            "seed",
        }
        values: dict[str, Any] = {key: int(value) if key in integer_fields else value for key, value in row.items()}
        return cls(**values)


@dataclass(frozen=True)
class _Span:
    start_byte: int
    end_byte: int
    spectra: int
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _manifest_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".manifest.json")


def _directory_identity(path: Path) -> dict[str, str]:
    if not path.is_dir():
        raise FileNotFoundError(f"knapsack directory not found: {path}")
    return {str(file.relative_to(path)): _sha256(file) for file in sorted(path.iterdir()) if file.is_file()}


def _runtime_identities(knapsack_path: Path) -> dict[str, dict[str, Any]]:
    models = load_models("experiments/benchmark/config/models.yaml")
    pixi_lock = Path("experiments/benchmark/envs/pixi.lock")
    base_checkpoint = Path(models["InstaNovo"].checkpoint)
    base_checkpoint_sha256 = _sha256(base_checkpoint)
    shared = {
        "pixi_lock_sha256": _sha256(pixi_lock),
        "knapsack": _directory_identity(knapsack_path),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "chunk_module_sha256": _sha256(Path(__file__)),
        "chunk_runner_sha256": _sha256(Path("experiments/benchmark/instanovo_chunk.sbatch")),
        "seeded_cli_sha256": _sha256(Path("experiments/benchmark/instanovo_seeded.py")),
    }
    identities: dict[str, dict[str, Any]] = {}
    for model, runner_dir in (("InstaNovo", "instanovo"), ("InstaNovo+", "instanovo-plus")):
        spec = models[model]
        checkpoint = Path(spec.checkpoint)
        value = {
            **shared,
            "model": model,
            "checkpoint_sha256": (base_checkpoint_sha256 if checkpoint == base_checkpoint else _sha256(checkpoint)),
            "runner_sha256": _sha256(Path(f"experiments/benchmark/model_runners/{runner_dir}/run.sh")),
        }
        identities[model] = {"key": _digest_json(value), "value": value}
    return identities


def _make_span(start_byte: int | None, end_byte: int, spectra: int, digest: Any | None) -> _Span:
    if start_byte is None or digest is None:
        raise RuntimeError("internal MGF chunk state is incomplete")
    return _Span(start_byte, end_byte, spectra, digest.hexdigest())


def _index_mgf(  # noqa: C901 - one streaming state machine validates and indexes MGF boundaries
    path: Path, chunk_size: int
) -> tuple[str, int, list[_Span]]:
    source_digest = hashlib.sha256()
    chunk_digest: Any | None = None
    spans: list[_Span] = []
    chunk_start: int | None = None
    chunk_spectra = 0
    total_spectra = 0
    offset = 0
    in_spectrum = False

    with path.open("rb") as handle:
        for line in handle:
            line_start = offset
            offset += len(line)
            source_digest.update(line)
            if line.startswith(b"BEGIN IONS"):
                if in_spectrum:
                    raise ValueError(f"nested BEGIN IONS in {path} at byte {line_start}")
                in_spectrum = True
                if chunk_start is None:
                    chunk_start = line_start
                    chunk_digest = hashlib.sha256()
            if chunk_digest is not None:
                chunk_digest.update(line)
            if line.startswith(b"END IONS"):
                if not in_spectrum:
                    raise ValueError(f"END IONS without BEGIN IONS in {path} at byte {line_start}")
                in_spectrum = False
                chunk_spectra += 1
                total_spectra += 1
                if chunk_spectra == chunk_size:
                    spans.append(_make_span(chunk_start, offset, chunk_spectra, chunk_digest))
                    chunk_start = None
                    chunk_digest = None
                    chunk_spectra = 0

    if in_spectrum:
        raise ValueError(f"unterminated spectrum in {path}")
    if chunk_spectra:
        spans.append(_make_span(chunk_start, offset, chunk_spectra, chunk_digest))
    if not spans:
        raise ValueError(f"no spectra found in {path}")
    return source_digest.hexdigest(), total_spectra, spans


def _read_source_manifest(path: Path) -> list[tuple[str, str, str, Path, Path]]:
    rows: list[tuple[str, str, str, Path, Path]] = []
    with path.open(newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            if len(row) != 7:
                raise ValueError(f"{path}:{line_number}: expected 7 columns, got {len(row)}")
            model, cell, species, source, output, _reason, _size = row
            if model not in {"InstaNovo", "InstaNovo+"}:
                raise ValueError(f"{path}:{line_number}: unsupported model {model!r}")
            source_path = Path(source)
            if source_path.stem != species:
                raise ValueError(f"{path}:{line_number}: species {species!r} does not match {source_path.stem!r}")
            rows.append((model, cell, species, source_path, Path(output)))
    if not rows:
        raise ValueError(f"empty source manifest: {path}")
    return rows


def _read_records(path: Path) -> list[ChunkRecord]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != MANIFEST_FIELDS:
            raise ValueError(f"unexpected chunk manifest columns in {path}: {reader.fieldnames}")
        return [ChunkRecord.from_row(row) for row in reader]


def _record_at(path: Path, task_id: int) -> ChunkRecord:
    records = _read_records(path)
    if task_id < 1 or task_id > len(records):
        raise ValueError(f"task ID {task_id} outside 1..{len(records)}")
    return records[task_id - 1]


def _output_identity(record: ChunkRecord) -> dict[str, Any]:
    value = asdict(record)
    value.pop("chunk_output")
    value.pop("final_output")
    return value


def _csv_rows(path: Path) -> int:
    with path.open(newline="") as handle:
        return max(0, sum(1 for _ in csv.reader(handle)) - 1)


def _expected_output_manifest(record: ChunkRecord, output: Path) -> dict[str, Any]:
    identity = _output_identity(record)
    return {
        "schema_version": SCHEMA_VERSION,
        "cache_key": _digest_json(identity),
        "identity": identity,
        "output": {
            "path": str(Path(record.chunk_output).resolve()),
            "rows": _csv_rows(output),
            "bytes": output.stat().st_size,
            "sha256": _sha256(output),
        },
    }


def _validate_record_output(record: ChunkRecord) -> tuple[bool, str]:
    output = Path(record.chunk_output)
    manifest = _manifest_path(output)
    if not output.is_file() or not manifest.is_file():
        return False, f"missing output or manifest: {output}"
    try:
        with manifest.open() as handle:
            observed = json.load(handle)
        expected = _expected_output_manifest(record, output)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return False, f"invalid cached output {output}: {error}"
    if expected["output"]["rows"] != record.chunk_spectra:
        return False, f"row mismatch for {output}: {expected['output']['rows']} != {record.chunk_spectra}"
    if observed != expected:
        return False, f"provenance mismatch for {output}"
    return True, f"valid cached output: {output}"


def _write_records(path: Path, records: list[ChunkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(asdict(record) for record in records)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


@app.command("build-manifest")
def build_manifest(  # noqa: C901, PLR0912, PLR0913 - validates one explicit execution contract
    source_manifest: Path,
    output_manifest: Path,
    chunk_root: Path,
    knapsack_path: Path,
    chunk_size: int = 49_152,
    instanovo_batch_size: int = 128,
    instanovoplus_batch_size: int = 32,
    seed: int = 101,
    instanovo_accelerator_profile: str = "h100",
    instanovoplus_accelerator_profile: str = "h100",
    model_filter: str | None = None,
    index_workers: int = 1,
) -> None:
    """Index source MGFs and write a content-addressed chunk manifest.

    Parameters
    ----------
    source_manifest : pathlib.Path
        Seven-column per-species reinference manifest.
    output_manifest : pathlib.Path
        Destination chunk TSV with a header.
    chunk_root : pathlib.Path
        Persistent directory for per-chunk prediction CSVs.
    knapsack_path : pathlib.Path
        Persisted InstaNovo knapsack directory used by every chunk.
    chunk_size : int, optional
        Spectra per chunk. Must be divisible by both active batch sizes.
    instanovo_batch_size : int, optional
        Production batch size for InstaNovo.
    instanovoplus_batch_size : int, optional
        Production batch size for InstaNovo+.
    seed : int, optional
        Base inference seed. Each chunk adds its zero-based index.
    instanovo_accelerator_profile : str, optional
        Required accelerator profile for InstaNovo chunks.
    instanovoplus_accelerator_profile : str, optional
        Required accelerator profile for InstaNovo+ chunks.
    model_filter : str or None, optional
        If set, emit chunks only for this model.
    index_workers : int, optional
        Number of source MGFs to index concurrently.
    """
    if chunk_size <= 0:
        raise typer.BadParameter("chunk_size must be positive")
    if seed < 0:
        raise typer.BadParameter("seed must be non-negative")
    if index_workers <= 0:
        raise typer.BadParameter("index_workers must be positive")
    batch_sizes = {"InstaNovo": instanovo_batch_size, "InstaNovo+": instanovoplus_batch_size}
    for model, batch_size in batch_sizes.items():
        if batch_size <= 0 or chunk_size % batch_size:
            raise typer.BadParameter(f"chunk_size {chunk_size} must be divisible by {model} batch size {batch_size}")
    accelerator_profiles = {
        "InstaNovo": instanovo_accelerator_profile,
        "InstaNovo+": instanovoplus_accelerator_profile,
    }
    supported_profiles = {"h100", "h100_pcie_1g.10gb"}
    unsupported_profiles = set(accelerator_profiles.values()) - supported_profiles
    if unsupported_profiles:
        raise typer.BadParameter(f"unsupported accelerator profiles: {sorted(unsupported_profiles)}")
    if model_filter is not None and model_filter not in accelerator_profiles:
        raise typer.BadParameter(f"unsupported model filter: {model_filter!r}")

    source_rows = _read_source_manifest(source_manifest)
    runtimes = _runtime_identities(knapsack_path)
    if model_filter is not None:
        source_rows = [row for row in source_rows if row[0] == model_filter]
        if not source_rows:
            raise ValueError(f"source manifest has no rows for {model_filter}")
    unique_sources = list(dict.fromkeys(row[3] for row in source_rows))
    if index_workers == 1:
        source_indexes = {source: _index_mgf(source, chunk_size) for source in unique_sources}
    else:
        with ProcessPoolExecutor(max_workers=index_workers) as executor:
            futures = {source: executor.submit(_index_mgf, source, chunk_size) for source in unique_sources}
            source_indexes = {source: future.result() for source, future in futures.items()}
    records: list[ChunkRecord] = []
    for model, cell, species, source, final_output in source_rows:
        source_sha, source_spectra, spans = source_indexes[source]
        model_dir = "instanovoplus" if model == "InstaNovo+" else "instanovo"
        for chunk_index, span in enumerate(spans):
            chunk_output = chunk_root / model_dir / cell / species / f"chunk_{chunk_index:05d}.csv"
            records.append(
                ChunkRecord(
                    model=model,
                    cell=cell,
                    accelerator_profile=accelerator_profiles[model],
                    species=species,
                    source_mgf=str(source.resolve()),
                    source_sha256=source_sha,
                    source_spectra=source_spectra,
                    chunk_index=chunk_index,
                    chunk_count=len(spans),
                    start_byte=span.start_byte,
                    end_byte=span.end_byte,
                    chunk_spectra=span.spectra,
                    padding_spectra=(-span.spectra) % batch_sizes[model] if model == "InstaNovo+" else 0,
                    chunk_sha256=span.sha256,
                    chunk_output=str(chunk_output.resolve()),
                    final_output=str(final_output.resolve()),
                    batch_size=batch_sizes[model],
                    seed=seed + chunk_index,
                    runtime_key=runtimes[model]["key"],
                )
            )

    _write_records(output_manifest, records)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "source_manifest": str(source_manifest.resolve()),
        "source_manifest_sha256": _sha256(source_manifest),
        "chunk_size": chunk_size,
        "base_seed": seed,
        "accelerator_profiles": accelerator_profiles,
        "model_filter": model_filter,
        "task_count": len(records),
        "index_workers": index_workers,
        "runtime": runtimes,
    }
    _write_json_atomic(output_manifest.with_suffix(output_manifest.suffix + ".metadata.json"), metadata)
    typer.echo(f"wrote {len(records)} tasks to {output_manifest}")


@app.command("filter-manifest")
def filter_manifest(manifest: Path, model: str, output_manifest: Path) -> None:
    """Select one model from an indexed chunk manifest without rescanning MGFs.

    Parameters
    ----------
    manifest : pathlib.Path
        Combined chunk manifest.
    model : str
        Model to retain: ``InstaNovo`` or ``InstaNovo+``.
    output_manifest : pathlib.Path
        Destination model-specific manifest.
    """
    if model not in {"InstaNovo", "InstaNovo+"}:
        raise typer.BadParameter(f"unsupported model: {model!r}")
    records = [record for record in _read_records(manifest) if record.model == model]
    if not records:
        raise ValueError(f"{manifest} has no records for {model}")
    _write_records(output_manifest, records)

    metadata_path = manifest.with_suffix(manifest.suffix + ".metadata.json")
    with metadata_path.open() as handle:
        metadata = json.load(handle)
    metadata["parent_manifest"] = str(manifest.resolve())
    metadata["parent_manifest_sha256"] = _sha256(manifest)
    metadata["model_filter"] = model
    metadata["task_count"] = len(records)
    _write_json_atomic(output_manifest.with_suffix(output_manifest.suffix + ".metadata.json"), metadata)
    typer.echo(f"wrote {len(records)} {model} tasks to {output_manifest}")


@app.command("task-count")
def task_count(manifest: Path) -> None:
    """Print the number of chunk tasks.

    Parameters
    ----------
    manifest : pathlib.Path
        Chunk manifest path.
    """
    typer.echo(str(len(_read_records(manifest))))


def _last_spectrum(path: Path) -> bytes:
    current: list[bytes] = []
    last: bytes | None = None
    in_spectrum = False
    with path.open("rb") as handle:
        for line in handle:
            if line.startswith(b"BEGIN IONS"):
                if in_spectrum:
                    raise ValueError(f"nested BEGIN IONS in extracted chunk: {path}")
                current = [line]
                in_spectrum = True
            elif in_spectrum:
                current.append(line)
            if line.startswith(b"END IONS"):
                if not in_spectrum:
                    raise ValueError(f"END IONS without BEGIN IONS in extracted chunk: {path}")
                last = b"".join(current)
                current = []
                in_spectrum = False
    if in_spectrum or last is None:
        raise ValueError(f"cannot identify final complete spectrum in {path}")
    return last


@app.command()
def extract(manifest: Path, task_id: int, output_mgf: Path) -> None:
    """Extract and verify one indexed MGF byte range.

    Parameters
    ----------
    manifest : pathlib.Path
        Chunk manifest path.
    task_id : int
        One-indexed manifest row.
    output_mgf : pathlib.Path
        Node-local MGF destination.
    """
    record = _record_at(manifest, task_id)
    remaining = record.end_byte - record.start_byte
    digest = hashlib.sha256()
    output_mgf.parent.mkdir(parents=True, exist_ok=True)
    with Path(record.source_mgf).open("rb") as source, output_mgf.open("wb") as output:
        source.seek(record.start_byte)
        while remaining:
            block = source.read(min(1 << 20, remaining))
            if not block:
                raise ValueError(f"short read from {record.source_mgf}")
            output.write(block)
            digest.update(block)
            remaining -= len(block)
    with output_mgf.open("rb") as output:
        spectra = sum(line.startswith(b"BEGIN IONS") for line in output)
    if digest.hexdigest() != record.chunk_sha256:
        raise ValueError(f"chunk hash mismatch for task {task_id}")
    if spectra != record.chunk_spectra:
        raise ValueError(f"chunk spectrum mismatch for task {task_id}: {spectra} != {record.chunk_spectra}")
    if record.padding_spectra:
        last_spectrum = _last_spectrum(output_mgf)
        with output_mgf.open("ab") as output:
            for _ in range(record.padding_spectra):
                output.write(last_spectrum)
    typer.echo(f"extracted task {task_id}: {spectra} source spectra + {record.padding_spectra} padding spectra")


@app.command("validate-output")
def validate_output(manifest: Path, task_id: int) -> None:
    """Validate one reusable chunk output and its provenance.

    Parameters
    ----------
    manifest : pathlib.Path
        Chunk manifest path.
    task_id : int
        One-indexed manifest row.
    """
    valid, detail = _validate_record_output(_record_at(manifest, task_id))
    typer.echo(detail)
    if not valid:
        raise typer.Exit(1)


def _copy_prediction_rows(source_csv: Path, destination: Any, keep_rows: int) -> None:
    with source_csv.open(newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"headerless prediction output: {source_csv}")
        writer = csv.DictWriter(destination, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        written = 0
        for row in reader:
            if written == keep_rows:
                break
            writer.writerow(row)
            written += 1
    if written != keep_rows:
        raise ValueError(f"prediction output has only {written} rows, expected at least {keep_rows}: {source_csv}")


@app.command("publish-output")
def publish_output(manifest: Path, task_id: int, source_csv: Path) -> None:
    """Atomically publish and record one complete chunk CSV.

    Parameters
    ----------
    manifest : pathlib.Path
        Chunk manifest path.
    task_id : int
        One-indexed manifest row.
    source_csv : pathlib.Path
        Completed node-local prediction CSV.
    """
    record = _record_at(manifest, task_id)
    rows = _csv_rows(source_csv)
    padded_rows = record.chunk_spectra + record.padding_spectra
    if rows != padded_rows:
        raise ValueError(f"chunk output has {rows} rows, expected {padded_rows}: {source_csv}")
    destination = Path(record.chunk_output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        if record.padding_spectra:
            with os.fdopen(fd, "w", newline="") as output:
                _copy_prediction_rows(source_csv, output, record.chunk_spectra)
                output.flush()
                os.fsync(output.fileno())
        else:
            with source_csv.open("rb") as source, os.fdopen(fd, "wb") as output:
                shutil.copyfileobj(source, output, length=1 << 20)
                output.flush()
                os.fsync(output.fileno())
        os.replace(tmp_name, destination)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    _write_json_atomic(_manifest_path(destination), _expected_output_manifest(record, destination))
    typer.echo(f"published task {task_id}: {destination}")


def _final_identity(records: list[ChunkRecord]) -> dict[str, Any]:
    first = records[0]
    return {
        "model": first.model,
        "accelerator_profile": first.accelerator_profile,
        "cell": first.cell,
        "species": first.species,
        "source_mgf": first.source_mgf,
        "source_sha256": first.source_sha256,
        "source_spectra": first.source_spectra,
        "batch_size": first.batch_size,
        "runtime_key": first.runtime_key,
        "chunk_cache_keys": [_digest_json(_output_identity(record)) for record in records],
    }


def _validate_final(output: Path, expected_identity: dict[str, Any]) -> bool:
    manifest = _manifest_path(output)
    if not output.is_file() or not manifest.is_file():
        return False
    try:
        with manifest.open() as handle:
            observed = json.load(handle)
        expected = {
            "schema_version": SCHEMA_VERSION,
            "cache_key": _digest_json(expected_identity),
            "identity": expected_identity,
            "output": {
                "path": str(output.resolve()),
                "rows": _csv_rows(output),
                "bytes": output.stat().st_size,
                "sha256": _sha256(output),
            },
        }
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return observed == expected and expected["output"]["rows"] == expected_identity["source_spectra"]


def _validate_group(output: Path, records: list[ChunkRecord]) -> None:
    first = records[0]
    if [record.chunk_index for record in records] != list(range(first.chunk_count)):
        raise ValueError(f"non-contiguous chunks for {output}")
    group_identity = (
        first.model,
        first.accelerator_profile,
        first.cell,
        first.species,
        first.source_sha256,
        first.runtime_key,
        first.batch_size,
    )
    if any(
        (
            record.model,
            record.accelerator_profile,
            record.cell,
            record.species,
            record.source_sha256,
            record.runtime_key,
            record.batch_size,
        )
        != group_identity
        for record in records
    ):
        raise ValueError(f"mixed chunk identities for {output}")
    for record in records:
        valid, detail = _validate_record_output(record)
        if not valid:
            raise ValueError(detail)


def _validated_header(record: ChunkRecord, observed: list[str] | None, expected: list[str] | None) -> list[str]:
    if observed is None:
        raise ValueError(f"headerless chunk output: {record.chunk_output}")
    if expected is not None and observed != expected:
        raise ValueError(f"header mismatch in {record.chunk_output}")
    missing = set(IDENTIFIER_COLUMNS) - set(observed)
    if missing:
        raise ValueError(f"missing identifier columns in {record.chunk_output}: {sorted(missing)}")
    return observed


def _concatenate_records(destination: Any, records: list[ChunkRecord]) -> int:
    first = records[0]
    writer: csv.DictWriter[str] | None = None
    fieldnames: list[str] | None = None
    total_rows = 0
    for record in records:
        with Path(record.chunk_output).open(newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = _validated_header(record, reader.fieldnames, fieldnames)
            if writer is None:
                writer = csv.DictWriter(destination, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()
            chunk_rows = 0
            for row in reader:
                row["experiment_name"] = first.species
                row["prediction_id"] = str(total_rows)
                row["spectrum_id"] = f"{first.species}:{total_rows}"
                row["scan_number"] = str(total_rows)
                writer.writerow(row)
                total_rows += 1
                chunk_rows += 1
            if chunk_rows != record.chunk_spectra:
                raise ValueError(
                    f"chunk row count changed during finalize: {record.chunk_output}: "
                    f"{chunk_rows} != {record.chunk_spectra}"
                )
    if total_rows != first.source_spectra:
        raise ValueError(f"final row mismatch: {total_rows} != {first.source_spectra}")
    return total_rows


def _publish_concatenation(output: Path, records: list[ChunkRecord]) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    try:
        with os.fdopen(fd, "w", newline="") as destination:
            total_rows = _concatenate_records(destination, records)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(tmp_name, output)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return total_rows


def _write_final_manifest(output: Path, identity: dict[str, Any], rows: int) -> None:
    value = {
        "schema_version": SCHEMA_VERSION,
        "cache_key": _digest_json(identity),
        "identity": identity,
        "output": {
            "path": str(output.resolve()),
            "rows": rows,
            "bytes": output.stat().st_size,
            "sha256": _sha256(output),
        },
    }
    _write_json_atomic(_manifest_path(output), value)


@app.command()
def finalize(manifest: Path) -> None:
    """Concatenate complete chunks and restore whole-file identifiers.

    Parameters
    ----------
    manifest : pathlib.Path
        Chunk manifest path.
    """
    groups: dict[str, list[ChunkRecord]] = defaultdict(list)
    for record in _read_records(manifest):
        groups[record.final_output].append(record)

    for output_name, group in groups.items():
        output = Path(output_name)
        records = sorted(group, key=lambda record: record.chunk_index)
        _validate_group(output, records)
        identity = _final_identity(records)
        if _validate_final(output, identity):
            typer.echo(f"valid final output; skipping: {output}")
            continue
        total_rows = _publish_concatenation(output, records)
        _write_final_manifest(output, identity, total_rows)
        typer.echo(f"published {output}: {total_rows} rows from {len(records)} chunks")


if __name__ == "__main__":
    app()
