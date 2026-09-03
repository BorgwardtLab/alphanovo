"""Attest and atomically publish the complete RNoVA v0.8.3 five-species cell."""

import csv
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import typer

from experiments.benchmark.derive_five_v083_predictions import EXPECTED_SPECIES_COUNTS

SUITE_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628")
STAGED_CELL = "five_v083_deleaked"
CANONICAL_CELL = "five_deleaked"
DEFAULT_MGF_DIR = SUITE_ROOT / "curated" / STAGED_CELL / "mgf"
DEFAULT_STAGED_DIR = SUITE_ROOT / "predictions" / "RNoVA" / STAGED_CELL
DEFAULT_CANONICAL_DIR = SUITE_ROOT / "predictions" / "RNoVA" / CANONICAL_CELL
REGISTERED_SPECIES = tuple(EXPECTED_SPECIES_COUNTS)
if len(REGISTERED_SPECIES) != 5:
    raise RuntimeError(f"RNoVA promotion requires exactly five registered species, found {len(REGISTERED_SPECIES)}")
MANIFEST_NAME = "manifest.json"
_HASH_CHUNK_BYTES = 1024 * 1024
_RENAME_NOREPLACE = 1
_AT_FDCWD = -100
_UNSUPPORTED_RENAMEAT2 = frozenset({errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP})

app = typer.Typer(add_completion=False, help="Promote the complete staged RNoVA five-species cell.")


def _require_directory(path: Path, label: str) -> None:
    """Require one real, non-symlink directory."""
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"{label} is not a directory: {path}")


def _require_exact_files(directory: Path, expected_names: set[str], label: str) -> dict[str, Path]:
    """Return exactly the expected regular files from ``directory``."""
    _require_directory(directory, label)
    entries = {entry.name: entry for entry in directory.iterdir()}
    missing = sorted(expected_names - entries.keys())
    unexpected = sorted(entries.keys() - expected_names)
    if missing or unexpected:
        raise ValueError(
            f"{label} files differ from the registered species; missing={missing}, unexpected={unexpected}"
        )
    for name, path in entries.items():
        if path.is_symlink():
            raise ValueError(f"{label} file must not be a symlink: {path}")
        if not path.is_file():
            raise ValueError(f"{label} entry must be a regular file: {path}")
        if path.name != name:
            raise AssertionError("directory entry name changed during validation")
    return entries


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mgf_rows(path: Path) -> int:
    """Count spectra in one authoritative MGF."""
    rows = 0
    with path.open("rb") as handle:
        for line in handle:
            if line.rstrip(b"\r\n") == b"BEGIN IONS":
                rows += 1
    if rows == 0:
        raise ValueError(f"authoritative MGF contains no spectra: {path}")
    return rows


def _csv_rows(path: Path) -> int:
    """Count and structurally validate data records in one prediction CSV."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, None)
        if header is None or not header or any(not column for column in header):
            raise ValueError(f"prediction CSV has no valid header: {path}")
        rows = 0
        for row in reader:
            if not row or len(row) != len(header):
                raise ValueError(f"prediction CSV has a malformed data row at index {rows}: {path}")
            rows += 1
    return rows


def _attest_files(mgf_dir: Path, staged_dir: Path, canonical_dir: Path) -> list[dict[str, Any]]:
    """Validate and attest every authoritative MGF and staged CSV."""
    mgf_names = {f"{species}.mgf" for species in REGISTERED_SPECIES}
    csv_names = {f"{species}.csv" for species in REGISTERED_SPECIES}
    mgfs = _require_exact_files(mgf_dir, mgf_names, "authoritative MGF directory")
    csvs = _require_exact_files(staged_dir, csv_names, "staged prediction directory")
    files: list[dict[str, Any]] = []
    for species in REGISTERED_SPECIES:
        mgf_path = mgfs[f"{species}.mgf"]
        csv_path = csvs[f"{species}.csv"]
        mgf_rows = _mgf_rows(mgf_path)
        csv_rows = _csv_rows(csv_path)
        if csv_rows != mgf_rows:
            raise ValueError(f"{species} prediction rows differ from authoritative MGF: {csv_rows} != {mgf_rows}")
        files.extend(
            (
                _file_attestation(species, "authoritative_mgf", mgf_path.resolve(strict=True), mgf_rows),
                _file_attestation(species, "prediction_csv", canonical_dir / csv_path.name, csv_rows, csv_path),
            )
        )
    return files


def _file_attestation(
    species: str,
    role: str,
    published_path: Path,
    rows: int,
    content_path: Path | None = None,
) -> dict[str, Any]:
    """Build one deterministic file-attestation record."""
    source = published_path if content_path is None else content_path
    return {
        "species": species,
        "role": role,
        "path": str(published_path),
        "rows": rows,
        "sha256": _sha256(source),
    }


def _manifest(files: list[dict[str, Any]], staged_dir: Path, canonical_dir: Path) -> dict[str, Any]:
    """Build the deterministic publication manifest."""
    expected_file_count = len(REGISTERED_SPECIES) * 2
    if len(files) != expected_file_count:
        raise AssertionError(f"expected {expected_file_count} attestations, found {len(files)}")
    return {
        "schema_version": 1,
        "model": "RNoVA",
        "cell": canonical_dir.name,
        "staging_cell": staged_dir.name,
        "species": list(REGISTERED_SPECIES),
        "files": files,
        "total_prediction_rows": sum(record["rows"] for record in files if record["role"] == "prediction_csv"),
    }


def _write_manifest_atomic(staged_dir: Path, manifest: dict[str, Any]) -> Path:
    """Atomically install ``manifest.json`` inside the still-private staging directory."""
    destination = staged_dir / MANIFEST_NAME
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{MANIFEST_NAME}.", suffix=".tmp", dir=staged_dir)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def _verify_attestations(
    files: list[dict[str, Any]],
    mgf_dir: Path,
    staged_dir: Path,
    canonical_dir: Path,
) -> None:
    """Revalidate the attested payload immediately before publication."""
    mgf_names = {f"{species}.mgf" for species in REGISTERED_SPECIES}
    staged_names = {f"{species}.csv" for species in REGISTERED_SPECIES} | {MANIFEST_NAME}
    _require_exact_files(mgf_dir, mgf_names, "authoritative MGF directory")
    _require_exact_files(staged_dir, staged_names, "attested staging directory")
    for record in files:
        species = record["species"]
        role = record["role"]
        if role == "authoritative_mgf":
            content_path = mgf_dir / f"{species}.mgf"
            rows = _mgf_rows(content_path)
        elif role == "prediction_csv":
            content_path = staged_dir / f"{species}.csv"
            rows = _csv_rows(content_path)
            expected_path = canonical_dir / content_path.name
            if record["path"] != str(expected_path):
                raise ValueError(f"prediction manifest path is not canonical: {record['path']}")
        else:
            raise ValueError(f"unknown attestation role: {role!r}")
        if rows != record["rows"] or _sha256(content_path) != record["sha256"]:
            raise ValueError(f"attested file changed before publication: {content_path}")


def _rename_directory_locked(source: Path, destination: Path) -> None:
    """Serialize an atomic plain rename when no-replace flags are unsupported."""
    lock_path = destination.with_name(f".{destination.name}.publish.lock")
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FileExistsError(
                errno.EEXIST,
                f"publication already in progress: {destination}",
                destination,
            ) from error
        if os.path.lexists(destination):
            raise FileExistsError(errno.EEXIST, f"canonical destination already exists: {destination}", destination)
        os.rename(source, destination)


def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically rename a directory without replacing an extant destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is not None:
        renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        renameat2.restype = ctypes.c_int
        result = renameat2(
            _AT_FDCWD,
            os.fsencode(source),
            _AT_FDCWD,
            os.fsencode(destination),
            _RENAME_NOREPLACE,
        )
        if result == 0:
            return
        error_number = ctypes.get_errno()
        if error_number not in _UNSUPPORTED_RENAMEAT2:
            raise OSError(error_number, os.strerror(error_number), destination)
    _rename_directory_locked(source, destination)


def promote_cell(mgf_dir: Path, staged_dir: Path, canonical_dir: Path) -> Path:
    """Validate, attest, and publish one complete RNoVA prediction cell.

    Parameters
    ----------
    mgf_dir : pathlib.Path
        Authoritative five-species MGF directory.
    staged_dir : pathlib.Path
        Private ``five_v083_deleaked`` prediction directory.
    canonical_dir : pathlib.Path
        Absent ``five_deleaked`` destination beside ``staged_dir``.

    Returns
    -------
    pathlib.Path
        Published manifest path inside ``canonical_dir``.

    Raises
    ------
    FileNotFoundError
        If an input directory or required species file is missing.
    ValueError
        If files, species, row counts, or paths violate the publication contract.
    FileExistsError
        If the canonical destination already exists.
    """
    mgf_dir = Path(mgf_dir)
    staged_dir = Path(staged_dir)
    canonical_dir = Path(canonical_dir)
    _require_directory(staged_dir.parent, "prediction parent directory")
    _require_directory(canonical_dir.parent, "canonical prediction parent directory")
    if staged_dir.name != STAGED_CELL:
        raise ValueError(f"staged prediction directory must be named {STAGED_CELL!r}: {staged_dir}")
    if canonical_dir.name != CANONICAL_CELL:
        raise ValueError(f"canonical prediction directory must be named {CANONICAL_CELL!r}: {canonical_dir}")
    if staged_dir.parent.resolve(strict=True) != canonical_dir.parent.resolve(strict=True):
        raise ValueError("staged and canonical prediction directories must be siblings")
    if os.path.lexists(canonical_dir):
        raise FileExistsError(f"canonical destination already exists: {canonical_dir}")
    canonical_absolute = canonical_dir.parent.resolve(strict=True) / canonical_dir.name
    files = _attest_files(mgf_dir, staged_dir, canonical_absolute)
    manifest_path = _write_manifest_atomic(staged_dir, _manifest(files, staged_dir, canonical_absolute))
    try:
        _verify_attestations(files, mgf_dir, staged_dir, canonical_absolute)
        _rename_directory_noreplace(staged_dir, canonical_dir)
    except BaseException:
        manifest_path.unlink(missing_ok=True)
        raise
    return canonical_dir / MANIFEST_NAME


@app.command()
def promote(
    mgf_dir: Path = typer.Option(DEFAULT_MGF_DIR, "--mgf-dir", help="Authoritative five-species MGF directory."),
    staged_dir: Path = typer.Option(DEFAULT_STAGED_DIR, "--staged-dir", help="Private RNoVA staging directory."),
    canonical_dir: Path = typer.Option(DEFAULT_CANONICAL_DIR, "--canonical-dir", help="Absent canonical destination."),
) -> None:
    """Attest all five species and install the canonical cell with one rename."""
    manifest_path = promote_cell(mgf_dir, staged_dir, canonical_dir)
    typer.echo(f"published {canonical_dir} with manifest {manifest_path}")


if __name__ == "__main__":
    app()
