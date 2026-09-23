"""Prepare the author-recommended pi-HelixNovo V1 checkpoint safely."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import typer

from experiments.benchmark.helixnovo2_audit import sanitize_checkpoint

ARCHIVE_URL = "https://zenodo.org/records/16735542/files/Evaluation_on_MassIVE-KB_dataset.zip?download=1"
ARCHIVE_SIZE = 1_558_588_729
CHECKPOINT_MEMBER = "Evaluation_on_MassIVE-KB_dataset/ModelWeights/pi-helixnovo_massivekb.ckpt"
CHECKPOINT_SIZE = 189_523_405

app = typer.Typer(add_completion=False, help="Prepare the pinned pi-HelixNovo V1 checkpoint.")


def _inspect_archive(archive: Path) -> ZipInfo:
    if not archive.is_file() or archive.is_symlink():
        raise ValueError(f"archive must be a regular file: {archive}")
    size = archive.stat().st_size
    if size != ARCHIVE_SIZE:
        raise ValueError(f"archive size mismatch: got {size}, expected {ARCHIVE_SIZE}")
    with ZipFile(archive) as bundle:
        info = bundle.getinfo(CHECKPOINT_MEMBER)
    if info.file_size != CHECKPOINT_SIZE:
        raise ValueError(f"checkpoint member size mismatch: got {info.file_size}, expected {CHECKPOINT_SIZE}")
    return info


def _extract_member(archive: Path, destination: Path) -> None:
    with ZipFile(archive) as bundle, bundle.open(CHECKPOINT_MEMBER) as source, destination.open("wb") as output:
        while chunk := source.read(1 << 20):
            output.write(chunk)


def _write_json_atomic(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def prepare_checkpoint(archive: Path, destination: Path, provenance: Path) -> dict[str, object]:
    """Extract, sanitize, and record the selected V1 checkpoint.

    Parameters
    ----------
    archive : pathlib.Path
        Published Zenodo MassIVE-KB evaluation archive.
    destination : pathlib.Path
        Destination for the safe tensor-and-primitive-only checkpoint.
    provenance : pathlib.Path
        Atomic producer-record destination.

    Returns
    -------
    dict[str, object]
        Archive URL, selected member, and sanitization metadata.
    """
    info = _inspect_archive(archive)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".pi-helixnovo-massivekb.",
        suffix=".ckpt",
        dir=destination.parent,
    )
    os.close(descriptor)
    raw_checkpoint = Path(temporary)
    try:
        _extract_member(archive, raw_checkpoint)
        sanitization = sanitize_checkpoint(raw_checkpoint, destination)
    finally:
        raw_checkpoint.unlink(missing_ok=True)

    value: dict[str, object] = {
        "archive": {
            "url": ARCHIVE_URL,
            "size": ARCHIVE_SIZE,
        },
        "checkpoint_member": {
            "path": CHECKPOINT_MEMBER,
            "size": info.file_size,
            "crc32": f"{info.CRC:08x}",
        },
        "sanitization": sanitization,
    }
    _write_json_atomic(provenance, value)
    return value


@app.command()
def prepare(archive: Path, destination: Path, provenance: Path) -> None:
    """Prepare and record the selected pi-HelixNovo V1 checkpoint."""
    value = prepare_checkpoint(archive, destination, provenance)
    typer.echo(json.dumps(value, sort_keys=True))


if __name__ == "__main__":
    app()
