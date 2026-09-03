"""Prepare the author-recommended pi-HelixNovo V1 checkpoint safely."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import typer

from experiments.benchmark.helixnovo2_audit import sanitize_checkpoint

ARCHIVE_URL = "https://zenodo.org/records/16735542/files/Evaluation_on_MassIVE-KB_dataset.zip?download=1"
ARCHIVE_SIZE = 1_558_588_729
ARCHIVE_SHA256 = "3fc4d9c1b7774bec43cf664e51ecfc8cebc6fa7aba07da9a6057a5a6d2117f97"
CHECKPOINT_MEMBER = "Evaluation_on_MassIVE-KB_dataset/ModelWeights/pi-helixnovo_massivekb.ckpt"
CHECKPOINT_SIZE = 189_523_405
CHECKPOINT_CRC32 = "49099bff"
CHECKPOINT_SHA256 = "c86ec47a663bcbf1b523d8b7f5362d7da7133775ead1eb565b06c413ab009488"
STATE_DICT_SHA256 = "f9352584b8bae99e3b26547017519d25241b0a9cab36c38be15dfea6df058e4a"

app = typer.Typer(add_completion=False, help="Prepare the pinned pi-HelixNovo V1 checkpoint.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_archive(archive: Path) -> ZipInfo:
    if not archive.is_file() or archive.is_symlink():
        raise ValueError(f"archive must be a regular file: {archive}")
    size = archive.stat().st_size
    if size != ARCHIVE_SIZE:
        raise ValueError(f"archive size mismatch: got {size}, expected {ARCHIVE_SIZE}")
    digest = _sha256(archive)
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"archive SHA-256 mismatch: got {digest}, expected {ARCHIVE_SHA256}")
    with ZipFile(archive) as bundle:
        info = bundle.getinfo(CHECKPOINT_MEMBER)
    if info.file_size != CHECKPOINT_SIZE:
        raise ValueError(f"checkpoint member size mismatch: got {info.file_size}, expected {CHECKPOINT_SIZE}")
    crc32 = f"{info.CRC:08x}"
    if crc32 != CHECKPOINT_CRC32:
        raise ValueError(f"checkpoint member CRC32 mismatch: got {crc32}, expected {CHECKPOINT_CRC32}")
    return info


def _extract_member(archive: Path, destination: Path) -> None:
    with ZipFile(archive) as bundle, bundle.open(CHECKPOINT_MEMBER) as source, destination.open("wb") as output:
        crc32 = 0
        while chunk := source.read(1 << 20):
            output.write(chunk)
            crc32 = zlib.crc32(chunk, crc32)
    observed_crc32 = f"{crc32 & 0xFFFFFFFF:08x}"
    if observed_crc32 != CHECKPOINT_CRC32:
        raise ValueError(f"extracted checkpoint CRC32 mismatch: got {observed_crc32}, expected {CHECKPOINT_CRC32}")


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
    """Verify, extract, sanitize, and attest the pinned V1 checkpoint.

    Parameters
    ----------
    archive : pathlib.Path
        Published Zenodo MassIVE-KB evaluation archive.
    destination : pathlib.Path
        Destination for the safe tensor-and-primitive-only checkpoint.
    provenance : pathlib.Path
        Atomic JSON attestation destination.

    Returns
    -------
    dict[str, object]
        Archive, member, sanitization, and state-dictionary hashes.
    """
    info = _verify_archive(archive)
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
        raw_sha256 = _sha256(raw_checkpoint)
        if raw_sha256 != CHECKPOINT_SHA256:
            raise ValueError(f"checkpoint SHA-256 mismatch: got {raw_sha256}, expected {CHECKPOINT_SHA256}")
        sanitization = sanitize_checkpoint(raw_checkpoint, destination)
    finally:
        raw_checkpoint.unlink(missing_ok=True)

    if sanitization["state_dict_sha256"] != STATE_DICT_SHA256:
        destination.unlink(missing_ok=True)
        raise ValueError(
            "checkpoint state-dictionary digest mismatch: "
            f"got {sanitization['state_dict_sha256']}, expected {STATE_DICT_SHA256}"
        )

    value: dict[str, object] = {
        "archive": {
            "url": ARCHIVE_URL,
            "size": ARCHIVE_SIZE,
            "sha256": ARCHIVE_SHA256,
        },
        "checkpoint_member": {
            "path": CHECKPOINT_MEMBER,
            "size": info.file_size,
            "crc32": CHECKPOINT_CRC32,
            "sha256": CHECKPOINT_SHA256,
        },
        "sanitization": sanitization,
    }
    _write_json_atomic(provenance, value)
    return value


@app.command()
def prepare(archive: Path, destination: Path, provenance: Path) -> None:
    """Prepare and attest the pinned pi-HelixNovo V1 checkpoint."""
    value = prepare_checkpoint(archive, destination, provenance)
    typer.echo(json.dumps(value, sort_keys=True))


if __name__ == "__main__":
    app()
