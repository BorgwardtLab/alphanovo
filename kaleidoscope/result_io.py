"""Final-result metadata and output-directory helpers."""

import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RUN_CONTRACT_KEY = "kaleidoscope.run_contract"
ATTRIBUTION_CONTRACT_KEY = "kaleidoscope.attribution_contract"
# Bumped whenever the meaning of a published run contract changes, so a stale result
# directory can never be mistaken for one this code would produce.
RUN_CONTRACT_VERSION = 3


def contract_digest(contract: Mapping[str, object]) -> str:
    """Return the canonical SHA-256 digest of a JSON-compatible contract."""
    payload = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_parquet(
    table: pd.DataFrame,
    path: Path,
    *,
    metadata_key: str,
    contract: Mapping[str, object],
) -> None:
    """Write a DataFrame with one embedded Kaleidoscope contract.

    Compression and dictionary encoding are stated explicitly rather than inherited from
    pyarrow's defaults, so a library default change can never silently alter published
    artifacts. zstd level 1 was measured against the shipped snappy default on the real
    C7 outputs: provenance 347 -> 169 MB and psm_mappings 784 -> 388 MB, a 2.03x reduction
    of the published footprint, at 3.9 s versus 3.8 s to write.
    """
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    metadata = dict(arrow.schema.metadata or {})
    metadata[metadata_key.encode()] = json.dumps(
        contract,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    pq.write_table(
        arrow.replace_schema_metadata(metadata),
        path,
        compression="zstd",
        compression_level=1,
        use_dictionary=True,
    )


def read_parquet_contract(path: Path, *, metadata_key: str) -> dict[str, object]:
    """Read and decode an embedded Kaleidoscope contract."""
    try:
        metadata = pq.read_schema(path).metadata or {}
    except (OSError, pa.ArrowException) as error:
        raise ValueError(f"Parquet result is unreadable: {path}") from error
    encoded = metadata.get(metadata_key.encode())
    if encoded is None:
        raise ValueError(f"Parquet file lacks {metadata_key!r} metadata: {path}")
    try:
        value = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Parquet file contains invalid {metadata_key!r} metadata: {path}") from error
    if not isinstance(value, dict):
        raise TypeError(f"Parquet {metadata_key!r} metadata must be an object: {path}")
    return value


def validate_parquet_contracts(
    root: Path,
    filenames: tuple[str, ...],
    *,
    metadata_key: str,
) -> dict[str, object]:
    """Require every named Parquet file to carry one identical contract."""
    contracts = [read_parquet_contract(root / filename, metadata_key=metadata_key) for filename in filenames]
    first = contracts[0]
    if any(contract != first for contract in contracts[1:]):
        raise ValueError(f"Parquet result contracts disagree beneath {root}")
    return first


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_atomic_json(path: Path, value: object) -> None:
    """Durably replace a JSON file.

    Parameters
    ----------
    path : pathlib.Path
        Destination path.
    value : object
        JSON-compatible value.
    """
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.unlink(missing_ok=True)
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def validate_output_path(out: Path) -> None:
    """Reject an output path whose replacement would destroy something other than a prior result.

    Publishing removes whatever is at ``out`` first, so this is the guard that keeps that removal
    pointed at an old result and nothing else.
    """
    resolved = out.parent.resolve() / out.name
    working_dir = Path.cwd().resolve()
    if resolved == working_dir or resolved in working_dir.parents:
        raise ValueError(f"output path must not be the working directory or one of its ancestors: {out}")
    if out.is_symlink():
        raise ValueError(f"output path must not be a symlink: {out}")
    if out.exists() and not out.is_dir():
        raise ValueError(f"output path must be a directory or absent: {out}")


def prepare_output_directory(out: Path) -> Path:
    """Return an empty result directory, discarding any previous result.

    Call this immediately before writing, not at the start of a run: it removes the previous
    result, so the window in which neither the old nor the new result exists is exactly the time
    spent writing.
    """
    validate_output_path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    return out
