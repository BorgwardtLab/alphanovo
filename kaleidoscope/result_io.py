"""Final-result metadata, scratch, and publication helpers."""

import fcntl
import hashlib
import json
import os
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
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


def validate_output_path(out: Path, *, allow_existing: bool = False) -> None:
    """Validate a direct result path without following output symlinks.

    Parameters
    ----------
    out : pathlib.Path
        Requested result directory.
    allow_existing : bool
        Whether a direct existing directory may be inspected for idempotent
        publication.
    """
    resolved = out.parent.resolve() / out.name
    working_dir = Path.cwd().resolve()
    if resolved == working_dir or resolved in working_dir.parents:
        raise ValueError(f"output path must not be the working directory or one of its ancestors: {out}")
    if out.is_symlink():
        raise ValueError(f"output path must not be a symlink: {out}")
    if out.exists() and not out.is_dir():
        raise ValueError(f"output path must be a directory or absent: {out}")
    if out.exists() and not allow_existing:
        raise ValueError(f"completed output directory already exists and is immutable: {out}")


def _work_path(out: Path) -> Path:
    return out.parent / f".{out.name}.kaleidoscope-work"


def _workspace_request_state(
    out: Path,
    request: Mapping[str, object],
    filenames: frozenset[str] | None,
) -> tuple[Path, dict[str, object]]:
    validate_output_path(out, allow_existing=True)
    if out.exists():
        observed = {path.name for path in out.iterdir()}
        if (
            filenames is None
            or observed != filenames
            or any(path.is_symlink() or not path.is_file() for path in out.iterdir())
        ):
            raise ValueError(f"completed output directory already exists and is immutable: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = _work_path(out)
    work.mkdir(mode=0o700, exist_ok=True)
    normalized_request = json.loads(json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return work, {
        "digest": contract_digest(normalized_request),
        "request": normalized_request,
    }


def _bind_workspace_request(work: Path, state: Mapping[str, object]) -> None:
    state_path = work / "request.json"
    if state_path.exists():
        try:
            observed = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"scratch workspace has invalid request metadata: {work}") from error
        if observed != state:
            raise ValueError(f"scratch workspace belongs to a different run request: {work}")
    else:
        write_atomic_json(state_path, state)


@contextmanager
def result_workspace(
    out: Path,
    request: Mapping[str, object],
    *,
    filenames: frozenset[str] | None = None,
) -> Iterator[Path]:
    """Open an exclusively leased resumable workspace for local work or publication.

    Scratch is retained when the caller raises. A successful caller must publish
    its ``final`` child with :func:`publish_result_directory`; publication then
    removes the remaining workspace.

    Parameters
    ----------
    out : pathlib.Path
        Final direct result directory.
    request : collections.abc.Mapping
        Exact JSON-compatible run request.
    filenames : frozenset[str] or None
        Required inventory when accepting a previously committed direct result.

    Yields
    ------
    pathlib.Path
        Exclusively locked resumable workspace.
    """
    work, state = _workspace_request_state(out, request, filenames)
    lock_path = work / "owner.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another Kaleidoscope run owns scratch workspace {work}") from error
        _bind_workspace_request(work, state)
        try:
            yield work
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _files_equal(left: Path, right: Path) -> bool:
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while left_chunk := left_handle.read(1024 * 1024):
            if left_chunk != right_handle.read(len(left_chunk)):
                return False
        return right_handle.read(1) == b""


def publish_result_directory(
    staged: Path,
    out: Path,
    *,
    filenames: frozenset[str],
) -> None:
    """Publish one final direct directory and remove successful scratch.

    A retry may acknowledge a byte-identical direct result left by a process
    interruption after the atomic rename. Any differing existing result remains
    immutable and is rejected.

    Parameters
    ----------
    staged : pathlib.Path
        Fully written staging directory inside the locked workspace.
    out : pathlib.Path
        Final direct result directory.
    filenames : frozenset[str]
        Exact final artifact inventory.
    """
    validate_output_path(out, allow_existing=True)
    if staged.is_symlink() or not staged.is_dir():
        raise ValueError(f"staged result must be a direct directory: {staged}")
    observed = {path.name for path in staged.iterdir()}
    if observed != filenames or any(path.is_symlink() or not path.is_file() for path in staged.iterdir()):
        raise ValueError(
            f"staged result has unexpected artifacts: expected={sorted(filenames)}, observed={sorted(observed)}"
        )
    for artifact in staged.iterdir():
        with artifact.open("rb") as handle:
            os.fsync(handle.fileno())
    _fsync_directory(staged)
    for artifact in staged.iterdir():
        artifact.chmod(0o444)

    if out.exists():
        existing = {path.name for path in out.iterdir()}
        if (
            existing != filenames
            or any(path.is_symlink() or not path.is_file() for path in out.iterdir())
            or any(not _files_equal(staged / filename, out / filename) for filename in filenames)
        ):
            raise ValueError(f"completed output directory already exists and is immutable: {out}")
        out.chmod(0o555)
    else:
        os.replace(staged, out)
        out.chmod(0o555)
        _fsync_directory(out.parent)

    work = _work_path(out)
    if work.exists():
        shutil.rmtree(work)
    _fsync_directory(out.parent)
