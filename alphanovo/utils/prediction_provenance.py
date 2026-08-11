"""Prediction artifact provenance and deterministic inference identities."""

import fcntl
import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

PREDICTION_PROVENANCE_SCHEMA = "alphanovo.prediction_provenance"
_READ_CHUNK_SIZE = 1024 * 1024


def _canonical_json(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_json_digest(payload: object) -> str:
    """Return the SHA-256 digest of a canonical JSON value.

    Parameters
    ----------
    payload : object
        JSON-serializable value.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _stable_file_content(path: str | Path) -> tuple[Path, str, os.stat_result]:
    resolved = Path(path).resolve(strict=True)
    path_before = resolved.stat()
    if not stat.S_ISREG(path_before.st_mode):
        raise ValueError(f"provenance input is not a regular file: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"provenance input changed type while it was opened: {resolved}")
        for chunk in iter(lambda: handle.read(_READ_CHUNK_SIZE), b""):
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    path_after = resolved.stat()
    path_before_identity = (
        path_before.st_dev,
        path_before.st_ino,
        path_before.st_size,
        path_before.st_mtime_ns,
    )
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    path_identity = (path_after.st_dev, path_after.st_ino, path_after.st_size, path_after.st_mtime_ns)
    if path_before_identity != before_identity:
        raise RuntimeError(f"file changed before its content identity was computed: {resolved}")
    if before_identity != after_identity:
        raise RuntimeError(f"file changed while its content identity was computed: {resolved}")
    if before_identity != path_identity:
        raise RuntimeError(f"file changed after its content identity was computed: {resolved}")
    return resolved, digest.hexdigest(), before


def content_file_identity(path: str | Path) -> dict[str, object]:
    """Return a stable content identity for a regular file.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing regular file.

    Returns
    -------
    dict[str, object]
        Resolved path, SHA-256 digest, byte size, and nanosecond modification time.
    """
    resolved, digest, file_stat = _stable_file_content(path)
    return {
        "path": str(resolved),
        "sha256": digest,
        "size": file_stat.st_size,
        "mtime_ns": file_stat.st_mtime_ns,
    }


def inference_implementation_manifest(repo_root: str | Path | None = None) -> dict[str, object]:
    """Identify every Python source that can produce prediction artifacts.

    Parameters
    ----------
    repo_root : str or pathlib.Path, optional
        Repository root. Defaults to the root containing this package.

    Returns
    -------
    dict[str, object]
        Aggregate digest and sorted per-file content identities.
    """
    root = Path(repo_root).resolve(strict=True) if repo_root is not None else Path(__file__).resolve().parents[2]
    package_root = root / "alphanovo"
    inference_script = root / "scripts" / "inference.py"
    source_paths = sorted(
        (*package_root.rglob("*.py"), inference_script),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not source_paths:
        raise RuntimeError(f"no inference implementation sources found under {root}")
    files: list[dict[str, object]] = []
    for source_path in source_paths:
        _, digest, file_stat = _stable_file_content(source_path)
        files.append(
            {
                "path": source_path.relative_to(root).as_posix(),
                "sha256": digest,
                "size": file_stat.st_size,
            }
        )
    observed_paths = sorted(
        (*package_root.rglob("*.py"), inference_script),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    observed_relative_paths = [path.relative_to(root).as_posix() for path in observed_paths]
    if observed_relative_paths != [item["path"] for item in files]:
        raise RuntimeError("inference implementation source set changed while its manifest was computed")
    return {"sha256": canonical_json_digest(files), "files": files}


def prediction_provenance_path(prediction_csv: str | Path) -> Path:
    """Return the provenance path paired with a prediction CSV.

    Parameters
    ----------
    prediction_csv : str or pathlib.Path
        AlphaNovo prediction CSV.

    Returns
    -------
    pathlib.Path
        Sibling path ending in ``.provenance.json``.
    """
    return Path(prediction_csv).with_suffix(".provenance.json")


def atomic_json(payload: Mapping[str, object], path: str | Path) -> None:
    """Atomically replace a file with canonical JSON.

    Parameters
    ----------
    payload : collections.abc.Mapping
        JSON object to serialize.
    path : str or pathlib.Path
        Destination JSON path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_json(payload))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _sibling_temporary(destination: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    return Path(name)


def _replace_prediction_pair(
    csv_temporary: Path,
    prediction_csv: Path,
    json_temporary: Path,
    provenance_path: Path,
) -> None:
    directory_descriptor = os.open(prediction_csv.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory_descriptor, fcntl.LOCK_EX)
        if prediction_csv.is_symlink() or provenance_path.is_symlink():
            raise ValueError("prediction CSV publication destinations must not be symbolic links")
        if prediction_csv.exists() or provenance_path.exists():
            raise FileExistsError(f"immutable prediction artifact already exists: {prediction_csv}")
        os.replace(csv_temporary, prediction_csv)
        os.replace(json_temporary, provenance_path)
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)


def publish_prediction_csv(
    table: pd.DataFrame,
    prediction_csv: str | Path,
    provenance: Mapping[str, object],
    *,
    index: bool = False,
    before_commit: Callable[[], None] | None = None,
) -> Path:
    """Publish a new CSV and provenance pair that readers certify together.

    Parameters
    ----------
    table : pandas.DataFrame
        Final prediction rows.
    prediction_csv : str or pathlib.Path
        Destination prediction CSV.
    provenance : collections.abc.Mapping
        Provenance fields other than ``prediction_csv``.
    index : bool, optional
        Whether to serialize the DataFrame index.
    before_commit : collections.abc.Callable, optional
        Validation invoked after staging and immediately before pair replacement.

        The callback runs while both final paths are still absent.

    Returns
    -------
    pathlib.Path
        Published provenance path.
    """
    destination = Path(prediction_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    provenance_path = prediction_provenance_path(destination)
    if destination.is_symlink() or provenance_path.is_symlink():
        raise ValueError("prediction CSV publication destinations must not be symbolic links")
    csv_temporary = _sibling_temporary(destination)
    json_temporary: Path | None = None
    try:
        json_temporary = _sibling_temporary(provenance_path)
        table.to_csv(csv_temporary, index=index)
        prediction_identity = content_file_identity(csv_temporary)
        prediction_identity["path"] = str(destination.resolve(strict=False))
        payload = dict(provenance)
        payload["prediction_csv"] = prediction_identity
        json_temporary.write_bytes(_canonical_json(payload) + b"\n")
        with csv_temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        with json_temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        if before_commit is not None:
            before_commit()
        _replace_prediction_pair(csv_temporary, destination, json_temporary, provenance_path)
    finally:
        csv_temporary.unlink(missing_ok=True)
        if json_temporary is not None:
            json_temporary.unlink(missing_ok=True)
    return provenance_path
