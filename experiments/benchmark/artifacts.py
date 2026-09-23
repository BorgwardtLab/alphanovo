"""Small filesystem helpers for benchmark artifacts and descriptive metadata."""

import json
import os
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def temporary_path_alias(path: Path) -> Iterator[str]:
    """Expose a short Linux path to an existing private temporary directory.

    Keep the context open until every child finishes. Files stay under ``path``;
    only their lookup path avoids Unix-socket limits.
    """
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        alias = f"/proc/{os.getpid()}/fd/{descriptor}"
        if not Path(alias).is_dir():
            raise RuntimeError("private temporary paths require accessible Linux procfs")
        yield alias
    finally:
        os.close(descriptor)


def file_identity(path: Path) -> dict:
    """Describe a file without reading its contents or authenticating its size."""
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "size": path.stat().st_size}


def _write_json(path: Path, payload: dict, *, replace: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            # Atomic no-clobber installation, including dangling-symlink collisions.
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def source_identity(root: Path) -> dict:
    """Record the source location and revision without inventorying its files."""
    root = Path(root).resolve(strict=True)
    revision = subprocess.check_output(  # noqa: S603 - fixed Git inspection command
        ["git", "-C", str(root), "rev-parse", "HEAD"],  # noqa: S607
        text=True,
    ).strip()
    return {"root": str(root), "revision": revision}
