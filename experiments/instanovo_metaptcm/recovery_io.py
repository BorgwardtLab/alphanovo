"""Durable local writes and exclusive ownership for resumable experiments."""

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Hash a file while rejecting changes during the read."""
    before = path.stat()
    assert path.is_file()
    assert before.st_size >= 0
    digest = hashlib.sha256()
    chunk_size = 8 * 1024 * 1024
    with path.open("rb") as stream:
        for _ in range((before.st_size + chunk_size - 1) // chunk_size):
            block = stream.read(chunk_size)
            if not block:
                raise ValueError(f"File changed during hashing: {path}")
            digest.update(block)
        if stream.read(1):
            raise ValueError(f"File grew during hashing: {path}")
    after = path.stat()
    previous = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    current = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if previous != current:
        raise ValueError(f"File changed during hashing: {path}")
    return digest.hexdigest()


def fsync_directory(path: Path) -> None:
    """Persist directory entries after renaming a completed local artifact."""
    assert path.is_dir()
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_replace_file(temporary: Path, destination: Path) -> None:
    """Publish a flushed file without exposing an incomplete replacement."""
    assert temporary != destination
    if temporary.is_symlink() or not temporary.is_file():
        raise ValueError(f"Expected a regular temporary file: {temporary}")
    assert destination.parent.is_dir()
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    fsync_directory(destination.parent)


def atomic_write_json(path: Path, data: dict) -> None:
    """Persist JSON through a sibling temporary file and atomic rename."""
    assert isinstance(data, dict)
    encoded = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Reject a second writer to the same run without waiting indefinitely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process owns this run: {path}") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
