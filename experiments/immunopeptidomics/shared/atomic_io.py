"""Atomically publish tables and metadata so concurrent readers never see partial files."""

import os
import stat
import tempfile
from pathlib import Path

import pandas as pd


def _default_file_mode() -> int:
    """Return ordinary file permissions after applying the process umask."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def write_parquet_atomic(frame: pd.DataFrame, out: str | Path) -> None:
    """Write a Parquet table atomically, preserving destination permissions.

    Use a temporary file in the destination directory so replacement stays on one
    filesystem. Failed writes raise an error and leave the previous file intact.

    Parameters
    ----------
    frame : pd.DataFrame
        Table to publish.
    out : str | Path
        Final path. Its parent directory is created if missing.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(out.stat().st_mode) if out.exists() else _default_file_mode()
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".parquet")
    os.close(fd)
    try:
        frame.to_parquet(tmp, index=False)
        os.chmod(tmp, mode)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_csv_atomic(frame: pd.DataFrame, out: str | Path, *, sep: str = ",") -> None:
    """Write a CSV atomically, preserving destination permissions.

    Failed writes raise an error and leave the previous file intact.

    Parameters
    ----------
    frame : pd.DataFrame
        Table to publish.
    out : str | Path
        Final path. Its parent directory is created if missing.
    sep : str, default=","
        Field delimiter passed to :meth:`pandas.DataFrame.to_csv`.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(out.stat().st_mode) if out.exists() else _default_file_mode()
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".csv")
    os.close(fd)
    try:
        frame.to_csv(tmp, index=False, sep=sep)
        os.chmod(tmp, mode)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_text_atomic(text: str, out: str | Path) -> None:
    """Write text atomically, preserving destination permissions.

    Failed writes raise an error and leave the previous file intact.

    Parameters
    ----------
    text : str
        Content to publish.
    out : str | Path
        Final path. Its parent directory is created if missing.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(out.stat().st_mode) if out.exists() else _default_file_mode()
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
