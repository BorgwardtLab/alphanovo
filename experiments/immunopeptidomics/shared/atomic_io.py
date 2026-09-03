"""Publish a materialized table so a concurrent reader never sees a partial file.

Every aggregate in the predictor campaigns -- ``classI_predictors.parquet``, ``classI_predictors_mf.parquet``,
``nmii_cores.parquet``, ``nmii_cores_mix.parquet`` -- is overwritten in place by a rerun while
``render_panels.sbatch`` reads it, and a bare ``DataFrame.to_parquet`` onto a live path lets a reader
observe a truncated file. Under the render's ``set -e`` that aborts every panel after the failure,
including panels with nothing to do with the campaign. It has cost two renders.

The same defect shape as the hand-maintained model lists this campaign removed: a producer and a consumer
disagreeing about an invariant nobody had written down. There it was which models exist; here it is whether
a file is safe to read while it is being written.

Stdlib + pandas only, deliberately: ``hla_1/add_mhcflurry_ranks.py`` runs in an isolated MHCflurry pixi
environment with no repo dependencies, so anything it needs cannot reach into the rest of the tree.
"""

import os
import stat
import tempfile
from pathlib import Path

import pandas as pd


def _default_file_mode() -> int:
    """Permissions an ordinary file creation would land on, i.e. ``0666`` minus the process umask."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def write_parquet_atomic(frame: pd.DataFrame, out: str | Path) -> None:
    """Write ``frame`` to ``out`` so a reader sees either the previous table or the whole new one.

    The temp file is a sibling IN the destination directory, then ``os.replace``d onto the final path.
    ``os.replace`` is atomic only within one filesystem, and these targets live on GPFS while ``/tmp`` is
    node-local: staging through ``/tmp`` would degrade to a cross-device copy and reintroduce exactly the
    torn read this removes.

    ``os.replace`` carries the temp file's permissions onto the target, and ``mkstemp`` deliberately
    creates 0600. Left alone that quietly makes every republished table group-unreadable, where the
    in-place writes it replaces kept the 0664 these shared benchmark trees are maintained at. So the mode
    is carried over from the table being replaced, falling back to what an ordinary create would produce.

    A failed write propagates. Unlike :func:`denovo_spectra._store`, which guards an optional cache, the
    aggregate here IS the deliverable: a partial one may never be published, and a broken one may never be
    reported as success.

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
    """Write ``frame`` to ``out`` without exposing a partial CSV.

    The sibling temp file and permission handling follow :func:`write_parquet_atomic`. A failed
    serialization leaves the previous final path untouched and propagates to the caller.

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
    """Write ``text`` to ``out`` so a reader sees either the previous file or the whole new one.

    Same publish discipline and same reasons as :func:`write_parquet_atomic`: sibling temp file in the
    destination directory, permissions carried from the file being replaced, ``os.replace`` onto the final
    path. ``eval_matrix.sbatch`` rewrites ``shared_rawbases.txt`` from every array task of a benchmark
    while sibling tasks read it, and a torn read there is silent -- a short run list shrinks the shared
    denominator instead of raising.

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
