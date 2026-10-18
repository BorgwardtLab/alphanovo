"""Backfill acquisition precursors while preserving an existing HLA peak HDF."""

import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pyarrow as pa
import typer

from experiments.benchmark.acquisition_backfill import (
    SourceMzKind,
    _matching_metadata,
    _require_float32_parity,
    _source_mz_values,
)

app = typer.Typer(add_completion=False)


def _source_columns(source: Path, scan_column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(source, "r") as handle:
        group = handle["library/precursor_df"]
        required = {scan_column, "rt"}
        if missing := required - set(group):
            raise ValueError(f"{source}: missing acquisition join columns {sorted(missing)}")
        mz_column = "precursor_mz_observed" if "precursor_mz_observed" in group else "precursor_mz"
        if mz_column == "precursor_mz":
            for name in ("sequence", "mods", "mod_sites"):
                if name not in group or any(value not in ("", b"") for value in group[name][:]):
                    raise ValueError(f"{source}: source precursor_mz requires acquisition-only reference fields")
            if "nAA" in group and np.any(group["nAA"][:] != 0):
                raise ValueError(f"{source}: source precursor_mz requires acquisition-only reference fields")
        scans, times, mzs = (group[name][:] for name in (scan_column, "rt", mz_column))
    if scans.ndim != 1 or not np.issubdtype(scans.dtype, np.integer):
        raise ValueError(f"{source}: scan column {scan_column} must contain integer spectrum indices")
    if len(scans) == 0 or len(np.unique(scans)) != len(scans):
        raise ValueError(f"{source}: source spectrum indices must be nonempty and unique")
    if times.shape != scans.shape or mzs.shape != scans.shape:
        raise ValueError(f"{source}: acquisition join columns have inconsistent shapes")
    return scans, times, mzs


def _observed_columns(
    source: Path, metadata: Path, scan_column: str, scan_offset: int, source_mz_kind: SourceMzKind
) -> tuple[np.ndarray, np.ndarray]:
    scans, times, mzs = _source_columns(source, scan_column)
    raw_scans = np.asarray([int(value) + scan_offset for value in scans], dtype=np.int64)
    raw = _matching_metadata(metadata, raw_scans)
    _require_float32_parity(pa.array(times), raw.column("rt"), field="rt", identity=(str(source),))
    _require_float32_parity(
        pa.array(mzs),
        _source_mz_values(raw, source_mz_kind, identity=(str(metadata),)),
        field="source precursor m/z",
        identity=(str(source),),
    )
    observed_mzs = np.asarray(raw.column("precursor_mz_observed").to_numpy(zero_copy_only=False), dtype=np.float64)
    observed_charges = np.asarray(raw.column("charge_observed").to_numpy(zero_copy_only=False), dtype=np.float64)
    if not np.all(np.isfinite(observed_mzs) & (observed_mzs > 0)):
        raise ValueError(f"{metadata}: invalid acquisition precursor m/z")
    if not np.all(
        np.isfinite(observed_charges) & (observed_charges >= 0) & (observed_charges == np.floor(observed_charges))
    ):
        raise ValueError(f"{metadata}: invalid acquisition precursor charge; every source row is required")
    return observed_mzs, observed_charges.astype(np.int64)


def _replace_column(group: h5py.Group, name: str, values: np.ndarray) -> None:
    attributes = dict(group[name].attrs) if name in group else {}
    if name in group:
        del group[name]
    group.create_dataset(name, data=values).attrs.update(attributes)


def backfill_hdf(  # noqa: PLR0913 - acquisition source and indexing convention are explicit
    source: Path,
    metadata: Path,
    destination: Path,
    *,
    scan_column: str = "spec_idx",
    scan_offset: int,
    source_mz_kind: SourceMzKind,
) -> None:
    """Publish acquired precursor values without changing source spectra or labels.

    Parameters
    ----------
    source : Path
        Existing peak HDF. Its spectrum IDs, row order, peaks, and reference fields remain intact.
    metadata : Path
        Independently extracted acquisition metadata Parquet for this exact run.
    destination : Path
        Fresh output HDF; existing files and symlinks are refused.
    scan_column : str, default="spec_idx"
        Source HDF column containing the original acquisition scan identity.
    scan_offset : int
        Explicit offset added before matching acquisition metadata ``spec_idx``.
    source_mz_kind : SourceMzKind
        Declared source m/z convention, verified with retention time at float32 precision.
    """
    source = source.resolve(strict=True)
    metadata = metadata.resolve(strict=True)
    if destination.is_symlink():
        raise FileExistsError(f"backfill output already exists: {destination}")
    if destination.resolve() in {source, metadata}:
        raise ValueError("backfill output must differ from both immutable inputs")
    if destination.exists():
        raise FileExistsError(f"backfill output already exists: {destination}")
    observed_mzs, observed_charges = _observed_columns(
        source, metadata, scan_column, scan_offset, SourceMzKind(source_mz_kind)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copyfile(source, temporary)
        with h5py.File(temporary, "r+") as handle:
            group = handle["library/precursor_df"]
            for column in ("precursor_mz_observed", "precursor_mz"):
                _replace_column(group, column, observed_mzs)
            for column in ("charge_observed", "charge"):
                _replace_column(group, column, observed_charges)
        os.chmod(temporary, stat.S_IMODE(source.stat().st_mode))
        os.link(temporary, destination)
    finally:
        temporary.unlink()


@app.command()
def backfill(  # noqa: PLR0913 - CLI requires exact acquisition inputs and indexing convention
    source: Path,
    metadata: Path,
    destination: Path,
    scan_offset: Annotated[int, typer.Option("--scan-offset")],
    source_mz_kind: Annotated[SourceMzKind, typer.Option("--source-mz-kind")],
    scan_column: str = typer.Option("spec_idx", help="Original acquisition scan column in the source HDF."),
) -> None:
    """Join one acquisition metadata file to a fresh HDF without dropping spectra."""
    backfill_hdf(
        source, metadata, destination, scan_column=scan_column, scan_offset=scan_offset, source_mz_kind=source_mz_kind
    )


if __name__ == "__main__":
    app()
