"""Read selected Thermo precursor metadata without materializing spectrum peaks."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alpharaw.raw_access.pythermorawfilereader import RawFileReader
from alpharaw.thermo import _get_mono_and_charge

app = typer.Typer(add_completion=False)
_MAX_SELECTED_SCANS = 5_000_000


def _selected_indices(path: Path) -> np.ndarray:
    parquet = pq.ParquetFile(path)
    if not 0 < parquet.metadata.num_rows <= _MAX_SELECTED_SCANS:
        raise ValueError(f"{path}: selected scan count is outside the supported range")
    column = parquet.read(columns=["spec_idx"]).column("spec_idx")
    if not pa.types.is_integer(column.type) or column.null_count:
        raise ValueError(f"{path}: selected acquisition indices must be non-null integers")
    indices = np.sort(column.to_numpy(zero_copy_only=False))
    if np.any(indices < 0) or np.any(indices[1:] == indices[:-1]):
        raise ValueError(f"{path}: selected acquisition indices must be nonnegative and unique")
    return indices


def _read_selected(source: Path, indices: np.ndarray) -> pa.Table:
    reader = RawFileReader(str(source))
    rows = []
    try:
        for index in indices:
            scan = int(index) + 1  # AlphaRaw defines Thermo spec_idx as the native scan number minus one.
            if not reader.FirstSpectrumNumber <= scan <= reader.LastSpectrumNumber:
                raise ValueError(f"{source}: selected native scan {scan} is outside the acquisition")
            if reader.GetMSOrderForScanNum(scan) <= 1:
                raise ValueError(f"{source}: selected native scan {scan} is not an MS/MS spectrum")
            event = reader.GetScanEventForScanNum(scan)
            center = float(event.GetReaction(0).PrecursorMass)
            width = float(event.GetIsolationWidth(0))
            mono_mz, charge = _get_mono_and_charge(reader.GetTrailerExtraForScanNum(scan), event)
            acquired_mz = mono_mz if mono_mz > 0 else center
            rows.append(
                {
                    "spec_idx": int(index),
                    "rt": float(reader.RTFromScanNum(scan)),
                    "precursor_mz_observed": acquired_mz,
                    "charge_observed": charge,
                    "isolation_center": center,
                    "isolation_window_target_mz": center,
                    "isolation_window_lower_offset": width / 2,
                    "isolation_window_upper_offset": width / 2,
                }
            )
    finally:
        reader.Close()
    schema = pa.schema(
        [(name, pa.int64() if name in {"spec_idx", "charge_observed"} else pa.float64()) for name in rows[0]]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _state(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def extract_selected(source: Path, selection: Path, destination: Path) -> None:
    """Export selected acquisition precursors using AlphaRaw's trailer interpretation.

    Parameters
    ----------
    source : Path
        Original Thermo RAW acquisition, read without creating a cache.
    selection : Path
        Parquet containing unique zero-based acquisition ``spec_idx`` values.
    destination : Path
        New metadata Parquet. Unknown acquisition charge remains unknown.
    """
    source = source.resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".raw":
        raise ValueError(f"selected Thermo extraction requires a RAW file: {source}")
    if destination.resolve() in {source, selection.resolve(strict=True)}:
        raise ValueError("metadata output must be distinct from both inputs")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"acquisition metadata already exists: {destination}")
    indices = _selected_indices(selection)
    before = _state(source)
    try:
        table = _read_selected(source, indices)
    finally:
        if _state(source) != before:
            raise RuntimeError(f"acquisition changed while being read: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        pq.write_table(table, temporary)
        os.link(temporary, destination)
    finally:
        temporary.unlink()


@app.command()
def extract(source: Path, selection: Path, destination: Path) -> None:
    """Read selected native scan metadata with no peak-array decoding."""
    extract_selected(source, selection, destination)


if __name__ == "__main__":
    app()
