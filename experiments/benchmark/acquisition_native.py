"""Extract measured precursor and isolation metadata from RAW or mzML without reading peaks.

Write all acquisition spectra, or the exact acquisition indices in a selection
Parquet, through one CLI. The format readers preserve AlphaRaw's precursor and
charge interpretation; the output contains no peptide assignments or peak arrays.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from experiments.benchmark.acquisition_mzml_native import read_metadata as read_mzml_metadata
from experiments.benchmark.acquisition_thermo_native import read_metadata as read_thermo_metadata

app = typer.Typer(add_completion=False)
_MAX_SELECTED_SCANS = 5_000_000


@app.callback()
def main() -> None:
    """Read acquisition metadata in the prepared AlphaRaw environment."""


def _physical_state(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _validate_paths(source: Path, destination: Path, selection: Path | None) -> None:
    if not source.is_file():
        raise ValueError(f"acquisition must be a regular file: {source}")
    if source.suffix.lower() not in {".raw", ".mzml"}:
        raise ValueError(f"unsupported acquisition format: {source}")
    if selection is not None and not selection.is_file():
        raise ValueError(f"selection must be a regular file: {selection}")
    if destination.resolve() in {source, selection}:
        raise ValueError("metadata output must be distinct from its inputs")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"acquisition metadata already exists: {destination}")


def _selected_indices(path: Path) -> np.ndarray:
    parquet = pq.ParquetFile(path)
    if not 0 < parquet.metadata.num_rows <= _MAX_SELECTED_SCANS:
        raise ValueError(f"{path}: selected scan count is outside the supported range")
    if "spec_idx" not in parquet.schema_arrow.names:
        raise ValueError(f"{path}: selection lacks acquisition spec_idx")
    column = parquet.read(columns=["spec_idx"]).column("spec_idx")
    if not pa.types.is_integer(column.type) or column.null_count:
        raise ValueError(f"{path}: selected acquisition indices must be non-null integers")
    indices = np.sort(column.to_numpy(zero_copy_only=False))
    if np.any(indices < 0) or np.any(indices[1:] == indices[:-1]):
        raise ValueError(f"{path}: selected acquisition indices must be nonnegative and unique")
    return indices


def extract_metadata(source: Path, destination: Path, *, selection: Path | None = None) -> None:
    """Write acquisition metadata to a fresh Parquet without decoding fragment peaks.

    Parameters
    ----------
    source : Path
        Original Thermo RAW or mzML acquisition, opened without creating a cache.
    destination : Path
        New Parquet containing measured precursors and isolation-window fields.
    selection : Path, optional
        Parquet with unique zero-based acquisition ``spec_idx`` values. Omit to
        retain every acquisition position, including MS1 spectra.
    """
    source = source.resolve(strict=True)
    selection = selection.resolve(strict=True) if selection is not None else None
    _validate_paths(source, destination, selection)
    inputs = (source,) if selection is None else (source, selection)
    before = {path: _physical_state(path) for path in inputs}
    try:
        indices = _selected_indices(selection) if selection is not None else None
        read_metadata = read_thermo_metadata if source.suffix.lower() == ".raw" else read_mzml_metadata
        table = read_metadata(source, indices)
        if indices is not None:
            assert np.array_equal(table.column("spec_idx").to_numpy(zero_copy_only=False), indices), (
                "metadata extraction must preserve the requested acquisition indices"
            )
    finally:
        for path, state in before.items():
            if _physical_state(path) != state:
                raise RuntimeError(f"acquisition input changed while being read: {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        pq.write_table(table, handle)


@app.command()
def extract(
    source: Path,
    destination: Path,
    selection: Path | None = typer.Option(None, help="Parquet containing the acquisition spec_idx values to read."),
) -> None:
    """Extract all acquisition metadata, or only scans supplied with --selection."""
    extract_metadata(source, destination, selection=selection)


if __name__ == "__main__":
    app()
