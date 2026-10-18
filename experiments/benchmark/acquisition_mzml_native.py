"""Read selected mzML precursor metadata without decoding fragment peak arrays."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alpharaw.mzml import parse_mzml_entry
from pyteomics import mzml

app = typer.Typer(add_completion=False)
_MAX_SELECTED_SCANS = 5_000_000
_WINDOW_FIELDS = {
    "isolation_window_target_mz": "isolation window target m/z",
    "isolation_window_lower_offset": "isolation window lower offset",
    "isolation_window_upper_offset": "isolation window upper offset",
}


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


def _metadata_row(spectrum: dict, index: int) -> dict:
    metadata_only = {**spectrum, "m/z array": np.empty(0), "intensity array": np.empty(0)}
    rt, precursor_mz, _lower, _upper, ms_level, _nce, charge, _mzs, _intensities = parse_mzml_entry(metadata_only)
    if ms_level <= 1:
        raise ValueError(f"selected acquisition index {index} is not an MS/MS spectrum")
    precursors = spectrum.get("precursorList", {}).get("precursor", [])
    window = precursors[0].get("isolationWindow", {}) if precursors else {}
    fields = {
        name: float(window[xml_name]) if xml_name in window else None for name, xml_name in _WINDOW_FIELDS.items()
    }
    return {
        "spec_idx": index,
        "rt": rt,
        "precursor_mz_observed": precursor_mz,
        "charge_observed": charge,
        "isolation_center": fields["isolation_window_target_mz"],
        **fields,
    }


def _read_selected(source: Path, indices: np.ndarray) -> pa.Table:
    with mzml.MzML(str(source), decode_binary=False, use_index=True) as reader:
        if np.any(indices >= len(reader)):
            raise ValueError(f"{source}: selected acquisition index is outside the mzML")
        rows = [_metadata_row(reader.get_by_index(int(index)), int(index)) for index in indices]
    schema = pa.schema(
        [(name, pa.int64() if name in {"spec_idx", "charge_observed"} else pa.float64()) for name in rows[0]]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def _state(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def extract_selected(source: Path, selection: Path, destination: Path) -> None:
    """Export selected mzML scalars using AlphaRaw's existing interpretation.

    Parameters
    ----------
    source : Path
        Original mzML acquisition, opened with indexed metadata-only reads.
    selection : Path
        Parquet containing unique zero-based acquisition ``spec_idx`` positions.
    destination : Path
        Fresh metadata Parquet. Unknown charge remains unknown, and absent
        isolation-window fields remain null instead of being inferred.
    """
    source = source.resolve(strict=True)
    selection = selection.resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != ".mzml":
        raise ValueError(f"selected mzML extraction requires an mzML file: {source}")
    if destination.resolve() in {source, selection}:
        raise ValueError("metadata output must be distinct from both inputs")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"acquisition metadata already exists: {destination}")
    before = {path: _state(path) for path in (source, selection)}
    try:
        table = _read_selected(source, _selected_indices(selection))
    finally:
        for path, state in before.items():
            if _state(path) != state:
                raise RuntimeError(f"acquisition input changed while being read: {path}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        pq.write_table(table, temporary)
        os.chmod(temporary, 0o664)
        os.link(temporary, destination)
    finally:
        temporary.unlink()


@app.command()
def extract(source: Path, selection: Path, destination: Path) -> None:
    """Read selected mzML metadata by exact acquisition position with no peak decoding."""
    extract_selected(source, selection, destination)


if __name__ == "__main__":
    app()
