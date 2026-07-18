"""I/O helpers for validating isolation-window metadata in materialized files."""

from pathlib import Path
from typing import Any

import h5py
import pyarrow as pa
from pyarrow import ipc

from alphanovo.utils.isolation_windows import (
    ISOLATION_WINDOW_COLUMNS,
    validate_isolation_window_completeness,
    validate_isolation_window_metadata,
)


def validate_hdf_precursor_group_isolation_windows(precursor_group: Any, *, where: str) -> bool:
    """Validate isolation-window metadata under an HDF precursor group.

    Parameters
    ----------
    precursor_group : Any
        HDF group containing precursor columns.
    where : str
        Location used in error messages.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent.
    """
    present = set(precursor_group.keys())
    iso_present = present & set(ISOLATION_WINDOW_COLUMNS)
    if not iso_present:
        return False
    metadata = {col: precursor_group[col][:] for col in iso_present}
    return validate_isolation_window_metadata(metadata, where=where)


def validate_hdf_file_isolation_windows(hdf_path: Path) -> bool:
    """Validate isolation-window metadata in a flat spectral-library HDF file.

    Parameters
    ----------
    hdf_path : Path
        HDF file containing ``library/precursor_df``.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent.
    """
    with h5py.File(hdf_path, "r") as handle:
        return validate_hdf_precursor_group_isolation_windows(
            handle["library"]["precursor_df"],
            where=str(hdf_path),
        )


def validate_arrow_table_isolation_windows(table: pa.Table | pa.RecordBatch, *, where: str) -> bool:
    """Validate isolation-window metadata in an Arrow table or record batch.

    Parameters
    ----------
    table : pyarrow.Table | pyarrow.RecordBatch
        Arrow data containing precursor rows.
    where : str
        Location used in error messages.

    Returns
    -------
    bool
        ``True`` when complete isolation-window columns are present, ``False``
        when all three are absent.
    """
    if not validate_isolation_window_completeness(set(table.schema.names), where=where):
        return False
    metadata = {col: table.column(table.schema.get_field_index(col)).to_pylist() for col in ISOLATION_WINDOW_COLUMNS}
    return validate_isolation_window_metadata(metadata, where=where)


def validate_arrow_split_isolation_windows(split_dir: Path) -> None:
    """Validate isolation-window metadata across all shards in an Arrow split.

    Parameters
    ----------
    split_dir : Path
        Directory containing ``data-*.arrow`` IPC stream shards.
    """
    for shard_path in sorted(split_dir.glob("data-*.arrow")):
        with shard_path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            if not validate_isolation_window_completeness(set(reader.schema.names), where=str(shard_path)):
                continue
            for batch in reader:
                validate_arrow_table_isolation_windows(batch, where=str(shard_path))
