"""Add acquisition precursor m/z and charge to labelled Arrow datasets.

The manifest maps each literal project, partition and raw-file identity to a
Parquet metadata file and the source's observed-m/z convention. Spectra join by
an explicitly selected scan column and offset; retention time and any existing
observed m/z must agree. A new Arrow tree retains the original spectra and labels
while recording the acquisition m/z, charge, metadata path and scan index.
"""

import csv
import json
import shutil
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from pyarrow import ipc

app = typer.Typer(add_completion=False)

_IDENTITY_COLUMNS = ("metadata_project_name", "metadata_partition_name", "metadata_raw_name")
_METADATA_COLUMNS = ("spec_idx", "rt", "precursor_mz_observed", "charge_observed")
_ISOLATION_COLUMNS = ("isolation_center", "isolation_window_lower_offset", "isolation_window_upper_offset")
_MAX_SHARD_ROWS = 200_000
_MAX_ACQUISITION_ROWS = 5_000_000


class SourceMzKind(StrEnum):
    """Declared acquisition convention used by the source's existing observed m/z."""

    MONOISOTOPIC = "monoisotopic"
    ISOLATION_CENTER = "isolation-center"
    THERMO_RAW_FILE_PARSER_2 = "thermorawfileparser-2.0"


_SOURCE_MZ_COLUMNS = {
    SourceMzKind.MONOISOTOPIC: ("precursor_mz_observed",),
    SourceMzKind.ISOLATION_CENTER: ("isolation_center",),
    SourceMzKind.THERMO_RAW_FILE_PARSER_2: ("precursor_mz_observed", *_ISOLATION_COLUMNS),
}


@dataclass(frozen=True)
class AcquisitionMetadata:
    """Acquisition metadata path and its declared source observed-m/z convention."""

    path: Path
    source_mz_kind: SourceMzKind


def _observed_features(features: dict) -> None:
    features["precursor_mz_observed"] = {"dtype": "float64", "_type": "Value"}
    features["charge_observed"] = {"dtype": "int64", "_type": "Value"}
    features["acquisition_metadata"] = {"dtype": "string", "_type": "Value"}
    features["acquisition_spec_idx"] = {"dtype": "int64", "_type": "Value"}


def _update_arrow_features(table: pa.Table) -> pa.Table:
    metadata = dict(table.schema.metadata or {})
    if b"huggingface" in metadata:
        payload = json.loads(metadata[b"huggingface"])
        _observed_features(payload["info"]["features"])
        metadata[b"huggingface"] = json.dumps(payload).encode()
    return table.replace_schema_metadata(metadata)


def _copy_dataset_metadata(source: Path, destination: Path) -> None:
    if source.name != "dataset_info.json":
        shutil.copyfile(source, destination)
        return
    metadata = json.loads(source.read_text())
    if metadata.get("features") is not None:
        _observed_features(metadata["features"])
    destination.write_text(json.dumps(metadata, indent=2) + "\n")


def _manifest_records(path: Path) -> dict[tuple[str, str, str], AcquisitionMetadata]:
    mappings: dict[tuple[str, str, str], AcquisitionMetadata] = {}
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle)
        required = {*_IDENTITY_COLUMNS, "acquisition_metadata", "source_mz_kind"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: manifest requires columns {sorted(required)}")
        for row in rows:
            key = (row[_IDENTITY_COLUMNS[0]], row[_IDENTITY_COLUMNS[1]], row[_IDENTITY_COLUMNS[2]])
            if any(not value for value in key):
                raise ValueError(f"{path}: acquisition identity fields must be nonempty")
            if key in mappings:
                raise ValueError(f"{path}: duplicate acquisition identity {key}")
            source_mz_kind = SourceMzKind(row["source_mz_kind"])
            metadata_path = Path(row["acquisition_metadata"])
            if not metadata_path.is_absolute():
                metadata_path = path.parent / metadata_path
            if not metadata_path.is_file():
                raise FileNotFoundError(f"missing acquisition metadata for {key}: {metadata_path}")
            mappings[key] = AcquisitionMetadata(metadata_path, source_mz_kind)
    if not mappings:
        raise ValueError(f"{path}: acquisition manifest is empty")
    return mappings


def _read_arrow(path: Path) -> pa.Table:
    batches = []
    count = 0
    with path.open("rb") as handle:
        reader = ipc.open_stream(handle)
        schema = reader.schema
        for batch in reader:
            count += batch.num_rows
            if count > _MAX_SHARD_ROWS:
                raise ValueError(f"{path}: Arrow shard exceeds {_MAX_SHARD_ROWS} rows")
            batches.append(batch)
    return pa.Table.from_batches(batches, schema=schema)


def _read_acquisition_metadata(path: Path) -> pa.Table:
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows > _MAX_ACQUISITION_ROWS:
        raise ValueError(f"{path}: acquisition metadata exceeds {_MAX_ACQUISITION_ROWS} rows")
    missing = set(_METADATA_COLUMNS) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"{path}: missing acquisition metadata columns {sorted(missing)}")
    columns = [*_METADATA_COLUMNS, *(name for name in _ISOLATION_COLUMNS if name in parquet.schema_arrow.names)]
    return parquet.read(columns=columns)


def _acquisition_index(path: Path) -> tuple[pa.Table, np.ndarray, np.ndarray]:
    table = _read_acquisition_metadata(path)
    indices = table.column("spec_idx")
    if not pa.types.is_integer(indices.type) or indices.null_count:
        raise ValueError(f"{path}: acquisition spectrum indices must be non-null integers")
    values = indices.to_numpy(zero_copy_only=False)
    order = np.argsort(values)
    sorted_indices = values[order]
    if np.any(sorted_indices[1:] == sorted_indices[:-1]):
        raise ValueError(f"{path}: duplicate acquisition spectrum indices")
    assert np.all(sorted_indices[1:] > sorted_indices[:-1]), "scan lookup requires strictly increasing indices"
    return table, sorted_indices, order


def _matching_metadata(path: Path, scans: np.ndarray) -> pa.Table:
    table, indices, order = _acquisition_index(path)
    positions = np.searchsorted(indices, scans)
    if np.any(positions >= len(indices)) or not np.array_equal(indices[positions], scans):
        raise ValueError(f"{path}: acquisition metadata does not cover every source spectrum")
    return table.take(pa.array(order[positions], type=pa.int64()))


def _require_float32_parity(
    source: pa.Array | pa.ChunkedArray, raw: pa.ChunkedArray, *, field: str, identity: tuple
) -> None:
    source_values = np.asarray(source.to_numpy(zero_copy_only=False), dtype=np.float32)
    raw_values = np.asarray(raw.to_numpy(zero_copy_only=False), dtype=np.float32)
    if not np.array_equal(source_values, raw_values):
        raise ValueError(f"{identity}: {field} differs from the acquisition; verify the scan column and offset")


def _source_mz_values(raw: pa.Table, kind: SourceMzKind, *, identity: tuple) -> pa.ChunkedArray:
    required = _SOURCE_MZ_COLUMNS[kind]
    if not set(required).issubset(raw.column_names):
        raise ValueError(f"{identity}: acquisition metadata lacks declared {kind} source m/z")
    if kind == SourceMzKind.THERMO_RAW_FILE_PARSER_2:
        return _thermo_parser_mz(raw, identity=identity)
    return raw.column(required[0])


def _thermo_parser_mz(raw: pa.Table, *, identity: tuple) -> pa.ChunkedArray:
    assert set(_SOURCE_MZ_COLUMNS[SourceMzKind.THERMO_RAW_FILE_PARSER_2]).issubset(raw.column_names)
    mono = raw.column("precursor_mz_observed").to_numpy(zero_copy_only=False)
    center = raw.column("isolation_center").to_numpy(zero_copy_only=False)
    half_width = (
        raw.column("isolation_window_lower_offset").to_numpy(zero_copy_only=False)
        + raw.column("isolation_window_upper_offset").to_numpy(zero_copy_only=False)
    ) / 2
    if not np.all(np.isfinite(mono) & np.isfinite(center) & np.isfinite(half_width) & (half_width >= 0)):
        raise ValueError(
            f"{identity}: invalid acquisition metadata for declared {SourceMzKind.THERMO_RAW_FILE_PARSER_2} source m/z"
        )
    # ThermoRawFileParser v.2.0.0-dev, SpectrumWriter.CalculateSelectedIonMz (a30bbac).
    # Its narrow-window bounds are fixed offsets, rather than the physical isolation width.
    inside_window = np.where(
        half_width <= 2.0,
        (mono >= center - 3.0) & (mono <= center + 2.5),
        (mono >= center - half_width) & (mono <= center + half_width),
    )
    use_mono = (mono > 0.0001) & (np.abs(center - mono) > 0.0001) & inside_window
    selected_mz = np.where(use_mono, mono, center)
    assert np.all(np.isfinite(selected_mz)), "source-convention validation must not introduce unavailable m/z values"
    return pa.chunked_array([pa.array(selected_mz, type=pa.float64())])


def _set_column(table: pa.Table, name: str, values: list, dtype: pa.DataType) -> pa.Table:
    column = pa.array(values, type=dtype)
    if name in table.column_names:
        return table.set_column(table.column_names.index(name), name, column)
    return table.append_column(name, column)


def _align_group(
    selected: pa.Table, path: Path, scan_column: str, scan_offset: int, source_mz_kind: SourceMzKind
) -> pa.Table:
    raw_scans = np.asarray([value + scan_offset for value in selected.column(scan_column).to_pylist()], dtype=np.int64)
    raw = _matching_metadata(path, raw_scans)
    _require_float32_parity(selected.column("rt"), raw.column("rt"), field="rt", identity=(str(path),))
    if "precursor_mz_observed" in selected.column_names:
        _require_float32_parity(
            selected.column("precursor_mz_observed"),
            _source_mz_values(raw, source_mz_kind, identity=(str(path),)),
            field="observed precursor m/z",
            identity=(str(path),),
        )
    return raw


def backfill_table(
    table: pa.Table,
    mappings: dict[tuple[str, str, str], AcquisitionMetadata],
    *,
    scan_column: str,
    scan_offset: int,
) -> pa.Table:
    """Add raw precursor fields using an explicit acquisition identity and scan convention.

    Parameters
    ----------
    table : pa.Table
        Original labelled Arrow shard. Row membership and reference fields are retained.
    mappings : dict[tuple[str, str, str], AcquisitionMetadata]
        Exact identity keys mapped to acquisition metadata and the original observed-m/z convention.
    scan_column : str
        Source column containing original acquisition spectrum indices.
    scan_offset : int
        Explicit offset added to each source index before joining raw ``spec_idx``.

    Returns
    -------
    pa.Table
        Original rows with independently extracted observed m/z and charge.
    """
    required = {*_IDENTITY_COLUMNS, scan_column, "rt"}
    missing = required - set(table.column_names)
    if missing:
        raise ValueError(f"Arrow source is missing acquisition join columns {sorted(missing)}")
    scans = table.column(scan_column)
    if not pa.types.is_integer(scans.type) or scans.null_count:
        raise ValueError(f"source scan column {scan_column} must contain non-null integers")
    groups: dict[tuple[str, str, str], list[int]] = {}
    for row, key in enumerate(zip(*(table.column(name).to_pylist() for name in _IDENTITY_COLUMNS), strict=True)):
        groups.setdefault(key, []).append(row)
    observed_mzs = [None] * table.num_rows
    observed_charges = [None] * table.num_rows
    acquisition_paths = [None] * table.num_rows
    for identity, positions in groups.items():
        if identity not in mappings:
            raise ValueError(f"no acquisition metadata declared for literal identity {identity}")
        selected = table.take(pa.array(positions, type=pa.int64()))
        metadata = mappings[identity]
        raw = _align_group(selected, metadata.path, scan_column, scan_offset, metadata.source_mz_kind)
        acquisition_path = str(metadata.path.resolve(strict=True))
        mzs = raw.column("precursor_mz_observed").to_pylist()
        charges = raw.column("charge_observed").to_pylist()
        for position, mz, charge in zip(positions, mzs, charges, strict=True):
            observed_mzs[position] = mz
            observed_charges[position] = charge
            acquisition_paths[position] = acquisition_path
    table = _set_column(table, "precursor_mz_observed", observed_mzs, pa.float64())
    table = _set_column(table, "acquisition_metadata", acquisition_paths, pa.string())
    table = _set_column(
        table,
        "acquisition_spec_idx",
        [int(value) + scan_offset for value in table.column(scan_column).to_pylist()],
        pa.int64(),
    )
    return _update_arrow_features(_set_column(table, "charge_observed", observed_charges, pa.int64()))


def backfill_tree(source: Path, manifest: Path, destination: Path, *, scan_column: str, scan_offset: int) -> None:
    """Backfill Arrow shards into a fresh tree and save the complete tree atomically.

    Parameters
    ----------
    source : Path
        Original Arrow directory tree, read without modification.
    manifest : Path
        CSV mapping literal identities to ``acquisition_metadata`` paths and required ``source_mz_kind`` values.
    destination : Path
        New output directory outside the source tree.
    scan_column : str
        Explicit original spectrum-index column.
    scan_offset : int
        Explicit offset converting source indices to acquisition ``spec_idx``.
    """
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise ValueError(f"Arrow source must be a directory: {source}")
    if destination.resolve().is_relative_to(source):
        raise ValueError("backfill destination must be outside the source tree")
    staging = destination.with_name(f".{destination.name}.staging")
    for path in (destination, staging):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"backfill output or staging path already exists: {path}")
    shards = sorted(source.rglob("*.arrow"))
    metadata = sorted({path for name in ("dataset_info.json", "dataset_dict.json") for path in source.rglob(name)})
    if not shards:
        raise ValueError(f"no Arrow shards found under {source}")
    mappings = _manifest_records(manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    try:
        for shard in shards:
            table = backfill_table(
                _read_arrow(shard),
                mappings,
                scan_column=scan_column,
                scan_offset=scan_offset,
            )
            output = staging / shard.relative_to(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
                writer.write_table(table)
        for path in metadata:
            output = staging / path.relative_to(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            _copy_dataset_metadata(path, output)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"backfill output appeared during preparation: {destination}")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


@app.command()
def backfill(
    source: Path,
    manifest: Path,
    destination: Path,
    scan_column: Annotated[str, typer.Option("--scan-column")],
    scan_offset: Annotated[int, typer.Option("--scan-offset")],
) -> None:
    """Join acquisition metadata to original Arrow references without guessing scan indexing."""
    backfill_tree(source, manifest, destination, scan_column=scan_column, scan_offset=scan_offset)


if __name__ == "__main__":
    app()
