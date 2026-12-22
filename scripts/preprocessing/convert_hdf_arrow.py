"""Bidirectional converter between HDF SpeclibFlat and materialized Arrow formats.

Converts validation HDF files to Arrow for the HF streaming pipeline, and
converts Arrow datasets back to HDF for tools that require SpeclibFlat.
"""

import json
from pathlib import Path
from typing import Annotated, Any

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from datasets import DatasetInfo
from loguru import logger
from pyarrow import ipc
from tqdm import tqdm

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.fragments import FRAGMENT_FIELD_COLUMNS
from alphanovo.utils.converters.labels import LABEL_COLUMNS, ConversionMode
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import (
    ISOLATION_WINDOW_COLUMNS,
    validate_hdf_precursor_group_isolation_windows,
    validate_isolation_window_completeness,
    validate_isolation_window_metadata,
)

app = typer.Typer(help="Convert between HDF spectral libraries and materialized Arrow datasets.")

_COLUMNS_EXCLUDED_FROM_ARROW = {
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
    "frag_start_idx",
    "frag_stop_idx",
    "mod_seq_hash",
    "mod_seq_charge_hash",
}

_STRING_COLUMNS = {
    "sequence",
    "mods",
    "mod_sites",
    "raw_name",
    "activation",
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
    "proteins",
}

_INTEGER_COLUMNS = {
    "spec_idx",
    "nAA",
}


def _pa_type_for_column(col_name: str, hdf_dtype: np.dtype) -> pa.DataType:
    """Map an HDF column to its Arrow type."""
    if col_name in _STRING_COLUMNS:
        return pa.string()
    if col_name in _INTEGER_COLUMNS:
        return pa.int64()
    if hdf_dtype == np.bool_:
        return pa.bool_()
    if np.issubdtype(hdf_dtype, np.floating):
        return pa.float32() if hdf_dtype.itemsize <= 4 else pa.float64()
    if np.issubdtype(hdf_dtype, np.integer):
        return pa.int64()
    return pa.string()


def _decode_bytes(value: Any) -> Any:
    """Decode bytes/bytearray to str."""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8")
    return value


def _write_shard(
    shard_path: Path,
    buffers: dict[str, list[Any]],
    schema: pa.Schema,
) -> None:
    """Write a single Arrow IPC shard."""
    arrays = [pa.array(buffers[field.name], type=field.type) for field in schema]
    table = pa.Table.from_arrays(arrays, schema=schema)
    with shard_path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _write_split_metadata(output_dir: Path, split_num_examples: dict[str, int]) -> None:
    """Write HF dataset metadata files."""
    dataset_dict = {
        "splits": {split: {"num_examples": int(num_examples)} for split, num_examples in split_num_examples.items()}
    }
    (output_dir / "dataset_dict.json").write_text(json.dumps(dataset_dict))

    dataset_info = DatasetInfo(
        splits={
            split: {
                "name": split,
                "num_examples": int(num_examples),
                "num_bytes": sum(path.stat().st_size for path in (output_dir / split).glob("*.arrow")),
            }
            for split, num_examples in split_num_examples.items()
        }
    )
    dataset_info.write_to_directory(str(output_dir))
    logger.info("Wrote dataset_info.json and dataset_dict.json")


def _prepare_arrow_split_dir(split_dir: Path, *, overwrite: bool) -> None:
    """Ensure *split_dir* exists and is empty of Arrow files."""
    if split_dir.exists() and list(split_dir.glob("*.arrow")):
        if not overwrite:
            raise FileExistsError(
                f"Output directory already contains Arrow files: {split_dir}. Use --overwrite to proceed."
            )
        for p in split_dir.glob("*.arrow"):
            p.unlink()
    split_dir.mkdir(parents=True, exist_ok=True)


def hdf_to_arrow(  # noqa: PLR0913
    hdf_path: Path,
    output_dir: Path,
    *,
    split_name: str = "validation",
    rows_per_shard: int = 100_000,
    overwrite: bool = False,
    mode: ConversionMode = ConversionMode.LABELED,
) -> None:
    """Convert an HDF SpeclibFlat file to a materialized Arrow dataset.

    Parameters
    ----------
    hdf_path : Path
        Input HDF file path.
    output_dir : Path
        Output dataset root directory. Shards go into ``output_dir / split_name``.
    split_name : str
        Name of the split (default ``"validation"``).
    rows_per_shard : int
        Maximum number of precursor rows per output shard.
    overwrite : bool
        Whether to overwrite existing output.
    mode : ConversionMode, optional
        Preserve valid labels and reject invalid labels by default, or discard all labels.

    Raises
    ------
    ValueError
        If the HDF file has no ``precursor_mz_observed`` column.
    """
    mode = ConversionMode(mode)
    with h5py.File(hdf_path, "r") as f:
        precursor_grp = f["library"]["precursor_df"]
        fragment_grp = f["library"]["fragment_df"]
        ColumnConfig.require_precursor_mz_observed(precursor_grp.keys(), source=hdf_path)

        all_cols = mode.input_columns(k for k in precursor_grp if k not in _COLUMNS_EXCLUDED_FROM_ARROW)
        if not validate_hdf_precursor_group_isolation_windows(precursor_grp, where=str(hdf_path)):
            all_cols = [col for col in all_cols if col not in ISOLATION_WINDOW_COLUMNS]
        logger.info(f"Precursor columns to convert: {sorted(all_cols)}")

        split_dir = output_dir / split_name
        start_idx = precursor_grp["flat_frag_start_idx"][:]
        stop_idx = precursor_grp["flat_frag_stop_idx"][:]
        frag_mz = fragment_grp["mz"][:]
        frag_intensity = fragment_grp["intensity"][:]
        n_precursors = len(start_idx)

        precursor_data = {col: precursor_grp[col][:] for col in all_cols}
        labels = pd.DataFrame(
            {
                col: [_decode_bytes(value) for value in precursor_data[col]]
                for col in (*LABEL_COLUMNS, "source_file", "spec_idx")
                if col in precursor_data
            },
            index=range(n_precursors),
        )
        labels = mode.apply_labels(labels, source=str(hdf_path))
        for col in LABEL_COLUMNS:
            precursor_data[col] = labels[col].to_numpy()
            if col not in all_cols:
                all_cols.append(col)

        col_dtypes = {col: precursor_data[col].dtype for col in all_cols}
        schema_fields = [pa.field(col, _pa_type_for_column(col, col_dtypes[col])) for col in all_cols]
        schema_fields.append(pa.field("mzs", pa.list_(pa.float32())))
        schema_fields.append(pa.field("intensities", pa.list_(pa.float32())))
        schema = pa.schema(schema_fields)

        _prepare_arrow_split_dir(split_dir, overwrite=overwrite)
        shard_paths: list[Path] = []
        total_written = 0

        for shard_idx, chunk_start in enumerate(tqdm(range(0, n_precursors, rows_per_shard), desc="Writing shards")):
            chunk_end = min(chunk_start + rows_per_shard, n_precursors)
            buffers: dict[str, list[Any]] = {field.name: [] for field in schema}

            for col in all_cols:
                raw_values = precursor_data[col][chunk_start:chunk_end]
                if col in _STRING_COLUMNS:
                    buffers[col] = [_decode_bytes(v) for v in raw_values]
                else:
                    buffers[col] = raw_values.tolist()

            for i in range(chunk_start, chunk_end):
                s, e = int(start_idx[i]), int(stop_idx[i])
                buffers["mzs"].append(frag_mz[s:e].astype(np.float32).tolist())
                buffers["intensities"].append(frag_intensity[s:e].astype(np.float32).tolist())

            shard_path = split_dir / f"data-{shard_idx:05d}.arrow"
            shard_paths.append(shard_path)
            _write_shard(shard_path, buffers, schema)
            total_written += chunk_end - chunk_start
            logger.info(f"Wrote shard {shard_idx} with {chunk_end - chunk_start} rows")

    total_shards = len(shard_paths)
    for idx, sp in enumerate(shard_paths):
        new_name = f"data-{idx:05d}-of-{total_shards:05d}.arrow"
        sp.rename(sp.with_name(new_name))

    _write_split_metadata(output_dir, {split_name: total_written})
    logger.info(f"Conversion complete: {total_written} rows across {total_shards} shards")


def _drop_empty_non_isolation_columns(precursor_df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that are entirely null and absent from the source HDF.

    Charge and isolation-window columns preserve missing acquisition values.

    Parameters
    ----------
    precursor_df : pd.DataFrame
        Precursor frame to clean.

    Returns
    -------
    pd.DataFrame
        The frame without its all-null non-isolation columns.
    """
    all_null_cols = [
        c
        for c in precursor_df.columns
        if precursor_df[c].isna().all() and c not in {"charge", *ISOLATION_WINDOW_COLUMNS}
    ]
    if all_null_cols:
        logger.warning(f"Dropping all-null columns (not in source HDF): {all_null_cols}")
        precursor_df = precursor_df.drop(columns=all_null_cols)
    return precursor_df


def _check_shard_columns(shards: list[Path]) -> None:
    """Require the observed precursor m/z in every shard and report omitted per-peak fragment annotations."""
    omitted: set[str] = set()
    for shard_path in shards:
        with shard_path.open("rb") as handle:
            columns = ipc.open_stream(handle).schema.names
        ColumnConfig.require_precursor_mz_observed(columns, source=shard_path)
        omitted.update(set(columns).intersection(FRAGMENT_FIELD_COLUMNS))
    if omitted:
        logger.warning(f"Omitting per-peak fragment annotations from the HDF file: {sorted(omitted)}")


def arrow_to_hdf(
    arrow_dir: Path,
    hdf_path: Path,
    *,
    overwrite: bool = False,
    mode: ConversionMode = ConversionMode.LABELED,
) -> None:
    """Convert a materialized Arrow dataset back to HDF SpeclibFlat.

    Per-peak fragment annotations (``FRAGMENT_FIELD_COLUMNS``) are derived from the
    peptide label and are omitted from the HDF file in both modes.

    Parameters
    ----------
    arrow_dir : Path
        Directory containing ``data-*-of-*.arrow`` shards for one split.
    hdf_path : Path
        Output HDF file path.
    overwrite : bool
        Whether to overwrite an existing output file.
    mode : ConversionMode, optional
        Preserve valid labels and reject invalid labels by default, or discard all labels.

    Raises
    ------
    ValueError
        If a shard has no ``precursor_mz_observed`` column.
    """
    mode = ConversionMode(mode)
    if hdf_path.exists() and not overwrite:
        raise FileExistsError(f"Output HDF file already exists: {hdf_path}. Use --overwrite to proceed.")

    shards = sorted(arrow_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards found in {arrow_dir}")

    logger.info(f"Found {len(shards)} Arrow shards in {arrow_dir}")
    _check_shard_columns(shards)

    precursor_rows: list[dict[str, Any]] = []
    flat_mz: list[np.ndarray] = []
    flat_intensity: list[np.ndarray] = []
    frag_offset = 0

    for shard_path in tqdm(shards, desc="Reading shards"):
        with shard_path.open("rb") as handle:
            reader = ipc.open_stream(handle)
            col_names = reader.schema.names
            has_isolation_windows = validate_isolation_window_completeness(set(col_names), where=str(shard_path))
            for batch in reader:
                if not batch.num_rows:
                    continue

                mzs_col = batch.column(reader.schema.get_field_index("mzs"))
                int_col = batch.column(reader.schema.get_field_index("intensities"))

                precursor_col_names = mode.input_columns(
                    column
                    for column in col_names
                    if column not in ("mzs", "intensities", *FRAGMENT_FIELD_COLUMNS)
                    and (has_isolation_windows or column not in ISOLATION_WINDOW_COLUMNS)
                )
                col_arrays = {
                    c: batch.column(reader.schema.get_field_index(c)).to_pylist() for c in precursor_col_names
                }

                for i in range(batch.num_rows):
                    row: dict[str, Any] = {c: col_arrays[c][i] for c in precursor_col_names}

                    mzs = np.asarray(mzs_col[i].as_py(), dtype=np.float32)
                    intensities = np.asarray(int_col[i].as_py(), dtype=np.float32)

                    row["flat_frag_start_idx"] = frag_offset
                    frag_offset += len(mzs)
                    row["flat_frag_stop_idx"] = frag_offset

                    flat_mz.append(mzs)
                    flat_intensity.append(intensities)
                    precursor_rows.append(row)

    logger.info(f"Read {len(precursor_rows)} precursors, {frag_offset} fragments total")

    precursor_df = mode.apply_labels(pd.DataFrame(precursor_rows), source=str(arrow_dir))
    validate_isolation_window_metadata(precursor_df, where=str(arrow_dir))
    precursor_df = _drop_empty_non_isolation_columns(precursor_df)

    if flat_mz:
        concat_mz = np.concatenate(flat_mz)
        concat_int = np.concatenate(flat_intensity)
    else:
        concat_mz = np.array([], dtype=np.float32)
        concat_int = np.array([], dtype=np.float32)

    fragment_df = pd.DataFrame(
        {
            "mz": concat_mz,
            "intensity": concat_int,
        }
    )

    speclib = SpecLibFlat()
    speclib._precursor_df = precursor_df
    speclib._fragment_df = fragment_df
    speclib._protein_df = pd.DataFrame()

    hdf_path.parent.mkdir(parents=True, exist_ok=True)
    speclib.save_hdf(str(hdf_path))
    logger.info(f"Saved HDF SpeclibFlat to {hdf_path}")


@app.command("hdf-to-arrow")
def hdf_to_arrow_cli(  # noqa: PLR0913
    *,
    input_path: Annotated[Path, typer.Option("--input", help="Input HDF file")],
    output_dir: Annotated[Path, typer.Option("--output", help="Output Arrow dataset directory")],
    split_name: str = "validation",
    rows_per_shard: int = 100_000,
    overwrite: bool = False,
    mode: Annotated[
        ConversionMode, typer.Option("--mode", help="Validate and preserve peptide labels or discard all labels")
    ] = ConversionMode.LABELED,
) -> None:
    """Convert an HDF spectral library to a materialized Arrow dataset."""
    configure_logging(output_dir / "convert_hdf_to_arrow.log")
    hdf_to_arrow(
        input_path,
        output_dir,
        split_name=split_name,
        rows_per_shard=rows_per_shard,
        overwrite=overwrite,
        mode=mode,
    )


@app.command("arrow-to-hdf")
def arrow_to_hdf_cli(
    *,
    input_dir: Annotated[Path, typer.Option("--input", help="Input Arrow split directory")],
    output_path: Annotated[Path, typer.Option("--output", help="Output HDF file")],
    overwrite: bool = False,
    mode: Annotated[
        ConversionMode, typer.Option("--mode", help="Validate and preserve peptide labels or discard all labels")
    ] = ConversionMode.LABELED,
) -> None:
    """Convert a materialized Arrow dataset to an HDF spectral library."""
    configure_logging()
    arrow_to_hdf(input_dir, output_path, overwrite=overwrite, mode=mode)


def main() -> None:
    """Run the bidirectional spectrum-format conversion CLI."""
    app()


if __name__ == "__main__":
    main()
