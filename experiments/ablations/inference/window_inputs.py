"""Add recorded isolation windows to an Arrow evaluation split.

Baseline 1009357 reads the instrument precursor m/z, which the merged Arrow splits
carry, while the recorded acquisition windows that ``window`` matching needs exist
only in the curated HDF inputs. Both hold the same spectra in different orders.
"""

import json
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pyarrow as pa
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

app = typer.Typer(add_completion=False)

# Curated spectra are identified by project, raw file and source scan, not reindexed spec_idx.
SPECTRUM_KEY = ("metadata_project_name", "raw_name", "source_spec_idx")


def _decoded(values: np.ndarray) -> list:
    return [value.decode() if isinstance(value, bytes) else value for value in values.tolist()]


def add_isolation_windows(table: pa.Table, precursors: dict[str, np.ndarray]) -> pa.Table:
    """Append each spectrum's recorded isolation window, matched one to one.

    Parameters
    ----------
    table : pyarrow.Table
        Arrow evaluation rows with the spectrum key and ``precursor_mz_observed``.
    precursors : dict of str to numpy.ndarray
        HDF ``precursor_df`` columns for the same spectra.

    Returns
    -------
    pyarrow.Table
        ``table`` in its original order with the isolation-window columns appended.
    """
    hdf_keys = list(zip(*(_decoded(precursors[name]) for name in SPECTRUM_KEY), strict=True))
    hdf_row = {key: row for row, key in enumerate(hdf_keys)}
    if len(hdf_row) != len(hdf_keys):
        raise ValueError("HDF spectrum keys are not unique.")
    arrow_keys = list(zip(*(table[name].to_pylist() for name in SPECTRUM_KEY), strict=True))
    missing = [key for key in arrow_keys if key not in hdf_row]
    if missing or len(arrow_keys) != len(hdf_keys) or len(set(arrow_keys)) != len(arrow_keys):
        raise ValueError(
            f"Arrow and HDF spectra differ: {len(arrow_keys)} Arrow rows, {len(hdf_keys)} HDF rows, "
            f"{len(missing)} Arrow keys missing from the HDF (first: {missing[:3]})."
        )
    order = np.fromiter((hdf_row[key] for key in arrow_keys), dtype=np.int64, count=len(arrow_keys))
    observed_difference = np.abs(table["precursor_mz_observed"].to_numpy() - precursors["precursor_mz_observed"][order])
    if observed_difference.max(initial=0.0) > 0:
        raise ValueError(f"Matched spectra disagree on precursor_mz_observed by up to {observed_difference.max()}.")
    for name in ISOLATION_WINDOW_COLUMNS:
        table = table.append_column(name, pa.array(precursors[name][order]))
    return table


@app.command()
def main(
    arrow_split: Annotated[Path, typer.Option(help="Split directory with one data-*-of-*.arrow stream.")],
    hdf: Annotated[Path, typer.Option(help="Curated HDF with the recorded isolation windows.")],
    output: Annotated[Path, typer.Option(help="Fresh dataset root; the split keeps its directory name.")],
) -> None:
    """Write the Arrow split with recorded isolation windows and its dataset metadata."""
    (shard,) = sorted(arrow_split.glob("data-*-of-*.arrow"))
    with pa.memory_map(str(shard), "r") as source:
        table = ipc.open_stream(source).read_all()
    with h5py.File(hdf, "r") as handle:
        group = handle["library/precursor_df"]
        precursors = {
            name: group[name][:] for name in (*SPECTRUM_KEY, "precursor_mz_observed", *ISOLATION_WINDOW_COLUMNS)
        }
    table = add_isolation_windows(table, precursors)

    split = output / arrow_split.name
    split.mkdir(parents=True, exist_ok=False, mode=0o700)
    configure_logging(output / "prepare.log")
    with pa.OSFile(str(split / shard.name), "wb") as sink, ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    dataset_info = {"splits": {split.name: {"name": split.name, "num_bytes": 0, "num_examples": table.num_rows}}}
    (output / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2) + "\n")
    (output / "manifest.json").write_text(
        json.dumps({"arrow_split": str(arrow_split), "hdf": str(hdf), "rows": table.num_rows}, indent=2) + "\n"
    )
    logger.info("Wrote {} spectra with recorded isolation windows to {}", table.num_rows, split)


if __name__ == "__main__":
    app()
