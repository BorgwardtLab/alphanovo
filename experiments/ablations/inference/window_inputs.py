"""Add recorded isolation windows to an Arrow evaluation split.

Baseline 1009357 reads the instrument precursor m/z, which the merged Arrow splits
carry, while the recorded acquisition windows that ``window`` matching needs exist
only in the curated HDF inputs. Both hold the same spectra in different orders.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

app = typer.Typer(add_completion=False)

# Curated spectra are identified by project, raw file and source scan, not reindexed spec_idx.
SPECTRUM_KEY = ("metadata_project_name", "raw_name", "source_spec_idx")
# Protein N-terminal acetylation has the same mass and position as the vocabulary's N-terminal acetyl.
PROTEIN_N_TERM_ACETYL = ("Acetyl@Protein_N-term", "Acetyl@Any_N-term")
WINDOW_SOURCE_COLUMNS = ("precursor_mz_observed", *ISOLATION_WINDOW_COLUMNS)


def _decoded(values: np.ndarray) -> list:
    return [value.decode() if isinstance(value, bytes) else value for value in values.tolist()]


def add_isolation_windows(table: pa.Table, precursors: dict[str, np.ndarray]) -> pa.Table:
    """Append each spectrum's recorded isolation window, matched by scan.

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
    # Chimeric scans carry one row per annotated peptide; the window belongs to the scan.
    hdf_keys = list(zip(*(_decoded(precursors[name]) for name in SPECTRUM_KEY), strict=True))
    hdf_row = {}
    for row, key in enumerate(hdf_keys):
        first = hdf_row.setdefault(key, row)
        if any(precursors[name][first] != precursors[name][row] for name in WINDOW_SOURCE_COLUMNS):
            raise ValueError(f"HDF rows of spectrum {key} disagree on their precursor window.")
    arrow_keys = list(zip(*(table[name].to_pylist() for name in SPECTRUM_KEY), strict=True))
    if Counter(arrow_keys) != Counter(hdf_keys):
        missing = [key for key in arrow_keys if key not in hdf_row]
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
    output: Annotated[Path, typer.Option(help="Dataset root; the split keeps its directory name and must be new.")],
) -> None:
    """Write the Arrow split with recorded isolation windows and its dataset metadata."""
    (shard,) = sorted(arrow_split.glob("data-*-of-*.arrow"))
    with pa.memory_map(str(shard), "r") as source:
        table = ipc.open_stream(source).read_all()
    with h5py.File(hdf, "r") as handle:
        group = handle["library/precursor_df"]
        precursors = {name: group[name][:] for name in (*SPECTRUM_KEY, *WINDOW_SOURCE_COLUMNS)}
    table = add_isolation_windows(table, precursors)
    mods_column = table.schema.get_field_index("mods")
    table = table.set_column(mods_column, "mods", pc.replace_substring(table["mods"], *PROTEIN_N_TERM_ACETYL))

    split = output / arrow_split.name
    split.mkdir(parents=True, exist_ok=False, mode=0o700)
    configure_logging(output / "prepare.log")
    with pa.OSFile(str(split / shard.name), "wb") as sink, ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    # Splits share one dataset root, so each run adds its entry to the root metadata.
    info_path, manifest_path = output / "dataset_info.json", output / "manifest.json"
    dataset_info = json.loads(info_path.read_text()) if info_path.exists() else {"splits": {}}
    dataset_info["splits"][split.name] = {"name": split.name, "num_bytes": 0, "num_examples": table.num_rows}
    info_path.write_text(json.dumps(dataset_info, indent=2) + "\n")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[split.name] = {"arrow_split": str(arrow_split), "hdf": str(hdf), "rows": table.num_rows}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info("Wrote {} spectra with recorded isolation windows to {}", table.num_rows, split)


if __name__ == "__main__":
    app()
