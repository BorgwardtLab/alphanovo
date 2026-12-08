"""Export declared precursor metadata without reading spectral arrays."""

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import h5py
import pyarrow as pa
import typer
from pyarrow import ipc

app = typer.Typer(no_args_is_help=True)

PRECURSOR_FIELDS = (
    "spec_idx",
    "metadata_project_name",
    "raw_name",
    "source_spec_idx",
    "charge",
    "precursor_mz",
    "precursor_mz_observed",
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)
OUTPUT_FIELDS = ("dataset", "regime", *PRECURSOR_FIELDS)


def _arrow_rows(path: Path) -> Iterator[dict]:
    with pa.memory_map(str(path), "r") as handle:
        schema = ipc.open_stream(handle).schema
        indices = [schema.names.index(name) for name in PRECURSOR_FIELDS]
        handle.seek(0)
        options = ipc.IpcReadOptions(included_fields=indices)
        for batch in ipc.open_stream(handle, options=options):
            yield from batch.select(PRECURSOR_FIELDS).to_pylist()


def _hdf_rows(path: Path) -> Iterator[dict]:
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        columns = {name: group[name][:] for name in PRECURSOR_FIELDS}
        for values in zip(*columns.values(), strict=True):
            yield {
                name: value.decode("utf-8") if isinstance(value, bytes) else value
                for name, value in zip(PRECURSOR_FIELDS, values, strict=True)
            }


def export_inputs(manifest: Path, output: Path) -> int:
    """Write unchanged precursor metadata to a fresh CSV.

    Parameters
    ----------
    manifest : pathlib.Path
        Analysis index listing source files, which are opened read-only.
    output : pathlib.Path
        Explicit CSV destination. Existing files are never overwritten.

    Returns
    -------
    int
        Number of spectrum-label entries exported, retaining repeated acquisitions.
    """
    readers = {".arrow": _arrow_rows, ".hdf": _hdf_rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        count = 0
        for dataset in json.loads(manifest.read_text())["datasets"]:
            for source in dataset["files"]:
                path = Path(source)
                if path.suffix == ".json":
                    continue
                for row in readers[path.suffix](path):
                    writer.writerow({"dataset": dataset["name"], "regime": dataset["regime"], **row})
                    count += 1
    return count


@app.command()
def run(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Export declared label, model-input and recorded-window metadata to CSV."""
    count = export_inputs(manifest, output)
    typer.echo(f"Exported precursor metadata for {count} spectrum-label entries to {output}")


if __name__ == "__main__":
    app()
