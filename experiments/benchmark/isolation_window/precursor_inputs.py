"""Export source precursor metadata without reading spectral arrays.

Adapted from AlphaNovo's ``precursor_inputs`` exporter at
https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/experiments/ablations/isolation_window/precursor_inputs.py.
The local adaptation adds data provenance and a directory-based export CLI.
"""

import csv
import hashlib
import json
import math
import shutil
from collections.abc import Iterator
from numbers import Integral, Real
from pathlib import Path
from typing import Annotated

import h5py
import pyarrow as pa
import typer
from loguru import logger
from pyarrow import ipc

from alphanovo.utils.logging import configure_logging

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
        missing = set(PRECURSOR_FIELDS).difference(schema.names)
        if missing:
            raise ValueError(f"{path} lacks required precursor fields: {sorted(missing)}")
        indices = [schema.names.index(name) for name in PRECURSOR_FIELDS]
        handle.seek(0)
        options = ipc.IpcReadOptions(included_fields=indices)
        for batch in ipc.open_stream(handle, options=options):
            yield from batch.select(PRECURSOR_FIELDS).to_pylist()


def _hdf_rows(path: Path) -> Iterator[dict]:
    with h5py.File(path, "r") as handle:
        group = handle["library/precursor_df"]
        missing = set(PRECURSOR_FIELDS).difference(group)
        if missing:
            raise ValueError(f"{path} lacks required precursor fields: {sorted(missing)}")
        columns = {name: group[name][:] for name in PRECURSOR_FIELDS}
        if any(values.ndim != 1 for values in columns.values()):
            raise ValueError(f"Precursor metadata columns must be one-dimensional: {path}")
        for values in zip(*columns.values(), strict=True):
            yield {
                name: value.decode("utf-8") if isinstance(value, bytes) else value
                for name, value in zip(PRECURSOR_FIELDS, values, strict=True)
            }


def _validate_row(row: dict, path: Path) -> None:
    for name in ("spec_idx", "source_spec_idx", "charge"):
        value = row[name]
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a defined integer: {path}")
    if row["charge"] <= 0:
        raise ValueError(f"charge must be positive: {path}")
    for name in PRECURSOR_FIELDS[5:]:
        value = row[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a defined finite number: {path}")
        if name.endswith("_offset"):
            if value < 0:
                raise ValueError(f"{name} must be nonnegative: {path}")
        elif value <= 0:
            raise ValueError(f"{name} must be positive: {path}")
    if row["isolation_window_target_mz"] - row["isolation_window_lower_offset"] <= 0:
        raise ValueError(f"isolation-window lower edge must be positive: {path}")


def _write_source(writer: csv.DictWriter, dataset: dict, identity: dict, identifiers: set[int]) -> dict:
    readers = {".arrow": _arrow_rows, ".hdf": _hdf_rows}
    path = Path(identity["path"])
    if path.suffix not in readers:
        raise ValueError(f"Unsupported precursor metadata source: {path}")
    before = path.stat()
    count = 0
    for row in readers[path.suffix](path):
        if any(value is None for value in row.values()):
            raise ValueError(f"{path} contains null required precursor metadata.")
        _validate_row(row, path)
        identifier = row["spec_idx"]
        if identifier in identifiers:
            raise ValueError(f"Duplicate spec_idx {identifier} in dataset {dataset['name']}")
        identifiers.add(identifier)
        writer.writerow({"dataset": dataset["name"], "regime": dataset["regime"], **row})
        count += 1
    after = path.stat()
    assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ), f"Precursor metadata source changed during export: {path}"
    return {
        "dataset": dataset["name"],
        "regime": dataset["regime"],
        "path": str(path.resolve()),
        "declared_identity": identity,
        "size_bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "spectrum_metadata_entries": count,
    }


def _write_sources(writer: csv.DictWriter, datasets: list[dict]) -> list[dict]:
    sources = []
    for dataset in datasets:
        if not dataset["name"] or not dataset["regime"]:
            raise ValueError("Every source dataset requires a name and regime.")
        identifiers = set()
        dataset_sources = [
            _write_source(writer, dataset, identity, identifiers)
            for identity in dataset["files"]
            if Path(identity["path"]).suffix != ".json"
        ]
        if not sum(source["spectrum_metadata_entries"] for source in dataset_sources):
            raise ValueError(f"Dataset {dataset['name']} contains no spectrum metadata entries.")
        sources.extend(dataset_sources)
    return sources


def _export_inputs(manifest: Path, output: Path) -> tuple[int, list[dict]]:
    datasets = json.loads(manifest.read_text())["datasets"]
    names = [dataset["name"] for dataset in datasets]
    if not names or len(set(names)) != len(names):
        raise ValueError("Manifest datasets must be nonempty and have unique names.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        try:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            sources = _write_sources(writer, datasets)
        except Exception:
            output.unlink()
            raise
    count = sum(source["spectrum_metadata_entries"] for source in sources)
    assert count > 0
    return count, sources


def export_inputs(manifest: Path, output: Path) -> int:
    """Write unchanged precursor metadata to a fresh CSV.

    Parameters
    ----------
    manifest : pathlib.Path
        Native inference manifest declaring read-only HDF or Arrow source files.
    output : pathlib.Path
        Explicit CSV destination. Existing files are never overwritten, and a
        partially written CSV is removed if metadata extraction fails.

    Returns
    -------
    int
        Number of spectrum metadata entries exported, retaining repeated
        acquisitions and the original dataset, file and spectrum order.
    """
    count, _sources = _export_inputs(manifest, output)
    return count


def export_metadata(manifest: Path, output_root: Path) -> dict:
    """Export precursor metadata and its provenance into a fresh directory.

    Parameters
    ----------
    manifest : pathlib.Path
        Original native inference manifest selecting the source metadata.
    output_root : pathlib.Path
        Explicit directory that must not already exist.

    Returns
    -------
    dict
        Provenance for ``precursors.csv``, including the complete manifest,
        source identities and exported spectrum metadata entry counts.
    """
    manifest_bytes = manifest.read_bytes()
    output_root.mkdir(parents=True, exist_ok=False)
    configure_logging(output_root / "precursor_inputs.log")
    try:
        output = output_root / "precursors.csv"
        count, sources = _export_inputs(manifest, output)
        assert manifest.read_bytes() == manifest_bytes, "Inference manifest changed during precursor export."
        with output.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        report = {
            "manifest": {
                "path": str(manifest.resolve()),
                "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "contents": json.loads(manifest_bytes),
            },
            "sources": sources,
            "output": {"path": output.name, "sha256": digest},
            "spectrum_metadata_entries": count,
            "ordering": "manifest dataset order, then declared file order, then source spectrum order",
            "population": "every source spectrum metadata entry, including repeated acquisitions",
            "transformations": "none; source precursor fields are copied without synthesis or mass conversion",
        }
        (output_root / "source.json").write_text(json.dumps(report, indent=2) + "\n")
    except Exception:
        shutil.rmtree(output_root)
        raise
    logger.info("Exported {} spectrum metadata entries to {}", count, output)
    return report


@app.command()
def run(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_root: Annotated[Path, typer.Option(help="Fresh directory for precursor metadata and provenance.")],
) -> None:
    """Export declared label, model-input and recorded-window metadata."""
    export_metadata(manifest, output_root)


if __name__ == "__main__":
    app()
