"""Extract acquisition precursor metadata in the prepared AlphaRaw environment."""

import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alpharaw.mzml import MzMLReader
from alpharaw.thermo import ThermoRawData

app = typer.Typer(add_completion=False)


@app.callback()
def main() -> None:
    """Read original acquisitions in the prepared AlphaRaw environment."""


def _physical_state(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_metadata(source: Path) -> pa.Table:
    reader = (
        ThermoRawData(process_count=1, save_as_hdf=False, dda=True)
        if source.suffix.lower() == ".raw"
        else MzMLReader(save_as_hdf=False)
    )
    reader.import_raw(str(source))
    frame = reader.spectrum_df[["spec_idx", "rt", "precursor_mz", "precursor_charge"]].rename(
        columns={"precursor_mz": "precursor_mz_observed", "precursor_charge": "charge_observed"}
    )
    fields = [
        ("spec_idx", pa.int64()),
        ("rt", pa.float64()),
        ("precursor_mz_observed", pa.float64()),
        ("charge_observed", pa.int64()),
    ]
    if source.suffix.lower() == ".raw" and {"isolation_lower_mz", "isolation_upper_mz"}.issubset(
        reader.spectrum_df.columns
    ):
        frame["isolation_center"] = (
            reader.spectrum_df["isolation_lower_mz"] + reader.spectrum_df["isolation_upper_mz"]
        ) / 2
        fields.append(("isolation_center", pa.float64()))
    return pa.Table.from_pandas(frame, schema=pa.schema(fields), preserve_index=False, safe=True)


def extract_metadata(source: Path, destination: Path) -> None:
    """Export acquisition indices, retention times, precursor values, and isolation centers.

    Parameters
    ----------
    source : Path
        Original Thermo RAW or mzML acquisition, opened without creating a cache.
    destination : Path
        New Parquet containing acquisition metadata only.
    """
    source = source.resolve(strict=True)
    if destination.resolve() == source:
        raise ValueError("acquisition and metadata output must be distinct")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"acquisition metadata already exists: {destination}")
    if not source.is_file():
        raise ValueError(f"acquisition must be a regular file: {source}")
    if source.suffix.lower() not in {".raw", ".mzml"}:
        raise ValueError(f"unsupported acquisition format: {source}")
    before = _physical_state(source)
    try:
        table = _read_metadata(source)
    finally:
        if _physical_state(source) != before:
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
def extract(source: Path, destination: Path) -> None:
    """Extract acquisition metadata to a fresh Parquet file without peptide labels."""
    extract_metadata(source, destination)


if __name__ == "__main__":
    app()
