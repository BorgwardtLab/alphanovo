"""Read selected Thermo spectra in the separate AlphaRaw vendor runtime."""

import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alpharaw.raw_access.pythermorawfilereader import RawFileReader
from alpharaw.thermo import _get_mono_and_charge

_SCHEMA = pa.schema(
    [
        ("source_spec_idx", pa.int64()),
        ("rt", pa.float64()),
        ("precursor_mz_observed", pa.float64()),
        ("charge_observed", pa.int64()),
        ("isolation_window_target_mz", pa.float64()),
        ("isolation_window_lower_offset", pa.float64()),
        ("isolation_window_upper_offset", pa.float64()),
        ("mzs", pa.list_(pa.float64())),
        ("intensities", pa.list_(pa.float64())),
    ],
)


def _read_selection(selection: Path) -> list[int]:
    with selection.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None, selection
        assert "source_spec_idx" in reader.fieldnames, selection
        indices = [int(record["source_spec_idx"]) for record in reader]
    assert indices, "Selection requires original acquisition indices"
    assert min(indices) >= 0, "Selection requires nonnegative original acquisition indices"
    assert len(indices) == len(set(indices)), "Selected acquisition indices must be unique"
    return indices


def _read_spectrum(reader: RawFileReader, source_index: int) -> dict[str, object]:
    scan_native = source_index + 1
    assert reader.FirstSpectrumNumber <= scan_native <= reader.LastSpectrumNumber, scan_native
    assert reader.GetMSOrderForScanNum(scan_native) == 2, f"Selected scan {scan_native} is not MS2"
    event = reader.GetScanEventForScanNum(scan_native)
    mz_mono, charge = _get_mono_and_charge(reader.GetTrailerExtraForScanNum(scan_native), event)
    mz_center = float(event.GetReaction(0).PrecursorMass)
    width = float(event.GetIsolationWidth(0))
    rt_min = float(reader.RTFromScanNum(scan_native))
    # AlphaRaw _import_batch DDA convention, adapted to selected scans:
    # https://github.com/MannLabs/alpharaw/blob/6d96ecf52b42c28723fb626f653c4eb67a6cee22/alpharaw/thermo.py
    mz_observed = mz_mono if mz_mono > 0 else mz_center
    assert np.isfinite([mz_mono, mz_center, width, rt_min]).all(), scan_native
    assert mz_observed > 0, scan_native
    assert width > 0, scan_native
    assert mz_center > width / 2, scan_native
    assert rt_min >= 0, scan_native
    assert charge >= 0, f"Selected scan {scan_native} has invalid acquisition charge {charge}"
    mzs, intensities = reader.GetCentroidMassListFromScanNum(scan_native)
    mzs, intensities = np.asarray(mzs, dtype=np.float64), np.asarray(intensities, dtype=np.float64)
    assert mzs.ndim == 1, scan_native
    assert mzs.size > 0, scan_native
    assert mzs.shape == intensities.shape, scan_native
    assert np.isfinite(mzs).all(), scan_native
    assert np.isfinite(intensities).all(), scan_native
    assert (mzs > 0).all(), scan_native
    assert (intensities >= 0).all(), scan_native
    assert (np.diff(mzs) >= 0).all(), scan_native
    return {
        "source_spec_idx": source_index,
        "rt": rt_min,
        "precursor_mz_observed": mz_observed,
        "charge_observed": charge,
        "isolation_window_target_mz": mz_center,
        "isolation_window_lower_offset": width / 2,
        "isolation_window_upper_offset": width / 2,
        "mzs": mzs.tolist(),
        "intensities": intensities.tolist(),
    }


def read_thermo(source: Path, selection: Path, output: Path) -> None:
    """Export selected RAW spectra with acquisition precursors and complete peaks.

    Parameters
    ----------
    source : Path
        Original Thermo RAW acquisition, opened read-only.
    selection : Path
        CSV with unique zero-based acquisition indices in ``source_spec_idx``.
    output : Path
        New Parquet file outside the source acquisition directory. Retention
        times are in minutes; unknown acquisition charge remains zero.
    """
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source, selection = source.resolve(strict=True), selection.resolve(strict=True)
    output = output.resolve()
    assert source.is_file(), source
    assert source.suffix.lower() == ".raw", source
    assert output != selection, output
    assert not output.is_relative_to(source.parent), output
    indices = _read_selection(selection)
    reader = RawFileReader(str(source))
    try:
        assert len(indices) <= reader.LastSpectrumNumber - reader.FirstSpectrumNumber + 1
        records = [_read_spectrum(reader, index) for index in indices]
    finally:
        reader.Close()
    table = pa.Table.from_pylist(records, schema=_SCHEMA)
    assert table.num_rows == len(indices)
    assert table["source_spec_idx"].to_pylist() == indices
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        pq.write_table(table, handle)
    typer.echo(f"Wrote {table.num_rows} acquisition spectra to {output}")


if __name__ == "__main__":
    typer.run(read_thermo)
