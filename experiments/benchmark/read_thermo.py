"""Read selected Thermo spectra in the separate AlphaRaw vendor runtime.

Adapted from alphanovo_baselines; local materialization uses the shared prepared-entry contract.
https://github.com/BorgwardtLab/alphanovo_baselines/blob/7b281597ab7add9c94dd37a7f551134eea0bbcda/campaigns/acquisition/preparation/read_thermo.py
"""

import json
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
        ("source_spectrum_id", pa.string()),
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


def _read_spectrum(
    reader: RawFileReader, source_index: int, *, include_reference_and_exception_peaks: bool
) -> dict[str, object]:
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
    if (
        include_reference_and_exception_peaks
        and not reader.source.GetScanStatsForScanNumber(scan_native).IsCentroidScan
    ):
        # Thermo RawFileReader GetCentroidStream includes flagged peaks only when requested:
        # https://github.com/thermofisherlsms/RawFileReader/blob/cd0a429a9894c13cc8bc0a5a10d54f5b7eb991bb/Libs/Net471/ThermoFisher.CommonCore.RawFileReader.xml#L10646-L10654
        stream = reader.source.GetCentroidStream(scan_native, True)  # noqa: FBT003 - vendor API flag
        mzs, intensities = list(stream.Masses), list(stream.Intensities)
    else:
        mzs, intensities = reader.GetCentroidMassListFromScanNum(scan_native)
    mzs, intensities = np.asarray(mzs, dtype=np.float64), np.asarray(intensities, dtype=np.float64)
    assert mzs.ndim == 1, scan_native
    assert mzs.size > 0, scan_native
    assert mzs.shape == intensities.shape, scan_native
    assert np.isfinite(mzs).all(), scan_native
    assert np.isfinite(intensities).all(), scan_native
    assert (mzs > 0).all(), scan_native
    assert (intensities >= 0).all(), scan_native
    return {
        "source_spec_idx": source_index,
        "source_spectrum_id": str(scan_native),
        "rt": rt_min,
        "precursor_mz_observed": mz_observed,
        "charge_observed": charge,
        "isolation_window_target_mz": mz_center,
        "isolation_window_lower_offset": width / 2,
        "isolation_window_upper_offset": width / 2,
        "mzs": mzs.tolist(),
        "intensities": intensities.tolist(),
    }


def read_thermo(source: Path, indices: list[int], output: Path, *, include_reference_and_exception_peaks: bool) -> None:
    """Export selected RAW spectra with acquisition precursors and complete peaks.

    Parameters
    ----------
    source : Path
        Original Thermo RAW acquisition, opened read-only.
    indices : list of int
        Unique zero-based acquisition indices in the requested output order.
    output : Path
        New Parquet file outside the source acquisition directory. Retention
        times are in minutes; unknown acquisition charge remains zero.
    include_reference_and_exception_peaks : bool
        Preserve flagged centroid peaks when the source producer included them.
    """
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source = source.resolve(strict=True)
    output = output.resolve()
    assert source.is_file(), source
    assert source.suffix.lower() == ".raw", source
    assert not output.is_relative_to(source.parent), output
    assert indices, "Selection requires original acquisition indices"
    assert all(type(index) is int and index >= 0 for index in indices), "Selection requires nonnegative integer indices"
    assert len(indices) == len(set(indices)), "Selected acquisition indices must be unique"
    reader = RawFileReader(str(source))
    try:
        assert len(indices) <= reader.LastSpectrumNumber - reader.FirstSpectrumNumber + 1
        records = [
            _read_spectrum(reader, index, include_reference_and_exception_peaks=include_reference_and_exception_peaks)
            for index in indices
        ]
    finally:
        reader.Close()
    table = pa.Table.from_pylist(records, schema=_SCHEMA)
    assert table.num_rows == len(indices)
    assert table["source_spec_idx"].to_pylist() == indices
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        pq.write_table(table, handle)
    typer.echo(f"Wrote {table.num_rows} acquisition spectra to {output}")


def read_batch(manifest: Path) -> None:
    """Read a configured batch in one vendor-runtime process.

    Parameters
    ----------
    manifest : Path
        JSON list of source paths, selected acquisition indices, peak settings and output paths.
    """
    requests = json.loads(manifest.read_text())
    assert isinstance(requests, list), "Declare acquisitions as a list"
    assert requests, "Declare at least one acquisition"
    assert len({request["source"] for request in requests}) == len(requests)
    assert len({request["output"] for request in requests}) == len(requests)
    for request in requests:
        read_thermo(
            Path(request["source"]),
            request["indices"],
            Path(request["output"]),
            include_reference_and_exception_peaks=request["include_reference_and_exception_peaks"],
        )


if __name__ == "__main__":
    typer.run(read_batch)
