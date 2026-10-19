"""Extract one Thermo precursor and its instrument-associated MS1 spectrum."""

import csv
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

import numpy as np
import typer
from alpharaw.raw_access import pythermorawfilereader
from alpharaw.raw_access.pythermorawfilereader import RawFileReader


def sha256(path: Path) -> str:
    """Return a bounded-memory content digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_state(path: Path) -> dict:
    """Return the complete physical state used for same-host source guards."""
    stat = path.stat()
    return {
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "atime_ns": stat.st_atime_ns,
    }


def _export_native_survey(
    reader: RawFileReader,
    native_scan: int,
    mz_bounds: tuple[float, float],
    max_scan_lookback: int,
    output: Path,
) -> dict:
    lower_search_bound = max(reader.FirstSpectrumNumber, native_scan - max_scan_lookback)
    preceding_scan = next(
        scan for scan in range(native_scan - 1, lower_search_bound - 1, -1) if reader.GetMSOrderForScanNum(scan) == 1
    )
    trailer = dict(reader.GetTrailerExtraForScanNum(native_scan))
    survey_scan = int(str(trailer["Master Scan Number:"]).strip())
    assert reader.FirstSpectrumNumber <= survey_scan
    assert survey_scan < native_scan
    assert reader.GetMSOrderForScanNum(survey_scan) == 1, "Master scan must be a survey MS1"
    masses, intensities = reader.GetProfileMassListFromScanNum(survey_scan)
    masses = np.asarray(masses, dtype=float)
    intensities = np.asarray(intensities, dtype=float)
    assert masses.shape == intensities.shape
    assert len(masses) > 0
    assert np.all(np.isfinite(masses))
    assert np.all(np.isfinite(intensities))
    assert np.all(intensities >= 0)
    assert np.all(np.diff(masses) >= 0)
    keep = (masses >= mz_bounds[0]) & (masses <= mz_bounds[1])
    assert np.any(keep), "No survey points in the requested precursor interval"
    with (output / "ms1_spectrum.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mz", "intensity"])
        writer.writerows(zip(masses[keep], intensities[keep], strict=True))
    return {
        "ms1_native_scan": survey_scan,
        "ms1_retention_time_min": float(reader.RTFromScanNum(survey_scan)),
        "ms1_is_centroid": bool(reader.IsCentroidScanForScanNum(survey_scan)),
        "ms1_filter": str(reader.GetScanEventStringForScanNum(survey_scan)),
        "ms1_total_native_points": len(masses),
        "ms1_exported_points": int(np.count_nonzero(keep)),
        "ms1_export_lower_mz": mz_bounds[0],
        "ms1_export_upper_mz": mz_bounds[1],
        "nearest_preceding_ms1_native_scan": preceding_scan,
        "nearest_preceding_ms1_retention_time_min": float(reader.RTFromScanNum(preceding_scan)),
        "survey_selection": "Instrument-associated MS1 from the exact Master Scan Number trailer",
        "spectrum_method": "GetProfileMassListFromScanNum: native segmented scan points; no centroiding or peak synthesis",
    }


def main(
    source: Path = typer.Option(..., exists=True, dir_okay=False),
    native_scan: int = typer.Option(..., min=2),
    output: Path = typer.Option(...),
    half_span_th: float = typer.Option(2.0, min=0.1),
    max_scan_lookback: int = typer.Option(2048, min=1),
) -> None:
    """Save direct precursor metadata and the associated measured MS1 spectrum.

    Parameters
    ----------
    source : Path
        Read-only original Thermo RAW file.
    native_scan : int
        One-based native MS2 scan number.
    output : Path
        Owned destination, outside the source acquisition directory.
    half_span_th : float
        Survey-spectrum range on either side of the isolation centre, in Th.
    max_scan_lookback : int
        Upper bound on predecessor scans examined to find the survey MS1.
    """
    source = source.resolve(strict=True)
    output = output.resolve()
    assert not output.is_relative_to(source.parent), "Output is inside source storage"
    assert half_span_th > 0
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.chmod(output, 0o700)

    before = file_state(source)
    source_sha_before = sha256(source)
    reader = RawFileReader(str(source))
    try:
        assert reader.FirstSpectrumNumber <= native_scan <= reader.LastSpectrumNumber
        assert reader.GetMSOrderForScanNum(native_scan) == 2
        trailer = dict(reader.GetTrailerExtraForScanNum(native_scan))
        raw_mono = str(trailer["Monoisotopic M/Z:"])
        mono_mz = float(raw_mono.strip())
        assert np.isfinite(mono_mz), "Direct mono m/z is unavailable"
        assert mono_mz > 0, "Direct mono m/z is unavailable"
        charge = int(str(trailer["Charge State:"]).strip())
        assert charge > 0, "Direct acquisition charge is unavailable"
        centre = float(reader.GetPrecursorMassForScanNum(native_scan))
        width = float(reader.GetIsolationWidthForScanNum(native_scan))
        assert np.isfinite(centre)
        assert centre > 0
        assert np.isfinite(width)
        assert width > 0
        survey = _export_native_survey(
            reader,
            native_scan,
            (centre - half_span_th, centre + half_span_th),
            max_scan_lookback,
            output,
        )
        result = {
            "source": str(source),
            "source_before": before,
            "source_sha256_before": source_sha_before,
            "ms2_native_scan": native_scan,
            "ms2_source_spec_idx": native_scan - 1,
            "ms2_retention_time_min": float(reader.RTFromScanNum(native_scan)),
            "ms2_filter": str(reader.GetScanEventStringForScanNum(native_scan)),
            "ms2_trailer": {str(key): str(value) for key, value in trailer.items()},
            "monoisotopic_mz_trailer_raw": raw_mono,
            "monoisotopic_mz_trailer": mono_mz,
            "charge_trailer": charge,
            "isolation_centre_mz": centre,
            "isolation_width_th": width,
            "isolation_lower_mz": centre - width / 2,
            "isolation_upper_mz": centre + width / 2,
            **survey,
            "precursor_method": "Direct Monoisotopic M/Z trailer; GetPrecursorMassForScanNum and GetIsolationWidthForScanNum for acquisition window",
            "producer": str(Path(__file__).resolve()),
            "producer_sha256": sha256(Path(__file__).resolve()),
            "alpharaw_version": importlib.metadata.version("alpharaw"),
            "reader_module": str(Path(pythermorawfilereader.__file__).resolve()),
            "reader_module_sha256": sha256(Path(pythermorawfilereader.__file__)),
            "python": sys.executable,
        }
    finally:
        reader.Close()
    source_sha_after = sha256(source)
    after = file_state(source)
    assert all(before[key] == after[key] for key in before if key != "atime_ns"), (
        "Source physical state changed during extraction"
    )
    assert source_sha_before == source_sha_after, "Source content changed"
    result["source_after"] = after
    result["source_sha256_after"] = source_sha_after
    result["source_unchanged"] = True
    result["source_access_time_changed"] = before["atime_ns"] != after["atime_ns"]
    result["ms1_spectrum_sha256"] = sha256(output / "ms1_spectrum.csv")
    (output / "scan_metadata.json").write_text(json.dumps(result, indent=2) + "\n")
    typer.echo(str(output / "scan_metadata.json"))


if __name__ == "__main__":
    typer.run(main)
