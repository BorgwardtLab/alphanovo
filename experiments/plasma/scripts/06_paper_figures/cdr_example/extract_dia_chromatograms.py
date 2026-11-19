"""Extract targeted DIA evidence with the existing AlphaRaw/Mono environment.

Run ``extract_dia_chromatograms.py`` with a request JSON in the existing AlphaRaw/Mono environment.
The reader opens source RAW files read-only and does not materialize whole acquisitions.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from alpharaw.raw_access.pythermorawfilereader import RawFileReader


@dataclass(frozen=True)
class ExtractionRequest:
    """Explicit input paths, extraction window and fragment tolerance.

    Parameters
    ----------
    raw, fragments, output_dir : Path
        Source RAW, fragment CSV and destination directory.
    precursor_mz : float
        Precursor m/z used to select isolation windows.
    rt_start_min, rt_stop_min : float
        Inclusive retention-time interval in minutes.
    tolerance_ppm : float
        Maximum absolute fragment mass error in ppm.
    """

    raw: Path
    fragments: Path
    precursor_mz: float
    rt_start_min: float
    rt_stop_min: float
    tolerance_ppm: float
    output_dir: Path


def _load_fragments(request: ExtractionRequest) -> pd.DataFrame:
    values = [request.precursor_mz, request.rt_start_min, request.rt_stop_min, request.tolerance_ppm]
    if not np.isfinite(values).all():
        raise ValueError("Extraction parameters must be finite")
    if request.precursor_mz <= 0 or request.tolerance_ppm <= 0:
        raise ValueError("Precursor m/z and tolerance must be positive")
    if not 0 <= request.rt_start_min < request.rt_stop_min:
        raise ValueError("Retention-time interval must be nonnegative and increasing")
    frame = pd.read_csv(request.fragments, keep_default_na=False)
    required = ["fragment", "library_mz", "predicted_intensity"]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"Fragment CSV requires columns {required}")
    frame = frame[required].copy()
    if not 1 <= len(frame) <= 512:
        raise ValueError("Targeted extraction requires between 1 and 512 fragments")
    if frame.fragment.duplicated().any() or frame.fragment.eq("").any() or frame.fragment.eq("rt_min").any():
        raise ValueError("Fragment labels must be nonempty, unique and distinct from rt_min")
    for column in required[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(frame[required[1:]].to_numpy()).all():
        raise ValueError("Fragment m/z and intensity must be finite")
    if frame.library_mz.le(0).any() or frame.predicted_intensity.lt(0).any():
        raise ValueError("Fragment m/z must be positive and intensity nonnegative")
    return frame


def match_fragments(
    mz: np.ndarray, intensity: np.ndarray, targets: np.ndarray, tolerance_ppm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Match each target to the nearest centroid within the explicit tolerance.

    Parameters
    ----------
    mz, intensity : np.ndarray
        Sorted centroid m/z and corresponding nonnegative intensities.
    targets : np.ndarray
        Positive theoretical fragment m/z values.
    tolerance_ppm : float
        Positive maximum absolute ppm error.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Matched intensity and signed ppm error; absent signal is zero and NaN.
    """
    if mz.ndim != 1 or intensity.shape != mz.shape or targets.ndim != 1:
        raise ValueError("Centroid and target arrays must be one-dimensional and aligned")
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all() or not np.isfinite(targets).all():
        raise ValueError("Centroid and target arrays must be finite")
    if np.any(mz <= 0) or np.any(np.diff(mz) < 0) or np.any(intensity < 0) or np.any(targets <= 0):
        raise ValueError("Centroids must be sorted, masses positive and intensity nonnegative")
    if not np.isfinite(tolerance_ppm) or tolerance_ppm <= 0:
        raise ValueError("Tolerance must be finite and positive")
    matched = np.zeros(targets.shape, dtype=np.float64)
    ppm = np.full(targets.shape, np.nan, dtype=np.float64)
    if len(mz) == 0:
        return matched, ppm
    right = np.searchsorted(mz, targets, side="left").clip(0, len(mz) - 1)
    left = (np.searchsorted(mz, targets, side="left") - 1).clip(0, len(mz) - 1)
    closest = np.where(np.abs(mz[left] - targets) <= np.abs(mz[right] - targets), left, right)
    error = (mz[closest] - targets) / targets * 1e6
    valid = (np.abs(error) <= tolerance_ppm) & (intensity[closest] > 0)
    matched[valid] = intensity[closest[valid]]
    ppm[valid] = error[valid]
    assert matched.shape == targets.shape
    assert np.array_equal(np.isfinite(ppm), matched > 0)
    return matched, ppm


def _read_scans(reader: RawFileReader, request: ExtractionRequest, targets: np.ndarray) -> tuple:
    first = max(reader.FirstSpectrumNumber, reader.ScanNumFromRT(request.rt_start_min) - 1)
    last = min(reader.LastSpectrumNumber, reader.ScanNumFromRT(request.rt_stop_min) + 1)
    if not 1 <= last - first + 1 <= 100_000:
        raise ValueError("Targeted RT interval must contain between 1 and 100000 scans")
    scans, times, intensities, errors, windows = [], [], [], [], []
    for scan in range(first, last + 1):
        rt = float(reader.RTFromScanNum(scan))
        if not np.isfinite(rt):
            raise ValueError(f"Nonfinite retention time in scan {scan}")
        if not request.rt_start_min <= rt <= request.rt_stop_min or reader.GetMSOrderForScanNum(scan) != 2:
            continue
        center = float(reader.GetPrecursorMassForScanNum(scan))
        width = float(reader.GetIsolationWidthForScanNum(scan))
        if not np.isfinite([center, width]).all() or center <= 0 or width <= 0:
            raise ValueError(f"Invalid MS2 isolation window in scan {scan}")
        lower, upper = center - width / 2, center + width / 2
        if not lower <= request.precursor_mz <= upper:
            continue
        mz, intensity = reader.GetCentroidMassListFromScanNum(scan)
        matched, ppm = match_fragments(
            np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64), targets, request.tolerance_ppm
        )
        scans.append(scan)
        times.append(rt)
        windows.append([lower, upper])
        intensities.append(matched)
        errors.append(ppm)
    if not scans:
        raise ValueError("No MS2 scans contain the precursor inside the requested RT interval")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Selected scan retention times must be strictly increasing")
    assert len(scans) == len(times)
    assert len(intensities) == len(errors)
    return scans, np.asarray(times), np.stack(intensities), np.stack(errors), windows, [first, last]


def _fragment_summary(
    fragments: pd.DataFrame, times: np.ndarray, intensity: np.ndarray, ppm: np.ndarray
) -> pd.DataFrame:
    assert intensity.shape == ppm.shape
    assert intensity.shape == (len(times), len(fragments))
    result = fragments.copy()
    apex = np.argmax(intensity, axis=0)
    columns = np.arange(len(fragments))
    heights = intensity[apex, columns]
    result["apex_rt_min"] = np.where(heights > 0, times[apex], np.nan)
    result["apex_intensity"] = heights
    result["apex_ppm"] = ppm[apex, columns]
    # Match the reference figure's sum-over-scans definition; this is not a time integral.
    result["xic_area"] = intensity.sum(axis=0)
    maximum = float(result.xic_area.max())
    result["observed_intensity"] = result.xic_area / maximum if maximum > 0 else 0.0
    return result


def _validate_destination(request: ExtractionRequest) -> None:
    output = request.output_dir.resolve()
    raw = request.raw.resolve(strict=True)
    if "pool-mann-projects" in output.parts or output.is_relative_to(raw.parent):
        raise ValueError("Derived evidence must be written outside the source-data directory")
    fragment_source = request.fragments.resolve(strict=True)
    for name in ("dia_xic.csv", "dia_fragments.csv", "dia_evidence_receipt.json"):
        destination = (output / name).resolve()
        if destination in (raw, fragment_source):
            raise ValueError(f"Evidence output would overwrite an input: {destination}")
        if "pool-mann-projects" in destination.parts or destination.is_relative_to(raw.parent):
            raise ValueError(f"Evidence output points into source data: {destination}")


def extract_dia(request: ExtractionRequest) -> dict:
    """Write targeted XICs, fragment evidence and a reproducible extraction receipt.

    Parameters
    ----------
    request : ExtractionRequest
        Explicit source files, precursor, RT interval, tolerance and destination.

    Returns
    -------
    dict
        Source path, extraction parameters and selected scans.
    """
    _validate_destination(request)
    fragments = _load_fragments(request)
    raw = request.raw.resolve(strict=True)
    reader = RawFileReader(str(raw))
    try:
        scans, times, intensity, ppm, windows, scan_bounds = _read_scans(
            reader, request, fragments.library_mz.to_numpy(dtype=np.float64)
        )
    finally:
        reader.Close()
    summary = _fragment_summary(fragments, times, intensity, ppm)
    xic = pd.DataFrame(intensity, columns=fragments.fragment.tolist())
    xic.insert(0, "rt_min", times)
    request.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [request.output_dir / "dia_xic.csv", request.output_dir / "dia_fragments.csv"]
    xic.to_csv(outputs[0], index=False)
    summary.to_csv(outputs[1], index=False)
    receipt = {
        "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(request).items()},
        "raw": str(raw),
        "scan_bounds_considered_inclusive": scan_bounds,
        "selected_scans": scans,
        "selected_rt_min": times.tolist(),
        "isolation_windows_mz": windows,
        "peak_matching": "nearest centroid within tolerance; ties choose lower m/z; absent signal has NaN ppm",
        "xic_area_definition": "sum of extracted centroid intensity over selected scans, not a time integral",
    }
    (request.output_dir / "dia_evidence_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def main(requests: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Extract each explicitly requested precursor and original RT interval.

    Parameters
    ----------
    requests : pathlib.Path
        JSON request list emitted by ``prepare_example_sources.py``.
    """
    for values in json.loads(requests.read_text()):
        for key in ("raw", "fragments", "output_dir"):
            values[key] = Path(values[key])
        extract_dia(ExtractionRequest(**values))


if __name__ == "__main__":
    typer.run(main)
