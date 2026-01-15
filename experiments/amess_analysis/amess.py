#!/usr/bin/env python3
"""
Find MS2 spectra whose precursor m/z has no observed MS1 peak.

This script scans mzML files and, for each MS2 spectrum, checks the most
recent MS1 spectrum to see if a peak is observed within a tolerance window
around the MS2 precursor m/z. It summarizes counts and retention time (RT)
statistics for missing peaks and can plot RT distributions.

Commands
--------
- ``main`` (default): Aggregate statistics and RT histograms
- ``all``: Run aggregate statistics and detailed scan IDs
- ``list-ids``: Detailed CSV with individual scan IDs

Outputs (main command)
----------------------
- Aggregate log: ``<output-dir>/ms2_no_ms1_peak_aggregate.log``
- Per-file summary CSV: ``<output-dir>/ms2_no_ms1_peak_summary.csv``
- Per-file RT histograms:
  - ``<output-dir>/<mzml-stem>_ms2_no_ms1_peak_rt_hist.png``
  - ``<output-dir>/<mzml-stem>_ms1_no_ms2_rt_hist.png``
- Per-file index CSVs:
  ``<output-dir>/<mzml-stem>_ms2_no_ms1_peak_ms1_no_ms2_indices.csv``

Outputs (list-ids command)
--------------------------
- Detailed CSV: ``<output-dir>/ms2_no_ms1_peak_scan_ids.csv``
- Log file: ``<output-dir>/ms2_no_ms1_peak_scan_ids.log``

Usage
-----
Single file (aggregate stats):
    uv run python experiments/amess_analysis/amess.py main \\
        /path/to/file.mzML

Directory (all *.mzML):
    uv run python experiments/amess_analysis/amess.py main \\
        /path/to/mzML_dir \\
        --output-dir logs

List individual scan IDs:
    uv run python experiments/amess_analysis/amess.py list-ids \\
        /path/to/mzML_dir \\
        --workers 8

Run aggregate stats + list-ids:
    uv run python experiments/amess_analysis/amess.py all \\
        /path/to/mzML_dir \\
        --output-dir logs
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, TypeVar

import numpy as np
import typer
from loguru import logger
from pyteomics import mzml
from tqdm import tqdm

from alphanovo.utils.converters.mzml_to_speclib import MzMLParser

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None

app = typer.Typer(
    name="find-ms2-no-ms1-peak",
    help="Find MS2 scans whose precursor has no MS1 peak.",
    add_completion=False,
)


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class MS1State:
    """State of the most recent MS1 spectrum.

    Attributes
    ----------
    mz_array : np.ndarray
        Sorted array of m/z values.
    intensity_array : np.ndarray
        Intensity array aligned with ``mz_array``.
    scan_id : str
        Scan ID of the MS1 spectrum.
    scan_index : int
        Index of the MS1 spectrum in the file.
    rt : float | None
        Retention time of the MS1 scan.
    """

    mz_array: np.ndarray
    intensity_array: np.ndarray
    scan_id: str
    scan_index: int
    rt: float | None


@dataclass
class MS2Info:
    """Information about an MS2 spectrum and its precursor match status.

    Attributes
    ----------
    scan_id : str
        Scan ID of the MS2 spectrum.
    scan_index : int
        Index of the MS2 spectrum in the file.
    precursor_mz : float
        Precursor m/z of the MS2.
    rt : float | None
        Retention time of the MS2 scan.
    ms1_state : MS1State | None
        The preceding MS1 state, or None if no MS1 before this MS2.
    peak_found : bool
        Whether the precursor peak was found in the MS1.
    nearest_mz_diff : float | None
        Nearest m/z difference when peak not found.
    """

    scan_id: str
    scan_index: int
    precursor_mz: float
    rt: float | None
    ms1_state: MS1State | None
    peak_found: bool
    nearest_mz_diff: float | None

    @property
    def reason(self) -> str | None:
        """Return the reason for missing, or None if peak was found."""
        if self.peak_found:
            return None
        if self.ms1_state is None:
            return "no_ms1_before"
        return "no_peak_in_ms1"


@dataclass
class ScanState:
    """Track MS1 context while scanning spectra.

    Attributes
    ----------
    last_ms1 : MS1State | None
        The most recent MS1 spectrum state.
    saw_ms2_since_last_ms1 : bool
        Whether any MS2 scans were seen since the last MS1.
    """

    last_ms1: MS1State | None = None
    saw_ms2_since_last_ms1: bool = False


@dataclass
class Ms2ProcessingContext:
    """Context for processing MS2 spectra.

    Attributes
    ----------
    state : ScanState
        Stateful tracker for MS1/MS2 relationships.
    tolerance_ppm : float
        PPM tolerance when matching precursor m/z in MS1.
    tolerance_mz : float | None
        Absolute tolerance when matching precursor m/z in MS1.
    min_intensity : float
        Minimum MS1 intensity to count as an observed peak.
    missing_ms2_indices : list[int]
        Accumulator for MS2 scans missing precursor peaks.
    missing_rt : list[float]
        Accumulator for RT values of MS2 scans missing MS1 precursor peaks.
    reason_counts : dict[str, int]
        Counter for missing-peak reasons.
    """

    state: ScanState
    tolerance_ppm: float
    tolerance_mz: float | None
    min_intensity: float
    missing_ms2_indices: list[int]
    missing_rt: list[float]
    reason_counts: dict[str, int]


@dataclass
class FileSummary:
    """Summary statistics for a single mzML file.

    Attributes
    ----------
    file_path : Path
        Path to the mzML file.
    total_ms2 : int
        Total number of MS2 spectra scanned.
    missing_count : int
        Number of MS2 spectra without an observed MS1 peak.
    missing_pct : float
        Percentage of MS2 spectra without an observed MS1 peak.
    missing_rt_min : float | None
        Minimum RT among MS2 scans missing MS1 precursor peaks.
    missing_rt_median : float | None
        Median RT among MS2 scans missing MS1 precursor peaks.
    missing_rt_mean : float | None
        Mean RT among MS2 scans missing MS1 precursor peaks.
    missing_rt_max : float | None
        Maximum RT among MS2 scans missing MS1 precursor peaks.
    ms1_no_ms2_rt_min : float | None
        Minimum RT among MS1 scans with no MS2 scans.
    ms1_no_ms2_rt_median : float | None
        Median RT among MS1 scans with no MS2 scans.
    ms1_no_ms2_rt_mean : float | None
        Mean RT among MS1 scans with no MS2 scans.
    ms1_no_ms2_rt_max : float | None
        Maximum RT among MS1 scans with no MS2 scans.
    """

    file_path: Path
    total_ms2: int
    missing_count: int
    missing_pct: float
    missing_rt_min: float | None
    missing_rt_median: float | None
    missing_rt_mean: float | None
    missing_rt_max: float | None
    ms1_no_ms2_rt_min: float | None
    ms1_no_ms2_rt_median: float | None
    ms1_no_ms2_rt_mean: float | None
    ms1_no_ms2_rt_max: float | None


@dataclass
class FileAnalysisResult:
    """Analysis outputs for a single mzML file.

    Attributes
    ----------
    summary : FileSummary
        Summary statistics for the file.
    missing_rt : list[float]
        Retention times for MS2 scans missing a precursor peak in MS1.
    missing_ms2_indices : list[int]
        Scan indices for MS2 scans missing a precursor peak.
    ms1_empty_indices : list[int]
        Scan indices for MS1 scans that yield no MS2 scans.
    ms1_no_ms2_rt : list[float]
        Retention times for MS1 scans that yield no MS2 scans.
    """

    summary: FileSummary
    missing_rt: list[float]
    missing_ms2_indices: list[int]
    ms1_empty_indices: list[int]
    ms1_no_ms2_rt: list[float]


@dataclass
class MissingPeakRecord:
    """Record of an MS2 scan whose precursor is missing from the preceding MS1.

    Attributes
    ----------
    file_path : Path
        Path to the mzML file.
    ms2_scan_id : str
        Scan ID of the MS2 spectrum.
    ms2_scan_index : int
        Index of the MS2 spectrum in the file.
    precursor_mz : float
        Precursor m/z of the MS2.
    ms2_rt : float | None
        Retention time of the MS2 scan.
    ms1_scan_id : str | None
        Scan ID of the preceding MS1 spectrum (None if no MS1 before MS2).
    ms1_scan_index : int | None
        Index of the preceding MS1 spectrum.
    ms1_rt : float | None
        Retention time of the preceding MS1 scan.
    reason : str
        Reason for missing: "no_ms1_before" or "no_peak_in_ms1".
    nearest_mz_diff : float | None
        Nearest m/z difference when peak not found.
    """

    file_path: Path
    ms2_scan_id: str
    ms2_scan_index: int
    precursor_mz: float
    ms2_rt: float | None
    ms1_scan_id: str | None
    ms1_scan_index: int | None
    ms1_rt: float | None
    reason: str
    nearest_mz_diff: float | None

    @classmethod
    def from_ms2_info(cls, file_path: Path, info: MS2Info) -> MissingPeakRecord:
        """Create a MissingPeakRecord from MS2Info.

        Parameters
        ----------
        file_path : Path
            Path to the mzML file.
        info : MS2Info
            MS2 information with missing precursor.

        Returns
        -------
        MissingPeakRecord
            Record of the missing precursor.
        """
        reason = info.reason
        if reason is None:
            raise ValueError("Cannot create MissingPeakRecord from MS2Info with peak_found=True")

        return cls(
            file_path=file_path,
            ms2_scan_id=info.scan_id,
            ms2_scan_index=info.scan_index,
            precursor_mz=info.precursor_mz,
            ms2_rt=info.rt,
            ms1_scan_id=info.ms1_state.scan_id if info.ms1_state else None,
            ms1_scan_index=info.ms1_state.scan_index if info.ms1_state else None,
            ms1_rt=info.ms1_state.rt if info.ms1_state else None,
            reason=reason,
            nearest_mz_diff=info.nearest_mz_diff,
        )


# =============================================================================
# Utility Functions
# =============================================================================


def setup_logging(log_path: Path) -> None:
    """Configure loguru to log to stdout and a file.

    Parameters
    ----------
    log_path : Path
        File path for the log output.
    """
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add(log_path, level="INFO")


def extract_scan_start_time(spectrum: dict[str, Any]) -> float | None:
    """Extract scan start time from a spectrum dict.

    Parameters
    ----------
    spectrum : dict[str, Any]
        Spectrum dictionary from pyteomics.

    Returns
    -------
    float | None
        Scan start time if present.
    """
    try:
        return float(spectrum["scan start time"])
    except KeyError:
        try:
            return float(spectrum["scanList"]["scan"][0]["scan start time"])
        except (KeyError, IndexError, TypeError, ValueError):
            return None


def compute_tolerance_mz(precursor_mz: float, tolerance_ppm: float, tolerance_mz: float | None) -> float:
    """Compute absolute m/z tolerance.

    Parameters
    ----------
    precursor_mz : float
        Precursor m/z value.
    tolerance_ppm : float
        PPM tolerance (used if tolerance_mz is None).
    tolerance_mz : float | None
        Absolute m/z tolerance (overrides ppm if provided).

    Returns
    -------
    float
        Absolute m/z tolerance value.
    """
    if tolerance_mz is not None:
        return float(tolerance_mz)
    return precursor_mz * float(tolerance_ppm) / 1e6


def resolve_input_files(input_path: Path) -> list[Path]:
    """Resolve a single file or directory into a list of mzML files.

    Parameters
    ----------
    input_path : Path
        Path to an mzML file or a directory containing mzML files.

    Returns
    -------
    list[Path]
        Sorted list of mzML file paths.

    Raises
    ------
    FileNotFoundError
        If the input path does not exist.
    """
    if input_path.is_file():
        return [input_path]

    if input_path.is_dir():
        return sorted(input_path.glob("*.mzML"))

    raise FileNotFoundError(f"Input path not found: {input_path}")


def compute_rt_stats(
    rt_values: Iterable[float],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute min/median/mean/max for retention times.

    Parameters
    ----------
    rt_values : Iterable[float]
        Retention times to summarize.

    Returns
    -------
    tuple[float | None, float | None, float | None, float | None]
        Min, median, mean, and max RT values.
    """
    rt_list = list(rt_values)
    if not rt_list:
        return None, None, None, None

    rt_array = np.asarray(rt_list, dtype=float)
    return (
        float(np.min(rt_array)),
        float(np.median(rt_array)),
        float(np.mean(rt_array)),
        float(np.max(rt_array)),
    )


def build_plot_path(
    file_path: Path,
    output_dir: Path,
    plot_path: Path | None,
    plot_label: str,
) -> Path:
    """Build the output path for a per-file RT histogram plot.

    Parameters
    ----------
    file_path : Path
        Path to the mzML file being plotted.
    output_dir : Path
        Default directory for plot outputs.
    plot_path : Path | None
        Optional directory or filename prefix for plots. If a file path is
        provided, its stem is used as a prefix for per-file plots.
    plot_label : str
        Label inserted into the output filename (e.g., "ms2_no_ms1_peak").

    Returns
    -------
    Path
        Full output path for the plot image.
    """
    suffix = f"{plot_label}_rt_hist.png"
    if plot_path is None:
        return output_dir / f"{file_path.stem}_{suffix}"
    if plot_path.suffix:
        return plot_path.with_name(f"{plot_path.stem}_{file_path.stem}_{suffix}")
    return plot_path / f"{file_path.stem}_{suffix}"


def write_index_summary(
    output_path: Path,
    missing_ms2_indices: Iterable[int],
    ms1_empty_indices: Iterable[int],
) -> None:
    """Write per-file index summary for missing MS2 and empty MS1 scans.

    Parameters
    ----------
    output_path : Path
        Destination CSV path.
    missing_ms2_indices : Iterable[int]
        Scan indices for MS2 scans missing a precursor peak.
    ms1_empty_indices : Iterable[int]
        Scan indices for MS1 scans with no MS2 scans.
    """
    rows = [(index, "ms2_no_ms1_peak") for index in missing_ms2_indices]
    rows.extend((index, "ms1_no_ms2") for index in ms1_empty_indices)
    rows.sort(key=lambda item: item[0])

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scan_index", "scan_type"])
        for scan_index, scan_type in rows:
            writer.writerow([scan_index, scan_type])


# =============================================================================
# Core Analysis Functions
# =============================================================================


def find_peak_in_ms1(
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    target_mz: float,
    tolerance_mz: float,
    min_intensity: float,
) -> tuple[bool, float | None]:
    """Check whether an MS1 peak exists within tolerance of target m/z.

    Parameters
    ----------
    mz_array : np.ndarray
        Sorted array of m/z values for the MS1 spectrum.
    intensity_array : np.ndarray
        Intensity array aligned with ``mz_array``.
    target_mz : float
        Precursor m/z to match in the MS1 spectrum.
    tolerance_mz : float
        Absolute tolerance around ``target_mz``.
    min_intensity : float
        Minimum intensity to count as a valid peak.

    Returns
    -------
    tuple[bool, float | None]
        A flag indicating whether a peak is found, and the nearest m/z
        difference when missing.
    """
    if mz_array.size == 0:
        return False, None

    left = np.searchsorted(mz_array, target_mz - tolerance_mz, side="left")
    right = np.searchsorted(mz_array, target_mz + tolerance_mz, side="right")

    if left < right:
        window_intensity = intensity_array[left:right]
        if np.any(window_intensity >= min_intensity):
            return True, 0.0

    nearest_idx = np.searchsorted(mz_array, target_mz)
    candidates = [
        abs(float(mz_array[idx]) - target_mz)
        for idx in (nearest_idx - 1, nearest_idx, nearest_idx + 1)
        if 0 <= idx < mz_array.size
    ]

    nearest_diff = min(candidates) if candidates else None
    return False, nearest_diff


def update_ms1_state(
    spectrum: dict[str, Any],
    spectrum_index: int,
    state: ScanState,
    ms1_empty_indices: list[int],
    ms1_no_ms2_rt: list[float],
) -> None:
    """Update the MS1 tracking state when a new MS1 spectrum is seen.

    Parameters
    ----------
    spectrum : dict[str, Any]
        Spectrum dictionary from pyteomics.
    spectrum_index : int
        Index of the spectrum in the file.
    state : ScanState
        Stateful tracker for MS1/MS2 relationships.
    ms1_empty_indices : list[int]
        Accumulator for MS1 scan indices with no MS2 scans.
    ms1_no_ms2_rt : list[float]
        Accumulator for RT values of MS1 scans with no MS2 scans.
    """
    if state.last_ms1 is not None and not state.saw_ms2_since_last_ms1:
        ms1_empty_indices.append(state.last_ms1.scan_index)
        if state.last_ms1.rt is not None:
            ms1_no_ms2_rt.append(float(state.last_ms1.rt))

    mz_array = np.asarray(spectrum.get("m/z array", []), dtype=float)
    intensity_array = np.asarray(spectrum.get("intensity array", []), dtype=float)
    scan_id = MzMLParser._parse_scan_number(
        spectrum.get("id", f"scan_{spectrum_index}"),
        spectrum_index,
    )
    state.last_ms1 = MS1State(
        mz_array=mz_array,
        intensity_array=intensity_array,
        scan_id=str(scan_id),
        scan_index=spectrum_index,
        rt=extract_scan_start_time(spectrum),
    )
    state.saw_ms2_since_last_ms1 = False


def process_ms2_spectrum(
    spectrum: dict[str, Any],
    spectrum_index: int,
    context: Ms2ProcessingContext,
) -> int:
    """Process an MS2 spectrum and update missing-peak counts.

    Parameters
    ----------
    spectrum : dict[str, Any]
        Spectrum dictionary from pyteomics.
    spectrum_index : int
        Index of the spectrum in the file.
    context : Ms2ProcessingContext
        Context containing state, thresholds, and accumulators.

    Returns
    -------
    int
        Increment (0 or 1) for total MS2 count.
    """
    context.state.saw_ms2_since_last_ms1 = True

    try:
        precursor_info = MzMLParser._extract_precursor_info(spectrum, spectrum_index)
    except ValueError as exc:
        logger.warning(
            "Skipping MS2 at index {} due to missing precursor info: {}",
            spectrum_index,
            exc,
        )
        return 0

    precursor_mz = float(precursor_info["precursor_mz"])
    ms2_rt = precursor_info.get("rt")
    tolerance_mz_value = compute_tolerance_mz(
        precursor_mz,
        context.tolerance_ppm,
        context.tolerance_mz,
    )

    if context.state.last_ms1 is None:
        context.reason_counts["no_ms1_before"] += 1
        context.missing_ms2_indices.append(spectrum_index)
        if ms2_rt is not None:
            context.missing_rt.append(float(ms2_rt))
        return 1

    found, _ = find_peak_in_ms1(
        context.state.last_ms1.mz_array,
        context.state.last_ms1.intensity_array,
        precursor_mz,
        tolerance_mz_value,
        float(context.min_intensity),
    )
    if not found:
        context.reason_counts["no_peak_in_ms1"] += 1
        context.missing_ms2_indices.append(spectrum_index)
        if ms2_rt is not None:
            context.missing_rt.append(float(ms2_rt))

    return 1


def iter_ms2_with_precursor_check(
    input_path: Path,
    tolerance_ppm: float,
    tolerance_mz: float | None,
    min_intensity: float,
    *,
    show_progress: bool = True,
) -> Generator[MS2Info, None, None]:
    """Iterate through MS2 spectra and check for precursor peaks in MS1.

    This is the core iteration function that yields MS2Info objects for each
    MS2 spectrum, with information about whether the precursor was found.

    Parameters
    ----------
    input_path : Path
        Path to the mzML file.
    tolerance_ppm : float
        PPM tolerance when matching precursor m/z in MS1.
    tolerance_mz : float | None
        Absolute tolerance when matching precursor m/z in MS1.
    min_intensity : float
        Minimum MS1 intensity to count as an observed peak.
    show_progress : bool, optional
        Whether to show a progress bar while scanning spectra.

    Yields
    ------
    MS2Info
        Information about each MS2 spectrum and its precursor match status.
    """
    last_ms1: MS1State | None = None

    with mzml.MzML(str(input_path)) as mzml_reader:
        iterator: Any = mzml_reader
        if show_progress:
            iterator = tqdm(
                mzml_reader,
                desc=f"Scanning {input_path.name}",
                unit="spectrum",
                leave=False,
            )

        for spectrum_index, spectrum in enumerate(iterator):
            ms_level = spectrum.get("ms level")

            if ms_level == 1:
                mz_array = np.asarray(spectrum.get("m/z array", []), dtype=float)
                intensity_array = np.asarray(spectrum.get("intensity array", []), dtype=float)
                scan_id = MzMLParser._parse_scan_number(
                    spectrum.get("id", f"scan_{spectrum_index}"),
                    spectrum_index,
                )
                last_ms1 = MS1State(
                    mz_array=mz_array,
                    intensity_array=intensity_array,
                    scan_id=str(scan_id),
                    scan_index=spectrum_index,
                    rt=extract_scan_start_time(spectrum),
                )
                continue

            if ms_level != 2:
                continue

            try:
                precursor_info = MzMLParser._extract_precursor_info(spectrum, spectrum_index)
            except ValueError as exc:
                logger.warning(
                    "Skipping MS2 at index {} due to missing precursor info: {}",
                    spectrum_index,
                    exc,
                )
                continue

            precursor_mz = float(precursor_info["precursor_mz"])
            ms2_scan_id = MzMLParser._parse_scan_number(
                spectrum.get("id", f"scan_{spectrum_index}"),
                spectrum_index,
            )
            ms2_rt = precursor_info.get("rt")
            tolerance_mz_value = compute_tolerance_mz(precursor_mz, tolerance_ppm, tolerance_mz)

            if last_ms1 is None:
                yield MS2Info(
                    scan_id=str(ms2_scan_id),
                    scan_index=spectrum_index,
                    precursor_mz=precursor_mz,
                    rt=float(ms2_rt) if ms2_rt is not None else None,
                    ms1_state=None,
                    peak_found=False,
                    nearest_mz_diff=None,
                )
                continue

            found, nearest_diff = find_peak_in_ms1(
                last_ms1.mz_array,
                last_ms1.intensity_array,
                precursor_mz,
                tolerance_mz_value,
                float(min_intensity),
            )

            yield MS2Info(
                scan_id=str(ms2_scan_id),
                scan_index=spectrum_index,
                precursor_mz=precursor_mz,
                rt=float(ms2_rt) if ms2_rt is not None else None,
                ms1_state=last_ms1,
                peak_found=found,
                nearest_mz_diff=nearest_diff,
            )


def analyze_file(
    input_path: Path,
    tolerance_ppm: float,
    tolerance_mz: float | None,
    min_intensity: float,
    *,
    show_progress: bool = True,
) -> FileAnalysisResult:
    """Analyze one mzML file and return summary + missing RTs.

    Parameters
    ----------
    input_path : Path
        Path to the mzML file.
    tolerance_ppm : float
        PPM tolerance when matching precursor m/z in MS1.
    tolerance_mz : float | None
        Absolute tolerance when matching precursor m/z in MS1.
    min_intensity : float
        Minimum MS1 intensity to count as an observed peak.
    show_progress : bool, optional
        Whether to show a progress bar while scanning spectra.

    Returns
    -------
    FileAnalysisResult
        Summary statistics and RTs for MS2 scans missing MS1 peaks, plus scan
        indices and RTs for MS1 scans that yield no MS2 scans.
    """
    missing_rt: list[float] = []
    missing_ms2_indices: list[int] = []
    ms1_empty_indices: list[int] = []
    ms1_no_ms2_rt: list[float] = []
    reason_counts = {"no_ms1_before": 0, "no_peak_in_ms1": 0}
    total_ms2 = 0

    state = ScanState()
    context = Ms2ProcessingContext(
        state=state,
        tolerance_ppm=tolerance_ppm,
        tolerance_mz=tolerance_mz,
        min_intensity=min_intensity,
        missing_ms2_indices=missing_ms2_indices,
        missing_rt=missing_rt,
        reason_counts=reason_counts,
    )

    with mzml.MzML(str(input_path)) as mzml_reader:
        iterator: Any = mzml_reader
        if show_progress:
            iterator = tqdm(
                mzml_reader,
                desc=f"Scanning {input_path.name}",
                unit="spectrum",
                leave=False,
            )

        for spectrum_index, spectrum in enumerate(iterator):
            ms_level = spectrum.get("ms level")

            if ms_level == 1:
                update_ms1_state(spectrum, spectrum_index, state, ms1_empty_indices, ms1_no_ms2_rt)
                continue

            if ms_level != 2:
                continue

            total_ms2 += process_ms2_spectrum(
                spectrum,
                spectrum_index,
                context,
            )

    if state.last_ms1 is not None and not state.saw_ms2_since_last_ms1:
        ms1_empty_indices.append(state.last_ms1.scan_index)
        if state.last_ms1.rt is not None:
            ms1_no_ms2_rt.append(float(state.last_ms1.rt))

    missing_count = reason_counts["no_ms1_before"] + reason_counts["no_peak_in_ms1"]
    missing_pct = (missing_count / total_ms2 * 100.0) if total_ms2 else 0.0
    rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(missing_rt)
    ms1_rt_min, ms1_rt_median, ms1_rt_mean, ms1_rt_max = compute_rt_stats(ms1_no_ms2_rt)

    summary = FileSummary(
        file_path=input_path,
        total_ms2=total_ms2,
        missing_count=missing_count,
        missing_pct=missing_pct,
        missing_rt_min=rt_min,
        missing_rt_median=rt_median,
        missing_rt_mean=rt_mean,
        missing_rt_max=rt_max,
        ms1_no_ms2_rt_min=ms1_rt_min,
        ms1_no_ms2_rt_median=ms1_rt_median,
        ms1_no_ms2_rt_mean=ms1_rt_mean,
        ms1_no_ms2_rt_max=ms1_rt_max,
    )

    return FileAnalysisResult(
        summary=summary,
        missing_rt=missing_rt,
        missing_ms2_indices=missing_ms2_indices,
        ms1_empty_indices=ms1_empty_indices,
        ms1_no_ms2_rt=ms1_no_ms2_rt,
    )


def analyze_file_detailed(
    input_path: Path,
    tolerance_ppm: float,
    tolerance_mz: float | None,
    min_intensity: float,
    *,
    show_progress: bool = True,
) -> list[MissingPeakRecord]:
    """Analyze one mzML file and return detailed records of missing precursors.

    Parameters
    ----------
    input_path : Path
        Path to the mzML file.
    tolerance_ppm : float
        PPM tolerance when matching precursor m/z in MS1.
    tolerance_mz : float | None
        Absolute tolerance when matching precursor m/z in MS1.
    min_intensity : float
        Minimum MS1 intensity to count as an observed peak.
    show_progress : bool, optional
        Whether to show a progress bar while scanning spectra.

    Returns
    -------
    list[MissingPeakRecord]
        Records for each MS2 scan missing its precursor in MS1.
    """
    return [
        MissingPeakRecord.from_ms2_info(input_path, info)
        for info in iter_ms2_with_precursor_check(
            input_path, tolerance_ppm, tolerance_mz, min_intensity, show_progress=show_progress
        )
        if not info.peak_found
    ]


# =============================================================================
# Parallel Processing
# =============================================================================

T = TypeVar("T")


@dataclass
class AnalysisParams:
    """Parameters for file analysis.

    Attributes
    ----------
    tolerance_ppm : float
        PPM tolerance for matching.
    tolerance_mz : float | None
        Absolute m/z tolerance.
    min_intensity : float
        Minimum MS1 intensity threshold.
    show_progress : bool
        Whether to show a progress bar while scanning spectra.
    """

    tolerance_ppm: float
    tolerance_mz: float | None
    min_intensity: float
    show_progress: bool


def analyze_file_with_params(
    input_path: Path,
    params: AnalysisParams,
) -> FileAnalysisResult:
    """Analyze one mzML file using shared analysis parameters.

    Parameters
    ----------
    input_path : Path
        Path to the mzML file.
    params : AnalysisParams
        Analysis parameters including the progress setting.

    Returns
    -------
    FileAnalysisResult
        Summary statistics and RTs for missing MS1 peaks, plus scan indices
        for missing MS2 peaks and MS1 scans that yield no MS2 scans.
    """
    return analyze_file(
        input_path,
        params.tolerance_ppm,
        params.tolerance_mz,
        params.min_intensity,
        show_progress=params.show_progress,
    )


def analyze_file_detailed_with_params(
    input_path: Path,
    params: AnalysisParams,
) -> list[MissingPeakRecord]:
    """Analyze one mzML file and return detailed missing precursor records.

    Parameters
    ----------
    input_path : Path
        Path to the mzML file.
    params : AnalysisParams
        Analysis parameters including the progress setting.

    Returns
    -------
    list[MissingPeakRecord]
        Records for each MS2 scan missing its precursor in MS1.
    """
    return analyze_file_detailed(
        input_path,
        params.tolerance_ppm,
        params.tolerance_mz,
        params.min_intensity,
        show_progress=params.show_progress,
    )


def process_files_parallel(  # noqa: PLR0913
    input_files: list[Path],
    analyze_func: Callable[[Path, AnalysisParams], T],
    params: AnalysisParams,
    workers: int,
    on_result: Callable[[Path, T], None],
    on_error: Callable[[Path, Exception], None],
) -> None:
    """Process multiple files with optional parallelization.

    Parameters
    ----------
    input_files : list[Path]
        List of mzML files to process.
    analyze_func : Callable
        Function to analyze each file. Should accept (path, params).
    params : AnalysisParams
        Analysis parameters.
    workers : int
        Number of parallel workers (1 for sequential).
    on_result : Callable[[Path, T], None]
        Callback for successful results.
    on_error : Callable[[Path, Exception], None]
        Callback for errors.
    """
    if workers == 1:
        for file_path in tqdm(input_files, desc="Processing files", unit="file"):
            logger.info("Processing {}", file_path)
            try:
                result = analyze_func(file_path, params)
                on_result(file_path, result)
            except (OSError, ValueError, RuntimeError) as exc:
                on_error(file_path, exc)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(analyze_func, file_path, params): file_path for file_path in input_files}

            with tqdm(total=len(futures), desc="Processing files", unit="file") as pbar:
                for future in as_completed(futures):
                    file_path = futures[future]
                    try:
                        result = future.result()
                        on_result(file_path, result)
                    except (OSError, ValueError, RuntimeError) as exc:
                        on_error(file_path, exc)
                    pbar.update(1)


# =============================================================================
# CLI Commands
# =============================================================================


@app.command()
def main(  # noqa: PLR0913, C901, PLR0915
    input_path: Annotated[
        Path,
        typer.Argument(
            help="Path to an mzML file or a directory containing mzML files.",
            exists=True,
        ),
    ],
    tolerance_ppm: Annotated[
        float,
        typer.Option(
            "--tolerance-ppm",
            help="PPM tolerance for matching precursor m/z in MS1.",
        ),
    ] = 10.0,
    tolerance_mz: Annotated[
        float | None,
        typer.Option(
            "--tolerance-mz",
            help="Absolute m/z tolerance (overrides --tolerance-ppm).",
        ),
    ] = None,
    min_intensity: Annotated[
        float,
        typer.Option(
            "--min-intensity",
            help="Minimum MS1 intensity to count as an observed peak.",
        ),
    ] = 0.0,
    bins: Annotated[
        int,
        typer.Option(
            "--bins",
            help="Number of bins for the RT histogram plot.",
        ),
    ] = 60,
    plot_path: Annotated[
        Path | None,
        typer.Option(
            "--plot-path",
            help=(
                "Directory or filename prefix for per-file RT histogram plots. "
                "Defaults to <output-dir>/<mzml-stem>_<label>_rt_hist.png "
                "(labels: ms2_no_ms1_peak, ms1_no_ms2)."
            ),
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory for logs, plots, and summary tables.",
        ),
    ] = Path("logs"),
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            "-w",
            help="Number of parallel workers. Use 1 for sequential processing.",
        ),
    ] = 1,
) -> None:
    """Find MS2 scans whose precursor has no MS1 peak (aggregate statistics)."""
    input_files = resolve_input_files(input_path)
    if not input_files:
        raise typer.BadParameter(f"No mzML files found in: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "ms2_no_ms1_peak_aggregate.log"
    setup_logging(log_path)

    logger.info("Analyzing {} mzML file(s) from {}", len(input_files), input_path)
    logger.info(
        "Tolerance: {}",
        f"{tolerance_mz} m/z" if tolerance_mz is not None else f"{tolerance_ppm} ppm",
    )
    logger.info("Minimum MS1 intensity: {}", min_intensity)
    logger.info("Workers: {}", workers)

    all_missing_ms2_rt: list[float] = []
    all_ms1_no_ms2_rt: list[float] = []
    summaries: list[FileSummary] = []
    plot_base_path = plot_path
    plot_warning_logged = False

    def on_result(file_path: Path, result: FileAnalysisResult) -> None:
        nonlocal plot_warning_logged
        summary = result.summary
        summaries.append(summary)
        all_missing_ms2_rt.extend(result.missing_rt)
        all_ms1_no_ms2_rt.extend(result.ms1_no_ms2_rt)
        logger.info(
            "Completed {}: {} MS2, {} missing ({:.2f}%), {} MS1 with no MS2",
            file_path.name,
            summary.total_ms2,
            summary.missing_count,
            summary.missing_pct,
            len(result.ms1_empty_indices),
        )

        index_output = output_dir / f"{file_path.stem}_ms2_no_ms1_peak_ms1_no_ms2_indices.csv"
        write_index_summary(index_output, result.missing_ms2_indices, result.ms1_empty_indices)
        logger.info("Wrote index summary to {}", index_output)

        def plot_rt_hist(rt_values: list[float], plot_label: str, title: str, color: str) -> None:
            nonlocal plot_warning_logged
            if not rt_values:
                return
            if plt is None:
                if not plot_warning_logged:
                    logger.warning("Matplotlib not available, skipping plots.")
                    plot_warning_logged = True
                return

            plot_output_path = build_plot_path(file_path, output_dir, plot_base_path, plot_label)
            plot_output_path.parent.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(
                np.asarray(rt_values, dtype=float),
                bins=bins,
                color=color,
                edgecolor="white",
            )
            ax.set_title(title)
            ax.set_xlabel("Retention Time")
            ax.set_ylabel("Count")
            fig.tight_layout()
            fig.savefig(plot_output_path, dpi=150)
            plt.close(fig)
            logger.info("Saved {} RT histogram to {}", plot_label, plot_output_path)

        plot_rt_hist(
            result.missing_rt,
            "ms2_no_ms1_peak",
            f"RT Distribution (MS2 missing MS1 peak) for {file_path.name}",
            "#336699",
        )
        plot_rt_hist(
            result.ms1_no_ms2_rt,
            "ms1_no_ms2",
            f"RT Distribution (MS1 with no MS2) for {file_path.name}",
            "#993366",
        )

    def on_error(file_path: Path, exc: Exception) -> None:
        logger.error("Failed to process {}: {}", file_path, exc)

    params = AnalysisParams(
        tolerance_ppm=tolerance_ppm,
        tolerance_mz=tolerance_mz,
        min_intensity=min_intensity,
        show_progress=workers == 1,
    )
    process_files_parallel(
        input_files,
        analyze_file_with_params,
        params,
        workers,
        on_result,
        on_error,
    )

    # Sort summaries by file path for consistent output
    summaries.sort(key=lambda s: s.file_path)

    # Log per-file summaries
    for summary in summaries:
        logger.info(
            "Summary for {}: total_ms2={}, missing_ms1={} ({:.2f}%)",
            summary.file_path.name,
            summary.total_ms2,
            summary.missing_count,
            summary.missing_pct,
        )
        if summary.missing_rt_min is not None:
            logger.info(
                "MS2 missing MS1 RT stats for {} (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
                summary.file_path.name,
                summary.missing_rt_min,
                summary.missing_rt_median,
                summary.missing_rt_mean,
                summary.missing_rt_max,
            )
        if summary.ms1_no_ms2_rt_min is not None:
            logger.info(
                "MS1 with no MS2 RT stats for {} (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
                summary.file_path.name,
                summary.ms1_no_ms2_rt_min,
                summary.ms1_no_ms2_rt_median,
                summary.ms1_no_ms2_rt_mean,
                summary.ms1_no_ms2_rt_max,
            )

    if all_missing_ms2_rt:
        rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(all_missing_ms2_rt)
        logger.info(
            "Aggregate MS2 missing MS1 RT stats (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rt_min,
            rt_median,
            rt_mean,
            rt_max,
        )
    if all_ms1_no_ms2_rt:
        rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(all_ms1_no_ms2_rt)
        logger.info(
            "Aggregate MS1 with no MS2 RT stats (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rt_min,
            rt_median,
            rt_mean,
            rt_max,
        )

    # Write summary CSV
    summary_csv = output_dir / "ms2_no_ms1_peak_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "file_path",
                "total_ms2",
                "missing_count",
                "missing_pct",
                "missing_rt_min",
                "missing_rt_median",
                "missing_rt_mean",
                "missing_rt_max",
                "ms1_no_ms2_rt_min",
                "ms1_no_ms2_rt_median",
                "ms1_no_ms2_rt_mean",
                "ms1_no_ms2_rt_max",
            ]
        )
        for summary in summaries:
            writer.writerow(
                [
                    summary.file_path,
                    summary.total_ms2,
                    summary.missing_count,
                    f"{summary.missing_pct:.4f}",
                    summary.missing_rt_min,
                    summary.missing_rt_median,
                    summary.missing_rt_mean,
                    summary.missing_rt_max,
                    summary.ms1_no_ms2_rt_min,
                    summary.ms1_no_ms2_rt_median,
                    summary.ms1_no_ms2_rt_mean,
                    summary.ms1_no_ms2_rt_max,
                ]
            )
    logger.info("Wrote summary CSV to {}", summary_csv)
    logger.info("Log written to {}", log_path)


@app.command(name="all")
def run_all(  # noqa: PLR0913
    input_path: Annotated[
        Path,
        typer.Argument(
            help="Path to an mzML file or a directory containing mzML files.",
            exists=True,
        ),
    ],
    tolerance_ppm: Annotated[
        float,
        typer.Option(
            "--tolerance-ppm",
            help="PPM tolerance for matching precursor m/z in MS1.",
        ),
    ] = 10.0,
    tolerance_mz: Annotated[
        float | None,
        typer.Option(
            "--tolerance-mz",
            help="Absolute m/z tolerance (overrides --tolerance-ppm).",
        ),
    ] = None,
    min_intensity: Annotated[
        float,
        typer.Option(
            "--min-intensity",
            help="Minimum MS1 intensity to count as an observed peak.",
        ),
    ] = 0.0,
    bins: Annotated[
        int,
        typer.Option(
            "--bins",
            help="Number of bins for the RT histogram plot.",
        ),
    ] = 60,
    plot_path: Annotated[
        Path | None,
        typer.Option(
            "--plot-path",
            help=(
                "Directory or filename prefix for per-file RT histogram plots. "
                "Defaults to <output-dir>/<mzml-stem>_<label>_rt_hist.png "
                "(labels: ms2_no_ms1_peak, ms1_no_ms2)."
            ),
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory for logs, plots, and summary tables.",
        ),
    ] = Path("logs"),
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            "-w",
            help="Number of parallel workers. Use 1 for sequential processing.",
        ),
    ] = 1,
) -> None:
    """Run aggregate stats and detailed scan ID outputs.

    Parameters
    ----------
    input_path : Path
        Path to an mzML file or a directory containing mzML files.
    tolerance_ppm : float
        PPM tolerance for matching precursor m/z in MS1.
    tolerance_mz : float | None
        Absolute m/z tolerance (overrides ppm if provided).
    min_intensity : float
        Minimum MS1 intensity to count as an observed peak.
    bins : int
        Number of bins for the RT histogram plot.
    plot_path : Path | None
        Directory or filename prefix for per-file RT histogram plots.
    output_dir : Path
        Directory for logs, plots, and summary tables.
    workers : int
        Number of parallel workers. Use 1 for sequential processing.
    """
    main(
        input_path=input_path,
        tolerance_ppm=tolerance_ppm,
        tolerance_mz=tolerance_mz,
        min_intensity=min_intensity,
        bins=bins,
        plot_path=plot_path,
        output_dir=output_dir,
        workers=workers,
    )
    list_missing_ids(
        input_path=input_path,
        tolerance_ppm=tolerance_ppm,
        tolerance_mz=tolerance_mz,
        min_intensity=min_intensity,
        output_dir=output_dir,
        workers=workers,
    )


@app.command(name="list-ids")
def list_missing_ids(  # noqa: PLR0913
    input_path: Annotated[
        Path,
        typer.Argument(
            help="Path to an mzML file or a directory containing mzML files.",
            exists=True,
        ),
    ],
    tolerance_ppm: Annotated[
        float,
        typer.Option(
            "--tolerance-ppm",
            help="PPM tolerance for matching precursor m/z in MS1.",
        ),
    ] = 10.0,
    tolerance_mz: Annotated[
        float | None,
        typer.Option(
            "--tolerance-mz",
            help="Absolute m/z tolerance (overrides --tolerance-ppm).",
        ),
    ] = None,
    min_intensity: Annotated[
        float,
        typer.Option(
            "--min-intensity",
            help="Minimum MS1 intensity to count as an observed peak.",
        ),
    ] = 0.0,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory for output files.",
        ),
    ] = Path("logs"),
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            "-w",
            help="Number of parallel workers. Use 1 for sequential processing.",
        ),
    ] = 1,
) -> None:
    """List MS2 scan IDs whose precursor has no MS1 peak.

    This command outputs a detailed CSV with each MS2 scan that has no
    corresponding precursor peak in the preceding MS1 spectrum, including
    both scan IDs, retention times, and the reason for missing.
    """
    input_files = resolve_input_files(input_path)
    if not input_files:
        raise typer.BadParameter(f"No mzML files found in: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "ms2_no_ms1_peak_scan_ids.log"
    setup_logging(log_path)

    logger.info("Analyzing {} mzML file(s) from {}", len(input_files), input_path)
    logger.info(
        "Tolerance: {}",
        f"{tolerance_mz} m/z" if tolerance_mz is not None else f"{tolerance_ppm} ppm",
    )
    logger.info("Minimum MS1 intensity: {}", min_intensity)
    logger.info("Workers: {}", workers)

    all_records: list[MissingPeakRecord] = []

    def on_result(file_path: Path, records: list[MissingPeakRecord]) -> None:
        all_records.extend(records)
        logger.info("Found {} MS2 scans without MS1 peak in {}", len(records), file_path.name)

    def on_error(file_path: Path, exc: Exception) -> None:
        logger.error("Failed to process {}: {}", file_path, exc)

    params = AnalysisParams(
        tolerance_ppm=tolerance_ppm,
        tolerance_mz=tolerance_mz,
        min_intensity=min_intensity,
        show_progress=workers == 1,
    )
    process_files_parallel(
        input_files,
        analyze_file_detailed_with_params,
        params,
        workers,
        on_result,
        on_error,
    )

    # Sort by file path and then by MS2 scan index
    all_records.sort(key=lambda r: (r.file_path, r.ms2_scan_index))

    # Write detailed CSV
    output_csv = output_dir / "ms2_no_ms1_peak_scan_ids.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "file_path",
                "ms2_scan_id",
                "ms2_scan_index",
                "precursor_mz",
                "ms2_rt",
                "ms1_scan_id",
                "ms1_scan_index",
                "ms1_rt",
                "reason",
                "nearest_mz_diff",
            ]
        )
        for record in all_records:
            writer.writerow(
                [
                    record.file_path,
                    record.ms2_scan_id,
                    record.ms2_scan_index,
                    f"{record.precursor_mz:.6f}",
                    record.ms2_rt,
                    record.ms1_scan_id,
                    record.ms1_scan_index,
                    record.ms1_rt,
                    record.reason,
                    record.nearest_mz_diff,
                ]
            )

    logger.info("Wrote {} records to {}", len(all_records), output_csv)

    # Summary statistics
    reason_counts = {"no_ms1_before": 0, "no_peak_in_ms1": 0}
    for record in all_records:
        reason_counts[record.reason] += 1

    logger.info("Total MS2 scans without MS1 peak: {}", len(all_records))
    logger.info("  - No MS1 before MS2: {}", reason_counts["no_ms1_before"])
    logger.info("  - No peak in MS1: {}", reason_counts["no_peak_in_ms1"])

    # Per-file summary
    file_counts: dict[Path, int] = {}
    for record in all_records:
        file_counts[record.file_path] = file_counts.get(record.file_path, 0) + 1

    logger.info("Per-file counts:")
    for file_path in sorted(file_counts.keys()):
        logger.info("  {}: {}", file_path.name, file_counts[file_path])

    logger.info("Log written to {}", log_path)


if __name__ == "__main__":
    app()
