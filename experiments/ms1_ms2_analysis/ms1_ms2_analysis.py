#!/usr/bin/env python3
"""
Analyze MS1-MS2 relationships and unfragmented precursor peaks.

This script scans mzML files and performs several analyses:
1. For each MS2 spectrum, checks if the precursor m/z has a peak in the
   referenced MS1 spectrum (via spectrumRef).
2. For each MS2 spectrum, checks if the precursor m/z appears as an
   unfragmented peak in the MS2 spectrum itself.

Outputs
-------
- Aggregate log: ``<output-dir>/ms2_no_ms1_peak.log``
- Per-file summary CSV: ``<output-dir>/ms2_no_ms1_peak_summary.csv``
- Detailed scan IDs CSV: ``<output-dir>/ms2_no_ms1_peak_scan_ids.csv``
- Per-file RT histograms (if matplotlib available):
  - ``<output-dir>/<mzml-stem>_ms2_no_ms1_peak_rt_hist.png``
  - ``<output-dir>/<mzml-stem>_ms1_no_ms2_rt_hist.png``
  - ``<output-dir>/<mzml-stem>_unfragmented_precursor_rt_hist.png``
- Per-file index CSVs:
  ``<output-dir>/<mzml-stem>_ms2_no_ms1_peak_ms1_no_ms2_indices.csv``

Usage
-----
Single file:
    uv run python experiments/ms1_ms2_analysis/ms1_ms2_analysis.py /path/to/file.mzML

Directory (all *.mzML):
    uv run python experiments/ms1_ms2_analysis/ms1_ms2_analysis.py /path/to/mzML_dir

With options (workers parallelize spectrum processing within each file):
    uv run python experiments/ms1_ms2_analysis/ms1_ms2_analysis.py /path/to/mzML_dir -w 8 --tolerance-ppm 20
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from loguru import logger
from pyteomics import mzml
from tqdm import tqdm

from alphanovo.utils.converters.mzml_to_speclib import MzMLParser

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency
    plt = None


# =============================================================================
# Type Definitions
# =============================================================================


class MS1Data(TypedDict):
    """Stored data for an MS1 spectrum."""

    mz_array: np.ndarray
    intensity_array: np.ndarray
    scan_id: str
    scan_index: int
    rt: float | None


class MS2Data(TypedDict):
    """Stored data for an MS2 spectrum."""

    mz_array: np.ndarray
    intensity_array: np.ndarray
    scan_id: str
    scan_index: int
    rt: float | None
    precursor_mz: float
    spectrum_ref: str | None
    raw_spectrum: dict[str, Any]


class MissingPeakRecord(TypedDict):
    """Record of an MS2 scan whose precursor is missing from the referenced MS1."""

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


class UnfragmentedPrecursorRecord(TypedDict):
    """Record of an MS2 scan with unfragmented precursor peak."""

    file_path: Path
    ms2_scan_id: str
    ms2_scan_index: int
    precursor_mz: float
    ms2_rt: float | None
    unfrag_intensity: float
    unfrag_relative_intensity: float
    base_peak_mz: float
    base_peak_intensity: float


class FileResult(TypedDict):
    """Complete analysis result for a single mzML file."""

    file_path: Path
    total_ms2: int
    missing_count: int
    missing_pct: float
    precursor_found_count: int
    precursor_most_intense_count: int
    precursor_most_intense_pct: float
    missing_rt_min: float | None
    missing_rt_median: float | None
    missing_rt_mean: float | None
    missing_rt_max: float | None
    ms1_no_ms2_rt_min: float | None
    ms1_no_ms2_rt_median: float | None
    ms1_no_ms2_rt_mean: float | None
    ms1_no_ms2_rt_max: float | None
    unfrag_precursor_count: int
    unfrag_precursor_pct: float
    unfrag_relative_intensity_min: float | None
    unfrag_relative_intensity_median: float | None
    unfrag_relative_intensity_mean: float | None
    unfrag_relative_intensity_max: float | None
    unfrag_rt_min: float | None
    unfrag_rt_median: float | None
    unfrag_rt_mean: float | None
    unfrag_rt_max: float | None
    missing_rt: list[float]
    missing_ms2_indices: list[int]
    ms1_empty_indices: list[int]
    ms1_no_ms2_rt: list[float]
    unfrag_rt: list[float]
    unfrag_relative_intensities: list[float]
    detailed_records: list[MissingPeakRecord]
    unfrag_records: list[UnfragmentedPrecursorRecord]


class AnalysisParams(TypedDict):
    """Parameters for file analysis."""

    tolerance_ppm: float
    tolerance_mz: float | None
    min_intensity: float
    workers: int
    file_workers: int
    show_progress: bool


class MS2AnalysisResult(TypedDict):
    """Result of analyzing a single MS2 spectrum."""

    ms2_scan_id: str
    ms2_scan_index: int
    precursor_mz: float
    ms2_rt: float | None
    precursor_in_ms1: bool
    is_most_intense_in_ms1: bool
    ms1_scan_id: str | None
    ms1_scan_index: int | None
    ms1_rt: float | None
    missing_reason: str | None
    nearest_mz_diff: float | None
    unfrag_found: bool
    unfrag_intensity: float | None
    unfrag_relative_intensity: float | None
    base_peak_mz: float | None
    base_peak_intensity: float | None


class AccumulatorState(TypedDict):
    """Accumulated results across multiple files."""

    results: list[FileResult]
    all_missing_rt: list[float]
    all_ms1_no_ms2_rt: list[float]
    all_records: list[MissingPeakRecord]
    all_unfrag_records: list[UnfragmentedPrecursorRecord]
    all_unfrag_rt: list[float]
    all_unfrag_relative_intensities: list[float]
    total_precursor_found: int
    total_precursor_most_intense: int
    total_unfrag_count: int
    total_ms2: int


class PeakSearchResult(TypedDict):
    """Result of searching for a peak in a spectrum."""

    found: bool
    nearest_diff: float | None
    is_most_intense: bool
    found_intensity: float | None
    base_peak_mz: float | None
    base_peak_intensity: float | None


# =============================================================================
# Pure Functions - Spectrum Analysis
# =============================================================================


def extract_precursor_spectrum_ref(spectrum: dict[str, Any]) -> str | None:
    """Extract the spectrumRef from the precursor list."""
    try:
        precursor_list = spectrum.get("precursorList", {}).get("precursor", [])
        if precursor_list:
            return precursor_list[0].get("spectrumRef")
    except (KeyError, IndexError, TypeError):
        pass
    return None


def compute_tolerance(precursor_mz: float, tolerance_ppm: float, tolerance_mz: float | None) -> float:
    """Compute absolute m/z tolerance for a given precursor."""
    if tolerance_mz is not None:
        return tolerance_mz
    return precursor_mz * tolerance_ppm / 1e6


def find_peak_in_spectrum(
    mz_array: np.ndarray,
    intensity_array: np.ndarray,
    target_mz: float,
    tolerance: float,
    min_intensity: float,
) -> PeakSearchResult:
    """Check if a peak exists within tolerance of target m/z.

    Returns a PeakSearchResult with:
        - found: Whether a peak was found within tolerance
        - nearest_diff: Distance to nearest m/z (None if not found and no peaks)
        - is_most_intense: Whether the found peak is the most intense in spectrum
        - found_intensity: Intensity of the found peak (max in tolerance window)
        - base_peak_mz: m/z of the base peak in the spectrum
        - base_peak_intensity: Intensity of the base peak
    """
    if mz_array.size == 0:
        return {
            "found": False,
            "nearest_diff": None,
            "is_most_intense": False,
            "found_intensity": None,
            "base_peak_mz": None,
            "base_peak_intensity": None,
        }

    # Find base peak
    max_idx = np.argmax(intensity_array)
    base_peak_mz = float(mz_array[max_idx])
    base_peak_intensity = float(intensity_array[max_idx])

    left = np.searchsorted(mz_array, target_mz - tolerance, side="left")
    right = np.searchsorted(mz_array, target_mz + tolerance, side="right")

    if left < right:
        intensities_in_window = intensity_array[left:right]
        if np.any(intensities_in_window >= min_intensity):
            max_intensity_in_window = float(np.max(intensities_in_window))
            is_most_intense = max_intensity_in_window >= base_peak_intensity
            return {
                "found": True,
                "nearest_diff": 0.0,
                "is_most_intense": is_most_intense,
                "found_intensity": max_intensity_in_window,
                "base_peak_mz": base_peak_mz,
                "base_peak_intensity": base_peak_intensity,
            }

    # Find nearest m/z difference
    nearest_idx = np.searchsorted(mz_array, target_mz)
    candidates = [
        abs(float(mz_array[i]) - target_mz)
        for i in (nearest_idx - 1, nearest_idx, nearest_idx + 1)
        if 0 <= i < mz_array.size
    ]
    return {
        "found": False,
        "nearest_diff": min(candidates) if candidates else None,
        "is_most_intense": False,
        "found_intensity": None,
        "base_peak_mz": base_peak_mz,
        "base_peak_intensity": base_peak_intensity,
    }


def analyze_single_ms2(
    ms2_data: MS2Data,
    ms1_by_id: dict[str, MS1Data],
    tolerance_ppm: float,
    tolerance_mz: float | None,
    min_intensity: float,
) -> MS2AnalysisResult:
    """Analyze a single MS2 spectrum for precursor in MS1 and unfragmented precursor.

    This function is designed to be called in parallel.
    """
    precursor_mz = ms2_data["precursor_mz"]
    tolerance = compute_tolerance(precursor_mz, tolerance_ppm, tolerance_mz)

    # Check MS1 for precursor
    ms1_ref = ms2_data["spectrum_ref"]
    ms1_data = ms1_by_id.get(ms1_ref) if ms1_ref else None

    if ms1_ref is None:
        precursor_in_ms1, nearest_diff, is_most_intense_ms1 = False, None, False
        missing_reason = "no_ms1_ref"
        ms1_scan_id, ms1_scan_index, ms1_rt = None, None, None
    elif ms1_data is None:
        precursor_in_ms1, nearest_diff, is_most_intense_ms1 = False, None, False
        missing_reason = "ms1_not_found"
        ms1_scan_id, ms1_scan_index, ms1_rt = None, None, None
    else:
        result = find_peak_in_spectrum(
            ms1_data["mz_array"], ms1_data["intensity_array"], precursor_mz, tolerance, min_intensity
        )
        precursor_in_ms1 = result["found"]
        nearest_diff = result["nearest_diff"]
        is_most_intense_ms1 = result["is_most_intense"]
        missing_reason = None if precursor_in_ms1 else "no_peak_in_ms1"
        ms1_scan_id = ms1_data["scan_id"]
        ms1_scan_index = ms1_data["scan_index"]
        ms1_rt = ms1_data["rt"]

    # Check MS2 for unfragmented precursor
    unfrag_result = find_peak_in_spectrum(
        ms2_data["mz_array"], ms2_data["intensity_array"], precursor_mz, tolerance, min_intensity
    )

    unfrag_relative_intensity = None
    if (
        unfrag_result["found"]
        and unfrag_result["found_intensity"] is not None
        and unfrag_result["base_peak_intensity"] is not None
        and unfrag_result["base_peak_intensity"] > 0
    ):
        unfrag_relative_intensity = unfrag_result["found_intensity"] / unfrag_result["base_peak_intensity"]

    return {
        "ms2_scan_id": ms2_data["scan_id"],
        "ms2_scan_index": ms2_data["scan_index"],
        "precursor_mz": precursor_mz,
        "ms2_rt": ms2_data["rt"],
        "precursor_in_ms1": precursor_in_ms1,
        "is_most_intense_in_ms1": is_most_intense_ms1,
        "ms1_scan_id": ms1_scan_id,
        "ms1_scan_index": ms1_scan_index,
        "ms1_rt": ms1_rt,
        "missing_reason": missing_reason,
        "nearest_mz_diff": nearest_diff,
        "unfrag_found": unfrag_result["found"],
        "unfrag_intensity": unfrag_result["found_intensity"],
        "unfrag_relative_intensity": unfrag_relative_intensity,
        "base_peak_mz": unfrag_result["base_peak_mz"],
        "base_peak_intensity": unfrag_result["base_peak_intensity"],
    }


# =============================================================================
# Pure Functions - Utilities
# =============================================================================


def setup_logging(log_path: Path) -> None:
    """Configure loguru to log to stdout and a file."""
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add(log_path, level="INFO")


def extract_scan_start_time(spectrum: dict[str, Any]) -> float | None:
    """Extract scan start time from a spectrum dict."""
    try:
        return float(spectrum["scan start time"])
    except KeyError:
        try:
            return float(spectrum["scanList"]["scan"][0]["scan start time"])
        except (KeyError, IndexError, TypeError, ValueError):
            return None


def resolve_input_files(input_path: Path) -> list[Path]:
    """Resolve a single file or directory into a list of mzML files."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(input_path.glob("*.mzML"))
    raise FileNotFoundError(f"Input path not found: {input_path}")


def compute_rt_stats(rt_values: list[float]) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute min/median/mean/max for retention times."""
    if not rt_values:
        return None, None, None, None
    arr = np.asarray(rt_values, dtype=float)
    return float(np.min(arr)), float(np.median(arr)), float(np.mean(arr)), float(np.max(arr))


def build_plot_path(file_path: Path, output_dir: Path, plot_label: str) -> Path:
    """Build the output path for a per-file RT histogram plot."""
    return output_dir / f"{file_path.stem}_{plot_label}_rt_hist.png"


def write_index_summary(output_path: Path, missing_ms2_indices: list[int], ms1_empty_indices: list[int]) -> None:
    """Write per-file index summary for missing MS2 and empty MS1 scans."""
    rows = [(idx, "ms2_no_ms1_peak") for idx in missing_ms2_indices]
    rows.extend((idx, "ms1_no_ms2") for idx in ms1_empty_indices)
    rows.sort(key=lambda x: x[0])

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scan_index", "scan_type"])
        writer.writerows(rows)


def plot_rt_histogram(rt_values: list[float], output_path: Path, title: str, color: str, bins: int) -> bool:
    """Plot RT histogram and save to file. Returns True if plotted."""
    if not rt_values or plt is None:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(np.asarray(rt_values, dtype=float), bins=bins, color=color, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel("Retention Time")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


# =============================================================================
# Pure Functions - Core Analysis
# =============================================================================


def collect_ms1_without_ms2(ms1_by_id: dict[str, MS1Data], ms1_with_ms2: set[str]) -> tuple[list[int], list[float]]:
    """Collect MS1 scans that have no MS2 references."""
    ms1_empty_indices: list[int] = []
    ms1_no_ms2_rt: list[float] = []
    for ms1 in ms1_by_id.values():
        if ms1["scan_id"] not in ms1_with_ms2:
            ms1_empty_indices.append(ms1["scan_index"])
            if ms1["rt"] is not None:
                ms1_no_ms2_rt.append(ms1["rt"])
    return ms1_empty_indices, ms1_no_ms2_rt


def build_missing_records(
    file_path: Path, ms2_results: list[MS2AnalysisResult]
) -> tuple[list[MissingPeakRecord], list[float], list[int]]:
    """Build records for MS2 scans missing precursor in MS1."""
    missing_records: list[MissingPeakRecord] = []
    missing_rt: list[float] = []
    missing_ms2_indices: list[int] = []

    for r in ms2_results:
        if not r["precursor_in_ms1"]:
            missing_ms2_indices.append(r["ms2_scan_index"])
            if r["ms2_rt"] is not None:
                missing_rt.append(r["ms2_rt"])
            missing_records.append(
                {
                    "file_path": file_path,
                    "ms2_scan_id": r["ms2_scan_id"],
                    "ms2_scan_index": r["ms2_scan_index"],
                    "precursor_mz": r["precursor_mz"],
                    "ms2_rt": r["ms2_rt"],
                    "ms1_scan_id": r["ms1_scan_id"],
                    "ms1_scan_index": r["ms1_scan_index"],
                    "ms1_rt": r["ms1_rt"],
                    "reason": r["missing_reason"] or "",
                    "nearest_mz_diff": r["nearest_mz_diff"],
                }
            )

    return missing_records, missing_rt, missing_ms2_indices


def build_unfrag_records(
    file_path: Path, ms2_results: list[MS2AnalysisResult]
) -> tuple[list[UnfragmentedPrecursorRecord], list[float], list[float]]:
    """Build records for MS2 scans with unfragmented precursor peaks."""
    unfrag_records: list[UnfragmentedPrecursorRecord] = []
    unfrag_rt: list[float] = []
    unfrag_relative_intensities: list[float] = []

    for r in ms2_results:
        if r["unfrag_found"] and r["unfrag_intensity"] is not None:
            if r["ms2_rt"] is not None:
                unfrag_rt.append(r["ms2_rt"])
            if r["unfrag_relative_intensity"] is not None:
                unfrag_relative_intensities.append(r["unfrag_relative_intensity"])
            unfrag_records.append(
                {
                    "file_path": file_path,
                    "ms2_scan_id": r["ms2_scan_id"],
                    "ms2_scan_index": r["ms2_scan_index"],
                    "precursor_mz": r["precursor_mz"],
                    "ms2_rt": r["ms2_rt"],
                    "unfrag_intensity": r["unfrag_intensity"],
                    "unfrag_relative_intensity": r["unfrag_relative_intensity"] or 0.0,
                    "base_peak_mz": r["base_peak_mz"] or 0.0,
                    "base_peak_intensity": r["base_peak_intensity"] or 0.0,
                }
            )

    return unfrag_records, unfrag_rt, unfrag_relative_intensities


def parse_spectra(input_path: Path, *, show_progress: bool) -> tuple[dict[str, MS1Data], list[MS2Data]]:
    """Parse all spectra from mzML file into memory.

    Returns
    -------
    tuple[dict[str, MS1Data], list[MS2Data]]
        Dictionary of MS1 spectra indexed by ID, and list of MS2 spectra.
    """
    ms1_by_id: dict[str, MS1Data] = {}
    ms2_list: list[MS2Data] = []

    with mzml.MzML(str(input_path)) as reader:
        iterator: Any = reader
        if show_progress:
            iterator = tqdm(reader, desc=f"Parsing {input_path.name}", unit="spectrum", leave=False)

        for idx, spectrum in enumerate(iterator):
            ms_level = spectrum.get("ms level")
            scan_id_raw = spectrum.get("id", f"scan_{idx}")
            scan_id = str(MzMLParser._parse_scan_number(scan_id_raw, idx))
            rt = extract_scan_start_time(spectrum)

            if ms_level == 1:
                ms1_by_id[scan_id_raw] = {
                    "mz_array": np.asarray(spectrum.get("m/z array", []), dtype=float),
                    "intensity_array": np.asarray(spectrum.get("intensity array", []), dtype=float),
                    "scan_id": scan_id,
                    "scan_index": idx,
                    "rt": rt,
                }
            elif ms_level == 2:
                try:
                    precursor_info = MzMLParser._extract_precursor_info(spectrum, idx)
                    precursor_mz = float(precursor_info["precursor_mz"])
                except (ValueError, KeyError) as exc:
                    logger.warning("Skipping MS2 at index {} due to missing precursor info: {}", idx, exc)
                    continue

                ms2_list.append(
                    {
                        "mz_array": np.asarray(spectrum.get("m/z array", []), dtype=float),
                        "intensity_array": np.asarray(spectrum.get("intensity array", []), dtype=float),
                        "scan_id": scan_id,
                        "scan_index": idx,
                        "rt": rt,
                        "precursor_mz": precursor_mz,
                        "spectrum_ref": extract_precursor_spectrum_ref(spectrum),
                        "raw_spectrum": spectrum,
                    }
                )

    return ms1_by_id, ms2_list


def aggregate_results(
    file_path: Path,
    ms2_results: list[MS2AnalysisResult],
    ms1_by_id: dict[str, MS1Data],
) -> FileResult:
    """Aggregate individual MS2 analysis results into a FileResult."""
    total_ms2 = len(ms2_results)

    # Track MS1 scans that have MS2 references
    ms1_with_ms2: set[str] = {r["ms1_scan_id"] for r in ms2_results if r["ms1_scan_id"] is not None}

    # Collect data using helper functions
    ms1_empty_indices, ms1_no_ms2_rt = collect_ms1_without_ms2(ms1_by_id, ms1_with_ms2)
    missing_records, missing_rt, missing_ms2_indices = build_missing_records(file_path, ms2_results)
    unfrag_records, unfrag_rt, unfrag_relative_intensities = build_unfrag_records(file_path, ms2_results)

    # Aggregate MS1 precursor stats
    precursor_found_count = sum(1 for r in ms2_results if r["precursor_in_ms1"])
    precursor_most_intense_count = sum(1 for r in ms2_results if r["is_most_intense_in_ms1"])

    # Compute statistics
    missing_count = len(missing_records)
    missing_pct = (missing_count / total_ms2 * 100.0) if total_ms2 else 0.0
    precursor_most_intense_pct = (
        precursor_most_intense_count / precursor_found_count * 100.0 if precursor_found_count else 0.0
    )
    unfrag_count = len(unfrag_records)
    unfrag_pct = (unfrag_count / total_ms2 * 100.0) if total_ms2 else 0.0

    rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(missing_rt)
    ms1_rt_min, ms1_rt_median, ms1_rt_mean, ms1_rt_max = compute_rt_stats(ms1_no_ms2_rt)
    unfrag_rt_min, unfrag_rt_median, unfrag_rt_mean, unfrag_rt_max = compute_rt_stats(unfrag_rt)
    unfrag_rel_min, unfrag_rel_median, unfrag_rel_mean, unfrag_rel_max = compute_rt_stats(unfrag_relative_intensities)

    return {
        "file_path": file_path,
        "total_ms2": total_ms2,
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "precursor_found_count": precursor_found_count,
        "precursor_most_intense_count": precursor_most_intense_count,
        "precursor_most_intense_pct": precursor_most_intense_pct,
        "missing_rt_min": rt_min,
        "missing_rt_median": rt_median,
        "missing_rt_mean": rt_mean,
        "missing_rt_max": rt_max,
        "ms1_no_ms2_rt_min": ms1_rt_min,
        "ms1_no_ms2_rt_median": ms1_rt_median,
        "ms1_no_ms2_rt_mean": ms1_rt_mean,
        "ms1_no_ms2_rt_max": ms1_rt_max,
        "unfrag_precursor_count": unfrag_count,
        "unfrag_precursor_pct": unfrag_pct,
        "unfrag_relative_intensity_min": unfrag_rel_min,
        "unfrag_relative_intensity_median": unfrag_rel_median,
        "unfrag_relative_intensity_mean": unfrag_rel_mean,
        "unfrag_relative_intensity_max": unfrag_rel_max,
        "unfrag_rt_min": unfrag_rt_min,
        "unfrag_rt_median": unfrag_rt_median,
        "unfrag_rt_mean": unfrag_rt_mean,
        "unfrag_rt_max": unfrag_rt_max,
        "missing_rt": missing_rt,
        "missing_ms2_indices": missing_ms2_indices,
        "ms1_empty_indices": ms1_empty_indices,
        "ms1_no_ms2_rt": ms1_no_ms2_rt,
        "unfrag_rt": unfrag_rt,
        "unfrag_relative_intensities": unfrag_relative_intensities,
        "detailed_records": missing_records,
        "unfrag_records": unfrag_records,
    }


def analyze_file(input_path: Path, params: AnalysisParams) -> FileResult:
    """Analyze one mzML file for MS1-MS2 relationship issues and unfragmented precursors.

    Parallelizes MS2 spectrum analysis within the file after parsing.
    """
    # Parse all spectra (single-threaded, I/O bound)
    ms1_by_id, ms2_list = parse_spectra(input_path, show_progress=params["show_progress"])

    if not ms2_list:
        return {
            "file_path": input_path,
            "total_ms2": 0,
            "missing_count": 0,
            "missing_pct": 0.0,
            "precursor_found_count": 0,
            "precursor_most_intense_count": 0,
            "precursor_most_intense_pct": 0.0,
            "missing_rt_min": None,
            "missing_rt_median": None,
            "missing_rt_mean": None,
            "missing_rt_max": None,
            "ms1_no_ms2_rt_min": None,
            "ms1_no_ms2_rt_median": None,
            "ms1_no_ms2_rt_mean": None,
            "ms1_no_ms2_rt_max": None,
            "unfrag_precursor_count": 0,
            "unfrag_precursor_pct": 0.0,
            "unfrag_relative_intensity_min": None,
            "unfrag_relative_intensity_median": None,
            "unfrag_relative_intensity_mean": None,
            "unfrag_relative_intensity_max": None,
            "unfrag_rt_min": None,
            "unfrag_rt_median": None,
            "unfrag_rt_mean": None,
            "unfrag_rt_max": None,
            "missing_rt": [],
            "missing_ms2_indices": [],
            "ms1_empty_indices": [],
            "ms1_no_ms2_rt": [],
            "unfrag_rt": [],
            "unfrag_relative_intensities": [],
            "detailed_records": [],
            "unfrag_records": [],
        }

    # Create partial function for parallel execution
    analyze_fn = partial(
        analyze_single_ms2,
        ms1_by_id=ms1_by_id,
        tolerance_ppm=params["tolerance_ppm"],
        tolerance_mz=params["tolerance_mz"],
        min_intensity=params["min_intensity"],
    )

    # Process MS2 spectra (parallel if workers > 1)
    ms2_results: list[MS2AnalysisResult] = []

    if params["workers"] == 1:
        # Sequential processing
        iterator: Any = ms2_list
        if params["show_progress"]:
            iterator = tqdm(ms2_list, desc=f"Analyzing MS2 {input_path.name}", unit="spectrum", leave=False)
        ms2_results.extend(analyze_fn(ms2_data) for ms2_data in iterator)
    else:
        # Parallel processing within the file
        with ThreadPoolExecutor(max_workers=params["workers"]) as executor:
            futures = [executor.submit(analyze_fn, ms2_data) for ms2_data in ms2_list]

            iterator = as_completed(futures)
            if params["show_progress"]:
                iterator = tqdm(
                    iterator, total=len(futures), desc=f"Analyzing MS2 {input_path.name}", unit="spectrum", leave=False
                )

            ms2_results.extend(future.result() for future in iterator)

    # Sort results by scan index for consistent output
    ms2_results.sort(key=lambda r: r["ms2_scan_index"])

    return aggregate_results(input_path, ms2_results, ms1_by_id)


# =============================================================================
# Pure Functions - Accumulator Operations
# =============================================================================


def empty_accumulator() -> AccumulatorState:
    """Create an empty accumulator state."""
    return {
        "results": [],
        "all_missing_rt": [],
        "all_ms1_no_ms2_rt": [],
        "all_records": [],
        "all_unfrag_records": [],
        "all_unfrag_rt": [],
        "all_unfrag_relative_intensities": [],
        "total_precursor_found": 0,
        "total_precursor_most_intense": 0,
        "total_unfrag_count": 0,
        "total_ms2": 0,
    }


def accumulate_result(acc: AccumulatorState, result: FileResult) -> AccumulatorState:
    """Accumulate a file result into the state, returning a new state."""
    return {
        "results": acc["results"] + [result],
        "all_missing_rt": acc["all_missing_rt"] + result["missing_rt"],
        "all_ms1_no_ms2_rt": acc["all_ms1_no_ms2_rt"] + result["ms1_no_ms2_rt"],
        "all_records": acc["all_records"] + result["detailed_records"],
        "all_unfrag_records": acc["all_unfrag_records"] + result["unfrag_records"],
        "all_unfrag_rt": acc["all_unfrag_rt"] + result["unfrag_rt"],
        "all_unfrag_relative_intensities": acc["all_unfrag_relative_intensities"]
        + result["unfrag_relative_intensities"],
        "total_precursor_found": acc["total_precursor_found"] + result["precursor_found_count"],
        "total_precursor_most_intense": acc["total_precursor_most_intense"] + result["precursor_most_intense_count"],
        "total_unfrag_count": acc["total_unfrag_count"] + result["unfrag_precursor_count"],
        "total_ms2": acc["total_ms2"] + result["total_ms2"],
    }


def handle_file_result(
    file_path: Path, result: FileResult, output_dir: Path, bins: int, *, plot_warning_logged: bool
) -> bool:
    """Process a single file result: log, write index summary, plot histograms.

    Returns whether a plot warning was logged (to avoid repeated warnings).
    """
    logger.info(
        "Completed {}: {} MS2, {} missing ({:.2f}%), {} MS1 with no MS2, "
        "precursor most intense: {}/{} ({:.2f}%), unfrag precursor: {} ({:.2f}%)",
        file_path.name,
        result["total_ms2"],
        result["missing_count"],
        result["missing_pct"],
        len(result["ms1_empty_indices"]),
        result["precursor_most_intense_count"],
        result["precursor_found_count"],
        result["precursor_most_intense_pct"],
        result["unfrag_precursor_count"],
        result["unfrag_precursor_pct"],
    )

    # Write per-file index summary
    index_output = output_dir / f"{file_path.stem}_ms2_no_ms1_peak_ms1_no_ms2_indices.csv"
    write_index_summary(index_output, result["missing_ms2_indices"], result["ms1_empty_indices"])

    # Plot histograms
    warning_logged = plot_warning_logged
    for rt_vals, label, title_part, color in [
        (result["missing_rt"], "ms2_no_ms1_peak", "MS2 missing MS1 peak", "#336699"),
        (result["ms1_no_ms2_rt"], "ms1_no_ms2", "MS1 with no MS2", "#993366"),
        (result["unfrag_rt"], "unfragmented_precursor", "Unfragmented precursor in MS2", "#339966"),
    ]:
        if not rt_vals:
            continue
        if plt is None:
            if not warning_logged:
                logger.warning("Matplotlib not available, skipping plots.")
                warning_logged = True
            continue
        plot_out = build_plot_path(file_path, output_dir, label)
        if plot_rt_histogram(rt_vals, plot_out, f"RT Distribution ({title_part}) for {file_path.name}", color, bins):
            logger.info("Saved {} RT histogram to {}", label, plot_out)

    return warning_logged


def handle_file_error(file_path: Path, exc: Exception) -> None:
    """Log an error for a failed file."""
    logger.error("Failed to process {}: {}", file_path, exc)


def analyze_file_worker(args: tuple[Path, AnalysisParams]) -> tuple[Path, FileResult | Exception]:
    """Worker function for file-level parallelization.

    This runs in a separate process, so it must be a module-level function
    that accepts picklable arguments.
    """
    file_path, params = args
    # Disable progress bars in worker processes to avoid cluttered output
    params_copy: AnalysisParams = {
        "tolerance_ppm": params["tolerance_ppm"],
        "tolerance_mz": params["tolerance_mz"],
        "min_intensity": params["min_intensity"],
        "workers": params["workers"],
        "file_workers": params["file_workers"],
        "show_progress": False,  # Disable nested progress bars in workers
    }
    try:
        return file_path, analyze_file(file_path, params_copy)
    except (OSError, ValueError, RuntimeError) as exc:
        return file_path, exc


def process_files(input_files: list[Path], params: AnalysisParams, output_dir: Path, bins: int) -> AccumulatorState:
    """Process multiple files with optional file-level parallelization.

    Returns the accumulated state of all results.
    """
    acc = empty_accumulator()
    plot_warning_logged = False

    if params["file_workers"] <= 1:
        # Sequential file processing
        for file_path in tqdm(input_files, desc="Processing files", unit="file"):
            logger.info("Processing {}", file_path)
            try:
                result = analyze_file(file_path, params)
                plot_warning_logged = handle_file_result(
                    file_path, result, output_dir, bins, plot_warning_logged=plot_warning_logged
                )
                acc = accumulate_result(acc, result)
            except (OSError, ValueError, RuntimeError) as exc:
                handle_file_error(file_path, exc)
    else:
        # Parallel file processing using ProcessPoolExecutor
        logger.info("Using {} file workers", params["file_workers"])

        # Use 'spawn' context for cleaner subprocess handling
        ctx = multiprocessing.get_context("spawn")

        work_items = [(f, params) for f in input_files]

        with ProcessPoolExecutor(max_workers=params["file_workers"], mp_context=ctx) as executor:
            futures = {executor.submit(analyze_file_worker, item): item[0] for item in work_items}

            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing files", unit="file"):
                file_path = futures[future]
                try:
                    returned_path, result = future.result()
                    if isinstance(result, Exception):
                        handle_file_error(returned_path, result)
                    else:
                        plot_warning_logged = handle_file_result(
                            returned_path, result, output_dir, bins, plot_warning_logged=plot_warning_logged
                        )
                        acc = accumulate_result(acc, result)
                except (OSError, ValueError, RuntimeError, BrokenPipeError) as exc:
                    handle_file_error(file_path, exc)

    return acc


# =============================================================================
# Pure Functions - CSV Output
# =============================================================================


def write_summary_csv(output_path: Path, results: list[FileResult]) -> None:
    """Write summary CSV for all files."""
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "file_path",
                "total_ms2",
                "missing_count",
                "missing_pct",
                "precursor_found_count",
                "precursor_most_intense_count",
                "precursor_most_intense_pct",
                "missing_rt_min",
                "missing_rt_median",
                "missing_rt_mean",
                "missing_rt_max",
                "ms1_no_ms2_rt_min",
                "ms1_no_ms2_rt_median",
                "ms1_no_ms2_rt_mean",
                "ms1_no_ms2_rt_max",
                "unfrag_precursor_count",
                "unfrag_precursor_pct",
                "unfrag_relative_intensity_min",
                "unfrag_relative_intensity_median",
                "unfrag_relative_intensity_mean",
                "unfrag_relative_intensity_max",
                "unfrag_rt_min",
                "unfrag_rt_median",
                "unfrag_rt_mean",
                "unfrag_rt_max",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r["file_path"],
                    r["total_ms2"],
                    r["missing_count"],
                    f"{r['missing_pct']:.4f}",
                    r["precursor_found_count"],
                    r["precursor_most_intense_count"],
                    f"{r['precursor_most_intense_pct']:.4f}",
                    r["missing_rt_min"],
                    r["missing_rt_median"],
                    r["missing_rt_mean"],
                    r["missing_rt_max"],
                    r["ms1_no_ms2_rt_min"],
                    r["ms1_no_ms2_rt_median"],
                    r["ms1_no_ms2_rt_mean"],
                    r["ms1_no_ms2_rt_max"],
                    r["unfrag_precursor_count"],
                    f"{r['unfrag_precursor_pct']:.4f}",
                    r["unfrag_relative_intensity_min"],
                    r["unfrag_relative_intensity_median"],
                    r["unfrag_relative_intensity_mean"],
                    r["unfrag_relative_intensity_max"],
                    r["unfrag_rt_min"],
                    r["unfrag_rt_median"],
                    r["unfrag_rt_mean"],
                    r["unfrag_rt_max"],
                ]
            )


def write_scan_ids_csv(output_path: Path, records: list[MissingPeakRecord]) -> None:
    """Write detailed scan IDs CSV for MS2 missing MS1 peak."""
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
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
        for r in records:
            writer.writerow(
                [
                    r["file_path"],
                    r["ms2_scan_id"],
                    r["ms2_scan_index"],
                    f"{r['precursor_mz']:.6f}",
                    r["ms2_rt"],
                    r["ms1_scan_id"],
                    r["ms1_scan_index"],
                    r["ms1_rt"],
                    r["reason"],
                    r["nearest_mz_diff"],
                ]
            )


def write_unfrag_csv(output_path: Path, records: list[UnfragmentedPrecursorRecord]) -> None:
    """Write detailed CSV for unfragmented precursor peaks in MS2."""
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "file_path",
                "ms2_scan_id",
                "ms2_scan_index",
                "precursor_mz",
                "ms2_rt",
                "unfrag_intensity",
                "unfrag_relative_intensity",
                "base_peak_mz",
                "base_peak_intensity",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r["file_path"],
                    r["ms2_scan_id"],
                    r["ms2_scan_index"],
                    f"{r['precursor_mz']:.6f}",
                    r["ms2_rt"],
                    f"{r['unfrag_intensity']:.2f}",
                    f"{r['unfrag_relative_intensity']:.6f}",
                    f"{r['base_peak_mz']:.6f}",
                    f"{r['base_peak_intensity']:.2f}",
                ]
            )


# =============================================================================
# Pure Functions - Logging
# =============================================================================


def _log_file_result(r: FileResult) -> None:
    """Log summary for a single file result."""
    logger.info(
        "Summary for {}: total_ms2={}, missing_ms1={} ({:.2f}%)",
        r["file_path"].name,
        r["total_ms2"],
        r["missing_count"],
        r["missing_pct"],
    )
    logger.info(
        "  Precursor most intense: {}/{} ({:.2f}%)",
        r["precursor_most_intense_count"],
        r["precursor_found_count"],
        r["precursor_most_intense_pct"],
    )
    logger.info(
        "  Unfragmented precursor in MS2: {}/{} ({:.2f}%)",
        r["unfrag_precursor_count"],
        r["total_ms2"],
        r["unfrag_precursor_pct"],
    )
    if r["missing_rt_min"] is not None:
        logger.info(
            "  MS2 missing MS1 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            r["missing_rt_min"],
            r["missing_rt_median"],
            r["missing_rt_mean"],
            r["missing_rt_max"],
        )
    if r["ms1_no_ms2_rt_min"] is not None:
        logger.info(
            "  MS1 with no MS2 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            r["ms1_no_ms2_rt_min"],
            r["ms1_no_ms2_rt_median"],
            r["ms1_no_ms2_rt_mean"],
            r["ms1_no_ms2_rt_max"],
        )
    if r["unfrag_relative_intensity_min"] is not None:
        logger.info(
            "  Unfrag relative intensity (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            r["unfrag_relative_intensity_min"],
            r["unfrag_relative_intensity_median"],
            r["unfrag_relative_intensity_mean"],
            r["unfrag_relative_intensity_max"],
        )


def _log_aggregate_summaries(acc: AccumulatorState) -> None:
    """Log aggregate summaries across all files."""
    if acc["all_missing_rt"]:
        rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(acc["all_missing_rt"])
        logger.info(
            "Aggregate MS2 missing MS1 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rt_min,
            rt_median,
            rt_mean,
            rt_max,
        )
    if acc["all_ms1_no_ms2_rt"]:
        rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(acc["all_ms1_no_ms2_rt"])
        logger.info(
            "Aggregate MS1 with no MS2 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rt_min,
            rt_median,
            rt_mean,
            rt_max,
        )

    if acc["total_precursor_found"] > 0:
        agg_pct = acc["total_precursor_most_intense"] / acc["total_precursor_found"] * 100.0
        logger.info(
            "Aggregate precursor most intense: {}/{} ({:.2f}%)",
            acc["total_precursor_most_intense"],
            acc["total_precursor_found"],
            agg_pct,
        )

    if acc["total_ms2"] > 0:
        unfrag_pct = acc["total_unfrag_count"] / acc["total_ms2"] * 100.0
        logger.info(
            "Aggregate unfragmented precursor in MS2: {}/{} ({:.2f}%)",
            acc["total_unfrag_count"],
            acc["total_ms2"],
            unfrag_pct,
        )
    if acc["all_unfrag_relative_intensities"]:
        rel_min, rel_median, rel_mean, rel_max = compute_rt_stats(acc["all_unfrag_relative_intensities"])
        logger.info(
            "Aggregate unfrag relative intensity (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rel_min,
            rel_median,
            rel_mean,
            rel_max,
        )


def _log_reason_counts(records: list[MissingPeakRecord]) -> None:
    """Log reason counts for missing MS1 peaks."""
    reason_counts: dict[str, int] = {"no_ms1_ref": 0, "ms1_not_found": 0, "no_peak_in_ms1": 0}
    for r in records:
        if r["reason"] in reason_counts:
            reason_counts[r["reason"]] += 1
    logger.info("Total MS2 scans without MS1 peak: {}", len(records))
    logger.info("  - No spectrumRef in MS2: {}", reason_counts["no_ms1_ref"])
    logger.info("  - Referenced MS1 not found: {}", reason_counts["ms1_not_found"])
    logger.info("  - No peak in referenced MS1: {}", reason_counts["no_peak_in_ms1"])


def log_summaries(acc: AccumulatorState) -> None:
    """Log per-file and aggregate summaries."""
    for r in acc["results"]:
        _log_file_result(r)

    _log_aggregate_summaries(acc)
    _log_reason_counts(acc["all_records"])


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    """Analyze MS1-MS2 relationships and unfragmented precursor peaks."""
    parser = argparse.ArgumentParser(
        description="Analyze MS1-MS2 relationships and unfragmented precursor peaks in MS2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_path", help="Path to an mzML file or directory")
    parser.add_argument("--tolerance-ppm", type=float, default=10.0, help="PPM tolerance for precursor matching")
    parser.add_argument("--tolerance-mz", type=float, default=None, help="Absolute m/z tolerance (overrides ppm)")
    parser.add_argument("--min-intensity", type=float, default=0.0, help="Minimum intensity threshold")
    parser.add_argument("--output-dir", default="logs", help="Directory for output files")
    parser.add_argument("--bins", type=int, default=60, help="Number of bins for RT histogram")
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers for spectrum processing within each file",
    )
    parser.add_argument(
        "-f",
        "--file-workers",
        type=int,
        default=1,
        help="Number of files to process in parallel (uses multiprocessing)",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)

    input_files = resolve_input_files(input_path)
    if not input_files:
        raise SystemExit(f"No mzML files found in: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "ms2_no_ms1_peak.log"
    setup_logging(log_path)

    logger.info("Analyzing {} mzML file(s) from {}", len(input_files), input_path)
    logger.info("Tolerance: {}", f"{args.tolerance_mz} m/z" if args.tolerance_mz else f"{args.tolerance_ppm} ppm")
    logger.info("Minimum intensity: {}", args.min_intensity)
    logger.info("Workers (per file): {}", args.workers)
    logger.info("File workers (parallel files): {}", args.file_workers)

    params: AnalysisParams = {
        "tolerance_ppm": args.tolerance_ppm,
        "tolerance_mz": args.tolerance_mz,
        "min_intensity": args.min_intensity,
        "workers": args.workers,
        "file_workers": args.file_workers,
        "show_progress": True,
    }

    acc = process_files(input_files, params, output_dir, args.bins)

    # Sort results and records
    sorted_results = sorted(acc["results"], key=lambda r: r["file_path"])
    sorted_records = sorted(acc["all_records"], key=lambda r: (r["file_path"], r["ms2_scan_index"]))
    sorted_unfrag_records = sorted(acc["all_unfrag_records"], key=lambda r: (r["file_path"], r["ms2_scan_index"]))

    # Create final sorted accumulator for logging
    sorted_acc: AccumulatorState = {
        **acc,
        "results": sorted_results,
        "all_records": sorted_records,
        "all_unfrag_records": sorted_unfrag_records,
    }

    log_summaries(sorted_acc)

    summary_csv = output_dir / "ms2_no_ms1_peak_summary.csv"
    write_summary_csv(summary_csv, sorted_results)
    logger.info("Wrote summary CSV to {}", summary_csv)

    scan_ids_csv = output_dir / "ms2_no_ms1_peak_scan_ids.csv"
    write_scan_ids_csv(scan_ids_csv, sorted_records)
    logger.info("Wrote {} MS2 missing MS1 peak records to {}", len(sorted_records), scan_ids_csv)

    unfrag_csv = output_dir / "unfragmented_precursor_scan_ids.csv"
    write_unfrag_csv(unfrag_csv, sorted_unfrag_records)
    logger.info("Wrote {} unfragmented precursor records to {}", len(sorted_unfrag_records), unfrag_csv)

    logger.info("Log written to {}", log_path)


if __name__ == "__main__":
    main()
