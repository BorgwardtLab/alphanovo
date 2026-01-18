#!/usr/bin/env python3
"""
Find MS2 spectra whose precursor m/z has no observed MS1 peak.

This script scans mzML files and, for each MS2 spectrum, checks the referenced
MS1 spectrum (via spectrumRef) to see if a peak is observed within a tolerance
window around the MS2 precursor m/z.

Outputs
-------
- Aggregate log: ``<output-dir>/ms2_no_ms1_peak.log``
- Per-file summary CSV: ``<output-dir>/ms2_no_ms1_peak_summary.csv``
- Detailed scan IDs CSV: ``<output-dir>/ms2_no_ms1_peak_scan_ids.csv``
- Per-file RT histograms (if matplotlib available):
  - ``<output-dir>/<mzml-stem>_ms2_no_ms1_peak_rt_hist.png``
  - ``<output-dir>/<mzml-stem>_ms1_no_ms2_rt_hist.png``
- Per-file index CSVs:
  ``<output-dir>/<mzml-stem>_ms2_no_ms1_peak_ms1_no_ms2_indices.csv``

Usage
-----
Single file:
    uv run python experiments/amess_analysis/amess.py /path/to/file.mzML

Directory (all *.mzML):
    uv run python experiments/amess_analysis/amess.py /path/to/mzML_dir

With options:
    uv run python experiments/amess_analysis/amess.py /path/to/mzML_dir -w 8 --tolerance-ppm 20
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
# Data Classes
# =============================================================================


@dataclass
class MS1Data:
    """Stored data for an MS1 spectrum."""

    mz_array: np.ndarray
    intensity_array: np.ndarray
    scan_id: str
    scan_index: int
    rt: float | None
    has_ms2: bool = False


@dataclass
class MissingPeakRecord:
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


@dataclass
class FileResult:
    """Complete analysis result for a single mzML file."""

    file_path: Path
    total_ms2: int
    missing_count: int
    missing_pct: float
    precursor_found_count: int = 0
    precursor_most_intense_count: int = 0
    precursor_most_intense_pct: float = 0.0
    missing_rt_min: float | None = None
    missing_rt_median: float | None = None
    missing_rt_mean: float | None = None
    missing_rt_max: float | None = None
    ms1_no_ms2_rt_min: float | None = None
    ms1_no_ms2_rt_median: float | None = None
    ms1_no_ms2_rt_mean: float | None = None
    ms1_no_ms2_rt_max: float | None = None
    missing_rt: list[float] = field(default_factory=list)
    missing_ms2_indices: list[int] = field(default_factory=list)
    ms1_empty_indices: list[int] = field(default_factory=list)
    ms1_no_ms2_rt: list[float] = field(default_factory=list)
    detailed_records: list[MissingPeakRecord] = field(default_factory=list)


@dataclass
class AnalysisParams:
    """Parameters for file analysis."""

    tolerance_ppm: float
    tolerance_mz: float | None
    min_intensity: float
    show_progress: bool = True


@dataclass
class ResultAccumulator:
    """Accumulates results across multiple files."""

    output_dir: Path
    bins: int
    results: list[FileResult] = field(default_factory=list)
    all_missing_rt: list[float] = field(default_factory=list)
    all_ms1_no_ms2_rt: list[float] = field(default_factory=list)
    all_records: list[MissingPeakRecord] = field(default_factory=list)
    total_precursor_found: int = 0
    total_precursor_most_intense: int = 0
    plot_warning_logged: bool = False


# =============================================================================
# MS1-MS2 Relationship Tracker (using explicit spectrumRef)
# =============================================================================


class MS1MS2Tracker:
    """Tracks relationships between MS1 and MS2 scans using explicit references.

    This class uses the spectrumRef from the mzML file to link MS2 precursors
    to their actual parent MS1 scan, rather than using heuristics.
    """

    def __init__(self, file_path: Path, tolerance_ppm: float, tolerance_mz: float | None, min_intensity: float) -> None:
        self.file_path = file_path
        self.tolerance_ppm = tolerance_ppm
        self.tolerance_mz = tolerance_mz
        self.min_intensity = min_intensity

        # Index of MS1 spectra by their ID
        self._ms1_by_id: dict[str, MS1Data] = {}

        # Results
        self.total_ms2 = 0
        self.precursor_found_count = 0
        self.precursor_most_intense_count = 0
        self.missing_rt: list[float] = []
        self.missing_ms2_indices: list[int] = []
        self.detailed_records: list[MissingPeakRecord] = []
        self.reason_counts = {"no_ms1_ref": 0, "ms1_not_found": 0, "no_peak_in_ms1": 0}

    def store_ms1(self, spectrum: dict[str, Any], idx: int) -> None:
        """Store MS1 spectrum data for later lookup."""
        scan_id = spectrum.get("id", f"scan_{idx}")
        self._ms1_by_id[scan_id] = MS1Data(
            mz_array=np.asarray(spectrum.get("m/z array", []), dtype=float),
            intensity_array=np.asarray(spectrum.get("intensity array", []), dtype=float),
            scan_id=str(MzMLParser._parse_scan_number(scan_id, idx)),
            scan_index=idx,
            rt=_extract_scan_start_time(spectrum),
        )

    def check_ms2(self, spectrum: dict[str, Any], idx: int) -> None:
        """Check if MS2 precursor has a peak in its referenced MS1."""
        try:
            precursor_info = MzMLParser._extract_precursor_info(spectrum, idx)
        except ValueError as exc:
            logger.warning("Skipping MS2 at index {} due to missing precursor info: {}", idx, exc)
            return

        self.total_ms2 += 1
        precursor_mz = float(precursor_info["precursor_mz"])
        ms2_rt = precursor_info.get("rt")
        ms2_scan_id = str(MzMLParser._parse_scan_number(spectrum.get("id", f"scan_{idx}"), idx))

        # Get the referenced MS1 spectrum from precursorList
        ms1_ref = self._get_precursor_spectrum_ref(spectrum)
        ms1_data = self._ms1_by_id.get(ms1_ref) if ms1_ref else None

        # Mark MS1 as having an MS2
        if ms1_data is not None:
            ms1_data.has_ms2 = True

        # Determine if precursor peak exists
        if ms1_ref is None:
            found, nearest_diff, is_most_intense, reason = False, None, False, "no_ms1_ref"
        elif ms1_data is None:
            found, nearest_diff, is_most_intense, reason = False, None, False, "ms1_not_found"
            logger.warning("MS2 at index {} references MS1 '{}' which was not found", idx, ms1_ref)
        else:
            tolerance = self._compute_tolerance(precursor_mz)
            found, nearest_diff, is_most_intense = self._find_peak(ms1_data, precursor_mz, tolerance)
            reason = "" if found else "no_peak_in_ms1"

        if found:
            self.precursor_found_count += 1
            if is_most_intense:
                self.precursor_most_intense_count += 1

        if not found:
            self.reason_counts[reason] += 1
            self.missing_ms2_indices.append(idx)
            if ms2_rt is not None:
                self.missing_rt.append(float(ms2_rt))

            self.detailed_records.append(
                MissingPeakRecord(
                    file_path=self.file_path,
                    ms2_scan_id=ms2_scan_id,
                    ms2_scan_index=idx,
                    precursor_mz=precursor_mz,
                    ms2_rt=float(ms2_rt) if ms2_rt is not None else None,
                    ms1_scan_id=ms1_data.scan_id if ms1_data else None,
                    ms1_scan_index=ms1_data.scan_index if ms1_data else None,
                    ms1_rt=ms1_data.rt if ms1_data else None,
                    reason=reason,
                    nearest_mz_diff=nearest_diff,
                )
            )

    def get_ms1_without_ms2(self) -> tuple[list[int], list[float]]:
        """Return indices and RTs of MS1 scans that have no MS2 references."""
        indices = []
        rts = []
        for ms1 in self._ms1_by_id.values():
            if not ms1.has_ms2:
                indices.append(ms1.scan_index)
                if ms1.rt is not None:
                    rts.append(ms1.rt)
        return indices, rts

    def _get_precursor_spectrum_ref(self, spectrum: dict[str, Any]) -> str | None:
        """Extract the spectrumRef from the precursor list."""
        try:
            precursor_list = spectrum.get("precursorList", {}).get("precursor", [])
            if precursor_list:
                return precursor_list[0].get("spectrumRef")
        except (KeyError, IndexError, TypeError):
            pass
        return None

    def _compute_tolerance(self, precursor_mz: float) -> float:
        """Compute absolute m/z tolerance for a given precursor."""
        if self.tolerance_mz is not None:
            return self.tolerance_mz
        return precursor_mz * self.tolerance_ppm / 1e6

    def _find_peak(self, ms1: MS1Data, target_mz: float, tolerance: float) -> tuple[bool, float | None, bool]:
        """Check if a peak exists within tolerance of target m/z.

        Returns
        -------
        tuple[bool, float | None, bool]
            - found: Whether a peak was found within tolerance
            - nearest_diff: Distance to nearest m/z (None if not found and no peaks)
            - is_most_intense: Whether the found peak is the most intense in MS1
        """
        if ms1.mz_array.size == 0:
            return False, None, False

        left = np.searchsorted(ms1.mz_array, target_mz - tolerance, side="left")
        right = np.searchsorted(ms1.mz_array, target_mz + tolerance, side="right")

        if left < right and np.any(ms1.intensity_array[left:right] >= self.min_intensity):
            # Found a peak - check if it's the most intense in the MS1 spectrum
            max_intensity_in_window = np.max(ms1.intensity_array[left:right])
            max_intensity_in_ms1 = np.max(ms1.intensity_array)
            is_most_intense = max_intensity_in_window >= max_intensity_in_ms1
            return True, 0.0, is_most_intense

        # Find nearest m/z difference
        nearest_idx = np.searchsorted(ms1.mz_array, target_mz)
        candidates = [
            abs(float(ms1.mz_array[i]) - target_mz)
            for i in (nearest_idx - 1, nearest_idx, nearest_idx + 1)
            if 0 <= i < ms1.mz_array.size
        ]
        return False, min(candidates) if candidates else None, False


# =============================================================================
# Utility Functions
# =============================================================================


def setup_logging(log_path: Path) -> None:
    """Configure loguru to log to stdout and a file."""
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add(log_path, level="INFO")


def _extract_scan_start_time(spectrum: dict[str, Any]) -> float | None:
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
# Core Analysis
# =============================================================================


def analyze_file(input_path: Path, params: AnalysisParams) -> FileResult:
    """Analyze one mzML file for MS1-MS2 relationship issues."""
    tracker = MS1MS2Tracker(input_path, params.tolerance_ppm, params.tolerance_mz, params.min_intensity)

    # First pass: store all MS1 spectra
    with mzml.MzML(str(input_path)) as reader:
        iterator: Any = reader
        if params.show_progress:
            iterator = tqdm(reader, desc=f"Indexing MS1 {input_path.name}", unit="spectrum", leave=False)

        for idx, spectrum in enumerate(iterator):
            if spectrum.get("ms level") == 1:
                tracker.store_ms1(spectrum, idx)

    # Second pass: check MS2 precursors against referenced MS1
    with mzml.MzML(str(input_path)) as reader:
        iterator = reader
        if params.show_progress:
            iterator = tqdm(reader, desc=f"Checking MS2 {input_path.name}", unit="spectrum", leave=False)

        for idx, spectrum in enumerate(iterator):
            if spectrum.get("ms level") == 2:
                tracker.check_ms2(spectrum, idx)

    ms1_empty_indices, ms1_no_ms2_rt = tracker.get_ms1_without_ms2()

    missing_count = sum(tracker.reason_counts.values())
    missing_pct = (missing_count / tracker.total_ms2 * 100.0) if tracker.total_ms2 else 0.0
    precursor_most_intense_pct = (
        tracker.precursor_most_intense_count / tracker.precursor_found_count * 100.0
        if tracker.precursor_found_count
        else 0.0
    )
    rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(tracker.missing_rt)
    ms1_rt_min, ms1_rt_median, ms1_rt_mean, ms1_rt_max = compute_rt_stats(ms1_no_ms2_rt)

    return FileResult(
        file_path=input_path,
        total_ms2=tracker.total_ms2,
        missing_count=missing_count,
        missing_pct=missing_pct,
        precursor_found_count=tracker.precursor_found_count,
        precursor_most_intense_count=tracker.precursor_most_intense_count,
        precursor_most_intense_pct=precursor_most_intense_pct,
        missing_rt_min=rt_min,
        missing_rt_median=rt_median,
        missing_rt_mean=rt_mean,
        missing_rt_max=rt_max,
        ms1_no_ms2_rt_min=ms1_rt_min,
        ms1_no_ms2_rt_median=ms1_rt_median,
        ms1_no_ms2_rt_mean=ms1_rt_mean,
        ms1_no_ms2_rt_max=ms1_rt_max,
        missing_rt=tracker.missing_rt,
        missing_ms2_indices=tracker.missing_ms2_indices,
        ms1_empty_indices=ms1_empty_indices,
        ms1_no_ms2_rt=ms1_no_ms2_rt,
        detailed_records=tracker.detailed_records,
    )


# =============================================================================
# Result Handling
# =============================================================================


def handle_file_result(file_path: Path, result: FileResult, acc: ResultAccumulator) -> None:
    """Process a single file result and update the accumulator."""
    acc.results.append(result)
    acc.all_missing_rt.extend(result.missing_rt)
    acc.all_ms1_no_ms2_rt.extend(result.ms1_no_ms2_rt)
    acc.all_records.extend(result.detailed_records)
    acc.total_precursor_found += result.precursor_found_count
    acc.total_precursor_most_intense += result.precursor_most_intense_count

    logger.info(
        "Completed {}: {} MS2, {} missing ({:.2f}%), {} MS1 with no MS2, precursor most intense: {}/{} ({:.2f}%)",
        file_path.name,
        result.total_ms2,
        result.missing_count,
        result.missing_pct,
        len(result.ms1_empty_indices),
        result.precursor_most_intense_count,
        result.precursor_found_count,
        result.precursor_most_intense_pct,
    )

    # Write per-file index summary
    index_output = acc.output_dir / f"{file_path.stem}_ms2_no_ms1_peak_ms1_no_ms2_indices.csv"
    write_index_summary(index_output, result.missing_ms2_indices, result.ms1_empty_indices)

    # Plot histograms
    for rt_vals, label, title_part, color in [
        (result.missing_rt, "ms2_no_ms1_peak", "MS2 missing MS1 peak", "#336699"),
        (result.ms1_no_ms2_rt, "ms1_no_ms2", "MS1 with no MS2", "#993366"),
    ]:
        if not rt_vals:
            continue
        if plt is None:
            if not acc.plot_warning_logged:
                logger.warning("Matplotlib not available, skipping plots.")
                acc.plot_warning_logged = True
            continue
        plot_out = build_plot_path(file_path, acc.output_dir, label)
        if plot_rt_histogram(
            rt_vals, plot_out, f"RT Distribution ({title_part}) for {file_path.name}", color, acc.bins
        ):
            logger.info("Saved {} RT histogram to {}", label, plot_out)


def handle_file_error(file_path: Path, exc: Exception) -> None:
    """Log an error for a failed file."""
    logger.error("Failed to process {}: {}", file_path, exc)


def process_files(input_files: list[Path], params: AnalysisParams, workers: int, acc: ResultAccumulator) -> None:
    """Process multiple files with optional parallelization."""
    if workers == 1:
        for file_path in tqdm(input_files, desc="Processing files", unit="file"):
            logger.info("Processing {}", file_path)
            try:
                handle_file_result(file_path, analyze_file(file_path, params), acc)
            except (OSError, ValueError, RuntimeError) as exc:
                handle_file_error(file_path, exc)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(analyze_file, fp, params): fp for fp in input_files}
            with tqdm(total=len(futures), desc="Processing files", unit="file") as pbar:
                for future in as_completed(futures):
                    file_path = futures[future]
                    try:
                        handle_file_result(file_path, future.result(), acc)
                    except (OSError, ValueError, RuntimeError) as exc:
                        handle_file_error(file_path, exc)
                    pbar.update(1)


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
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.file_path,
                    r.total_ms2,
                    r.missing_count,
                    f"{r.missing_pct:.4f}",
                    r.precursor_found_count,
                    r.precursor_most_intense_count,
                    f"{r.precursor_most_intense_pct:.4f}",
                    r.missing_rt_min,
                    r.missing_rt_median,
                    r.missing_rt_mean,
                    r.missing_rt_max,
                    r.ms1_no_ms2_rt_min,
                    r.ms1_no_ms2_rt_median,
                    r.ms1_no_ms2_rt_mean,
                    r.ms1_no_ms2_rt_max,
                ]
            )


def write_scan_ids_csv(output_path: Path, records: list[MissingPeakRecord]) -> None:
    """Write detailed scan IDs CSV."""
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
                    r.file_path,
                    r.ms2_scan_id,
                    r.ms2_scan_index,
                    f"{r.precursor_mz:.6f}",
                    r.ms2_rt,
                    r.ms1_scan_id,
                    r.ms1_scan_index,
                    r.ms1_rt,
                    r.reason,
                    r.nearest_mz_diff,
                ]
            )


def log_summaries(acc: ResultAccumulator) -> None:
    """Log per-file and aggregate summaries."""
    for r in acc.results:
        logger.info(
            "Summary for {}: total_ms2={}, missing_ms1={} ({:.2f}%)",
            r.file_path.name,
            r.total_ms2,
            r.missing_count,
            r.missing_pct,
        )
        logger.info(
            "  Precursor most intense: {}/{} ({:.2f}%)",
            r.precursor_most_intense_count,
            r.precursor_found_count,
            r.precursor_most_intense_pct,
        )
        if r.missing_rt_min is not None:
            logger.info(
                "  MS2 missing MS1 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
                r.missing_rt_min,
                r.missing_rt_median,
                r.missing_rt_mean,
                r.missing_rt_max,
            )
        if r.ms1_no_ms2_rt_min is not None:
            logger.info(
                "  MS1 with no MS2 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
                r.ms1_no_ms2_rt_min,
                r.ms1_no_ms2_rt_median,
                r.ms1_no_ms2_rt_mean,
                r.ms1_no_ms2_rt_max,
            )

    if acc.all_missing_rt:
        rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(acc.all_missing_rt)
        logger.info(
            "Aggregate MS2 missing MS1 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rt_min,
            rt_median,
            rt_mean,
            rt_max,
        )
    if acc.all_ms1_no_ms2_rt:
        rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(acc.all_ms1_no_ms2_rt)
        logger.info(
            "Aggregate MS1 with no MS2 RT (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rt_min,
            rt_median,
            rt_mean,
            rt_max,
        )

    # Precursor intensity summary
    if acc.total_precursor_found > 0:
        agg_pct = acc.total_precursor_most_intense / acc.total_precursor_found * 100.0
        logger.info(
            "Aggregate precursor most intense: {}/{} ({:.2f}%)",
            acc.total_precursor_most_intense,
            acc.total_precursor_found,
            agg_pct,
        )

    reason_counts = {"no_ms1_ref": 0, "ms1_not_found": 0, "no_peak_in_ms1": 0}
    for r in acc.all_records:
        reason_counts[r.reason] += 1
    logger.info("Total MS2 scans without MS1 peak: {}", len(acc.all_records))
    logger.info("  - No spectrumRef in MS2: {}", reason_counts["no_ms1_ref"])
    logger.info("  - Referenced MS1 not found: {}", reason_counts["ms1_not_found"])
    logger.info("  - No peak in referenced MS1: {}", reason_counts["no_peak_in_ms1"])


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    """Find MS2 scans whose precursor has no MS1 peak."""
    parser = argparse.ArgumentParser(
        description="Find MS2 scans whose precursor has no MS1 peak.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_path", help="Path to an mzML file or directory")
    parser.add_argument("--tolerance-ppm", type=float, default=10.0, help="PPM tolerance for precursor matching")
    parser.add_argument("--tolerance-mz", type=float, default=None, help="Absolute m/z tolerance (overrides ppm)")
    parser.add_argument("--min-intensity", type=float, default=0.0, help="Minimum MS1 intensity threshold")
    parser.add_argument("--output-dir", default="logs", help="Directory for output files")
    parser.add_argument("--bins", type=int, default=60, help="Number of bins for RT histogram")
    parser.add_argument("-w", "--workers", type=int, default=1, help="Number of parallel workers")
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
    logger.info("Minimum MS1 intensity: {}", args.min_intensity)
    logger.info("Workers: {}", args.workers)

    params = AnalysisParams(
        tolerance_ppm=args.tolerance_ppm,
        tolerance_mz=args.tolerance_mz,
        min_intensity=args.min_intensity,
        show_progress=args.workers == 1,
    )
    acc = ResultAccumulator(output_dir=output_dir, bins=args.bins)

    process_files(input_files, params, args.workers, acc)

    # Sort and write outputs
    acc.results.sort(key=lambda r: r.file_path)
    acc.all_records.sort(key=lambda r: (r.file_path, r.ms2_scan_index))

    log_summaries(acc)

    summary_csv = output_dir / "ms2_no_ms1_peak_summary.csv"
    write_summary_csv(summary_csv, acc.results)
    logger.info("Wrote summary CSV to {}", summary_csv)

    scan_ids_csv = output_dir / "ms2_no_ms1_peak_scan_ids.csv"
    write_scan_ids_csv(scan_ids_csv, acc.all_records)
    logger.info("Wrote {} detailed records to {}", len(acc.all_records), scan_ids_csv)

    logger.info("Log written to {}", log_path)


if __name__ == "__main__":
    main()
