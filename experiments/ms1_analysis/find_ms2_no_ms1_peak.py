#!/usr/bin/env python3
"""
Find MS2 spectra whose precursor m/z has no observed MS1 peak.

This script scans mzML files and, for each MS2 spectrum, checks the most
recent MS1 spectrum to see if a peak is observed within a tolerance window
around the MS2 precursor m/z. It summarizes counts and retention time (RT)
statistics for missing peaks and can plot RT distributions.

Commands
--------
- ``main`` (default): Aggregate statistics and RT histogram
- ``list-ids``: Detailed CSV with individual scan IDs

Outputs (main command)
----------------------
- Aggregate log: ``<output-dir>/ms2_no_ms1_peak_aggregate.log``
- Per-file summary CSV: ``<output-dir>/ms2_no_ms1_peak_summary.csv``
- Aggregate RT histogram: ``<output-dir>/ms2_no_ms1_peak_aggregate_rt_hist.png``

Outputs (list-ids command)
--------------------------
- Detailed CSV: ``<output-dir>/ms2_no_ms1_peak_scan_ids.csv``
- Log file: ``<output-dir>/ms2_no_ms1_peak_scan_ids.log``

Usage
-----
Single file (aggregate stats):
    uv run python experiments/ms1_analysis/find_ms2_no_ms1_peak.py \\
        /path/to/file.mzML

Directory (all *.mzML):
    uv run python experiments/ms1_analysis/find_ms2_no_ms1_peak.py \\
        /path/to/mzML_dir \\
        --output-dir logs

List individual scan IDs:
    uv run python experiments/ms1_analysis/find_ms2_no_ms1_peak.py list-ids \\
        /path/to/mzML_dir \\
        --workers 8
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
        Minimum RT among missing MS1 peaks.
    missing_rt_median : float | None
        Median RT among missing MS1 peaks.
    missing_rt_mean : float | None
        Mean RT among missing MS1 peaks.
    missing_rt_max : float | None
        Maximum RT among missing MS1 peaks.
    """

    file_path: Path
    total_ms2: int
    missing_count: int
    missing_pct: float
    missing_rt_min: float | None
    missing_rt_median: float | None
    missing_rt_mean: float | None
    missing_rt_max: float | None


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
) -> tuple[FileSummary, list[float]]:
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
    tuple[FileSummary, list[float]]
        Summary statistics and the RTs for missing MS1 peaks.
    """
    missing_rt: list[float] = []
    reason_counts = {"no_ms1_before": 0, "no_peak_in_ms1": 0}
    total_ms2 = 0

    for info in iter_ms2_with_precursor_check(
        input_path, tolerance_ppm, tolerance_mz, min_intensity, show_progress=show_progress
    ):
        total_ms2 += 1
        if not info.peak_found:
            reason = info.reason
            if reason is not None:
                reason_counts[reason] += 1
            if info.rt is not None:
                missing_rt.append(info.rt)

    missing_count = reason_counts["no_ms1_before"] + reason_counts["no_peak_in_ms1"]
    missing_pct = (missing_count / total_ms2 * 100.0) if total_ms2 else 0.0
    rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(missing_rt)

    summary = FileSummary(
        file_path=input_path,
        total_ms2=total_ms2,
        missing_count=missing_count,
        missing_pct=missing_pct,
        missing_rt_min=rt_min,
        missing_rt_median=rt_median,
        missing_rt_mean=rt_mean,
        missing_rt_max=rt_max,
    )

    return summary, missing_rt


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
    """

    tolerance_ppm: float
    tolerance_mz: float | None
    min_intensity: float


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
        # Create wrapper for multiprocessing
        def wrapper(args: tuple[Path, AnalysisParams]) -> T:
            path, p = args
            return analyze_func(path, p)

        task_args = [(fp, params) for fp in input_files]

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(wrapper, args): args[0] for args in task_args}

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
                "Path to save the aggregate RT histogram plot (PNG). "
                "Defaults to <output-dir>/ms2_no_ms1_peak_aggregate_rt_hist.png."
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

    all_missing_rt: list[float] = []
    summaries: list[FileSummary] = []

    def on_result(file_path: Path, result: tuple[FileSummary, list[float]]) -> None:
        summary, missing_rt = result
        summaries.append(summary)
        all_missing_rt.extend(missing_rt)
        logger.info(
            "Completed {}: {} MS2, {} missing ({:.2f}%)",
            file_path.name,
            summary.total_ms2,
            summary.missing_count,
            summary.missing_pct,
        )

    def on_error(file_path: Path, exc: Exception) -> None:
        logger.error("Failed to process {}: {}", file_path, exc)

    def analyze_wrapper(p: Path, params: AnalysisParams) -> tuple[FileSummary, list[float]]:
        # Show progress only in sequential mode (workers=1)
        show_progress = workers == 1
        return analyze_file(
            p, params.tolerance_ppm, params.tolerance_mz, params.min_intensity, show_progress=show_progress
        )

    params = AnalysisParams(tolerance_ppm, tolerance_mz, min_intensity)
    process_files_parallel(
        input_files,
        analyze_wrapper,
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
                "Missing RT stats for {} (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
                summary.file_path.name,
                summary.missing_rt_min,
                summary.missing_rt_median,
                summary.missing_rt_mean,
                summary.missing_rt_max,
            )

    if all_missing_rt:
        rt_min, rt_median, rt_mean, rt_max = compute_rt_stats(all_missing_rt)
        logger.info(
            "Aggregate missing RT stats (min/median/mean/max): {:.4f}/{:.4f}/{:.4f}/{:.4f}",
            rt_min,
            rt_median,
            rt_mean,
            rt_max,
        )

        actual_plot_path = plot_path
        if actual_plot_path is None:
            actual_plot_path = output_dir / "ms2_no_ms1_peak_aggregate_rt_hist.png"

        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            logger.warning("Matplotlib not available, skipping plot: {}", exc)
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(
                np.asarray(all_missing_rt, dtype=float),
                bins=bins,
                color="#336699",
                edgecolor="white",
            )
            ax.set_title("Aggregate RT Distribution for MS2 with No MS1 Peak")
            ax.set_xlabel("Retention Time")
            ax.set_ylabel("Count")
            fig.tight_layout()
            fig.savefig(actual_plot_path, dpi=150)
            plt.close(fig)
            logger.info("Saved aggregate RT histogram to {}", actual_plot_path)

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
                ]
            )
    logger.info("Wrote summary CSV to {}", summary_csv)
    logger.info("Log written to {}", log_path)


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

    def analyze_wrapper(p: Path, params: AnalysisParams) -> list[MissingPeakRecord]:
        # Show progress only in sequential mode (workers=1)
        show_progress = workers == 1
        return analyze_file_detailed(
            p, params.tolerance_ppm, params.tolerance_mz, params.min_intensity, show_progress=show_progress
        )

    params = AnalysisParams(tolerance_ppm, tolerance_mz, min_intensity)
    process_files_parallel(
        input_files,
        analyze_wrapper,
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
