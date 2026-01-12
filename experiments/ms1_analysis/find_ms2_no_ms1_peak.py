#!/usr/bin/env python3
"""
Find MS2 spectra whose precursor m/z has no observed MS1 peak.

This script scans mzML files and, for each MS2 spectrum, checks the most
recent MS1 spectrum to see if a peak is observed within a tolerance window
around the MS2 precursor m/z. It summarizes counts and retention time (RT)
statistics for missing peaks and can plot RT distributions.

Outputs
-------
- Aggregate log: ``<output-dir>/ms2_no_ms1_peak_aggregate.log``
- Per-file summary CSV: ``<output-dir>/ms2_no_ms1_peak_summary.csv``
- Aggregate RT histogram: ``<output-dir>/ms2_no_ms1_peak_aggregate_rt_hist.png``

Usage
-----
Single file:
    uv run python scripts/analysis/find_ms2_no_ms1_peak.py \
        /path/to/file.mzML

Directory (all *.mzML):
    uv run python scripts/analysis/find_ms2_no_ms1_peak.py \
        /path/to/mzML_dir \
        --output-dir logs

With parallelization:
    uv run python scripts/analysis/find_ms2_no_ms1_peak.py \
        /path/to/mzML_dir \
        --workers 8
"""

import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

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


def setup_logging(log_path: Path) -> None:
    """Configure loguru to log to stdout and a file.

    Parameters
    ----------
    log_path : Path
        File path for the log output.

    Returns
    -------
    None
        This function does not return a value.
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
    last_ms1 = None
    missing_rt = []
    reason_counts = {"no_ms1_before": 0, "no_peak_in_ms1": 0}
    total_ms2 = 0

    with mzml.MzML(str(input_path)) as mzml_reader:
        iterator = mzml_reader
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
                last_ms1 = {
                    "mz_array": mz_array,
                    "intensity_array": intensity_array,
                    "scan_id": MzMLParser._parse_scan_number(
                        spectrum.get("id", f"scan_{spectrum_index}"),
                        spectrum_index,
                    ),
                    "rt": extract_scan_start_time(spectrum),
                }
                continue

            if ms_level != 2:
                continue

            total_ms2 += 1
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
            tolerance_mz_value = (
                float(tolerance_mz) if tolerance_mz is not None else precursor_mz * float(tolerance_ppm) / 1e6
            )

            if last_ms1 is None:
                reason_counts["no_ms1_before"] += 1
                continue

            found, nearest_diff = find_peak_in_ms1(
                last_ms1["mz_array"],
                last_ms1["intensity_array"],
                precursor_mz,
                tolerance_mz_value,
                float(min_intensity),
            )

            if not found:
                reason_counts["no_peak_in_ms1"] += 1
                if precursor_info["rt"] is not None:
                    missing_rt.append(float(precursor_info["rt"]))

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


def _analyze_file_wrapper(
    args: tuple[Path, float, float | None, float],
) -> tuple[FileSummary, list[float]]:
    """Wrapper for analyze_file to use with ProcessPoolExecutor.

    Parameters
    ----------
    args : tuple[Path, float, float | None, float]
        Input arguments for ``analyze_file``.

    Returns
    -------
    tuple[FileSummary, list[float]]
        Summary statistics and missing RT values.
    """
    input_path, tolerance_ppm, tolerance_mz, min_intensity = args
    return analyze_file(
        input_path,
        tolerance_ppm,
        tolerance_mz,
        min_intensity,
        show_progress=False,  # Disable progress bar in parallel mode
    )


@app.command()
def main(  # noqa: PLR0913, C901, PLR0912, PLR0915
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
    """Find MS2 scans whose precursor has no MS1 peak."""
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

    if workers == 1:
        # Sequential processing with per-file progress
        for file_path in tqdm(input_files, desc="Processing files", unit="file"):
            logger.info("Processing {}", file_path)
            summary, missing_rt = analyze_file(
                file_path,
                tolerance_ppm,
                tolerance_mz,
                min_intensity,
                show_progress=True,
            )
            summaries.append(summary)
            all_missing_rt.extend(missing_rt)
    else:
        # Parallel processing
        task_args = [(fp, tolerance_ppm, tolerance_mz, min_intensity) for fp in input_files]

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_analyze_file_wrapper, args): args[0] for args in task_args}

            with tqdm(total=len(futures), desc="Processing files", unit="file") as pbar:
                for future in as_completed(futures):
                    file_path = futures[future]
                    try:
                        summary, missing_rt = future.result()
                        summaries.append(summary)
                        all_missing_rt.extend(missing_rt)
                        logger.info(
                            "Completed {}: {} MS2, {} missing ({:.2f}%)",
                            file_path.name,
                            summary.total_ms2,
                            summary.missing_count,
                            summary.missing_pct,
                        )
                    except (OSError, ValueError, RuntimeError) as exc:
                        logger.error("Failed to process {}: {}", file_path, exc)
                    pbar.update(1)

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

    summary_csv = output_dir / "ms2_no_ms1_peak_summary.csv"
    with summary_csv.open("w", encoding="utf-8") as handle:
        handle.write(
            "file_path,total_ms2,missing_count,missing_pct,"
            "missing_rt_min,missing_rt_median,missing_rt_mean,missing_rt_max\n"
        )
        for summary in summaries:
            handle.write(
                f"{summary.file_path},{summary.total_ms2},{summary.missing_count},"
                f"{summary.missing_pct:.4f},{summary.missing_rt_min},"
                f"{summary.missing_rt_median},{summary.missing_rt_mean},"
                f"{summary.missing_rt_max}\n"
            )
    logger.info("Wrote summary CSV to {}", summary_csv)
    logger.info("Log written to {}", log_path)


if __name__ == "__main__":
    app()
