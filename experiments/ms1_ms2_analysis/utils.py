"""Utility functions for MS1-MS2 analysis."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger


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


def compute_rank_stats(rank_values: list[int]) -> tuple[int | None, float | None, float | None, int | None]:
    """Compute min/median/mean/max for rank values."""
    if not rank_values:
        return None, None, None, None
    arr = np.asarray(rank_values, dtype=int)
    return int(np.min(arr)), float(np.median(arr)), float(np.mean(arr)), int(np.max(arr))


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
