"""Convert AlphaNovo predictions to PEAKS-formatted Peptide-PRISM input."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

DEFAULT_PEPTIDE_COLUMN = "peptide_prediction_detokenized_unmodified"


class ConversionCalibration(TypedDict):
    """Calibration metadata emitted for a converted cohort.

    Attributes
    ----------
    files : dict[str, dict[str, float]]
        Per-source lower and upper score anchors.
    min_len, max_len : int
        Inclusive peptide-length bounds.
    """

    files: dict[str, dict[str, float]]
    min_len: int
    max_len: int


@dataclass(frozen=True)
class PeaksConversionOptions:
    """Options for creating a PEAKS-formatted table.

    Attributes
    ----------
    min_length, max_length : int
        Inclusive peptide-length bounds.
    peptide_column : str
        AlphaNovo peptide column to emit.
    """

    min_length: int
    max_length: int
    peptide_column: str = DEFAULT_PEPTIDE_COLUMN


@dataclass(frozen=True)
class CohortConversionOptions:
    """Cohort label, per-file score calibration, and PEAKS-format options.

    Attributes
    ----------
    cohort : str
        Label written to every manifest row.
    p_low, p_high : float
        Per-file score percentiles mapped to PEAKS ALC 0 and 100.
    peaks : PeaksConversionOptions
        Row-format options shared by every acquisition.
    """

    cohort: str
    p_low: float
    p_high: float
    peaks: PeaksConversionOptions


def find_prediction_files(predictions_dir: Path) -> list[Path]:
    """Return prediction CSVs under an explicit directory.

    Parameters
    ----------
    predictions_dir : Path
        Directory containing AlphaNovo ``*_predictions.csv`` files.

    Returns
    -------
    list[Path]
        Sorted prediction paths, excluding confidence-summary CSVs.

    Raises
    ------
    FileNotFoundError
        If the directory contains no prediction CSVs.
    """
    files = sorted(
        path for path in predictions_dir.glob("*_predictions.csv") if not path.name.startswith("confidence_")
    )
    if not files:
        raise FileNotFoundError(f"No *_predictions.csv under {predictions_dir}")
    return files


def fit_anchors(score: pd.Series, p_low: float, p_high: float) -> tuple[float, float]:
    """Fit score values that map to PEAKS ALC 0 and 100.

    Parameters
    ----------
    score : pd.Series
        AlphaNovo per-PSM scores.
    p_low, p_high : float
        Percentiles from 0 to 100 used as the lower and upper anchors.

    Returns
    -------
    tuple[float, float]
        Lower and upper score anchors. A degenerate upper anchor is moved above
        the lower anchor so the mapping remains defined.

    Raises
    ------
    ValueError
        If a score is non-finite.
    """
    values = score.to_numpy()
    if not np.isfinite(values).all():
        count = int((~np.isfinite(values)).sum())
        raise ValueError(f"score has {count} non-finite value(s); cannot fit ALC anchors")
    low = float(np.percentile(values, p_low))
    high = float(np.percentile(values, p_high))
    if high <= low:
        high = low + 1e-9
    return low, high


def alc_from_score(score: pd.Series, low: float, high: float) -> pd.Series:
    """Map AlphaNovo scores monotonically to integer PEAKS ALC values.

    Parameters
    ----------
    score : pd.Series
        AlphaNovo per-PSM scores.
    low, high : float
        Score values mapped to 0 and 100.

    Returns
    -------
    pd.Series
        Integer values clamped to the inclusive range 0 to 100.

    Raises
    ------
    ValueError
        If a score is non-finite or ``high`` is not greater than ``low``.
    """
    if high <= low:
        raise ValueError(f"high anchor must exceed low anchor, got low={low} and high={high}")
    values = score.to_numpy()
    if not np.isfinite(values).all():
        count = int((~np.isfinite(values)).sum())
        raise ValueError(f"score has {count} non-finite value(s); cannot map to ALC")
    scaled = (score - low) / (high - low)
    return (scaled.clip(0.0, 1.0) * 100).round().astype(int)


def to_peaks_frame(
    predictions: pd.DataFrame,
    source_file: str,
    low: float,
    high: float,
    options: PeaksConversionOptions,
) -> pd.DataFrame:
    """Build the PEAKS-formatted table consumed by Peptide-PRISM.

    Parameters
    ----------
    predictions : pd.DataFrame
        AlphaNovo predictions with ``score``, ``spec_idx``, and the configured
        peptide column.
    source_file : str
        Acquisition name used in the ``Fraction`` and ``Scan`` columns.
    low, high : float
        Score anchors used by :func:`alc_from_score`.
    options : PeaksConversionOptions
        Peptide column and inclusive length bounds.

    Returns
    -------
    pd.DataFrame
        ``Fraction``, ``Scan``, ``Peptide``, ``ALC (%)``, and ``length`` columns.
    """
    peptides = predictions[options.peptide_column].astype(str)
    output = pd.DataFrame(
        {
            "Fraction": source_file,
            "Scan": source_file + ":" + predictions["spec_idx"].astype(str),
            "Peptide": peptides,
            "ALC (%)": alc_from_score(predictions["score"], low=low, high=high),
            "length": peptides.str.len(),
        }
    )
    keep = output["length"].between(options.min_length, options.max_length)
    return output[keep].reset_index(drop=True)


def _write_peaks_csv(
    predictions: pd.DataFrame,
    source_file: str,
    destination: Path,
    score_anchors: tuple[float, float],
    options: PeaksConversionOptions,
) -> int:
    low, high = score_anchors
    output = to_peaks_frame(
        predictions,
        source_file=source_file,
        low=low,
        high=high,
        options=options,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return len(output)


def convert_prediction_file(
    source: Path,
    destination: Path,
    low: float,
    high: float,
    options: PeaksConversionOptions,
) -> tuple[int, int]:
    """Convert one AlphaNovo prediction CSV to a PEAKS-formatted CSV.

    Parameters
    ----------
    source, destination : Path
        Input AlphaNovo CSV and output PEAKS-formatted CSV.
    low, high : float
        Score anchors used for this file.
    options : PeaksConversionOptions
        Peptide column and inclusive length bounds.

    Returns
    -------
    tuple[int, int]
        Input and retained row counts.
    """
    predictions = pd.read_csv(source)
    retained_rows = _write_peaks_csv(
        predictions,
        source_file=source.stem,
        destination=destination,
        score_anchors=(low, high),
        options=options,
    )
    return len(predictions), retained_rows


def convert_cohort(
    predictions_dir: Path,
    output_dir: Path,
    options: CohortConversionOptions,
) -> tuple[pd.DataFrame, ConversionCalibration]:
    """Convert a cohort with score calibration fitted independently per acquisition.

    Parameters
    ----------
    predictions_dir : Path
        Directory containing AlphaNovo prediction CSVs.
    output_dir : Path
        Destination for PEAKS-formatted CSVs, ``manifest.tsv``, and ``calibration.json``.
    options : CohortConversionOptions
        Cohort label, per-file score percentiles, peptide column, and length bounds.

    Returns
    -------
    tuple[pd.DataFrame, ConversionCalibration]
        Manifest and per-file calibration records written to ``output_dir``.
    """
    files = find_prediction_files(predictions_dir)
    file_calibrations: dict[str, dict[str, float]] = {}
    for path in files:
        score = pd.read_csv(path, usecols=["score"])["score"]
        low, high = fit_anchors(
            score,
            p_low=options.p_low,
            p_high=options.p_high,
        )
        file_calibrations[path.name] = {"lo": low, "hi": high}

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for path in files:
        source_file = path.stem
        destination = output_dir / f"{source_file}.peaks.csv"
        anchors = file_calibrations[path.name]
        convert_prediction_file(
            source=path,
            destination=destination,
            low=anchors["lo"],
            high=anchors["hi"],
            options=options.peaks,
        )
        rows.append({"cohort": options.cohort, "peaks_csv": str(destination)})

    manifest = pd.DataFrame(rows, columns=["cohort", "peaks_csv"])
    manifest.to_csv(output_dir / "manifest.tsv", sep="\t", index=False)
    calibration: ConversionCalibration = {
        "files": file_calibrations,
        "min_len": options.peaks.min_length,
        "max_len": options.peaks.max_length,
    }
    (output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2, sort_keys=True) + "\n")
    return manifest, calibration
