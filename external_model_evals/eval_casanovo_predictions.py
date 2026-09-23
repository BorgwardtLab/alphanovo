"""
Script to process Casanovo predictions and calculate metrics.

This script processes Casanovo peptide sequence predictions in either numeric mass-shift or
ProForma notation (e.g., "VM[Oxidation]QYFLK") and calculates various metrics including
accuracy, precision, recall, F1 score, and more.
"""

import re
from dataclasses import dataclass

import pandas as pd
import torch
from loguru import logger

from alphanovo.utils.logging import configure_logging
from external_model_evals._common import EvalRunConfig, normalize_log_level
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    SpectrumKeys,
    export_prediction_folder,
    extract_aa_sequence_and_mod_details,
    process_prediction_folder,
)

DEFAULT_MGF_DIR = "/fs/pool/pool-mann-borgwardt/alphanovo/casanovo/ninespecies/ninespecies_mgf/"
_SEARCH_ENGINE_SCORE_COLUMN = 8
_TITLE_COLUMN = "opt_title"
#: Casanovo >=5.2 made its mzTab spec-compliant: `sequence` became the bare peptide
#: backbone and the modified peptidoform moved to this optional column. Reading
#: `sequence` from such a file silently discards every modification, which scores a
#: correct modified prediction as wrong. Casanovo v4-era exports (and AdaNovo, ModaNovo)
#: carry no such column and keep their mass shifts in `sequence`, so this is a
#: preference, not a replacement.
_PROFORMA_COLUMN = "opt_global_cv_MS:1003169_proforma_peptidoform_sequence"


def peptide_column(df: pd.DataFrame) -> str | None:
    """Name the column holding the modified peptide of an mzTab PSM table.

    Prefers the ProForma peptidoform column when it is present and carries data,
    because Casanovo >=5.2 writes a modification-stripped ``sequence``. Falls back to
    ``sequence`` for exports that predate the change or never adopted it.

    Parameters
    ----------
    df : pd.DataFrame
        PSM table read from an mzTab file.

    Returns
    -------
    str | None
        Column name to read peptides from, or ``None`` when the table has neither.

    Example
    -------
    >>> import pandas as pd
    >>> from external_model_evals.eval_casanovo_predictions import peptide_column
    >>> stripped = pd.DataFrame(
    ...     {
    ...         "sequence": ["PEPTIDEK"],
    ...         "opt_global_cv_MS:1003169_proforma_peptidoform_sequence": ["PEPTC[Carbamidomethyl]IDEK"],
    ...     }
    ... )
    >>> peptide_column(stripped)
    'opt_global_cv_MS:1003169_proforma_peptidoform_sequence'
    >>> peptide_column(pd.DataFrame({"sequence": ["PEPTC+57.021IDEK"]}))
    'sequence'
    """
    if _PROFORMA_COLUMN in df.columns and df[_PROFORMA_COLUMN].notna().any():
        return _PROFORMA_COLUMN
    if "sequence" in df.columns:
        return "sequence"
    return None


def load_casanovo_predictions(mztab_path: str) -> pd.DataFrame | None:
    """Load peptide sequences from Casanovo mztab file.

    Parameters
    ----------
    mztab_path : str
        Path to mztab file with predictions

    Returns
    -------
    pd.DataFrame | None
        DataFrame with predictions or None if the file is invalid
    """
    psh_line = None
    with open(mztab_path) as f:
        for i, line in enumerate(f):
            if line.startswith("PSH"):
                psh_line = i
                break

    if psh_line is None:
        logger.error(f"Error: No PSH line found in {mztab_path}")
        return None

    # Pandas' default NA/NAN markers are valid peptides; mzTab uses null for missing values.
    df: pd.DataFrame = pd.read_csv(
        mztab_path, sep="\t", skiprows=psh_line, keep_default_na=False, na_values=["", "null"]
    )

    return df


def _mztab_scan_indices(df: pd.DataFrame) -> list[int] | None:
    """Parse the per-row scan index out of an mzTab ``spectra_ref`` column.

    Parameters
    ----------
    df : pd.DataFrame
        PSM table read from an mzTab file.

    Returns
    -------
    list[int] | None
        One nonnegative scan index per PSM row, or ``None`` for a flat export
        carrying no index labels (e.g. ModaNovo peak filenames). Malformed or
        mixed indexed/non-indexed rows fail instead of disappearing.
    """
    if "spectra_ref" not in df.columns:
        return None

    refs = df["spectra_ref"].astype(str).tolist()
    if not any("index=" in ref for ref in refs):
        return None
    scan_indices: list[int] = []
    for row, ref in enumerate(refs):
        match = re.fullmatch(r"ms_run\[\d+\]:index=(\d+)", ref.strip())
        if match is None:
            raise ValueError(f"Malformed or missing mzTab spectrum index at row {row}: {ref!r}")
        scan_indices.append(int(match.group(1)))
    return scan_indices


def _mztab_source_spectra(df: pd.DataFrame) -> SpectrumKeys | None:
    """Read the source spectrum of every PSM row: title, precursor charge and m/z.

    Parameters
    ----------
    df : pd.DataFrame
        PSM table read from an mzTab file.

    Returns
    -------
    SpectrumKeys | None
        One entry per PSM row, or ``None`` when the file does not name its
        spectra: it carries no ``opt_title`` column, or no usable precursor to
        check a title against. ModaNovo copies the peak file's ``TITLE=`` line
        into ``opt_title`` and records the precursor it read alongside it, which
        is the only thing that positions its exports on spectra; Casanovo and
        AdaNovo write no title column and are addressed by scan index instead.
    """
    columns = (_TITLE_COLUMN, "charge", "exp_mass_to_charge")
    if any(column not in df.columns for column in columns):
        return None

    charge = pd.to_numeric(df["charge"], errors="coerce")
    precursor_mz = pd.to_numeric(df["exp_mass_to_charge"], errors="coerce")
    if charge.isna().any() or precursor_mz.isna().any():
        logger.warning("mzTab carries opt_title but an unusable charge or exp_mass_to_charge column")
        return None

    return SpectrumKeys(
        titles=df[_TITLE_COLUMN].astype(str).tolist(),
        charges=charge.astype(int).tolist(),
        precursor_mz=precursor_mz.astype(float).tolist(),
    )


@dataclass(frozen=True, slots=True)
class _MzTabAlignment:
    """The one key that positions an mzTab's PSM rows on their source spectra.

    Attributes
    ----------
    scan_indices : list[int] | None
        Per-row scan index parsed from ``spectra_ref``, or ``None`` when the
        file carries none.
    source_spectra : SpectrumKeys | None
        Per-row source spectrum read from ``opt_title`` and the precursor
        columns, or ``None`` when the file names no spectra or a scan index
        already won on precedence.
    """

    scan_indices: list[int] | None
    source_spectra: SpectrumKeys | None


def _mztab_alignment(df: pd.DataFrame) -> _MzTabAlignment:
    """Resolve the single key both value paths of one mzTab are positioned on.

    Precedence is ``spectra_ref index=`` first (Casanovo, AdaNovo), then the
    named source spectrum from ``opt_title`` (ModaNovo), then neither, which
    leaves the rows in flat mzTab row order. Sharing the alignment across both
    value paths keeps each sequence paired with its own score. Duplicate indices
    use the first physical row, even when its peptide or confidence is blank.

    Parameters
    ----------
    df : pd.DataFrame
        PSM table read from an mzTab file.

    Returns
    -------
    _MzTabAlignment
        The winning key, with the losing one left ``None``.
    """
    scan_indices = _mztab_scan_indices(df)
    if scan_indices is not None:
        return _MzTabAlignment(scan_indices=scan_indices, source_spectra=None)
    return _MzTabAlignment(scan_indices=None, source_spectra=_mztab_source_spectra(df))


def _flat_row_order_key(alignment: _MzTabAlignment) -> str:
    """Name the key a flat row-order table will be aligned on, for log messages."""
    return _TITLE_COLUMN if alignment.source_spectra is not None else "none"


def _align_sequences(df: pd.DataFrame, alignment: _MzTabAlignment, mztab_path: str) -> tuple[list[str], bool]:
    """Position the peptide sequences of one mzTab on the shared alignment key.

    Parameters
    ----------
    df : pd.DataFrame
        PSM table read from an mzTab file.
    alignment : _MzTabAlignment
        Key resolved by :func:`_mztab_alignment`.
    mztab_path : str
        Path the table was read from, used for log messages.

    Returns
    -------
    tuple[list[str], bool]
        The peptide sequences and whether they were scattered to scan-index
        positions; ``False`` means flat mzTab row order.
    """
    column = peptide_column(df)
    if column is None:
        return [], False
    if column == _PROFORMA_COLUMN:
        logger.info(f"Reading peptides from the ProForma peptidoform column of {mztab_path}")

    scan_indices = alignment.scan_indices
    if scan_indices is None:
        logger.info(
            f"Loaded {len(df)} predictions from {mztab_path} in mzTab row order "
            f"(no scan index; alignment key: {_flat_row_order_key(alignment)})"
        )
        return df[column].fillna("").astype(str).tolist(), False

    sequences_full: list[str] = [""] * (max(scan_indices) + 1)
    seen: set[int] = set()
    for seq, idx in zip(df[column].fillna("").astype(str), scan_indices, strict=True):
        if idx in seen:
            continue
        seen.add(idx)

        sequences_full[idx] = seq

    num_missing = sequences_full.count("")
    logger.info(
        f"Loaded {len(df)} predictions from {mztab_path}. "
        f"Inserted {num_missing} dummy sequence(s) for missing scans (total scans = {len(sequences_full)})."
    )
    return sequences_full, True


def _align_confidence_scores(df: pd.DataFrame, alignment: _MzTabAlignment, mztab_path: str) -> tuple[list[float], bool]:
    """Position the confidence scores of one mzTab on the shared alignment key.

    Parameters
    ----------
    df : pd.DataFrame
        PSM table read from an mzTab file.
    alignment : _MzTabAlignment
        Key resolved by :func:`_mztab_alignment`, the same object the sequences
        were positioned on.
    mztab_path : str
        Path the table was read from, used for log messages.

    Returns
    -------
    tuple[list[float], bool]
        The confidence scores and whether they were scattered to scan-index
        positions; ``False`` means flat mzTab row order. When scattered, NaN
        marks a scan without a prediction.
    """
    if len(df.columns) <= _SEARCH_ENGINE_SCORE_COLUMN:
        logger.warning(f"Not enough columns in {mztab_path} for confidence scores")
        return [], False

    confidence_scores = df.iloc[:, _SEARCH_ENGINE_SCORE_COLUMN].astype(float)

    scan_indices = alignment.scan_indices
    if scan_indices is None:
        logger.info(
            f"Loaded {len(confidence_scores)} confidence scores from {mztab_path} in mzTab row order "
            f"(no scan index; alignment key: {_flat_row_order_key(alignment)})"
        )
        return confidence_scores.tolist(), False

    scores_full: list[float] = [float("nan")] * (max(scan_indices) + 1)
    seen: set[int] = set()
    for score, idx in zip(confidence_scores, scan_indices, strict=True):
        if idx in seen:
            continue
        seen.add(idx)

        scores_full[idx] = float(score)

    num_missing = sum(1 for score in scores_full if pd.isna(score))
    logger.info(
        f"Loaded {len(confidence_scores)} confidence scores from {mztab_path}. "
        f"Inserted {num_missing} NaN score(s) for missing scans (total scans = {len(scores_full)})."
    )

    return scores_full, True


def process_casanovo_predictions(mztab_path: str) -> tuple[list[str], bool]:
    """
    Load peptide sequences from a Casanovo-format mztab file and align them with scan indices.

    Predictions are scattered to their scan-index positions whenever
    ``spectra_ref`` carries ``index=``, inserting an empty string for every scan
    without a prediction so that list position is spectrum index. When no row
    carries a scan index the sequences are returned in flat mzTab row order
    instead, and the caller is told so it never mistakes row order for spectrum
    order; such an export is placed on its spectra by
    :func:`external_model_helpers._reconcile_prediction_length`, which resolves
    the ``opt_title`` key against the peak file.

    Parameters
    ----------
    mztab_path : str
        Path to the mztab file with predictions.

    Returns
    -------
    tuple[list[str], bool]
        The peptide sequences and whether they were scattered to scan-index
        positions; ``False`` means flat mzTab row order.
    """
    df = load_casanovo_predictions(mztab_path)

    if df is None:
        return [], False

    return _align_sequences(df, _mztab_alignment(df), mztab_path)


def process_casanovo_confidence_scores(mztab_path: str) -> tuple[list[float], bool]:
    """
    Load confidence scores from a Casanovo-format mztab file and align them with scan indices.

    Uses the same alignment key as :func:`process_casanovo_predictions`, so both
    lists are positioned identically and can be paired element-wise.

    Parameters
    ----------
    mztab_path : str
        Path to the mztab file with predictions.

    Returns
    -------
    tuple[list[float], bool]
        The confidence scores and whether they were scattered to scan-index
        positions; ``False`` means flat mzTab row order. When scattered, NaN
        marks a scan without a prediction.
    """
    df = load_casanovo_predictions(mztab_path)

    if df is None:
        return [], False

    return _align_confidence_scores(df, _mztab_alignment(df), mztab_path)


def _load_casanovo_predictions_helper(pred_path: str) -> LoadedPredictions | None:
    """Load and process Casanovo-format predictions with confidence scores.

    Reads the mzTab once and resolves its alignment key once, so the sequences
    and the confidence scores are positioned on the very same key and a sequence
    can never be paired with another spectrum's score.

    Parameters
    ----------
    pred_path : str
        Path to the mztab file with predictions.

    Returns
    -------
    LoadedPredictions | None
        Parsed sequences, modifications and confidence scores, carrying the
        alignment key observed while reading this particular file, or ``None``
        when the file holds no usable predictions.
    """
    df = load_casanovo_predictions(pred_path)
    if df is None:
        return None

    alignment = _mztab_alignment(df)
    raw_predictions, index_addressed = _align_sequences(df, alignment, pred_path)
    if not raw_predictions:
        return None

    sequences, mods, mod_sites, _parse_failed = extract_aa_sequence_and_mod_details(raw_predictions, prediction=True)

    confidence_scores, confidence_index_addressed = _align_confidence_scores(df, alignment, pred_path)
    pairable = len(confidence_scores) == len(sequences) and confidence_index_addressed == index_addressed
    conf_tensor = None
    if confidence_scores and pairable:
        conf_tensor = torch.tensor(confidence_scores, dtype=torch.float64)
    elif confidence_scores:
        logger.warning(
            f"Discarding confidence scores from {pred_path}: {len(confidence_scores)} scores "
            f"(index_addressed={confidence_index_addressed}) cannot be paired with {len(sequences)} "
            f"sequences (index_addressed={index_addressed})"
        )

    return LoadedPredictions(
        sequences=sequences,
        mods=mods,
        mod_sites=mod_sites,
        confidence=conf_tensor,
        index_addressed=index_addressed,
        source_spectra=alignment.source_spectra,
    )


def run(config: EvalRunConfig) -> None:
    """Execute the Casanovo evaluation workflow."""
    normalized_level = normalize_log_level(config.log_level)
    configure_logging(level=normalized_level)

    if config.export_tokenized_only:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".mztab",
            _load_casanovo_predictions_helper,
            accept_malformed_pyroglu=config.accept_malformed_pyroglu,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
        )
        return

    process_prediction_folder(
        config.pred_dir,
        config.mgf_dir,
        config.output,
        ".mztab",
        _load_casanovo_predictions_helper,
        accept_malformed_pyroglu=config.accept_malformed_pyroglu,
        hdf_dir=config.hdf_dir,
        reference_repair=config.reference_repair,
    )

    if config.export_tokenized_with_metrics:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".mztab",
            _load_casanovo_predictions_helper,
            accept_malformed_pyroglu=config.accept_malformed_pyroglu,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
        )
