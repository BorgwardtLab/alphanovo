"""
Script to process PiPrimeNovo predictions and calculate metrics.

This script processes PiPrimeNovo peptide sequence predictions (tab-separated files with the
columns: label, prediction, charge, score) and calculates metrics using the shared helper
functions in `external_model_helpers`.

The `label` column is expected to contain strings like ``Index=123,SourceFile=XYZ`` - the numeric
part after ``Index=`` is interpreted as the scan index so that predictions can be aligned with
the spectra in the corresponding MGF file. When a scan index is missing in the predictions,
empty placeholders are inserted to keep the alignment intact. A file whose labels carry no
``Index=`` at all is read in flat TSV row order, and the loader reports that so a shortfall
fails loudly instead of being padded onto misaligned ground truth.
"""

import re

import pandas as pd
import torch
from loguru import logger

from alphanovo.utils.logging import configure_logging
from external_model_evals._common import (
    EvalRunConfig,
    normalize_log_level,
)
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    export_prediction_folder,
    extract_aa_sequence_and_mod_details,
    process_prediction_folder,
)

DEFAULT_MGF_DIR = "/fs/pool/pool-mann-borgwardt/alphanovo/piprimenovo/ninespecies/ninespecies_mgf/"

pd.set_option("display.max_columns", None)


def load_piprimenovo_predictions(tsv_path: str) -> pd.DataFrame | None:
    """Load a TSV file produced by PiPrimeNovo.

    The required columns are ``label`` (e.g. ``Index=0,SourceFile=Sample``),
    ``prediction`` (raw peptide string), and ``score`` (float); a ``charge``
    column may also be present but is not read. If the file is missing any of
    ``label``, ``prediction``, or ``score``, *None* is returned.
    """
    try:
        df = pd.read_csv(tsv_path, sep="\t", keep_default_na=False, na_values=["", "null"])
    except (FileNotFoundError, pd.errors.ParserError) as e:
        logger.error(f"Error reading {tsv_path}: {e}")
        return None

    required_cols = {"label", "prediction", "score"}
    if not required_cols.issubset(df.columns):
        logger.error(f"File {tsv_path} is missing required columns. Found columns: {list(df.columns)}")
        return None

    return df


def _extract_scan_indices(labels: pd.Series) -> list[int]:
    """Extract numeric scan indices from the *label* column.

    Flat labels without any ``Index=`` marker retain row order. Once an index
    marker occurs, every row must carry a complete nonnegative integer index.
    """
    values = labels.astype(str).tolist()
    if not any("Index=" in label for label in values):
        return [-1] * len(values)
    scan_indices: list[int] = []
    for row, label in enumerate(values):
        match = re.search(r"(?:^|,)Index=(\d+)(?=,|$)", label)
        if match is None:
            raise ValueError(f"Malformed or missing PiPrimeNovo spectrum index at row {row}: {label!r}")
        scan_indices.append(int(match.group(1)))
    return scan_indices


def process_piprimenovo_predictions(tsv_path: str) -> tuple[list[str], list[float], bool]:
    """Align PiPrimeNovo predictions with scan indices.

    Predictions are scattered to their ``Index=`` positions whenever the *label*
    column carries them, inserting placeholders for scans without a prediction
    so that list position is spectrum index. When no label parses, the
    predictions are returned in flat TSV row order instead, and the caller is
    told so it never mistakes row order for spectrum order.

    Parameters
    ----------
    tsv_path
        Path to the TSV file with predictions.

    Returns
    -------
    tuple[list[str], list[float], bool]
        Two equally long lists containing the peptide sequences and their
        corresponding confidence scores (placeholders are empty string / NaN
        where no prediction is available for the scan), plus whether they were
        scattered to scan-index positions; ``False`` means flat TSV row order.

    Raises
    ------
    ValueError
        If distinct predictions share a scan index, making the Index->spectrum
        mapping ambiguous.
    """
    df = load_piprimenovo_predictions(tsv_path)
    if df is None or df.empty:
        return [], [], False

    scan_indices = _extract_scan_indices(df["label"])
    valid_indices = [idx for idx in scan_indices if idx >= 0]

    sequences = df["prediction"].fillna("").astype(str).tolist()
    scores = df["score"].astype(float).tolist()
    scores = [score if sequence.strip() else float("nan") for sequence, score in zip(sequences, scores, strict=True)]
    if not valid_indices:
        logger.info(f"Loaded {len(df)} predictions from {tsv_path} in TSV row order (no scan index to align on)")
        return sequences, scores, False

    max_scan = max(valid_indices)
    sequences_full: list[str] = [""] * (max_scan + 1)
    conf_full: list[float] = [float("nan")] * (max_scan + 1)

    seen: set[int] = set()
    n_collisions = 0
    for seq, conf, idx in zip(sequences, scores, scan_indices, strict=True):
        if idx in seen:
            n_collisions += 1
            continue

        seen.add(idx)
        sequences_full[idx] = seq
        conf_full[idx] = conf

    if n_collisions:
        raise ValueError(
            f"{tsv_path} contains {n_collisions} colliding scan index(es): only {len(seen)} unique "
            f"Index= values across {len(valid_indices)} predictions. Distinct spectra share the same "
            f"scan index, so the Index->spectrum mapping is ambiguous and predictions cannot be "
            f"realigned to the ground truth. Re-run PiPrimeNovo on the *_seqidx MGF (dense 0-based, "
            f"unique scan indices matching MGF file order) and re-score."
        )

    num_missing = sequences_full.count("")
    logger.info(
        f"Loaded {len(df)} predictions from {tsv_path}. "
        f"Inserted {num_missing} dummy sequence(s) for missing scans (total scans = {len(sequences_full)})."
    )

    return sequences_full, conf_full, True


def _load_piprimenovo_predictions_helper(pred_path: str) -> LoadedPredictions | None:
    """Load and transform PiPrimeNovo predictions into the common loader payload.

    Parameters
    ----------
    pred_path : str
        Path to the TSV file with predictions.

    Returns
    -------
    LoadedPredictions | None
        Parsed sequences, modifications and confidence scores, carrying the
        ``index_addressed`` flag observed while reading this particular file, or
        ``None`` when the file holds no usable predictions.
    """
    raw_sequences, conf_scores, index_addressed = process_piprimenovo_predictions(pred_path)
    if not raw_sequences:
        return None
    sequences, mods, mod_sites, _parse_failed = extract_aa_sequence_and_mod_details(raw_sequences, prediction=True)

    conf_tensor = None
    if conf_scores and len(conf_scores) == len(sequences):
        conf_tensor = torch.tensor(conf_scores, dtype=torch.float64)

    return LoadedPredictions(
        sequences=sequences,
        mods=mods,
        mod_sites=mod_sites,
        confidence=conf_tensor,
        index_addressed=index_addressed,
    )


def run(config: EvalRunConfig) -> None:
    """Execute the PiPrimeNovo evaluation workflow."""
    normalized_level = normalize_log_level(config.log_level)
    configure_logging(level=normalized_level)

    if config.export_tokenized_only:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".tsv",
            _load_piprimenovo_predictions_helper,
            accept_malformed_pyroglu=config.accept_malformed_pyroglu,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
        )
        return

    process_prediction_folder(
        config.pred_dir,
        config.mgf_dir,
        config.output,
        ".tsv",
        _load_piprimenovo_predictions_helper,
        accept_malformed_pyroglu=config.accept_malformed_pyroglu,
        hdf_dir=config.hdf_dir,
        reference_repair=config.reference_repair,
    )

    if config.export_tokenized_with_metrics:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".tsv",
            _load_piprimenovo_predictions_helper,
            accept_malformed_pyroglu=config.accept_malformed_pyroglu,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
        )
