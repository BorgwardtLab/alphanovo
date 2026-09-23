"""
Script to process InstaNovo predictions and calculate metrics.

This script processes InstaNovo peptide sequence predictions and calculates various metrics
including accuracy, precision, recall, F1 score, and more.
"""

import ast
import math
from typing import Any

import pandas as pd
import torch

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

DEFAULT_MGF_DIR = "/fs/pool/pool-mann-borgwardt/alphanovo/casanovo/ninespecies/ninespecies_mgf/"
DEFAULT_INSTANOVO_COLUMN = "transformer_predictions"


def load_instanovo_predictions(csv_path: str, prediction_column: str) -> list[str]:
    """Load peptide sequences from InstaNovo csv file.

    Parameters
    ----------
    csv_path : str
        Path to csv file with predictions
    prediction_column : str
        Column name containing the predictions

    Returns
    -------
    list[str]
        List of peptide sequences

    Raises
    ------
    KeyError
        If ``prediction_column`` is absent from the CSV. A mis-specified column
        must fail loudly rather than yield empty (and therefore invisible)
        InstaNovo metrics.
    """
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=["", "null"])
    if prediction_column not in df.columns:
        raise KeyError(
            f"Column '{prediction_column}' not found in {csv_path}; available columns: {df.columns.tolist()}"
        )
    return df[prediction_column].fillna("").astype(str).tolist()


TOKEN_LOG_PROB_COLUMNS = (
    "transformer_token_log_probabilities",
    "token_log_probabilities",
    "token_log_probs",
)
PEPTIDE_LOG_PROB_COLUMNS = (
    "log_probs",
    "transformer_log_probs",
    "prediction_log_probability",
)
NATIVE_SCORE_COLUMNS = ("score",)


def load_instanovo_token_log_probs(csv_path: str) -> list[Any]:
    """Read the first native token-score column; missing columns return []."""
    df = pd.read_csv(csv_path)
    for column in TOKEN_LOG_PROB_COLUMNS:
        if column in df:
            return df[column].tolist()
    return []


def _missing_score(raw: Any) -> bool:
    return raw is None or (isinstance(raw, str) and not raw.strip()) or (isinstance(raw, float) and math.isnan(raw))


def _scalar_score(raw: Any) -> float:
    """Parse a native ranking score, retaining negative infinity as bottom rank."""
    if isinstance(raw, bool):
        raise ValueError(f"Invalid peptide confidence: {raw!r}")  # noqa: TRY004 - malformed confidence data share one public error contract
    try:
        value = float(raw)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid peptide confidence: {raw!r}") from error
    if math.isnan(value) or value == math.inf:
        raise ValueError(f"Invalid peptide confidence: {raw!r}")
    return value


def _parse_token_confidence(raw: Any) -> float:
    """Sum token log probabilities without exponentiation or dropping bad tokens."""
    if _missing_score(raw):
        return math.nan
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw.strip())
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"Malformed token log probabilities: {raw!r}") from error
    if isinstance(raw, (list, tuple)):
        if not raw:
            return math.nan
        values = [_scalar_score(value) for value in raw]
        if any(value > 0 for value in values):
            raise ValueError(f"Positive token log probability: {raw!r}")
        return -math.inf if -math.inf in values else math.fsum(values)
    value = _scalar_score(raw)
    if value > 0:
        raise ValueError(f"Positive token log probability: {raw!r}")
    return value


def _calculate_peptide_confidence(  # noqa: C901, PLR0912 - preserve native score precedence and error semantics
    pred_path: str, num_sequences: int, *, emitted: list[bool] | None = None
) -> torch.Tensor | None:
    """Read native ranking scores with per-row token-to-scalar log fallback.

    Log probabilities stay on the native log scale in float64, preserving ranks
    even for very unlikely peptides. No probability-range inference or clipping
    is performed: a native scalar column is an uncalibrated ranking, not a
    declared probability. Blank token cells (including empty lists) may fall
    through to scalar log columns, but malformed populated cells fail loudly.
    A native ``score`` column is used only when the export has no populated log
    scores: mixing arbitrary score units and log units across rows is invalid.
    NaN denotes missing confidence, never an invented low-probability prediction.
    """
    df = pd.read_csv(pred_path)
    if len(df) != num_sequences:
        raise ValueError(f"Prediction/confidence row count differs in {pred_path}")
    if emitted is not None and len(emitted) != num_sequences:
        raise ValueError(f"Prediction/confidence row count differs in {pred_path}")
    log_columns = [column for column in (*TOKEN_LOG_PROB_COLUMNS, *PEPTIDE_LOG_PROB_COLUMNS) if column in df]
    score_columns = [column for column in NATIVE_SCORE_COLUMNS if column in df]
    if not log_columns and not score_columns:
        return None
    scores: list[float] = []
    for row_index, row in df.iterrows():
        if emitted is not None and not emitted[row_index]:
            scores.append(math.nan)
            continue
        value = math.nan
        for column in log_columns:
            raw = row[column]
            if _missing_score(raw):
                continue
            try:
                value = _parse_token_confidence(raw) if column in TOKEN_LOG_PROB_COLUMNS else _scalar_score(raw)
            except ValueError as error:
                raise ValueError(f"{pred_path}, row {row_index}, column {column}: {error}") from error
            if not math.isnan(value):
                break
        scores.append(value)
    if any(not math.isnan(value) for value in scores):
        if any(
            math.isnan(value)
            and (emitted is None or emitted[index])
            and any(not _missing_score(df.iloc[index][column]) for column in score_columns)
            for index, value in enumerate(scores)
        ):
            raise ValueError(f"Cannot mix native score and log-score units across rows in {pred_path}")
    else:
        for index, row in df.iterrows():
            if emitted is not None and not emitted[index]:
                continue
            for column in score_columns:
                if not _missing_score(row[column]):
                    try:
                        scores[index] = _scalar_score(row[column])
                    except ValueError as error:
                        raise ValueError(f"{pred_path}, row {index}, column {column}: {error}") from error
                    break
    return torch.tensor(scores, dtype=torch.float64)


def _load_instanovo_predictions_helper(pred_path: str, instanovo_column: str) -> LoadedPredictions | None:
    """Load and process InstaNovo predictions from a CSV file.

    Parameters
    ----------
    pred_path : str
        Path to the InstaNovo prediction CSV file.
    instanovo_column : str
        Name of the column containing the InstaNovo sequence predictions.

    Returns
    -------
    LoadedPredictions | None
        Parsed amino-acid sequences, the modification details from the
        Casanovo-format parse, and per-peptide confidence scores derived from
        whichever score column the model wrote (token/peptide log ranks or native
        scalar ranks), or None when no predictions can be loaded
        from the file. InstaNovo CSVs carry no scan index, so the payload always
        reports ``index_addressed=False``: the rows are flat CSV file order, and
        a shortfall against the MGF is a positional shift that must fail loudly
        rather than be right-padded.
    """
    raw_predictions = load_instanovo_predictions(pred_path, instanovo_column)
    if not raw_predictions:
        return None

    sequences, mods, mod_sites, _parse_failed = extract_aa_sequence_and_mod_details(raw_predictions, prediction=True)

    conf_tensor = _calculate_peptide_confidence(
        pred_path, len(sequences), emitted=[bool(raw.strip()) for raw in raw_predictions]
    )

    return LoadedPredictions(
        sequences=sequences,
        mods=mods,
        mod_sites=mod_sites,
        confidence=conf_tensor,
        index_addressed=False,
    )


def run(config: EvalRunConfig, instanovo_column: str = DEFAULT_INSTANOVO_COLUMN) -> None:
    """Execute the InstaNovo evaluation workflow."""
    normalized_level = normalize_log_level(config.log_level)
    configure_logging(level=normalized_level)

    def load_predictions_func(pred_path: str) -> LoadedPredictions | None:
        return _load_instanovo_predictions_helper(pred_path, instanovo_column)

    if config.export_tokenized_only:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".csv",
            load_predictions_func,
            accept_malformed_pyroglu=config.accept_malformed_pyroglu,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
        )
        return

    process_prediction_folder(
        config.pred_dir,
        config.mgf_dir,
        config.output,
        ".csv",
        load_predictions_func,
        accept_malformed_pyroglu=config.accept_malformed_pyroglu,
        hdf_dir=config.hdf_dir,
        reference_repair=config.reference_repair,
    )

    if config.export_tokenized_with_metrics:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".csv",
            load_predictions_func,
            accept_malformed_pyroglu=config.accept_malformed_pyroglu,
            hdf_dir=config.hdf_dir,
            reference_repair=config.reference_repair,
        )
