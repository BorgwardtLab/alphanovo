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
from loguru import logger

from alphanovo.utils.logging import configure_logging
from external_model_evals._common import (
    EvalRunConfig,
    normalize_log_level,
)
from external_model_evals.external_model_helpers import (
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
    """
    try:
        df = pd.read_csv(csv_path)
        if prediction_column not in df.columns:
            logger.error(f"Error: Column '{prediction_column}' not found in {csv_path}")
            logger.debug(f"Available columns: {df.columns.tolist()}")
            return []
        return df[prediction_column].tolist()
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error loading InstaNovo file {csv_path}: {e}")
        return []


def _try_load_column(csv_path: str, column: str) -> list | None:
    """Try to load a specific column from CSV file."""
    try:
        df = pd.read_csv(csv_path)

        if column not in df.columns:
            logger.warning(f"Column '{column}' not found in {csv_path}")
            return None

        return df[column].tolist()

    except Exception as e:  # noqa: BLE001
        logger.error(f"Error loading column {column} from {csv_path}: {e}")
        return None


def load_instanovo_token_log_probs(csv_path: str) -> list[Any]:
    """Load token log probabilities from InstaNovo csv file.

    Parameters
    ----------
    csv_path : str
        Path to csv file with predictions

    Returns
    -------
    list
        List of token log probability values. Returns empty list on error or if column not found.
    """
    candidate_columns = [
        "transformer_token_log_probabilities",
        "token_log_probabilities",
    ]

    for column in candidate_columns:
        result = _try_load_column(csv_path, column)
        if result is not None:
            return result

    logger.warning(
        f"No token log probability column found or successfully read in {csv_path} from candidates: {candidate_columns}"
    )
    return []


def _parse_string_log_probs(log_prob_str: str) -> float:
    """Parse string representation of log probabilities."""
    try:
        token_probs = ast.literal_eval(log_prob_str)

        if not isinstance(token_probs, list) or not token_probs:
            return float("-inf")

        numeric_log_probs = [p for p in token_probs if isinstance(p, (int, float)) and not math.isnan(p)]

        if not numeric_log_probs:
            return float("-inf")

        return sum(numeric_log_probs)

    except (ValueError, SyntaxError):
        logger.debug(f"Could not parse token_log_prob_item: {log_prob_str}")
        return float("-inf")


def _parse_token_confidence(log_prob_item: Any) -> float:
    """Parse a single token log probability item into a confidence score."""
    sum_log_probs = float("-inf")

    if isinstance(log_prob_item, str) and log_prob_item.startswith("["):
        sum_log_probs = _parse_string_log_probs(log_prob_item)

    elif isinstance(log_prob_item, float) and math.isnan(log_prob_item):
        sum_log_probs = float("-inf")

    elif isinstance(log_prob_item, (int, float)):
        sum_log_probs = float(log_prob_item)

    return math.exp(sum_log_probs)


def _calculate_instanovo_confidence(pred_path: str, num_sequences: int) -> torch.Tensor | None:
    """Calculate confidence scores from InstaNovo token log probabilities."""
    raw_token_log_probs = load_instanovo_token_log_probs(pred_path)

    if not raw_token_log_probs:
        return None

    if len(raw_token_log_probs) != num_sequences:
        logger.warning(f"Mismatch: {num_sequences} predictions vs {len(raw_token_log_probs)} token log probabilities")
        return None

    peptide_confidences = []
    for log_prob_item in raw_token_log_probs:
        confidence = _parse_token_confidence(log_prob_item)
        peptide_confidences.append(confidence)

    return torch.tensor(peptide_confidences, dtype=torch.float32)


def _load_instanovo_predictions_helper(
    pred_path: str, instanovo_column: str
) -> tuple[list[str], list[str], list[str], torch.Tensor | None] | None:
    """Load and process InstaNovo predictions."""
    raw_predictions = load_instanovo_predictions(pred_path, instanovo_column)
    if not raw_predictions:
        return None

    sequences, mods, mod_sites = extract_aa_sequence_and_mod_details(raw_predictions, source=pred_path)

    conf_tensor = _calculate_instanovo_confidence(pred_path, len(sequences))

    return sequences, mods, mod_sites, conf_tensor


def run(config: EvalRunConfig, instanovo_column: str = DEFAULT_INSTANOVO_COLUMN) -> None:
    """Execute the InstaNovo evaluation workflow."""
    normalized_level = normalize_log_level(config.log_level)
    configure_logging(level=normalized_level)

    def load_predictions_func(pred_path: str) -> tuple[list[str], list[str], list[str], torch.Tensor | None] | None:
        return _load_instanovo_predictions_helper(pred_path, instanovo_column)

    if config.export_tokenized_only:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".csv",
            load_predictions_func,
        )
        return

    process_prediction_folder(
        config.pred_dir,
        config.mgf_dir,
        config.output,
        ".csv",
        load_predictions_func,
    )

    if config.export_tokenized_with_metrics:
        export_prediction_folder(
            config.pred_dir,
            config.mgf_dir,
            config.output_tokenized,
            ".csv",
            load_predictions_func,
        )
