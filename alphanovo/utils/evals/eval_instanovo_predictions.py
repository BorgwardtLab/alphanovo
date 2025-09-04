"""
Script to process InstaNovo predictions and calculate metrics.

This script processes InstaNovo peptide sequence predictions and calculates various metrics
including accuracy, precision, recall, F1 score, and more.
"""

import argparse
import ast
import math
from typing import Any

import pandas as pd
import torch
from loguru import logger

from alphanovo.utils.evals.external_model_helpers import (
    export_prediction_folder,
    extract_aa_sequence_and_mod_details,
    process_prediction_folder,
)


def _extract_nterm_modifications(seq: str, ptm_map: dict) -> tuple[str, str]:
    """Extract N-terminal modifications from sequence."""
    nterm_prefix = ""

    for nterm_mod in ["[UNIMOD:1]", "[UNIMOD:5]", "[UNIMOD:385]"]:
        if seq.startswith(nterm_mod):
            nterm_prefix += ptm_map[nterm_mod]
            seq = seq[len(nterm_mod) :]

    return nterm_prefix, seq


def _process_unimod_modification(seq: str, i: int, ptm_map: dict) -> tuple[str, int]:
    """Process a UNIMOD modification at position i."""
    closing_bracket = seq.find("]", i)

    if closing_bracket == -1:
        return seq[i], i + 1

    mod = seq[i : closing_bracket + 1]

    if mod in ptm_map:
        return ptm_map[mod], closing_bracket + 1

    logger.warning(f"Unknown modification: {mod} in sequence {seq}")
    return seq[i], i + 1


def _process_residue_modifications(seq: str, ptm_map: dict) -> str:
    """Process residue modifications in the sequence."""
    converted_seq = ""
    i = 0

    while i < len(seq):
        if i < len(seq) - 10 and seq[i + 1 :].startswith("[UNIMOD:"):
            processed_mod, new_i = _process_unimod_modification(seq, i, ptm_map)
            converted_seq += processed_mod
            i = new_i
        else:
            converted_seq += seq[i]
            i += 1

    return converted_seq


def _convert_single_sequence(seq: str, ptm_map: dict) -> str:
    """Convert a single sequence from InstaNovo to Casanovo format."""
    if not seq or pd.isna(seq):
        return ""

    nterm_prefix, seq = _extract_nterm_modifications(seq, ptm_map)

    converted_seq = _process_residue_modifications(seq, ptm_map)

    return nterm_prefix + converted_seq


def convert_instanovo_to_casanovo_format(sequences: list[str]) -> list[str]:
    """Convert InstaNovo PTM format to the format expected by ModificationParser.

    Parameters
    ----------
    sequences : list[str]
        List of InstaNovo-formatted sequences

    Returns
    -------
    list[str]
        List of sequences in the format expected by ModificationParser
    """
    ptm_map = {
        "C[UNIMOD:4]": "C+57.021",
        "M[UNIMOD:35]": "M+15.995",
        "N[UNIMOD:7]": "N+0.984",
        "Q[UNIMOD:7]": "Q+0.984",
        "[UNIMOD:1]": "+42.011",
        "[UNIMOD:5]": "+43.006",
        "[UNIMOD:385]": "-17.027",
        "S[UNIMOD:21]": "S+79.966",
        "T[UNIMOD:21]": "T+79.966",
        "Y[UNIMOD:21]": "Y+79.966",
    }

    converted_sequences = []
    for seq in sequences:
        converted_seq = _convert_single_sequence(seq, ptm_map)
        converted_sequences.append(converted_seq)

    return converted_sequences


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

    converted_predictions = convert_instanovo_to_casanovo_format(raw_predictions)
    sequences, mods, mod_sites = extract_aa_sequence_and_mod_details(converted_predictions)

    conf_tensor = _calculate_instanovo_confidence(pred_path, len(sequences))

    return sequences, mods, mod_sites, conf_tensor


def main() -> None:
    """Main entry point for InstaNovo prediction processing."""
    parser = argparse.ArgumentParser(description="Process InstaNovo prediction files and create metrics CSV")
    parser.add_argument("pred_dir", help="Directory containing InstaNovo prediction CSV files")
    parser.add_argument(
        "--mgf_dir",
        default="/fs/pool/pool-mann-borgwardt/alphanovo/casanovo/ninespecies/ninespecies_mgf/",
        help="Directory containing ground truth MGF files",
    )
    parser.add_argument("--output", help="Output CSV file path", required=True)
    parser.add_argument(
        "--instanovo_column",
        default="transformer_predictions",
        help="Column name for InstaNovo predictions",
    )
    parser.add_argument(
        "--export-tokenized-only",
        action="store_true",
        help="Only export tokenized predictions, skip metrics calculation",
    )
    parser.add_argument(
        "--export-tokenized-with-metrics",
        action="store_true",
        help="Export tokenized predictions in addition to metrics calculation",
    )
    parser.add_argument(
        "--output-tokenized",
        help="Output path for tokenized predictions CSV (required if --export-tokenized-only or --export-tokenized-with-metrics is used)",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO)",
    )

    args = parser.parse_args()

    if (args.export_tokenized_only or args.export_tokenized_with_metrics) and not args.output_tokenized:
        parser.error("--output-tokenized is required when using export options")

    def load_predictions_func(pred_path: str) -> tuple[list[str], list[str], list[str], torch.Tensor | None] | None:
        return _load_instanovo_predictions_helper(pred_path, args.instanovo_column)

    if args.export_tokenized_only:
        export_prediction_folder(
            args.pred_dir,
            args.mgf_dir,
            args.output_tokenized,
            ".csv",
            load_predictions_func,
        )
        return

    process_prediction_folder(
        args.pred_dir,
        args.mgf_dir,
        args.output,
        ".csv",
        load_predictions_func,
    )

    if args.export_tokenized_with_metrics:
        export_prediction_folder(
            args.pred_dir,
            args.mgf_dir,
            args.output_tokenized,
            ".csv",
            load_predictions_func,
        )


if __name__ == "__main__":
    main()
