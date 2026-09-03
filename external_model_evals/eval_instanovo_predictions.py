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
    LoadedPredictions,
    export_prediction_folder,
    extract_aa_sequence_and_mod_details,
    process_prediction_folder,
)

DEFAULT_MGF_DIR = "/fs/pool/pool-mann-borgwardt/alphanovo/casanovo/ninespecies/ninespecies_mgf/"
DEFAULT_INSTANOVO_COLUMN = "transformer_predictions"


def _extract_nterm_modifications(seq: str, ptm_map: dict) -> tuple[str, str]:
    """Extract N-terminal modifications from sequence."""
    nterm_prefix = ""

    for nterm_mod in ["[UNIMOD:1]", "[UNIMOD:5]", "[UNIMOD:385]"]:
        if seq.startswith(nterm_mod):
            nterm_prefix += ptm_map[nterm_mod]
            seq = seq[len(nterm_mod) :]

    return nterm_prefix, seq


def _process_unimod_modification(seq: str, i: int, ptm_map: dict) -> tuple[str, int, bool]:
    """Process a UNIMOD modification at position i.

    Returns
    -------
    tuple[str, int, bool]
        (processed_token, new_index, was_unknown) where was_unknown is True when
        the modification was not in ptm_map and was silently dropped.
    """
    closing_bracket = seq.find("]", i)

    if closing_bracket == -1:
        return seq[i], i + 1, False

    mod = seq[i : closing_bracket + 1]

    if mod in ptm_map:
        return ptm_map[mod], closing_bracket + 1, False

    logger.warning(f"Unknown modification: {mod} in sequence {seq}")
    return seq[i], i + 1, True


def _process_residue_modifications(seq: str, ptm_map: dict) -> tuple[str, int]:
    """Process residue modifications in the sequence.

    Returns
    -------
    tuple[str, int]
        (converted_sequence, n_unknown_mods) where n_unknown_mods counts
        modifications that were not in ptm_map and were silently dropped.
    """
    converted_seq = ""
    n_unknown_mods = 0
    i = 0

    while i < len(seq):
        if i < len(seq) - 10 and seq[i + 1 :].startswith("[UNIMOD:"):
            processed_mod, new_i, was_unknown = _process_unimod_modification(seq, i, ptm_map)
            converted_seq += processed_mod
            if was_unknown:
                n_unknown_mods += 1
            i = new_i
        else:
            converted_seq += seq[i]
            i += 1

    return converted_seq, n_unknown_mods


def _convert_single_sequence(seq: str, ptm_map: dict) -> tuple[str, int]:
    """Convert a single sequence from InstaNovo to Casanovo format.

    Returns
    -------
    tuple[str, int]
        (converted_sequence, n_unknown_mods) where n_unknown_mods counts
        modifications that were not in ptm_map and were silently dropped.
    """
    if not seq or pd.isna(seq):
        return "", 0

    nterm_prefix, seq = _extract_nterm_modifications(seq, ptm_map)

    converted_seq, n_unknown_mods = _process_residue_modifications(seq, ptm_map)

    return nterm_prefix + converted_seq, n_unknown_mods


def convert_instanovo_to_casanovo_format(
    sequences: list[str],
) -> tuple[list[str], dict[str, int]]:
    """Convert InstaNovo PTM format to the format expected by ModificationParser.

    Modifications not present in the built-in PTM map are silently dropped from
    the output sequence; the returned stats dict surfaces how many predictions
    were affected so callers can log or act on the information.

    Parameters
    ----------
    sequences : list[str]
        List of InstaNovo-formatted sequences

    Returns
    -------
    tuple[list[str], dict[str, int]]
        A pair of (converted_sequences, stats) where stats contains:
        - ``n_predictions_altered``: number of sequences that had at least one
          unknown modification dropped.
        - ``n_unknown_mod_occurrences``: total number of unknown-mod occurrences
          across all sequences.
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
    n_predictions_altered = 0
    n_unknown_mod_occurrences = 0

    for seq in sequences:
        converted_seq, n_unknown = _convert_single_sequence(seq, ptm_map)
        converted_sequences.append(converted_seq)
        if n_unknown > 0:
            n_predictions_altered += 1
            n_unknown_mod_occurrences += n_unknown

    stats = {
        "n_predictions_altered": n_predictions_altered,
        "n_unknown_mod_occurrences": n_unknown_mod_occurrences,
    }

    return converted_sequences, stats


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
    df = pd.read_csv(csv_path)
    if prediction_column not in df.columns:
        raise KeyError(
            f"Column '{prediction_column}' not found in {csv_path}; available columns: {df.columns.tolist()}"
        )
    return df[prediction_column].tolist()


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
        "token_log_probs",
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
    if all(
        item is None or (isinstance(item, float) and math.isnan(item)) or (isinstance(item, str) and not item.strip())
        for item in raw_token_log_probs
    ):
        return None

    if len(raw_token_log_probs) != num_sequences:
        logger.warning(f"Mismatch: {num_sequences} predictions vs {len(raw_token_log_probs)} token log probabilities")
        return None

    peptide_confidences = []
    for log_prob_item in raw_token_log_probs:
        confidence = _parse_token_confidence(log_prob_item)
        peptide_confidences.append(confidence)

    return torch.tensor(peptide_confidences, dtype=torch.float32)


PEPTIDE_LOG_PROB_COLUMNS = (
    "log_probs",
    "transformer_log_probs",
    "prediction_log_probability",
)
PEPTIDE_PROBABILITY_COLUMNS = ("score",)


def _coerce_scalar_column(csv_path: str, column: str) -> list[float] | None:
    """Read ``column`` from ``csv_path`` as a list of scalar floats.

    Returns ``None`` when the column is absent or contains any value that is not
    a plain scalar number (e.g. RNoVA's semicolon-delimited per-token ``score``
    strings, which are not a peptide-level confidence). Genuine empty/NaN cells
    are preserved as ``float('nan')`` so downstream masking still works.
    """
    df = pd.read_csv(csv_path)
    if column not in df.columns:
        return None

    values: list[float] = []
    for raw in df[column].tolist():
        if isinstance(raw, (int, float)):
            values.append(float(raw))
            continue
        if raw is None:
            values.append(float("nan"))
            continue
        try:
            values.append(float(str(raw).strip()))
        except (TypeError, ValueError):
            return None
    return values


def _confidence_from_peptide_log_prob(pred_path: str, num_sequences: int) -> torch.Tensor | None:
    """Confidence from a peptide-level summed log-probability column.

    InstaNovo and InstaNovo+ write a scalar ``log_probs`` per spectrum (the sum
    of the token log-probabilities). Exponentiating maps it to a probability in
    ``(0, 1]`` so the ``conf >= threshold`` gate (threshold 0) never drops a
    prediction while still providing a genuine ranking for the FDR/AUC curves.
    """
    for column in PEPTIDE_LOG_PROB_COLUMNS:
        values = _coerce_scalar_column(pred_path, column)
        if values is None:
            continue
        if len(values) != num_sequences:
            logger.warning(f"Mismatch: {num_sequences} predictions vs {len(values)} '{column}' values in {pred_path}")
            continue
        finite = [v for v in values if math.isfinite(v)]
        if finite and any(v > 0 for v in finite) and min(finite) >= 0.0 and max(finite) <= 1.0:
            return torch.tensor(values, dtype=torch.float32)
        confidences = [math.exp(min(v, 0.0)) if math.isfinite(v) else float("nan") for v in values]
        return torch.tensor(confidences, dtype=torch.float32)
    return None


def _confidence_from_peptide_probability(pred_path: str, num_sequences: int) -> torch.Tensor | None:
    """Confidence from a native scalar peptide-score column.

    ContraNovo and RefineNovo write a scalar ``score`` that can be used directly
    as confidence. ContraNovo subtracts one when the predicted peptide misses
    the precursor-mass tolerance, so valid scores may be negative. Non-scalar
    values are still rejected, which excludes RNoVA's per-token score strings.
    """
    for column in PEPTIDE_PROBABILITY_COLUMNS:
        values = _coerce_scalar_column(pred_path, column)
        if values is None:
            continue
        if len(values) != num_sequences:
            logger.warning(f"Mismatch: {num_sequences} predictions vs {len(values)} '{column}' values in {pred_path}")
            continue
        finite = [v for v in values if math.isfinite(v)]
        if not finite or min(finite) < -1.0 or max(finite) > 1.5:
            continue
        return torch.tensor(values, dtype=torch.float32)
    return None


def _calculate_peptide_confidence(pred_path: str, num_sequences: int) -> torch.Tensor | None:
    """Derive a per-peptide confidence from whatever score column the model wrote.

    Tries, in order: token-level log-probability lists (InstaNovo
    ``token_log_probs``), a peptide-level summed log-probability
    (``log_probs``), and a peptide-level probability (``score`` for ContraNovo /
    RefineNovo). Returns ``None`` when no usable score column is present (e.g.
    RNoVA's per-token ``score`` strings), in which case the caller still reports
    the unbatched precision/recall because those metrics fall back to counting
    every prediction when confidence is absent.
    """
    conf = _calculate_instanovo_confidence(pred_path, num_sequences)
    if conf is not None:
        return conf

    conf = _confidence_from_peptide_log_prob(pred_path, num_sequences)
    if conf is not None:
        return conf

    return _confidence_from_peptide_probability(pred_path, num_sequences)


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
        whichever score column the model wrote (token/peptide log-probabilities
        or a peptide probability), or None when no predictions can be loaded
        from the file. InstaNovo CSVs carry no scan index, so the payload always
        reports ``index_addressed=False``: the rows are flat CSV file order, and
        a shortfall against the MGF is a positional shift that must fail loudly
        rather than be right-padded.
    """
    raw_predictions = load_instanovo_predictions(pred_path, instanovo_column)
    if not raw_predictions:
        return None

    converted_predictions, ptm_stats = convert_instanovo_to_casanovo_format(raw_predictions)
    if ptm_stats["n_predictions_altered"] > 0:
        logger.warning(
            f"{pred_path}: {ptm_stats['n_predictions_altered']} predictions had unknown PTMs dropped"
            f" ({ptm_stats['n_unknown_mod_occurrences']} total occurrences)"
        )
    sequences, mods, mod_sites, parse_failed = extract_aa_sequence_and_mod_details(
        converted_predictions, preserve_prediction_nterm_mods=True
    )

    conf_tensor = _calculate_peptide_confidence(pred_path, len(sequences))
    if conf_tensor is not None:
        for i, failed in enumerate(parse_failed):
            if failed:
                conf_tensor[i] = float("nan")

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
        )
