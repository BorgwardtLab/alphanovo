"""Export InferenceOutput to Winnow-compatible CSV format."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import torch
from loguru import logger

from alphanovo.model.outputs import InferenceOutput
from alphanovo.tokenizers import Alphabet

_DEFAULT_LOG_PROB = -10.0
_DEFAULT_CONFIDENCE = 0.0
_WINNOW_GROUP_NAME = "alphanovo"


def _conf_to_log_prob(conf: float) -> float:
    """Convert confidence score to log probability.

    Parameters
    ----------
    conf : float
        Confidence score (probability in [0, 1]).

    Returns
    -------
    float
        Log probability, or default value if confidence is non-positive.
    """
    if conf <= 0:
        logger.warning(f"Non-positive confidence {conf}, using default log_prob={_DEFAULT_LOG_PROB}")
        return _DEFAULT_LOG_PROB
    return math.log(conf)


def _build_beam_columns(
    predictions: torch.Tensor,
    confs: torch.Tensor | None,
    alphabet: Alphabet,
) -> dict[str, Any]:
    """Build beam-related columns for a single spectrum.

    Parameters
    ----------
    predictions : torch.Tensor
        Predictions tensor of shape (num_beams, seq_len).
    confs : torch.Tensor | None
        Confidence scores of shape (num_beams,), or None.
    alphabet : Alphabet
        Alphabet for decoding tokens.

    Returns
    -------
    dict[str, Any]
        Dictionary containing top prediction columns and per-beam columns.
    """
    row: dict[str, Any] = {}
    num_beams = predictions.shape[0]

    # Top prediction (beam 0)
    top_seq = alphabet.decode(predictions[0], remove_special_tokens=True, remove_modifications=True)
    top_conf = float(confs[0].item()) if confs is not None else _DEFAULT_CONFIDENCE
    top_log_prob = _conf_to_log_prob(top_conf)

    row["preds"] = top_seq
    row["confidence"] = top_conf
    row["log_probs"] = top_log_prob

    # InstaNovo compatibility columns
    row["instanovo_predictions"] = str(list(top_seq))
    row["instanovo_prediction_log_probability"] = top_log_prob
    row["preds_tokenised"] = ", ".join(list(top_seq))

    # Per-beam columns (1-indexed for Winnow compatibility)
    for beam_idx in range(num_beams):
        if beam_idx == 0:
            beam_seq, beam_conf, beam_log_prob = top_seq, top_conf, top_log_prob
        else:
            beam_seq = alphabet.decode(
                predictions[beam_idx],
                remove_special_tokens=True,
                remove_modifications=True,
            )
            beam_conf = float(confs[beam_idx].item()) if confs is not None else _DEFAULT_CONFIDENCE
            beam_log_prob = _conf_to_log_prob(beam_conf)

        col_suffix = beam_idx + 1
        row[f"preds_beam_{col_suffix}"] = beam_seq
        row[f"log_probs_beam_{col_suffix}"] = beam_log_prob
        row[f"token_log_probs_beam_{col_suffix}"] = ""  # required by Winnow schema

    return row


def inference_output_to_winnow_df(
    output: InferenceOutput,
    alphabet: Alphabet,
    spectrum_id_mapping: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Convert inference outputs to Winnow-compatible format.

    This function exports beam search results in the format expected by
    Winnow's InstaNovoDatasetLoader, with separate columns for each
    beam candidate.

    Parameters
    ----------
    output : InferenceOutput
        Inference output containing predictions, confidence scores, and metadata.
    alphabet : Alphabet
        Alphabet instance for decoding token IDs to sequences.
    spectrum_id_mapping : dict[int, str], optional
        Mapping from spec_idx to spectrum_id string (format: "source_file:scan").
        If None, spectrum_id will be generated as "spectrum:{spec_idx}".

    Returns
    -------
    pd.DataFrame
        DataFrame with Winnow-compatible columns.
    """
    if output.prediction is None:
        raise ValueError("prediction is required for Winnow export")
    if output.precursors is None:
        raise ValueError("precursors are required for Winnow export")

    batch_size = output.prediction.shape[0]
    is_beam_search = output.prediction.dim() == 3

    beam_margins: list[float] | None = output.beam_margin.tolist() if output.beam_margin is not None else None
    beam_entropies: list[float] | None = output.beam_entropy.tolist() if output.beam_entropy is not None else None
    spec_indices: list[int] | None = output.spec_idx.tolist() if output.spec_idx is not None else None

    rows = []
    for i in range(batch_size):
        if is_beam_search:
            predictions_i = output.prediction[i]
            confs_i = output.conf[i] if output.conf is not None else None
        else:
            predictions_i = output.prediction[i].unsqueeze(0)
            confs_i = output.conf[i].unsqueeze(0) if output.conf is not None else None

        precursor_mz = float(output.precursors[i, 2].item())
        precursor_charge = int(output.precursors[i, 1].item())

        beam_columns = _build_beam_columns(predictions_i, confs_i, alphabet)

        theoretical_mz = alphabet.get_sequence_mass(predictions_i[0], precursor_charge)
        if theoretical_mz > 0:
            delta_mass_ppm = (precursor_mz - theoretical_mz) / theoretical_mz * 1e6
        else:
            delta_mass_ppm = float("nan")

        spec_idx = spec_indices[i] if spec_indices is not None else i
        if spectrum_id_mapping and spec_idx in spectrum_id_mapping:
            spectrum_id = spectrum_id_mapping[spec_idx]
        else:
            spectrum_id = f"spectrum:{spec_idx}"

        row: dict[str, Any] = {
            "spectrum_id": spectrum_id,
            "prediction_id": i,
            "precursor_mz": precursor_mz,
            "precursor_charge": precursor_charge,
            **beam_columns,
            "group": _WINNOW_GROUP_NAME,
            "delta_mass_ppm": delta_mass_ppm,
        }

        if beam_margins is not None:
            row["margin"] = beam_margins[i]
        if beam_entropies is not None:
            row["entropy"] = beam_entropies[i]

        rows.append(row)

    return pd.DataFrame(rows)
