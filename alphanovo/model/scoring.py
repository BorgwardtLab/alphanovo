"""Scoring functions for peptide predictions.

This module provides Casanovo-style scoring functions that adjust peptide
and amino acid scores based on precursor m/z matching.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from alphanovo.tokenizers import Alphabet


def calculate_aa_and_peptide_scores(
    aa_scores: np.ndarray,
    *,
    fits_precursor_mz: bool,
) -> tuple[np.ndarray, float]:
    """
    Calculate amino acid and peptide-level confidence scores.

    This follows Casanovo's scoring approach:
    1. Peptide score is the mean of raw amino acid scores
    2. Amino acid scores are smoothed with the peptide score: (aa + peptide) / 2
    3. If peptide doesn't fit precursor m/z, apply -1 penalty to peptide score

    Parameters
    ----------
    aa_scores : np.ndarray of shape (seq_len,)
        Raw amino acid confidence scores.
    fits_precursor_mz : bool
        Whether the peptide matches the precursor m/z within tolerance.

    Returns
    -------
    aa_scores : np.ndarray
        Smoothed amino acid scores.
    peptide_score : float
        Overall peptide confidence score.
    """
    dtype = aa_scores.dtype if np.issubdtype(aa_scores.dtype, np.floating) else np.float64
    peptide_score = np.asarray(np.mean(aa_scores), dtype=dtype)

    # Smooth amino acid scores with peptide score
    aa_scores = (aa_scores + peptide_score) / 2

    # Apply penalty if peptide doesn't match precursor
    if not fits_precursor_mz:
        peptide_score = peptide_score - np.asarray(1, dtype=dtype)

    return aa_scores, float(peptide_score)


def check_precursor_match(
    tokens: torch.Tensor,
    precursor: torch.Tensor,
    alphabet: Alphabet,
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
) -> bool:
    """
    Check if a peptide sequence matches the precursor m/z within tolerance.

    Parameters
    ----------
    tokens : torch.Tensor of shape (seq_len,)
        Token sequence representing the peptide.
    precursor : torch.Tensor of shape (3,)
        Precursor information: [mass, charge, m/z].
    alphabet : Alphabet
        Tokenizer for mass calculations.
    precursor_mass_tol : float
        Precursor mass tolerance in ppm.
    isotope_error_range : tuple[int, int]
        Range of isotope errors to consider (min, max).

    Returns
    -------
    bool
        True if peptide matches precursor m/z within tolerance.
    """
    charge = precursor[1]
    precursor_mz = precursor[2]

    # Calculate peptide m/z
    calc_mz = alphabet.calc_mass_batch_from_tokens(tokens.unsqueeze(0), charge.unsqueeze(0))[0]

    # Check against all isotope errors
    for isotope in range(isotope_error_range[0], isotope_error_range[1] + 1):
        target_mz = precursor_mz - isotope * 1.00335 / charge
        delta_mass_ppm = abs(((calc_mz - target_mz) / precursor_mz) * 1e6)

        if delta_mass_ppm < precursor_mass_tol:
            return True

    return False


def extract_aa_scores_from_logits(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Extract per-amino-acid confidence scores from model logits.

    Parameters
    ----------
    logits : torch.Tensor of shape (seq_len, vocab_size)
        Raw model logits for each position.
    tokens : torch.Tensor of shape (seq_len,)
        Generated token IDs.
    temperature : float, optional
        Temperature for softmax. Default is 1.0.

    Returns
    -------
    np.ndarray of shape (seq_len,)
        Confidence scores for each amino acid in the sequence.
    """
    # Apply temperature and softmax
    probs = torch.softmax(logits / temperature, dim=-1)

    # Extract probabilities for the actual generated tokens
    return probs[range(len(tokens)), tokens].cpu().numpy()


def validate_peptide_sequence(  # noqa: PLR0913
    tokens: torch.Tensor,
    alphabet: Alphabet,
    n_term_indices: torch.Tensor,
    min_length: int,
    padding_idx: int,
    eos_idx: int,
) -> tuple[bool, str]:
    """
    Validate a peptide sequence against structural constraints.

    Parameters
    ----------
    tokens : torch.Tensor of shape (seq_len,)
        Token sequence to validate.
    alphabet : Alphabet
        Tokenizer for decoding.
    n_term_indices : torch.Tensor
        Indices of N-terminal modification tokens.
    min_length : int
        Minimum allowed peptide length.
    padding_idx : int
        Padding token index.
    eos_idx : int
        End-of-sequence token index.

    Returns
    -------
    is_valid : bool
        Whether the sequence is valid.
    error_msg : str
        Error message if invalid, empty string if valid.
    """
    # Remove padding and special tokens
    valid_tokens = tokens[(tokens != padding_idx) & (tokens != eos_idx)]

    # Check minimum length
    if len(valid_tokens) < min_length:
        return False, f"Sequence too short: {len(valid_tokens)} < {min_length}"

    # Check for multiple consecutive N-terminal modifications
    n_term_mask = torch.isin(valid_tokens, n_term_indices)
    if len(valid_tokens) > 1:
        for i in range(len(valid_tokens) - 1):
            if n_term_mask[i] and n_term_mask[i + 1]:
                return False, "Multiple consecutive N-terminal modifications"

    # Check for internal N-terminal modifications
    # N-term should only appear at the start
    if len(valid_tokens) > 1 and n_term_mask[1:].any():
        # Find positions of internal N-terms
        internal_positions = torch.where(n_term_mask[1:])[0] + 1
        return False, f"Internal N-terminal modifications at positions {internal_positions.tolist()}"

    return True, ""


def calculate_peptide_mass(
    tokens: torch.Tensor,
    charge: torch.Tensor,
    alphabet: Alphabet,
) -> float:
    """
    Calculate the m/z value for a peptide sequence.

    Parameters
    ----------
    tokens : torch.Tensor of shape (seq_len,)
        Token sequence representing the peptide.
    charge : torch.Tensor or float
        Precursor charge state.
    alphabet : Alphabet
        Tokenizer for mass calculations.

    Returns
    -------
    float
        Calculated m/z value.
    """
    if not isinstance(charge, torch.Tensor):
        charge = torch.tensor([charge], dtype=torch.long, device=tokens.device)
    elif charge.dim() == 0:
        charge = charge.unsqueeze(0)

    mz = alphabet.calc_mass_batch_from_tokens(tokens.unsqueeze(0), charge)[0]

    return float(mz.item())


def calculate_mass_error_ppm(
    predicted_mz: float,
    target_mz: float,
) -> float:
    """
    Calculate mass error in parts per million (ppm).

    Parameters
    ----------
    predicted_mz : float
        Predicted m/z value.
    target_mz : float
        Target m/z value.

    Returns
    -------
    float
        Mass error in ppm.
    """
    return abs((predicted_mz - target_mz) / target_mz) * 1e6


def beam_decode_output_to_peptides(  # noqa: PLR0913 # Too many arguments
    gen_ids: torch.Tensor,
    scores: torch.Tensor | None,
    precursors: torch.Tensor,
    alphabet: Alphabet,
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
) -> list[list[dict]]:
    """
    Convert beam search outputs to peptide predictions with scores.

    Parameters
    ----------
    gen_ids : torch.Tensor of shape (batch_size, num_beams, seq_len)
        Generated token IDs from beam search.
    scores : torch.Tensor or None
        Sequence scores from beam search (if available).
    precursors : torch.Tensor of shape (batch_size, 3)
        Precursor information for each spectrum.
    alphabet : Alphabet
        Tokenizer for decoding.
    precursor_mass_tol : float
        Precursor mass tolerance in ppm.
    isotope_error_range : tuple[int, int]
        Range of isotope errors to consider.

    Returns
    -------
    list[list[dict]]
        For each spectrum, a list of peptide predictions, each containing:
        - 'sequence': decoded peptide string
        - 'tokens': token tensor
        - 'score': confidence score
        - 'matches_precursor': whether it matches precursor m/z
    """
    batch_size, num_beams, seq_len = gen_ids.shape
    predictions = []

    for batch_idx in range(batch_size):
        spectrum_predictions = []

        for beam_idx in range(num_beams):
            tokens = gen_ids[batch_idx, beam_idx]

            # Remove padding and decode
            valid_tokens = tokens[tokens != alphabet.padding_idx]
            sequence = "".join(alphabet.detokenize(valid_tokens.unsqueeze(0)))

            # Check precursor match
            matches_precursor = check_precursor_match(
                valid_tokens,
                precursors[batch_idx],
                alphabet,
                precursor_mass_tol,
                isotope_error_range,
            )

            # Get score if available
            score = float(scores[batch_idx, beam_idx]) if scores is not None else 0.0

            spectrum_predictions.append(
                {
                    "sequence": sequence,
                    "tokens": valid_tokens,
                    "score": score,
                    "matches_precursor": matches_precursor,
                }
            )

        predictions.append(spectrum_predictions)

    return predictions
