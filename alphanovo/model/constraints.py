"""Custom generation constraints for peptide sequencing.

This module provides HuggingFace-compatible LogitsProcessors that implement
Casanovo-style constraints for peptide de novo sequencing, including:
- Precursor mass/m/z tolerance checking
- N-terminal modification validation
- Minimum peptide length enforcement
- Mean logits beam scoring

Note: Constraints are enforced through LogitsProcessors (which mask invalid tokens
by setting their scores to -inf) rather than StoppingCriteria. This approach is
more efficient as it prevents invalid sequences from being explored in the first place.
"""

import torch
from alphabase.constants.atom import MASS_ISOTOPE
from transformers import LogitsProcessor

from alphanovo.tokenizers import Alphabet


class PrecursorMassLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """
    Constrains generation by setting logits to -inf for tokens that would
    cause the peptide mass to exceed the precursor m/z tolerance.

    This processor checks during each generation step whether adding each
    possible amino acid would exceed the precursor mass tolerance (accounting
    for isotope errors and negative mass amino acids).

    Parameters
    ----------
    precursors : torch.Tensor of shape (batch_size, 3)
        Precursor information: [mass, charge, m/z] for each spectrum.
    alphabet : Alphabet
        The tokenizer/alphabet for mass calculations.
    precursor_mass_tol : float
        Precursor mass tolerance in ppm.
    isotope_error_range : tuple[int, int]
        Range of isotope errors to consider (min, max).
    eos_token_id : int
        End-of-sequence token ID (never masked).
    """

    def __init__(  # Too many arguments
        self,
        precursors: torch.Tensor,
        alphabet: Alphabet,
        precursor_mass_tol: float,
        isotope_error_range: tuple[int, int],
        eos_token_id: int,
    ) -> None:
        self.precursors = precursors
        self.alphabet = alphabet
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.eos_token_id = eos_token_id

        # Precompute minimum mass correction
        self.min_mass_correction = sum(self.alphabet.masses[aa] for aa in self.alphabet.aa_neg_mass[1:])

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """
        Modify scores to -inf for amino acids that would exceed the precursor mass tolerance.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token.

        Returns
        -------
        torch.Tensor
            Modified scores with invalid tokens masked to -inf.
        """
        device = scores.device
        base_batch_size = self.precursors.shape[0]
        batch_size_times_beams = input_ids.shape[0]
        num_beams = batch_size_times_beams // base_batch_size

        precursors_expanded = self.precursors.repeat_interleave(num_beams, dim=0).to(device)
        precursor_charges = precursors_expanded[:, 1]
        precursor_mzs = precursors_expanded[:, 2]

        current_mzs = self.alphabet.calc_mass_batch_from_tokens(input_ids, precursor_charges)
        float_dtype = current_mzs.dtype

        precursor_charges = precursor_charges.to(dtype=float_dtype)
        precursor_mzs = precursor_mzs.to(dtype=float_dtype)

        token_masses = self.alphabet.token_masses.to(device=device, dtype=current_mzs.dtype)
        min_mass_increase = token_masses + self.min_mass_correction

        # Hypothetical m/z if we were to add each token next (broadcasted over beams and vocab).
        hypothetical_mz = current_mzs[:, None] + min_mass_increase.unsqueeze(0) / precursor_charges[:, None]

        isotope_errors = torch.arange(
            self.isotope_error_range[0],
            self.isotope_error_range[1] + 1,
            device=device,
            dtype=current_mzs.dtype,
        )

        isotope_mass = torch.tensor(float(MASS_ISOTOPE), device=device, dtype=current_mzs.dtype)
        target_mz = precursor_mzs[:, None] - isotope_errors[None, :] * (isotope_mass / precursor_charges[:, None])

        delta_mass_ppm = (hypothetical_mz[:, None, :] - target_mz[:, :, None]) / precursor_mzs[:, None, None] * 1e6

        mask = (delta_mass_ppm > self.precursor_mass_tol).all(dim=1)
        mask[:, self.eos_token_id] = False
        scores.masked_fill_(mask, float("-inf"))

        return scores


class PadTokenLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """Prevent generation of the padding token."""

    def __init__(self, pad_token_id: int, eos_token_id: int) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        seen_eos = input_ids.eq(self.eos_token_id).any(dim=-1)
        scores[~seen_eos, self.pad_token_id] = float("-inf")
        return scores


class NTerminalModificationLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """
    Prevents invalid N-terminal modifications during generation.

    Rules:
    1. No multiple consecutive N-terminal modifications
    2. N-terminal modifications only at the beginning of the sequence

    Parameters
    ----------
    n_term_indices : torch.Tensor
        Indices of N-terminal modification tokens.
    bos_token_id : int
        Beginning-of-sequence token ID.
    """

    def __init__(self, n_term_indices: torch.Tensor, bos_token_id: int) -> None:
        self.possible_n_term_mod_tokens = n_term_indices
        self.bos_token_id = bos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """
        Mask out invalid N-terminal modification tokens.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token.

        Returns
        -------
        torch.Tensor
            Modified scores with invalid N-term tokens masked to -inf.
        """
        device = scores.device
        self.possible_n_term_mod_tokens = self.possible_n_term_mod_tokens.to(device)

        for seq_idx in range(input_ids.shape[0]):
            seq = input_ids[seq_idx]
            seq_len = seq.shape[0]

            # If we already have tokens beyond the start
            if seq_len > 1:
                last_token = seq[-1]

                # Rule 1: No consecutive N-term modifications
                if torch.isin(last_token, self.possible_n_term_mod_tokens):
                    # Mask all N-term tokens
                    scores[seq_idx, self.possible_n_term_mod_tokens] = float("-inf")

                # Rule 2: After position 1 (or 2 if considering BOS), no N-term allowed
                # Allow N-term at position 0 and 1 (1 after BOS)
                if seq_len > 2:  # After BOS and first token
                    scores[seq_idx, self.possible_n_term_mod_tokens] = float("-inf")

        return scores


class MinimumLengthLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """
    Prevents EOS token generation before minimum peptide length is reached.

    Parameters
    ----------
    min_length : int
        Minimum sequence length before EOS is allowed.
    eos_token_id : int
        End-of-sequence token ID.
    bos_token_id : int
        Beginning-of-sequence token ID (not counted in length).
    """

    def __init__(self, min_length: int, eos_token_id: int, bos_token_id: int) -> None:
        self.min_length = min_length
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """
        Mask EOS token if minimum length not reached.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token.

        Returns
        -------
        torch.Tensor
            Modified scores with EOS masked if length < min_length.
        """
        # Current length (excluding BOS token)
        cur_len = input_ids.shape[-1] - 1  # -1 for BOS token

        if cur_len < self.min_length:
            scores[:, self.eos_token_id] = float("-inf")

        return scores
