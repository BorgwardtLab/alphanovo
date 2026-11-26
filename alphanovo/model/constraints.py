"""Custom generation constraints for peptide sequencing.

This module provides HuggingFace-compatible LogitsProcessors that implement
Casanovo-style constraints for peptide de novo sequencing, including:
- Precursor mass/m/z tolerance checking
- Direction-aware terminal-modification placement
- Minimum peptide length enforcement
- Padding-token suppression before end-of-sequence

Note: Constraints are enforced through LogitsProcessors (which mask invalid tokens
by setting their scores to -inf) rather than StoppingCriteria. This approach is
more efficient as it prevents invalid sequences from being explored in the first place.
"""

import torch
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from transformers import LogitsProcessor

from alphanovo.tokenizers import Alphabet, DecodeDirection, validate_decode_direction
from alphanovo.utils.window_scoring import compute_isotope_adjusted_precursor_bounds


class PrecursorMassLogitsProcessor(LogitsProcessor):
    """Constrains generation by masking tokens above the precursor isolation window.

    This processor checks during each generation step whether adding each
    possible amino acid would exceed the upper bound of every isotope-adjusted
    precursor isolation window, accounting for negative mass amino acids.

    Parameters
    ----------
    precursors : torch.Tensor of shape (batch_size, 3)
        Precursor information: [mass, charge, m/z] for each spectrum.
    alphabet : Alphabet
        The tokenizer/alphabet for mass calculations.
    precursor_mass_tol : float
        Precursor mass tolerance in ppm, used when ``precursor_match_mode='ppm'``.
    isolation_windows : torch.Tensor | None
        Per-spectrum window tensor with columns
        ``[target_mz, lower_offset, upper_offset]`` for ``'window'`` mode.
    precursor_match_mode : str
        Precursor matching mode: ``'ppm'`` or ``'window'``. ``'window'`` uses the
        per-spectrum isolation window and requires a complete window for every spectrum.
    isotope_error_range : tuple[int, int]
        Range of isotope errors to consider (min, max).
    eos_token_id : int
        End-of-sequence token ID (never masked).
    """

    def __init__(  # noqa: PLR0913
        self,
        precursors: torch.Tensor,
        alphabet: Alphabet,
        precursor_mass_tol: float,
        isotope_error_range: tuple[int, int],
        eos_token_id: int,
        isolation_windows: torch.Tensor | None = None,
        precursor_match_mode: str = "ppm",
    ) -> None:
        self.precursors = precursors
        self.alphabet = alphabet
        self.precursor_mass_tol = precursor_mass_tol
        self.isolation_windows = isolation_windows
        self.precursor_match_mode = precursor_match_mode
        self.isotope_error_range = isotope_error_range
        self.eos_token_id = eos_token_id

        self.min_mass_correction = sum(self.alphabet.masses[aa] for aa in self.alphabet.aa_neg_mass[1:])
        self._cache_key: tuple[int, torch.device] | None = None

    def _cache_mass_constraints(self, num_beams: int, device: torch.device) -> None:
        charges = self.precursors[:, 1].to(device).repeat_interleave(num_beams)
        token_masses = self.alphabet.token_masses.to(device)
        dtype = torch.promote_types(token_masses.dtype, charges.dtype)
        _, upper_bound_mz = compute_isotope_adjusted_precursor_bounds(
            precursors=self.precursors,
            isolation_windows=self.isolation_windows,
            precursor_mass_tol=self.precursor_mass_tol,
            isotope_error_range=self.isotope_error_range,
            precursor_match_mode=self.precursor_match_mode,
            device=device,
            dtype=dtype,
            repeat_interleave=num_beams,
        )
        self._cached_upper_bound_mz = upper_bound_mz.amax(dim=1, keepdim=True)
        self._precursor_charges = charges
        self._proton_mass_per_precursor = charges * MASS_PROTON
        self._min_mz_increase = (token_masses.to(dtype) + self.min_mass_correction) / charges[:, None].to(dtype)
        self._prefix_token_masses = token_masses
        self._cache_key = (num_beams, device)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Modify scores to -inf for tokens that exceed the isolation window upper bound.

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
        num_beams = input_ids.shape[0] // self.precursors.shape[0]
        if self._cache_key != (num_beams, scores.device):
            self._cache_mass_constraints(num_beams, scores.device)

        # Incremental addition can move a candidate across the mass bound.
        prefix, _ = self.alphabet.trim_after_eos(input_ids)
        neutral_mass = self._prefix_token_masses[prefix].sum(dim=1) + MASS_H2O
        current_mz = (neutral_mass + self._proton_mass_per_precursor) / self._precursor_charges
        mask = current_mz[:, None] + self._min_mz_increase > self._cached_upper_bound_mz
        mask[:, self.eos_token_id] = False
        scores.masked_fill_(mask, float("-inf"))

        return scores


class PadTokenLogitsProcessor(LogitsProcessor):
    """Prevent generation of the padding token."""

    def __init__(self, pad_token_id: int, eos_token_id: int) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        seen_eos = input_ids.eq(self.eos_token_id).any(dim=-1)
        scores[:, self.pad_token_id].masked_fill_(~seen_eos, float("-inf"))
        return scores


class TerminalModificationLogitsProcessor(LogitsProcessor):
    """Enforce terminal-modification placement in checkpoint decode order.

    The modification at the checkpoint's starting terminus may occur only
    directly after CLS. The modification at its ending terminus may occur only
    after the configured minimum length and forces EOS as the next token.

    Parameters
    ----------
    n_term_indices : torch.Tensor
        Indices of standalone N-terminal modification tokens.
    c_term_indices : torch.Tensor
        Indices of standalone C-terminal modification tokens.
    eos_token_id : int
        End-of-sequence token ID.
    min_length : int
        Minimum decoded length before an ending-terminal modification.
    decode_direction : DecodeDirection
        Direction used by the checkpoint.
    """

    def __init__(
        self,
        n_term_indices: torch.Tensor,
        c_term_indices: torch.Tensor,
        eos_token_id: int,
        min_length: int,
        decode_direction: DecodeDirection,
    ) -> None:
        decode_direction = validate_decode_direction(decode_direction)
        self.start_terminal_indices = n_term_indices if decode_direction == "n_to_c" else c_term_indices
        self.end_terminal_indices = c_term_indices if decode_direction == "n_to_c" else n_term_indices
        self.eos_token_id = eos_token_id
        self.min_length = min_length
        self._device_tensors: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Mask invalid terminal-modification continuations.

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
        key = (scores.device, scores.dtype)
        if key not in self._device_tensors:
            self._device_tensors[key] = (
                self.start_terminal_indices.to(scores.device),
                self.end_terminal_indices.to(scores.device),
                scores.new_full((), float("-inf")),
            )
        start_terminal_indices, end_terminal_indices, masked_score = self._device_tensors[key]
        seq_len = input_ids.size(1)

        if start_terminal_indices.numel() and seq_len > 1:
            scores.index_fill_(1, start_terminal_indices, float("-inf"))

        if end_terminal_indices.numel():
            if seq_len - 1 < self.min_length:
                scores.index_fill_(1, end_terminal_indices, float("-inf"))

            ending_rows = (input_ids[:, -1:] == end_terminal_indices).any(dim=1, keepdim=True)
            eos_scores = scores[:, self.eos_token_id].clone()
            torch.where(ending_rows, masked_score, scores, out=scores)
            scores[:, self.eos_token_id] = eos_scores

        return scores


class MinimumLengthLogitsProcessor(LogitsProcessor):
    """Prevents EOS token generation before minimum peptide length is reached.

    Parameters
    ----------
    min_length : int
        Minimum sequence length before EOS is allowed.
    eos_token_id : int
        End-of-sequence token ID.
    """

    def __init__(self, min_length: int, eos_token_id: int) -> None:
        self.min_length = min_length
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Mask EOS token if minimum length not reached.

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
