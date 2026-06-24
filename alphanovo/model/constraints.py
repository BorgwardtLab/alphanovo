"""Custom generation constraints for peptide sequencing.

This module provides HuggingFace-compatible LogitsProcessors that implement
Casanovo-style constraints for peptide de novo sequencing, including:
- Precursor mass/m/z tolerance checking
- N-terminal modification validation
- Minimum peptide length enforcement
- Padding-token suppression before end-of-sequence

Note: Constraints are enforced through LogitsProcessors (which mask invalid tokens
by setting their scores to -inf) rather than StoppingCriteria. This approach is
more efficient as it prevents invalid sequences from being explored in the first place.
"""

import torch
from transformers import LogitsProcessor

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.isolation_windows import compute_isotope_adjusted_precursor_bounds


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
        per-spectrum isolation window.
    isolation_window_width : float | None
        Optional user-specified fallback window width (m/z) for spectra without a
        per-spectrum window. ``None`` raises ``NoIsolationWindowError`` for those spectra.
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
        precursor_match_mode: str = "window",
        isolation_window_width: float | None = None,
    ) -> None:
        self.precursors = precursors
        self.alphabet = alphabet
        self.precursor_mass_tol = precursor_mass_tol
        self.isolation_windows = isolation_windows
        self.precursor_match_mode = precursor_match_mode
        self.isolation_window_width = isolation_window_width
        self.isotope_error_range = isotope_error_range
        self.eos_token_id = eos_token_id

        # Precompute minimum mass correction
        self.min_mass_correction = sum(self.alphabet.masses[aa] for aa in self.alphabet.aa_neg_mass[1:])

        # The isotope-adjusted upper bound depends only on precursors, isolation
        # windows, and the beam count, all fixed for the whole decode. Cache it so
        # the per-step path avoids the repeated arange/broadcast and the device
        # syncs inside the bound computation.
        self._cached_upper_bound_mz: torch.Tensor | None = None
        self._cached_bound_key: tuple[int, torch.device, torch.dtype] | None = None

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
        device = scores.device
        base_batch_size = self.precursors.shape[0]
        batch_size_times_beams = input_ids.shape[0]
        num_beams = batch_size_times_beams // base_batch_size

        precursors_expanded = self.precursors.repeat_interleave(num_beams, dim=0).to(device)
        precursor_charges = precursors_expanded[:, 1]

        current_mzs = self.alphabet.calc_mass_batch_from_tokens(input_ids, precursor_charges)
        float_dtype = current_mzs.dtype

        precursor_charges = precursor_charges.to(dtype=float_dtype)

        token_masses = self.alphabet.token_masses.to(device=device, dtype=current_mzs.dtype)
        min_mass_increase = token_masses + self.min_mass_correction

        # Hypothetical m/z if we were to add each token next (broadcasted over beams and vocab).
        hypothetical_mz = current_mzs[:, None] + min_mass_increase.unsqueeze(0) / precursor_charges[:, None]

        bound_key = (num_beams, device, current_mzs.dtype)
        if self._cached_upper_bound_mz is None or self._cached_bound_key != bound_key:
            _lower_bound_mz, upper_bound_mz = compute_isotope_adjusted_precursor_bounds(
                precursors=self.precursors,
                isolation_windows=self.isolation_windows,
                isolation_window_width=self.isolation_window_width,
                precursor_mass_tol=self.precursor_mass_tol,
                isotope_error_range=self.isotope_error_range,
                precursor_match_mode=self.precursor_match_mode,
                device=device,
                dtype=current_mzs.dtype,
                repeat_interleave=num_beams,
            )
            self._cached_upper_bound_mz = upper_bound_mz
            self._cached_bound_key = bound_key
        upper_bound_mz = self._cached_upper_bound_mz

        mask = (hypothetical_mz[:, None, :] > upper_bound_mz[:, :, None]).all(dim=1)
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
        scores[~seen_eos, self.pad_token_id] = float("-inf")
        return scores


class NTerminalModificationLogitsProcessor(LogitsProcessor):
    """Prevents invalid N-terminal modifications during generation.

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
        """Mask out invalid N-terminal modification tokens.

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
        possible_n_term_mod_tokens = self.possible_n_term_mod_tokens.to(device=scores.device)

        if possible_n_term_mod_tokens.numel() == 0:
            return scores

        seq_len = input_ids.size(1)

        if seq_len <= 1:
            return scores

        if seq_len > 2:
            scores[:, possible_n_term_mod_tokens] = float("-inf")
            return scores

        last_tokens = input_ids[:, -1]
        mask_rows = torch.isin(last_tokens, possible_n_term_mod_tokens)

        if mask_rows.any():
            n_term_scores = scores[:, possible_n_term_mod_tokens]
            n_term_scores = torch.where(
                mask_rows[:, None],
                torch.full_like(n_term_scores, float("-inf")),
                n_term_scores,
            )
            scores[:, possible_n_term_mod_tokens] = n_term_scores

        return scores


class MinimumLengthLogitsProcessor(LogitsProcessor):
    """Prevents EOS token generation before minimum peptide length is reached.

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
