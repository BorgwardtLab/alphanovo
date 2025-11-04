"""Custom generation constraints for peptide sequencing.

This module provides HuggingFace-compatible LogitsProcessors and StoppingCriteria
that implement Casanovo-style constraints for peptide de novo sequencing, including:
- Precursor mass/m/z tolerance checking
- N-terminal modification validation
- Minimum peptide length enforcement
- Mean logits beam scoring
- Mean logits beam scoring
"""

# Required for nested class type annotations (_BeamContext used as type hint in MeanLogitsBeamScorer methods)
# This allows using the nested class name in type annotations before Python 3.10
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import LogitsProcessor, StoppingCriteria
from transformers.generation.beam_search import BeamSearchScorer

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
    aa_neg_mass : list
        List of amino acids with negative mass modifications.
    eos_token_id : int
        End-of-sequence token ID (never masked).
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        precursors: torch.Tensor,
        alphabet: Alphabet,
        precursor_mass_tol: float,
        isotope_error_range: tuple[int, int],
        aa_neg_mass: list,
        eos_token_id: int,
    ) -> None:
        self.precursors = precursors
        self.alphabet = alphabet
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.aa_neg_mass = aa_neg_mass
        self.eos_token_id = eos_token_id

        # Precompute minimum mass correction
        self.min_mass_correction = sum(self.alphabet.masses.get(aa, 0) for aa in self.aa_neg_mass[1:])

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
        batch_size_times_beams = input_ids.shape[0]
        num_beams = batch_size_times_beams // self.precursors.shape[0]

        # Expand precursors for beam search
        precursors_expanded = self.precursors.repeat_interleave(num_beams, dim=0)
        precursor_charges = precursors_expanded[:, 1]
        precursor_mzs = precursors_expanded[:, 2]

        # Calculate current m/z for all beams
        current_mzs = self.alphabet.calc_mass_batch_from_tokens(input_ids, precursor_charges)

        # Get masses for each token in vocabulary
        token_masses = torch.zeros(self.alphabet.vocab_size, device=scores.device, dtype=torch.float32)
        for idx in range(self.alphabet.vocab_size):
            token_str = self.alphabet.idx_to_tok.get(idx, "")
            token_masses[idx] = self.alphabet.masses.get(token_str, 0.0)

        # For each sequence in batch, check each possible next token
        for seq_idx in range(batch_size_times_beams):
            current_mz = current_mzs[seq_idx]
            charge = precursor_charges[seq_idx]
            precursor_mz = precursor_mzs[seq_idx]

            for token_idx in range(self.alphabet.vocab_size):
                # Never mask EOS token
                if token_idx == self.eos_token_id:
                    continue

                # Calculate minimum possible mass if we add this token
                # (minimum because we account for negative mass AAs)
                token_mass = token_masses[token_idx]
                min_possible_mass_increase = token_mass + self.min_mass_correction
                hypothetical_mz = current_mz + min_possible_mass_increase / charge

                # Check if this would exceed tolerance for ALL isotope errors
                exceeds_for_all_isotopes = True
                for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
                    target_mz = precursor_mz - isotope * 1.00335 / charge
                    delta_mass_ppm = abs(((hypothetical_mz - target_mz) / precursor_mz) * 1e6)

                    if delta_mass_ppm <= self.precursor_mass_tol:
                        exceeds_for_all_isotopes = False
                        break

                # If it exceeds for all isotope errors, mask this token
                if exceeds_for_all_isotopes:
                    scores[seq_idx, token_idx] = float("-inf")

        return scores


class PeptideStoppingCriteria(StoppingCriteria):  # type: ignore[unsupported-base]
    """
    Custom stopping criteria for peptide sequencing that checks:
    1. N-terminal modification validity (no multiple consecutive, no internal)
    2. Minimum peptide length
    3. Precursor m/z matching

    Note: This is a "soft" stopping criterion - it doesn't force stop but
    indicates when sequences COULD stop. The actual stopping is handled by
    EOS token generation.

    Parameters
    ----------
    precursors : torch.Tensor of shape (batch_size, 3)
        Precursor information: [mass, charge, m/z] for each spectrum.
    alphabet : Alphabet
        The tokenizer/alphabet for validation.
    min_peptide_len : int
        Minimum allowed peptide length.
    n_term_indices : torch.Tensor
        Indices of N-terminal modification tokens.
    precursor_mass_tol : float
        Precursor mass tolerance in ppm.
    isotope_error_range : tuple[int, int]
        Range of isotope errors to consider.
    padding_idx : int
        Padding token index.
    eos_token_id : int
        End-of-sequence token ID.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        precursors: torch.Tensor,
        alphabet: Alphabet,
        min_peptide_len: int,
        n_term_indices: torch.Tensor,
        precursor_mass_tol: float,
        isotope_error_range: tuple[int, int],
        padding_idx: int,
        eos_token_id: int,
    ) -> None:
        self.precursors = precursors
        self.alphabet = alphabet
        self.min_peptide_len = min_peptide_len
        self.n_term = n_term_indices
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.padding_idx = padding_idx
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs) -> bool:
        """
        Check if all sequences in the batch have finished generation.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token (unused here).

        Returns
        -------
        bool
            True if all sequences should stop, False otherwise.
        """
        # This is primarily handled by EOS token, so we return False
        # to let generation continue. The actual constraint enforcement
        # happens in the LogitsProcessor.
        return False

    def _has_invalid_n_term_mods(self, seq: torch.Tensor) -> bool:
        """
        Check if sequence has invalid N-terminal modifications.

        Parameters
        ----------
        seq : torch.Tensor of shape (seq_len,)
            Token sequence to check.

        Returns
        -------
        bool
            True if sequence has invalid N-terminal modifications.
        """
        device = seq.device
        self.n_term = self.n_term.to(device)

        # Check for multiple consecutive N-term mods
        if len(seq) > 1:
            for i in range(1, len(seq)):
                if i >= len(seq):
                    break
                if torch.isin(seq[i], self.n_term) and torch.isin(seq[i - 1], self.n_term):
                    return True

        # Check for internal N-term mods (should only be at position 0 or 1)
        # Position 0 might be CLS token, so N-term can be at position 0 or 1
        return bool(len(seq) > 2 and torch.isin(seq[2:], self.n_term).any())

    def _matches_precursor_mz(self, seq: torch.Tensor, precursor: torch.Tensor) -> bool:
        """
        Check if peptide mass matches precursor m/z within tolerance.

        Parameters
        ----------
        seq : torch.Tensor of shape (seq_len,)
            Token sequence to check.
        precursor : torch.Tensor of shape (3,)
            Precursor information [mass, charge, m/z].

        Returns
        -------
        bool
            True if sequence matches precursor m/z.
        """
        charge = precursor[1]
        precursor_mz = precursor[2]

        # Calculate peptide m/z
        calc_mz = self.alphabet.calc_mass_batch_from_tokens(seq.unsqueeze(0), charge.unsqueeze(0))[0]

        # Check against all isotope errors
        for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
            target_mz = precursor_mz - isotope * 1.00335 / charge
            delta_mass_ppm = abs(((calc_mz - target_mz) / precursor_mz) * 1e6)

            if delta_mass_ppm < self.precursor_mass_tol:
                return True

        return False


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
        self.n_term = n_term_indices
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
        self.n_term = self.n_term.to(device)

        for seq_idx in range(input_ids.shape[0]):
            seq = input_ids[seq_idx]
            seq_len = seq.shape[0]

            # If we already have tokens beyond the start
            if seq_len > 1:
                last_token = seq[-1]

                # Rule 1: No consecutive N-term modifications
                if torch.isin(last_token, self.n_term):
                    # Mask all N-term tokens
                    scores[seq_idx, self.n_term] = float("-inf")

                # Rule 2: After position 1 (or 2 if considering BOS), no N-term allowed
                # Allow N-term at position 0 and 1 (1 after BOS)
                if seq_len > 2:  # After BOS and first token
                    scores[seq_idx, self.n_term] = float("-inf")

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


class MeanLogitsBeamScorer(BeamSearchScorer):  # type: ignore[reportUnsupportedBase]
    """
    Beam scorer that uses the mean of logits instead of the sum for scoring sequences.

    This is particularly useful for peptide sequencing where we want to avoid bias
    towards shorter sequences that would naturally have higher cumulative scores.

    The scoring is computed as: score = sum(log_probs) / length

    Parameters
    ----------
    batch_size : int
        Number of sequences in the batch.
    num_beams : int
        Number of beams for beam search.
    device : torch.device
        Device to place tensors on.
    length_penalty : float, optional
        Exponential penalty to the length. Default is 1.0 (no penalty).
    do_early_stopping : bool, optional
        Whether to stop the beam search when at least `num_beams` sentences are finished.
    num_beam_hyps_to_keep : int, optional
        Number of beam hypotheses to keep in the end.
    num_beam_groups : int, optional
        Number of groups to divide `num_beams` into for diverse beam search.
    max_length : int, optional
        Maximum length of the sequences to generate.
    pad_token_id : int, optional
        Padding token ID for sequence padding.
    eos_token_id : int or list[int], optional
        End-of-sequence token ID(s).
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        batch_size: int,
        num_beams: int,
        device: torch.device,
        pad_token_id: int,
        eos_token_id: int,
        max_length: int,
        length_penalty: float = 1.0,
        do_early_stopping: bool = False,  # noqa: FBT001, FBT002 # Boolean argument
        num_beam_hyps_to_keep: int = 1,
        num_beam_groups: int = 1,
    ) -> None:
        super().__init__(
            batch_size=batch_size,
            num_beams=num_beams,
            device=device,
            length_penalty=length_penalty,
            do_early_stopping=do_early_stopping,
            num_beam_hyps_to_keep=num_beam_hyps_to_keep,
            num_beam_groups=num_beam_groups,
            max_length=max_length,
        )
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def process(
        self,
        input_ids: torch.Tensor,
        next_scores: torch.Tensor,
        next_tokens: torch.Tensor,
        next_indices: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """
        Process the beam search step by selecting top num_beams candidates.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Current input token IDs.
        next_scores : torch.Tensor of shape (batch_size, 2 * num_beams)
            Scores for the next tokens (cumulative log probs).
        next_tokens : torch.Tensor of shape (batch_size, 2 * num_beams)
            Next token IDs.
        next_indices : torch.Tensor of shape (batch_size, 2 * num_beams)
            Indices of the beams to continue.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary with processed beam search information.
        """
        batch_size = len(self._beam_hyps)
        device = next_scores.device

        # Select top num_beams from 2*num_beams candidates per batch (already sorted)
        batch_offset = torch.arange(batch_size, device=device).unsqueeze(1) * self.num_beams

        return {
            "next_beam_scores": next_scores[:, : self.num_beams].flatten(),
            "next_beam_tokens": next_tokens[:, : self.num_beams].flatten(),
            "next_beam_indices": (next_indices[:, : self.num_beams] + batch_offset).flatten(),
        }

    def _compute_sequence_lengths(
        self, input_ids: torch.Tensor, num_total_beams: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute sequence lengths excluding padding and EOS tokens."""
        is_not_pad = input_ids[:num_total_beams] != self.pad_token_id
        seq_lengths_no_pad = is_not_pad.sum(dim=1)
        has_eos = ((input_ids[:num_total_beams] == self.eos_token_id) & is_not_pad).any(dim=1)
        lengths = (seq_lengths_no_pad - has_eos.int()).clamp(min=1)
        return lengths, is_not_pad

    def _compute_mean_scores(
        self, final_beam_scores: torch.Tensor, lengths: torch.Tensor, batch_size: int, num_total_beams: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean scores per beam and sort indices."""
        cumulative_scores_flat = final_beam_scores.flatten()[:num_total_beams]
        mean_scores = cumulative_scores_flat / lengths.float()
        mean_scores_per_batch = mean_scores[: batch_size * self.num_beams].reshape(batch_size, self.num_beams)
        sorted_indices = torch.argsort(mean_scores_per_batch, dim=1, descending=True)
        return mean_scores_per_batch, sorted_indices

    @dataclass
    class _BeamContext:
        """Context for beam processing operations."""

        input_ids: torch.Tensor
        is_not_pad: torch.Tensor
        num_total_beams: int

        @property
        def device(self) -> torch.device:
            """Get device from input_ids."""
            return self.input_ids.device

    def _select_beam_hypothesis(
        self,
        batch_idx: int,
        beam_idx: int,
        context: _BeamContext,
        batch_mean_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, float] | None:
        """Select a single beam hypothesis, returning sequence and score or None if invalid."""
        idx = batch_idx * self.num_beams + beam_idx
        if idx >= context.num_total_beams:
            return None
        seq = context.input_ids[idx]
        seq_no_pad = seq[context.is_not_pad[idx]]
        if len(seq_no_pad) == 0:
            return None
        mean_score = batch_mean_scores[beam_idx].item()
        return seq_no_pad.clone(), mean_score

    def _select_batch_hypotheses(
        self,
        batch_idx: int,
        sorted_indices: torch.Tensor,
        mean_scores_per_batch: torch.Tensor,
        context: _BeamContext,
    ) -> list[tuple[torch.Tensor, float]]:
        """Select the top hypotheses from all beams for a single batch."""
        batch_sorted_indices = sorted_indices[batch_idx]
        batch_mean_scores = mean_scores_per_batch[batch_idx]
        selected = []

        for i in range(self.num_beam_hyps_to_keep):
            if i < len(batch_sorted_indices):
                beam_idx = batch_sorted_indices[i].item()
                result = self._select_beam_hypothesis(batch_idx, beam_idx, context, batch_mean_scores)
                if result is not None:
                    selected.append(result)
                    continue

            # Fallback to last valid hypothesis
            if len(batch_sorted_indices) > 0:
                beam_idx = batch_sorted_indices[-1].item()
                result = self._select_beam_hypothesis(batch_idx, beam_idx, context, batch_mean_scores)
                if result is not None:
                    selected.append(result)
                else:
                    selected.append((torch.tensor([], dtype=torch.long, device=context.device), 0.0))
            else:
                selected.append((torch.tensor([], dtype=torch.long, device=context.device), 0.0))

        return selected

    def _build_output_tensors(
        self,
        best_hyps: list[torch.Tensor],
        best_scores_list: list[float],
        batch_size: int,
        device: torch.device,
        score_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build output tensors from selected hypotheses."""
        if best_hyps:
            seq_lengths = torch.tensor([len(hyp) for hyp in best_hyps], dtype=torch.long, device=device)
            max_seq_len = min(seq_lengths.max().item() + 1 if len(seq_lengths) > 0 else 1, self.max_length)
            decoded = torch.full((len(best_hyps), max_seq_len), self.pad_token_id, dtype=torch.long, device=device)
            for i, hyp in enumerate(best_hyps):
                decoded[i, : seq_lengths[i]] = hyp
        else:
            decoded = torch.empty((batch_size * self.num_beam_hyps_to_keep, 0), dtype=torch.long, device=device)
            seq_lengths = torch.zeros(batch_size * self.num_beam_hyps_to_keep, dtype=torch.long, device=device)

        best_scores = torch.tensor(best_scores_list, device=device, dtype=score_dtype)
        return decoded, best_scores

    def finalize(
        self,
        input_ids: torch.Tensor,
        final_beam_scores: torch.Tensor,
        final_beam_tokens: torch.Tensor,
        final_beam_indices: torch.Tensor,
        beam_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Finalize beam search and normalize scores by length.

        This method converts cumulative scores to mean scores by dividing
        by sequence length before finalizing. Length calculation excludes
        CLS/BOS tokens (typically at position 0) but includes EOS tokens.
        """
        batch_size = len(self._beam_hyps)
        device = input_ids.device
        num_total_beams = min(batch_size * self.num_beams, input_ids.shape[0])

        lengths, is_not_pad = self._compute_sequence_lengths(input_ids, num_total_beams)
        mean_scores_per_batch, sorted_indices = self._compute_mean_scores(
            final_beam_scores, lengths, batch_size, num_total_beams
        )

        context = self._BeamContext(input_ids=input_ids, is_not_pad=is_not_pad, num_total_beams=num_total_beams)
        best_hyps = []
        best_scores_list = []
        for batch_idx in range(batch_size):
            selected = self._select_batch_hypotheses(batch_idx, sorted_indices, mean_scores_per_batch, context)
            for hyp, score in selected:
                best_hyps.append(hyp)
                best_scores_list.append(score)

        return self._build_output_tensors(best_hyps, best_scores_list, batch_size, device, final_beam_scores.dtype)


class KnapsackBeamSearchLogitsProcessor(LogitsProcessor):  # type: ignore[unsupported-base]
    """
    Implements knapsack-like beam search for peptide sequencing.

    This processor implements the knapsack approach from InstaNovo, which dynamically
    adjusts which amino acids are valid based on the remaining mass budget. It ensures
    that beams make efficient progress toward the target mass by:

    1. Calculating remaining mass budget for each beam
    2. Masking tokens that cannot lead to valid solutions
    3. Prioritizing tokens that efficiently use the mass budget

    The key insight is that we want to avoid exploring beams that:
    - Have too much remaining mass with too few possible additions
    - Have overshot the target mass
    - Cannot reach the target mass with remaining sequence length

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
    max_length : int
        Maximum sequence length allowed.
    min_peptide_len : int
        Minimum peptide length required.
    eos_token_id : int
        End-of-sequence token ID.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        precursors: torch.Tensor,
        alphabet: Alphabet,
        precursor_mass_tol: float,
        isotope_error_range: tuple[int, int],
        max_length: int,
        min_peptide_len: int,
        eos_token_id: int,
    ) -> None:
        self.precursors = precursors
        self.alphabet = alphabet
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.max_length = max_length
        self.min_peptide_len = min_peptide_len
        self.eos_token_id = eos_token_id

        # Precompute amino acid masses
        self.aa_masses = torch.zeros(alphabet.vocab_size)
        for idx in range(alphabet.vocab_size):
            token_str = alphabet.idx_to_tok.get(idx, "")
            self.aa_masses[idx] = alphabet.masses.get(token_str, 0.0)

        # Get statistics about amino acid masses
        valid_masses = self.aa_masses[self.aa_masses > 0]
        self.min_aa_mass = valid_masses.min().item() if len(valid_masses) > 0 else 57.0  # ~Glycine
        self.max_aa_mass = valid_masses.max().item() if len(valid_masses) > 0 else 186.0  # ~Tryptophan

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:  # noqa: PLR0912, C901 # Complex
        """
        Apply knapsack constraints to logits during generation.

        Parameters
        ----------
        input_ids : torch.Tensor of shape (batch_size * num_beams, seq_len)
            Currently generated token IDs.
        scores : torch.Tensor of shape (batch_size * num_beams, vocab_size)
            Logits for the next token.

        Returns
        -------
        torch.Tensor
            Modified scores with invalid tokens masked based on knapsack constraints.
        """
        batch_size_times_beams = input_ids.shape[0]
        num_beams = batch_size_times_beams // self.precursors.shape[0]
        device = scores.device

        # Move precomputed masses to device if needed
        if self.aa_masses.device != device:
            self.aa_masses = self.aa_masses.to(device)

        # Expand precursors for beam search
        precursors_expanded = self.precursors.repeat_interleave(num_beams, dim=0)
        precursor_charges = precursors_expanded[:, 1]
        precursor_mzs = precursors_expanded[:, 2]

        # Calculate current m/z for all beams
        current_mzs = self.alphabet.calc_mass_batch_from_tokens(input_ids, precursor_charges)

        for seq_idx in range(batch_size_times_beams):
            current_mz = current_mzs[seq_idx]
            charge = precursor_charges[seq_idx]
            precursor_mz = precursor_mzs[seq_idx]
            current_length = input_ids.shape[-1]

            # Calculate remaining positions
            remaining_positions = self.max_length - current_length

            # For each possible isotope error, calculate the target mz
            best_isotope_target = None
            min_delta = float("inf")

            for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
                target_mz = precursor_mz - isotope * 1.00335 / charge
                delta = abs(current_mz - target_mz)
                if delta < min_delta:
                    min_delta = delta
                    best_isotope_target = target_mz

            if best_isotope_target is None:
                continue

            # Calculate mass difference (in Da, not m/z)
            mass_diff = (best_isotope_target - current_mz) * charge

            # Knapsack logic: determine which tokens are feasible
            for token_idx in range(self.alphabet.vocab_size):
                if token_idx == self.eos_token_id:
                    # Handle EOS separately - only allow if we're close to target
                    # Exclude CLS token when checking peptide length
                    if (current_length - 1) < self.min_peptide_len:
                        scores[seq_idx, token_idx] = float("-inf")
                    else:
                        # Check if current mass is within tolerance
                        is_within_tolerance = False
                        for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
                            target_mz = precursor_mz - isotope * 1.00335 / charge
                            delta_mass_ppm = abs(((current_mz - target_mz) / precursor_mz) * 1e6)
                            if delta_mass_ppm <= self.precursor_mass_tol:
                                is_within_tolerance = True
                                break
                        if not is_within_tolerance:
                            scores[seq_idx, token_idx] = float("-inf")
                    continue

                token_mass = self.aa_masses[token_idx].item()

                # Skip special tokens (zero mass)
                if token_mass == 0:
                    continue

                # Calculate mass after adding this token
                new_mass_diff = mass_diff - token_mass

                # Check if we can still reach the target with remaining positions
                # Minimum additional mass needed after this token
                min_additional_mass = max(0, remaining_positions - 1) * self.min_aa_mass

                # Maximum additional mass possible after this token
                max_additional_mass = max(0, remaining_positions - 1) * self.max_aa_mass

                # Check if this token leads to an achievable state
                # We need: new_mass_diff to be achievable with remaining positions
                if new_mass_diff < -max_additional_mass:
                    # We would overshoot even with lightest amino acids
                    scores[seq_idx, token_idx] = float("-inf")
                elif new_mass_diff > min_additional_mass and remaining_positions <= 1:
                    # We can't reach target even with heaviest amino acids
                    # and we're running out of positions
                    scores[seq_idx, token_idx] = float("-inf")

        return scores
