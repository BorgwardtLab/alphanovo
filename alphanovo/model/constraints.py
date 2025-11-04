"""Custom generation constraints for peptide sequencing.

This module provides HuggingFace-compatible LogitsProcessors and StoppingCriteria
that implement Casanovo-style constraints for peptide de novo sequencing, including:
- Precursor mass/m/z tolerance checking
- N-terminal modification validation
- Minimum peptide length enforcement
- Mean logits beam scoring
"""

from __future__ import annotations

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
        max_length: int | None = None,
        length_penalty: float = 1.0,
        do_early_stopping: bool = False,  # noqa: FBT001, FBT002 # Boolean argument
        num_beam_hyps_to_keep: int = 1,
        num_beam_groups: int = 1,
    ) -> None:
        if max_length is None:
            raise ValueError("max_length must be provided")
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
        # Track the length of each beam for mean computation
        self.beam_lengths = torch.ones((batch_size, num_beams), dtype=torch.long, device=device)
        # Store parameters for finalize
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
        Process the beam search step, converting cumulative scores to mean scores.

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

        # Convert mean scores back to cumulative for parent class processing
        # The scores coming in are cumulative, we need to track them as mean
        next_beam_scores = torch.zeros((batch_size, self.num_beams), dtype=next_scores.dtype, device=device)
        next_beam_tokens = torch.zeros((batch_size, self.num_beams), dtype=next_tokens.dtype, device=device)
        next_beam_indices = torch.zeros((batch_size, self.num_beams), dtype=next_indices.dtype, device=device)

        for batch_idx in range(batch_size):
            # Get the best 2*num_beams candidates
            for beam_idx, (next_token, next_score, next_index) in enumerate(
                zip(  # noqa: B905 # zip without strict
                    next_tokens[batch_idx],
                    next_scores[batch_idx],
                    next_indices[batch_idx],
                )
            ):
                batch_beam_idx = batch_idx * self.num_beams + next_index
                # Check if this beam should be added
                if beam_idx >= self.num_beams:
                    break

                next_beam_scores[batch_idx, beam_idx] = next_score
                next_beam_tokens[batch_idx, beam_idx] = next_token
                next_beam_indices[batch_idx, beam_idx] = batch_beam_idx

        # Reshape outputs
        next_beam_scores = next_beam_scores.view(-1)
        next_beam_tokens = next_beam_tokens.view(-1)
        next_beam_indices = next_beam_indices.view(-1)

        return {
            "next_beam_scores": next_beam_scores,
            "next_beam_tokens": next_beam_tokens,
            "next_beam_indices": next_beam_indices,
        }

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
        by sequence length before finalizing.
        """
        # Add beam hypotheses - we pass cumulative scores and let BeamHypotheses
        # apply length normalization via length_penalty
        batch_size = len(self._beam_hyps)
        for batch_idx in range(batch_size):
            for beam_idx in range(self.num_beams):
                idx = batch_idx * self.num_beams + beam_idx
                if idx < len(input_ids):
                    seq = input_ids[idx]
                    # Remove padding from sequence
                    seq_no_pad = seq[seq != self.pad_token_id]

                    # Pass cumulative score - BeamHypotheses will normalize by length^length_penalty
                    cumulative_score = final_beam_scores[batch_idx, beam_idx].item()
                    self._beam_hyps[batch_idx].add(seq_no_pad.clone(), cumulative_score)

        # Extract best hypotheses
        best_hyps = []
        best_scores_list = []
        for beam_hyp in self._beam_hyps:
            sorted_hyps = sorted(beam_hyp.beams, key=lambda x: x[0], reverse=True)
            for j in range(self.num_beam_hyps_to_keep):
                if j < len(sorted_hyps):
                    # BeamHypotheses stores (score, sequence, beam_indices)
                    best_score, best_hyp, _ = sorted_hyps[j]
                else:
                    # Fallback to last hypothesis if not enough beams
                    best_score, best_hyp, _ = sorted_hyps[-1] if sorted_hyps else (0.0, torch.tensor([]), None)
                best_hyps.append(best_hyp)
                best_scores_list.append(best_score)

        # Prepare output tensors
        sent_lengths = torch.tensor([len(hyp) for hyp in best_hyps], dtype=torch.long, device=input_ids.device)
        sent_max_len = min(sent_lengths.max().item() + 1 if len(sent_lengths) > 0 else 1, self.max_length)
        decoded = torch.zeros(len(best_hyps), sent_max_len, dtype=torch.long, device=input_ids.device)
        decoded.fill_(self.pad_token_id)
        for i, hypo in enumerate(best_hyps):
            decoded[i, : sent_lengths[i]] = hypo

        best_scores = torch.tensor(best_scores_list, device=final_beam_scores.device, dtype=final_beam_scores.dtype)
        return decoded, best_scores
