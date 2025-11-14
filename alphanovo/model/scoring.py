"""Custom beam-search scoring utilities for inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.generation.beam_search import BeamSearchScorer


class MeanLogitsBeamScorer(BeamSearchScorer):  # type: ignore[reportUnsupportedBase]
    """Beam scorer that ranks hypotheses by mean log-probability."""

    def __init__(  # noqa: PLR0913
        self,
        batch_size: int,
        num_beams: int,
        device: torch.device,
        pad_token_id: int,
        eos_token_id: int,
        max_length: int,
        length_penalty: float = 1.0,
        do_early_stopping: bool = False,  # noqa: FBT001, FBT002
        num_beam_hyps_to_keep: int = 1,
        num_beam_groups: int = 1,
    ) -> None:
        """
        Parameters
        ----------
        batch_size : int
            Number of sequences in the batch.
        num_beams : int
            Number of beams for beam search.
        device : torch.device
            Device to place tensors on.
        pad_token_id : int
            Padding token ID used for generated sequences.
        eos_token_id : int
            End-of-sequence token ID.
        max_length : int
            Maximum sequence length for decoding.
        length_penalty : float, optional
            Length penalty passed to the parent scorer.
        do_early_stopping : bool, optional
            Whether to stop once `num_beams` finished sequences exist.
        num_beam_hyps_to_keep : int, optional
            Number of beam hypotheses to keep after decoding.
        num_beam_groups : int, optional
            Number of beam groups for diverse beam search.
        """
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
        self.final_scores: torch.Tensor | None = None

    def process(
        self,
        input_ids: torch.Tensor,
        next_scores: torch.Tensor,
        next_tokens: torch.Tensor,
        next_indices: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Select the top ``num_beams`` candidates for the next decoding step."""
        del kwargs  # unused
        batch_size = len(self._beam_hyps)
        device = next_scores.device
        batch_offset = torch.arange(batch_size, device=device).unsqueeze(1) * self.num_beams
        return {
            "next_beam_scores": next_scores[:, : self.num_beams].flatten(),
            "next_beam_tokens": next_tokens[:, : self.num_beams].flatten(),
            "next_beam_indices": (next_indices[:, : self.num_beams] + batch_offset).flatten(),
        }

    def _compute_sequence_lengths(
        self,
        input_ids: torch.Tensor,
        num_total_beams: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute non-padding sequence lengths and masks."""
        is_not_pad = input_ids[:num_total_beams] != self.pad_token_id
        seq_lengths_no_pad = is_not_pad.sum(dim=1)
        has_eos = ((input_ids[:num_total_beams] == self.eos_token_id) & is_not_pad).any(dim=1)
        lengths = (seq_lengths_no_pad - has_eos.int()).clamp(min=1)
        return lengths, is_not_pad

    def _compute_mean_scores(
        self,
        final_beam_scores: torch.Tensor,
        lengths: torch.Tensor,
        batch_size: int,
        num_total_beams: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Average cumulative log-scores by effective length and sort beams."""
        cumulative_scores_flat = final_beam_scores.flatten()[:num_total_beams]
        mean_scores = cumulative_scores_flat / lengths.float()
        mean_scores_per_batch = mean_scores[: batch_size * self.num_beams].reshape(batch_size, self.num_beams)
        sorted_indices = torch.argsort(mean_scores_per_batch, dim=1, descending=True)
        return mean_scores_per_batch, sorted_indices

    @dataclass
    class _BeamContext:
        input_ids: torch.Tensor
        is_not_pad: torch.Tensor
        num_total_beams: int

        @property
        def device(self) -> torch.device:
            return self.input_ids.device

    def _select_beam_hypothesis(
        self,
        batch_idx: int,
        beam_idx: int,
        context: _BeamContext,
        batch_mean_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, float] | None:
        """Return a single hypothesis (sequence, mean score) or ``None`` if invalid."""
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
        """Pick the top ``num_beam_hyps_to_keep`` hypotheses for a batch."""
        batch_sorted_indices = sorted_indices[batch_idx]
        batch_mean_scores = mean_scores_per_batch[batch_idx]
        selected: list[tuple[torch.Tensor, float]] = []

        for i in range(self.num_beam_hyps_to_keep):
            if i < len(batch_sorted_indices):
                beam_idx = batch_sorted_indices[i].item()
                result = self._select_beam_hypothesis(batch_idx, beam_idx, context, batch_mean_scores)
                if result is not None:
                    selected.append(result)
                    continue

            if len(batch_sorted_indices) > 0:
                beam_idx = batch_sorted_indices[-1].item()
                result = self._select_beam_hypothesis(batch_idx, beam_idx, context, batch_mean_scores)
                if result is not None:
                    selected.append(result)
                    continue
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
        """Pad hypotheses to a common length and convert mean scores to tensors."""
        if best_hyps:
            seq_lengths = torch.tensor([len(hyp) for hyp in best_hyps], dtype=torch.long, device=device)
            max_seq_len = min(seq_lengths.max().item() + 1 if len(seq_lengths) > 0 else 1, self.max_length)
            decoded = torch.full((len(best_hyps), max_seq_len), self.pad_token_id, dtype=torch.long, device=device)
            for i, hyp in enumerate(best_hyps):
                decoded[i, : seq_lengths[i]] = hyp
        else:
            decoded = torch.empty((batch_size * self.num_beam_hyps_to_keep, 0), dtype=torch.long, device=device)

        best_scores = torch.tensor(best_scores_list, device=device, dtype=score_dtype)
        self.final_scores = best_scores
        return decoded, best_scores

    def finalize(
        self,
        input_ids: torch.Tensor,
        final_beam_scores: torch.Tensor,
        final_beam_tokens: torch.Tensor,
        final_beam_indices: torch.Tensor,
        beam_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize scores by length before final beam selection."""
        del final_beam_tokens, final_beam_indices, beam_indices  # unused
        batch_size = len(self._beam_hyps)
        device = input_ids.device
        num_total_beams = min(batch_size * self.num_beams, input_ids.shape[0])

        lengths, is_not_pad = self._compute_sequence_lengths(input_ids, num_total_beams)
        mean_scores_per_batch, sorted_indices = self._compute_mean_scores(
            final_beam_scores,
            lengths,
            batch_size,
            num_total_beams,
        )

        context = self._BeamContext(
            input_ids=input_ids,
            is_not_pad=is_not_pad,
            num_total_beams=num_total_beams,
        )
        best_hyps: list[torch.Tensor] = []
        best_scores_list: list[float] = []
        for batch_idx in range(batch_size):
            selected = self._select_batch_hypotheses(batch_idx, sorted_indices, mean_scores_per_batch, context)
            for hyp, score in selected:
                best_hyps.append(hyp)
                best_scores_list.append(score)

        return self._build_output_tensors(best_hyps, best_scores_list, batch_size, device, final_beam_scores.dtype)
