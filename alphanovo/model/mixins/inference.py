"""Mixin class providing helper methods for inference and generation."""

from typing import Any

import einops
import torch
from torch.nn import functional
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.errors import IsolationWindowMissing
from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    PadTokenLogitsProcessor,
    PrecursorMassLogitsProcessor,
    TerminalModificationLogitsProcessor,
)
from alphanovo.model.outputs import InferenceOutput
from alphanovo.model.rope import compute_cumulative_mass
from alphanovo.tokenizers import (
    DecodeDirection,
    aligned_values_to_canonical_order,
    to_canonical_token_order,
    validate_decode_direction,
)
from alphanovo.utils.window_scoring import (
    compute_isotope_adjusted_precursor_bounds,
    validate_isolation_window_tensor,
)


class InferenceHelpersMixin:
    """Mixin class providing helper methods for inference and generation.

    This class contains private helper methods used during inference and generation.

    Notes
    -----
    The inheriting class must provide the following attributes:

    - alphabet : Alphabet
        Alphabet object with padding_idx, eos_idx, cls_idx.
    - decoder : torch.nn.Module
        The decoder model component.
    - device : torch.device
        The device the model is on.
    - max_length : int
        Maximum sequence length.
    - min_peptide_len : int
        Minimum peptide length.
    - precursor_mass_tol : float
        Precursor mass tolerance in ppm for legacy metrics and compatibility.
    - precursor_match_mode : str
        Precursor matching mode for confidence penalties and constrained generation.
    - isotope_error_range : tuple[int, int]
        Isotope error range tuple.
    - generation_config : GenerationConfig
        HuggingFace generation configuration object.
    - softmax : torch.nn.Module
        Softmax layer.
    """

    def _resolve_isolation_windows(self, batch: BatchDict) -> torch.Tensor | None:
        """Resolve per-spectrum isolation windows for a decode batch.

        Window mode enforces presence and values before scoring. Ppm mode preserves
        supplied window metadata without validating it because it does not affect
        precursor bounds.

        Parameters
        ----------
        batch : BatchDict
            Inference batch. Carries ``isolation_windows`` only in window mode during
            normal DataModule-driven inference.

        Returns
        -------
        torch.Tensor | None
            The supplied ``(batch, 3)`` window tensor, or ``None`` when absent.

        Raises
        ------
        IsolationWindowMissing
            If ``precursor_match_mode='window'`` but the batch carries no windows, or a
            row is NaN.
        IsolationWindowInvalid
            If a window-mode tensor has invalid shape or values.
        """
        if "isolation_windows" not in batch:
            if self.precursor_match_mode == "window":
                raise IsolationWindowMissing(
                    "precursor_match_mode='window' but this batch carries no isolation windows. "
                    "Provide isolation windows or use precursor_match_mode='ppm'."
                )
            return None
        isolation_windows = batch["isolation_windows"]
        if self.precursor_match_mode == "window":
            validate_isolation_window_tensor(isolation_windows, expected_rows=batch["spectra"].size(0))
        return isolation_windows

    def _autoregressive_greedy_decode(  # noqa: PLR0913
        self,
        encoder_outputs: BaseModelOutput,
        encoder_attention_mask: torch.Tensor,
        batch: BatchDict,
        context: torch.Tensor | None = None,
        encoder_mz: torch.Tensor | None = None,
        *,
        decode_direction: DecodeDirection,
    ) -> InferenceOutput:
        """Perform autoregressive greedy decoding.

        Parameters
        ----------
        encoder_outputs : BaseModelOutput
            Encoder outputs containing hidden states.
        encoder_attention_mask : torch.Tensor
            Attention mask for encoder outputs.
        batch : BatchDict
            Batch dictionary containing spectra, precursors, gt_tokens, spec_idx.
        context : torch.Tensor, optional
            Projected context vectors for conditioning.
        encoder_mz : torch.Tensor, optional
            Encoder m/z values for cross-attention RoPE.
        decode_direction : DecodeDirection
            Direction whose decoder generates the sequence.

        Returns
        -------
        InferenceOutput
            Output container with logits, predictions, confidences, and metadata.
        """
        decode_direction = validate_decode_direction(decode_direction)
        decoder = self.decoders[decode_direction]
        batch_size = batch["spectra"].size(0)
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]
        spec_idx = batch["spec_idx"]
        isolation_windows = self._resolve_isolation_windows(batch)

        target_length = gt_tokens.size(1) if gt_tokens is not None else None
        # Start with CLS token
        decoder_input = torch.full((batch_size, 1), self.alphabet.cls_idx, dtype=torch.long, device=self.device)

        # Store all logits and probabilities for each position
        all_logits = []
        all_probs = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        use_cache = self.use_kv_cache
        cache = self._create_kv_cache(1) if use_cache else None
        next_token = decoder_input[:, -1:]

        # Decode autoregressively
        for step in range(self.max_length):
            # Get logits for the last position only (batch_size, vocab_size).
            if use_cache:
                if step == 0:
                    # Prefill: embed the precursor slot + the [cls] seed.
                    current_logits = decoder(
                        decoder_input,
                        precursors,
                        encoder_outputs.last_hidden_state,
                        encoder_attention_mask,
                        encoder_mz,
                        context=context,
                        mass_basis=self.mass_basis,
                        past_key_values=cache,
                    ).logits[:, -1, :]
                else:
                    # Increment: feed only the newest token plus its absolute
                    # cumulative mass computed from the full running sequence.
                    cum_mass = compute_cumulative_mass(decoder_input, decoder.token_masses)
                    current_logits = decoder(
                        next_token,
                        precursors,
                        encoder_outputs.last_hidden_state,
                        encoder_attention_mask,
                        encoder_mz,
                        context=context,
                        mass_basis=self.mass_basis,
                        past_key_values=cache,
                        step_mass_last=cum_mass[:, -1:],
                    ).logits[:, -1, :]
            else:
                current_logits = decoder(
                    decoder_input,
                    precursors,
                    encoder_outputs.last_hidden_state,
                    encoder_attention_mask,
                    encoder_mz,
                    context=context,
                    mass_basis=self.mass_basis,
                ).logits[:, -1, :]

            current_probs = self.softmax(current_logits.unsqueeze(1)).squeeze(1)  # (batch_size, vocab_size)

            # Get next token greedily
            next_token = torch.argmax(current_probs, dim=-1, keepdim=True)  # (batch_size, 1)

            # Store logits and probs
            all_logits.append(current_logits)
            all_probs.append(torch.max(current_probs, dim=-1).values)

            # Append next token to sequence
            decoder_input = torch.cat([decoder_input, next_token], dim=1)

            # Check if finished (hit EOS token)
            finished |= next_token.squeeze(1) == self.alphabet.eos_idx
            if finished.all():
                break

        # Stack all logits: (batch_size, seq_len, vocab_size)
        logits = torch.stack(all_logits, dim=1)

        # Get greedy prediction (excluding CLS token at position 0)
        greedy_prediction = decoder_input[:, 1:]  # (batch_size, seq_len)
        probs_tensor = torch.stack(all_probs, dim=1)  # (batch_size, seq_len)

        greedy_prediction, valid_mask = self.alphabet.trim_after_eos(greedy_prediction)
        logits = logits.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        probs_tensor = probs_tensor.masked_fill(~valid_mask, 1.0)

        # Adjust to target length if specified (for loss computation with ground truth)
        if target_length is not None:
            greedy_prediction, _ = self.alphabet.pad_to_length(greedy_prediction, target_length, return_mask=True)
            logits, logits_pad_mask = self.alphabet.pad_to_length(logits, target_length, dim=1, return_mask=True)
            probs_tensor, probs_pad_mask = self.alphabet.pad_to_length(probs_tensor, target_length, return_mask=True)
            logits = logits.masked_fill(logits_pad_mask, 0.0)
            probs_tensor = probs_tensor.masked_fill(probs_pad_mask, 1.0)

        # Calculate confidence scores: mean top-token probability, minus the same
        # 1.0 precursor-mass penalty the beam path applies so mass-invalid
        # sequences can never outrank mass-valid ones during fusion.
        mask = greedy_prediction != self.alphabet.padding_idx
        conf = (probs_tensor * mask.float()).sum(dim=1) / mask.float().sum(dim=1)
        matches_precursor = self._compute_precursor_match_mask(
            greedy_prediction.unsqueeze(1), precursors, isolation_windows
        ).squeeze(1)
        conf = conf - (~matches_precursor).to(dtype=conf.dtype)
        token_scores = aligned_values_to_canonical_order(
            probs_tensor.masked_fill(~mask, 0.0), greedy_prediction, decode_direction, self.alphabet
        )
        greedy_prediction = to_canonical_token_order(greedy_prediction, decode_direction, self.alphabet)

        return InferenceOutput(
            logits=logits,
            logits_decode_direction=decode_direction,
            conf=conf,
            prediction=greedy_prediction,
            spec_idx=spec_idx,
            source_file=batch.get("source_file"),
            source_spectrum_id=batch.get("source_spectrum_id"),
            gt_tokens=gt_tokens,
            precursors=precursors,
            isolation_windows=isolation_windows,
            token_scores=token_scores,
        )

    def _compute_precursor_match_mask(
        self,
        predictions: torch.Tensor,
        precursors: torch.Tensor,
        isolation_windows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Determine whether predicted peptides fit the precursor isolation window.

        Parameters
        ----------
        predictions : torch.Tensor
            Generated token IDs, shape (batch_size, num_return_sequences, seq_len).
        precursors : torch.Tensor
            Precursor information tensor, shape (batch_size, >=3).
        isolation_windows : torch.Tensor | None, optional
            Optional per-spectrum window tensor with columns
            ``[target_mz, lower_offset, upper_offset]``.

        Returns
        -------
        torch.Tensor
            Boolean mask, shape (batch_size, num_return_sequences), indicating
            whether each peptide falls inside any isotope-adjusted isolation window.
        """
        batch_size, num_return_sequences, _ = predictions.shape
        device = predictions.device
        flat_predictions = predictions.view(batch_size * num_return_sequences, -1)

        charges = precursors[:, 1].to(device=device, dtype=torch.float32).repeat_interleave(num_return_sequences)
        calc_mzs = self.alphabet.calc_mass_batch_from_tokens(flat_predictions, charges)
        lower_bounds, upper_bounds = compute_isotope_adjusted_precursor_bounds(
            precursors=precursors,
            isolation_windows=isolation_windows,
            precursor_mass_tol=self.precursor_mass_tol,
            isotope_error_range=self.isotope_error_range,
            precursor_match_mode=self.precursor_match_mode,
            device=device,
            dtype=calc_mzs.dtype,
            repeat_interleave=num_return_sequences,
        )
        matches = ((calc_mzs[:, None] >= lower_bounds) & (calc_mzs[:, None] <= upper_bounds)).any(dim=1)

        return matches.view(batch_size, num_return_sequences)

    def _compute_beam_confidence(
        self,
        gen_output: Any,
        batch_size: int,
        precursors: torch.Tensor,
        predictions: torch.Tensor,
        isolation_windows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute final beam confidence as the geometric mean of per-token probabilities.

        The sequence-level mean log-probability is exponentiated, yielding the
        geometric mean of per-token probabilities (length-invariant, in ``(0, 1]``).
        A penalty of 1.0 is then subtracted for any beam whose mass does not match
        the precursor isolation window.

        Parameters
        ----------
        gen_output : Any
            Generation output from HuggingFace's generate() method.
        batch_size : int
            Batch size.
        precursors : torch.Tensor
            Precursor information tensor.
        predictions : torch.Tensor
            Generated predictions.
        isolation_windows : torch.Tensor | None, optional
            Optional per-spectrum isolation windows.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Confidence scores with shape ``(batch_size, num_return_sequences)``
            and per-token probabilities aligned with ``predictions``.
        """
        num_return_sequences = self.generation_config.num_return_sequences
        scores_1d, token_probs_1d = self._compute_sequence_scores_from_token_scores(
            gen_output=gen_output,
            predictions=predictions,
            batch_size=batch_size,
        )

        if num_return_sequences > 1:
            scores = einops.rearrange(scores_1d, "(b n) -> b n", b=batch_size, n=num_return_sequences)
            token_probs = einops.rearrange(token_probs_1d, "(b n) l -> b n l", b=batch_size, n=num_return_sequences)
        else:
            scores = scores_1d[:batch_size].unsqueeze(1)
            token_probs = token_probs_1d[:batch_size].unsqueeze(1)

        conf = torch.exp(scores)
        matches_precursor = self._compute_precursor_match_mask(predictions, precursors, isolation_windows)
        penalty = (~matches_precursor).to(dtype=conf.dtype)
        return conf - penalty, token_probs

    def _compute_sequence_scores_from_token_scores(
        self,
        gen_output: Any,
        predictions: torch.Tensor,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute sequence-level mean log-probability from generation outputs.

        The log-probability of the actually-selected token at every decoding step
        is recovered with HuggingFace's ``compute_transition_scores`` (which follows
        ``beam_indices`` for beam search), then averaged over the positions up to and
        including each sequence's first EOS. Beam search pads finished hypotheses to
        the batch's longest generation; counting that filler would inflate the
        exponentiated confidence by an amount set by the batch's longest sequence.
        Exponentiating this mean in ``_compute_beam_confidence`` yields the geometric
        mean of per-token probabilities. We do not use HuggingFace's
        ``sequences_scores`` directly so the same code path serves both beam and
        single-beam generation.

        Parameters
        ----------
        gen_output : Any
            Generation output from HuggingFace's ``generate()`` method. Must contain
            ``scores`` (per-step logits) and ``sequences``; ``beam_indices`` is used
            when present.
        predictions : torch.Tensor
            Generated token IDs, shape ``(batch_size, num_return_sequences, seq_len)``.
        batch_size : int
            Number of spectra in the batch.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Mean log-probability for each sequence, shape
            ``(batch_size * num_return_sequences,)``, and per-token probabilities
            aligned index-for-index with ``sequences`` (zero at the CLS seed and
            beyond each sequence's first EOS).
        """
        num_return_sequences = self.generation_config.num_return_sequences
        flat_predictions = einops.rearrange(predictions, "b n l -> (b n) l")

        token_scores = gen_output.get("scores", None)
        if token_scores is None or len(token_scores) == 0:
            raise ValueError("generation output does not contain token-level scores.")

        sequences = gen_output.get("sequences", None)
        if sequences is None:
            raise ValueError("generation output does not contain sequences needed to compute transition scores.")

        beam_indices = gen_output.get("beam_indices", None)

        transition_scores = self.compute_transition_scores(
            sequences=sequences,
            scores=token_scores,
            beam_indices=beam_indices,
            normalize_logits=True,
        )

        if transition_scores.size(0) != flat_predictions.size(0):
            raise ValueError(
                "sequence score count does not match flattened predictions: "
                f"{transition_scores.size(0)} != {flat_predictions.size(0)}"
            )

        generated_tokens = sequences[:, -transition_scores.size(1) :]
        _, valid_mask = self.alphabet.trim_after_eos(generated_tokens)
        valid_mask &= generated_tokens != self.alphabet.padding_idx
        transition_scores = transition_scores.masked_fill(~valid_mask, 0.0)
        token_counts = valid_mask.sum(dim=1).clamp_min(1)
        sequence_scores = transition_scores.sum(dim=1) / token_counts

        token_probs = functional.pad(
            torch.exp(transition_scores).masked_fill(~valid_mask, 0.0),
            (sequences.size(1) - transition_scores.size(1), 0),
        )

        limit = batch_size * num_return_sequences
        return sequence_scores[:limit], token_probs[:limit]

    @staticmethod
    def _sort_predictions_by_confidence(
        predictions: torch.Tensor,
        conf: torch.Tensor,
        token_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sort beam predictions by descending adjusted confidence.

        Parameters
        ----------
        predictions : torch.Tensor
            Predicted token IDs with shape ``(batch_size, num_return_sequences, seq_len)``.
        conf : torch.Tensor
            Adjusted confidence scores with shape ``(batch_size, num_return_sequences)``.
        token_scores : torch.Tensor
            Per-token probabilities aligned with ``predictions`` (same shape).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Predictions, confidence scores, and token scores sorted along the
            beam dimension.
        """
        sorted_indices = torch.argsort(conf, dim=1, descending=True)
        sorted_conf = torch.gather(conf, dim=1, index=sorted_indices)
        expanded = sorted_indices.unsqueeze(-1).expand(-1, -1, predictions.size(-1))
        sorted_predictions = torch.gather(predictions, dim=1, index=expanded)
        sorted_token_scores = torch.gather(token_scores, dim=1, index=expanded)
        return sorted_predictions, sorted_conf, sorted_token_scores

    def _create_generation_constraints(
        self,
        precursors: torch.Tensor,
        isolation_windows: torch.Tensor | None = None,
        *,
        decode_direction: DecodeDirection,
    ) -> tuple[LogitsProcessorList, StoppingCriteriaList]:
        """Create Casanovo-style generation constraints.

        All constraints are enforced through LogitsProcessors which mask invalid
        tokens by setting their scores to -inf. This is more efficient than
        StoppingCriteria as it prevents invalid sequences from being explored.

        Parameters
        ----------
        precursors : torch.Tensor
            Precursor information, shape (batch_size, >=3).
        isolation_windows : torch.Tensor | None, optional
            Optional per-spectrum window tensor with columns
            ``[target_mz, lower_offset, upper_offset]``.
        decode_direction : DecodeDirection
            Direction whose terminal-modification boundary the constraints enforce.

        Returns
        -------
        logits_processor : LogitsProcessorList
            List of logits processors for constraint enforcement.
        stopping_criteria : StoppingCriteriaList
            Empty list since constraints are enforced via LogitsProcessors.
        """
        decode_direction = validate_decode_direction(decode_direction)
        processors = [
            # Prevent generation of the padding token which leads to empty sequences in greedy decoding.
            PadTokenLogitsProcessor(pad_token_id=self.alphabet.padding_idx, eos_token_id=self.alphabet.eos_idx),
            # Enforce minimum length before allowing EOS
            MinimumLengthLogitsProcessor(
                min_length=self.min_peptide_len,
                eos_token_id=self.alphabet.eos_idx,
            ),
            # Keep standalone terminal modifications at the correct model-order boundary.
            TerminalModificationLogitsProcessor(
                n_term_indices=self.alphabet.possible_n_term_mod_tokens.to(precursors.device),
                c_term_indices=self.alphabet.possible_c_term_mod_tokens.to(precursors.device),
                eos_token_id=self.alphabet.eos_idx,
                min_length=self.min_peptide_len,
                decode_direction=decode_direction,
            ),
        ]

        processors.append(
            PrecursorMassLogitsProcessor(
                precursors=precursors,
                alphabet=self.alphabet,
                precursor_mass_tol=self.precursor_mass_tol,
                isotope_error_range=self.isotope_error_range,
                eos_token_id=self.alphabet.eos_idx,
                num_beams=self.generation_config.num_beams,
                isolation_windows=isolation_windows,
                precursor_match_mode=self.precursor_match_mode,
            )
        )

        logits_processor = LogitsProcessorList(processors)

        # No stopping criteria needed - constraints are enforced by processors
        stopping_criteria = StoppingCriteriaList([])

        return logits_processor, stopping_criteria

    def _constrained_generation(  # noqa: PLR0913
        self,
        encoder_outputs: BaseModelOutput,
        encoder_attention_mask: torch.Tensor,
        batch: BatchDict,
        context: torch.Tensor | None = None,
        encoder_mz: torch.Tensor | None = None,
        *,
        decode_direction: DecodeDirection,
    ) -> InferenceOutput:
        """Perform constrained generation using beam search with optional constraints.

        Parameters
        ----------
        encoder_outputs : BaseModelOutput
            Encoder outputs containing hidden states.
        encoder_attention_mask : torch.Tensor
            Attention mask for encoder outputs.
        batch : BatchDict
            Batch dictionary containing spectra, precursors, gt_tokens, spec_idx.
        context : torch.Tensor, optional
            Projected context vectors for conditioning.
        encoder_mz : torch.Tensor, optional
            Encoder m/z values for cross-attention RoPE.
        decode_direction : DecodeDirection
            Direction whose decoder generates the sequence.

        Returns
        -------
        InferenceOutput
            Output container with generated sequences, confidence scores, and config.
        """
        decode_direction = validate_decode_direction(decode_direction)
        batch_size = batch["spectra"].size(0)
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]
        spec_idx = batch["spec_idx"]
        isolation_windows = self._resolve_isolation_windows(batch)

        decoder_start = torch.full((batch_size, 1), self.alphabet.cls_idx, dtype=torch.long, device=self.device)

        gen_kwargs = {
            "decoder_input_ids": decoder_start,
            "encoder_outputs": encoder_outputs,
            "encoder_attention_mask": encoder_attention_mask,
            "precursors": precursors,
            "encoder_mz": encoder_mz,
            "context": context,
            "decode_direction": decode_direction,
            "generation_config": self.generation_config,
        }

        if self.use_constraints:
            logits_processor, stopping_criteria = self._create_generation_constraints(
                precursors=precursors,
                isolation_windows=isolation_windows,
                decode_direction=decode_direction,
            )
            gen_kwargs["logits_processor"] = logits_processor
            gen_kwargs["stopping_criteria"] = stopping_criteria

        gen_kwargs["return_dict_in_generate"] = True
        gen_kwargs.setdefault("output_scores", True)

        # Keep use_cache call-local so the setting does not persist across generate() calls.
        use_cache = self.use_kv_cache
        gen_kwargs["use_cache"] = use_cache
        if use_cache:
            gen_kwargs["past_key_values"] = self._create_kv_cache(self.generation_config.num_beams)

        gen_output = self.generate(**gen_kwargs)

        gen_ids = gen_output.sequences

        if self.generation_config.num_return_sequences > 1:
            gen_ids = einops.rearrange(gen_ids, "(b n) l -> b n l", n=self.generation_config.num_return_sequences)
        else:
            gen_ids = gen_ids.unsqueeze(1)

        gen_ids, _ = self.alphabet.trim_after_eos(gen_ids)

        beam_conf, token_scores = self._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=batch_size,
            precursors=precursors,
            predictions=gen_ids,
            isolation_windows=isolation_windows,
        )
        gen_ids, beam_conf, token_scores = self._sort_predictions_by_confidence(gen_ids, beam_conf, token_scores)
        token_scores = aligned_values_to_canonical_order(token_scores, gen_ids, decode_direction, self.alphabet)
        gen_ids = to_canonical_token_order(gen_ids, decode_direction, self.alphabet)

        return InferenceOutput(
            prediction=gen_ids,
            conf=beam_conf,
            spec_idx=spec_idx,
            source_file=batch.get("source_file"),
            source_spectrum_id=batch.get("source_spectrum_id"),
            gt_tokens=gt_tokens,
            precursors=precursors,
            isolation_windows=isolation_windows,
            gen_config=self.generation_config.to_dict(),
            token_scores=token_scores,
        )

    def _align_logits_with_targets(
        self, gt_tokens: torch.Tensor, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Align logits with ground truth by dropping the leading CLS token.

        Parameters
        ----------
        gt_tokens : torch.Tensor
            Ground truth token IDs, shape (batch_size, seq_len), including CLS token.
        logits : torch.Tensor
            Model logits, shape (batch_size, seq_len, vocab_size).

        Returns
        -------
        val_targets : torch.Tensor
            Ground truth without leading CLS, shape (batch_size, seq_len - 1).
        val_logits : torch.Tensor
            Logits aligned to target length, shape (batch_size, target_len, vocab_size).
        """
        # Drop the leading CLS token from the targets so logits line up with predicted tokens.
        val_targets = gt_tokens[:, 1:]
        target_len = val_targets.size(1)
        val_logits = logits[:, :target_len, :]
        return val_targets, val_logits

    def _validate_forward_inputs(
        self,
        encoder_outputs: BaseModelOutput | None,
        precursors: torch.Tensor | None,
        encoder_attention_mask: torch.Tensor | None,
    ) -> None:
        """Validate the inputs to the forward method."""
        if encoder_outputs is None:
            raise ValueError("encoder_outputs must be provided.")
        if precursors is None:
            raise ValueError("precursors must be provided to condition generation.")
        if encoder_attention_mask is None:
            raise ValueError(
                "encoder_attention_mask must be provided; encode_inputs returns it with the encoder outputs."
            )
