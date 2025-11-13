"""Mixin classes for the de novo peptide sequencing model."""

from typing import Any

import einops
import torch
from alphabase.constants.atom import MASS_ISOTOPE
from torch.nn import functional
from transformers.generation import LogitsProcessorList, StoppingCriteriaList  # type: ignore
from transformers.generation.beam_search import BeamSearchScorer
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    NTerminalModificationLogitsProcessor,
    PadTokenLogitsProcessor,
    PrecursorMassLogitsProcessor,
)
from alphanovo.model.outputs import InferenceOutput


class EncoderDecoderGenerationMixin:
    """
    Mixin class that provides GenerationMixin compatibility for encoder-decoder models.

    This class contains all the methods required to make a model compatible with
    HuggingFace's GenerationMixin. It assumes the inheriting class has the following
    attributes:
    - encoder: The encoder model component
    - decoder: The decoder model component
    - config: A PretrainedConfig object
    - alphabet: An Alphabet object with padding_idx, eos_idx, cls_idx

    Class Properties Required for GenerationMixin
    ----------------------------------------------
    base_model_prefix : str
        Prefix for the base model (default: "alphanovo")
    main_input_name : str
        Name of the main input (default: "spectra")
    _is_stateful : bool
        Whether the model is stateful (default: True)
    _supports_cache_class : bool
        Whether the model supports cache class (default: False)
    """

    # Properties required for GenerationMixin
    base_model_prefix: str = "alphanovo"
    main_input_name: str = "spectra"
    _is_stateful: bool = True
    _supports_cache_class: bool = False

    def get_encoder(self) -> Any:
        """
        Get the encoder component.

        This method is required for the GenerationMixin to work.

        Returns
        -------
        Any
            The encoder model component.
        """
        return self.encoder  # type: ignore[attr-defined]

    def get_decoder(self) -> Any:
        """
        Get the decoder component.

        This method is required for the GenerationMixin to work.

        Returns
        -------
        Any
            The decoder model component.
        """
        return self.decoder  # type: ignore[attr-defined]

    def encode_inputs(self, spectra: torch.Tensor) -> tuple[BaseModelOutput, torch.Tensor]:
        """
        Encode the input spectra.

        Parameters
        ----------
        spectra : torch.Tensor
            The input spectra to encode.

        Returns
        -------
        tuple[BaseModelOutput, torch.Tensor]
            A tuple containing:
            - BaseModelOutput with the encoded representations
            - Attention mask tensor
        """
        memories, mem_masks = self.encoder(spectra)  # type: ignore[attr-defined]
        return BaseModelOutput(last_hidden_state=memories), mem_masks

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **model_kwargs: Any) -> dict[str, Any]:
        """
        Prepare the inputs for generation.

        Parameters
        ----------
        input_ids : torch.Tensor
            The input token IDs.
        **model_kwargs : Any
            Additional model keyword arguments.

        Returns
        -------
        dict[str, Any]
            Dictionary containing prepared inputs for generation.
        """
        return {
            "input_ids": input_ids,
            "encoder_outputs": model_kwargs.get("encoder_outputs"),
            "encoder_attention_mask": model_kwargs.get("encoder_attention_mask"),
            "precursors": model_kwargs.get("precursors"),
            # NOTE: beam_scorer is passed through but not actually used by forward().
            # It's included here to satisfy HuggingFace's validation.
            "beam_scorer": model_kwargs.get("beam_scorer"),
        }

    def prepare_logits_for_generation(self, logits: torch.Tensor, cur_len: int, **kwargs: dict) -> torch.Tensor:
        """
        Prepare the logits for generation.

        This method can be used to modify logits before generation, e.g., to disallow
        special tokens by setting their logits to -inf.

        Parameters
        ----------
        logits : torch.Tensor
            The logits to prepare.
        cur_len : int
            The current sequence length.
        **kwargs : dict
            Additional keyword arguments.

        Returns
        -------
        torch.Tensor
            The prepared logits.
        """
        return logits

    def _expand_inputs_for_generation(
        self, input_ids: torch.Tensor, expand_size: int = 1, **model_kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """
        Expand the inputs for generation.

        This method is required for beam search and other generation strategies that
        require duplicating inputs.

        Parameters
        ----------
        input_ids : torch.Tensor
            The input token IDs.
        expand_size : int, optional
            The expansion factor (default: 1).
        **model_kwargs : Any
            Additional model keyword arguments.

        Returns
        -------
        tuple[torch.Tensor, dict[str, Any]]
            A tuple containing:
            - Expanded input_ids
            - Dictionary with expanded model kwargs
        """
        config = self.config  # type: ignore[attr-defined]
        if config.is_encoder_decoder:
            enc_out = model_kwargs.get("encoder_outputs")
            model_kwargs["encoder_outputs"] = BaseModelOutput(
                last_hidden_state=enc_out.last_hidden_state.repeat_interleave(expand_size, dim=0)  # type: ignore[possibly-unbound]
            )

        if model_kwargs.get("encoder_attention_mask") is not None:
            model_kwargs["encoder_attention_mask"] = model_kwargs["encoder_attention_mask"].repeat_interleave(
                expand_size, dim=0
            )

        if model_kwargs.get("precursors") is not None:
            model_kwargs["precursors"] = model_kwargs["precursors"].repeat_interleave(expand_size, dim=0)

        input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        return input_ids, model_kwargs


class InferenceHelpersMixin:
    """
    Mixin class providing helper methods for inference and generation.

    This class contains private helper methods used during inference and generation.
    It assumes the inheriting class has the following attributes:
    - alphabet: An Alphabet object with padding_idx, eos_idx, cls_idx
    - decoder: The decoder model component
    - device: The device the model is on
    - max_length: Maximum sequence length
    - min_peptide_len: Minimum peptide length
    - precursor_mass_tol: Precursor mass tolerance
    - isotope_error_range: Isotope error range tuple
    - generation_config: GenerationConfig object
    - softmax: Softmax layer
    """

    def _autoregressive_greedy_decode(
        self,
        encoder_outputs: BaseModelOutput,
        encoder_attention_mask: torch.Tensor,
        batch: BatchDict,
    ) -> InferenceOutput:
        """
        Perform autoregressive greedy decoding.

        Parameters
        ----------
        encoder_outputs : BaseModelOutput
            Encoder outputs containing hidden states.
        encoder_attention_mask : torch.Tensor
            Attention mask for encoder outputs.
        precursors : torch.Tensor
            Precursor information (m/z, charge, mass).
        batch : BatchDict
            Batch dictionary containing the keys specified in BatchDict.

        Returns
        -------
        InferenceOutput
            Output container with logits, predictions, confidences, and other metadata.
        """
        batch_size = batch["spectra"].size(0)
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]
        spec_idx = batch["spec_idx"]

        target_length = gt_tokens.size(1) if gt_tokens is not None else None
        # Start with CLS token
        decoder_input = torch.full((batch_size, 1), self.alphabet.cls_idx, dtype=torch.long, device=self.device)  # type: ignore[attr-defined]

        # Store all logits and probabilities for each position
        all_logits = []
        all_probs = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)  # type: ignore[attr-defined]

        # Decode autoregressively
        for _ in range(self.max_length):  # type: ignore[attr-defined]
            # Get logits for current sequence
            logits, _ = self.decoder(  # type: ignore[attr-defined]
                decoder_input, precursors, encoder_outputs.last_hidden_state, encoder_attention_mask
            )

            # Get logits and probs for the last position only
            current_logits = logits[:, -1, :]  # (batch_size, vocab_size)
            current_probs = self.softmax(current_logits.unsqueeze(1)).squeeze(1)  # type: ignore[attr-defined]  # (batch_size, vocab_size)

            # Get next token greedily
            next_token = torch.argmax(current_probs, dim=-1, keepdim=True)  # (batch_size, 1)

            # Store logits and probs
            all_logits.append(current_logits)
            all_probs.append(torch.max(current_probs, dim=-1).values)

            # Append next token to sequence
            decoder_input = torch.cat([decoder_input, next_token], dim=1)

            # Check if finished (hit EOS token)
            finished |= next_token.squeeze(1) == self.alphabet.eos_idx  # type: ignore[attr-defined]
            if finished.all():
                break

        # Stack all logits: (batch_size, seq_len, vocab_size)
        logits = torch.stack(all_logits, dim=1)

        # Get greedy prediction (excluding CLS token at position 0)
        greedy_prediction = decoder_input[:, 1:]  # (batch_size, seq_len)
        probs_tensor = torch.stack(all_probs, dim=1)  # (batch_size, seq_len)

        greedy_prediction, valid_mask = self._apply_stop_token_padding(greedy_prediction)
        logits = logits.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        probs_tensor = probs_tensor.masked_fill(~valid_mask, 1.0)

        # Adjust to target length if specified (for loss computation with ground truth)
        if target_length is not None:
            current_length = greedy_prediction.size(1)
            if current_length < target_length:
                pad_length = target_length - current_length
                greedy_prediction = torch.nn.functional.pad(
                    greedy_prediction,
                    (0, pad_length),
                    value=self.alphabet.padding_idx,  # type: ignore[attr-defined]
                )
                logits = torch.nn.functional.pad(logits, (0, 0, 0, pad_length), value=0.0)
                probs_tensor = torch.nn.functional.pad(probs_tensor, (0, pad_length), value=1.0)
            elif current_length > target_length:
                greedy_prediction = greedy_prediction[:, :target_length]
                logits = logits[:, :target_length, :]
                probs_tensor = probs_tensor[:, :target_length]

        # Calculate confidence scores
        mask = greedy_prediction != self.alphabet.padding_idx  # type: ignore[attr-defined]
        conf = (probs_tensor * mask.float()).sum(dim=1) / mask.float().sum(dim=1)

        return InferenceOutput(
            logits=logits,
            conf=conf,
            prediction=greedy_prediction,
            spec_idx=spec_idx,
            gt_tokens=gt_tokens,
            precursors=precursors,
        )

    def _apply_stop_token_padding(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Replace positions following the first <eos> token with padding.

        Parameters
        ----------
        tokens : torch.Tensor
            Predicted token IDs of shape ``(batch, seq_len)`` or
            ``(batch, num_return_sequences, seq_len)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The updated tokens with post-EOS positions set to ``padding_idx`` and a
            boolean mask where True denotes positions up to and including the first
            EOS (or the full sequence if EOS is absent).
        """
        if tokens.dim() == 0:
            return tokens, torch.zeros_like(tokens, dtype=torch.bool)
        if tokens.dim() == 3:
            batch, beams, seq_len = tokens.shape
            reshaped = tokens.view(-1, seq_len)
            trimmed, mask = self._apply_stop_token_padding(reshaped)
            return trimmed.view(batch, beams, seq_len), mask.view(batch, beams, seq_len)
        if tokens.dim() != 2:
            raise ValueError(f"Expected 2D or 3D tensor, got {tokens.dim()}D")

        batch_size, seq_len = tokens.shape
        if seq_len == 0:
            empty_mask = torch.zeros_like(tokens, dtype=torch.bool)
            return tokens, empty_mask

        eos_positions = tokens == self.stop_token  # type: ignore[attr-defined]
        eos_found = eos_positions.any(dim=1)
        first_eos_idx = torch.where(
            eos_found,
            eos_positions.float().argmax(dim=1).to(dtype=torch.long),
            torch.full((batch_size,), seq_len - 1, device=tokens.device, dtype=torch.long),
        )

        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(batch_size, -1)
        valid_mask = positions <= first_eos_idx.unsqueeze(1)

        trimmed_tokens = tokens.clone()
        trimmed_tokens = trimmed_tokens.masked_fill(~valid_mask, self.alphabet.padding_idx)  # type: ignore[attr-defined]

        return trimmed_tokens, valid_mask

    def _compute_precursor_match_mask(
        self,
        predictions: torch.Tensor,
        precursors: torch.Tensor,
    ) -> torch.Tensor:
        """
        Determine whether each predicted peptide fits the precursor m/z tolerance.

        Parameters
        ----------
        predictions : torch.Tensor
            Generated token IDs of shape (batch_size, num_return_sequences, seq_len).
        precursors : torch.Tensor
            Precursor information tensor of shape (batch_size, 3).

        Returns
        -------
        torch.Tensor
            Boolean mask of shape (batch_size, num_return_sequences) indicating
            whether each peptide matches the precursor tolerance.
        """
        batch_size, num_return_sequences, _ = predictions.shape
        device = predictions.device

        flat_predictions = predictions.view(batch_size * num_return_sequences, -1)

        charges = precursors[:, 1].to(device=device, dtype=torch.float32)
        precursor_mzs = precursors[:, 2].to(device=device, dtype=torch.float32)

        charges = charges.repeat_interleave(num_return_sequences)
        precursor_mzs = precursor_mzs.repeat_interleave(num_return_sequences)

        calc_mzs = self.alphabet.calc_mass_batch_from_tokens(flat_predictions, charges)  # type: ignore[attr-defined]

        matches = torch.zeros_like(calc_mzs, dtype=torch.bool)
        for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):  # type: ignore[attr-defined]
            target_mz = precursor_mzs - isotope * MASS_ISOTOPE / charges
            # PPM error is referenced to the observed precursor m/z to stay consistent with vendor tooling.
            delta_mass_ppm = ((calc_mzs - target_mz) / precursor_mzs) * 1e6
            matches |= delta_mass_ppm.abs() <= self.precursor_mass_tol  # type: ignore[attr-defined]

        return matches.view(batch_size, num_return_sequences)

    def _compute_beam_confidence(
        self,
        gen_output: Any,
        batch_size: int,
        precursors: torch.Tensor,
        predictions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute final beam confidence from HuggingFace sequence scores.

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

        Returns
        -------
        torch.Tensor
            Confidence scores of shape (batch_size, num_return_sequences).
        """
        num_return_sequences = self.generation_config.num_return_sequences  # type: ignore[attr-defined]
        scores_1d = gen_output.get("sequences_scores", None)
        if scores_1d is None:
            scores_1d = self._compute_sequence_scores_from_token_scores(
                gen_output=gen_output,
                predictions=predictions,
                batch_size=batch_size,
            )

        if num_return_sequences > 1:
            scores = einops.rearrange(scores_1d, "(b n) -> b n", b=batch_size, n=num_return_sequences)
        else:
            scores = scores_1d[:batch_size].unsqueeze(1)

        matches_precursor = self._compute_precursor_match_mask(predictions, precursors)
        penalty = (~matches_precursor).to(dtype=scores.dtype)
        if torch.any(penalty):
            scores = scores - penalty

        return torch.exp(scores)

    def _compute_sequence_scores_from_token_scores(
        self,
        gen_output: Any,
        predictions: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """
        Derive sequence-level scores from token-level logits when sequences_scores are unavailable.
        """
        token_scores = gen_output.get("scores", None)
        if token_scores is None or len(token_scores) == 0:
            raise ValueError(
                "sequence scores are unavailable and generation output does not contain token-level scores."
            )

        num_return_sequences = self.generation_config.num_return_sequences  # type: ignore[attr-defined]
        flat_predictions = einops.rearrange(predictions, "b n l -> (b n) l")

        # Drop the explicit BOS token if present - generate() prepends it to every sequence.
        if torch.all(flat_predictions[:, 0] == self.alphabet.cls_idx):  # type: ignore[attr-defined]
            flat_predictions = flat_predictions[:, 1:]

        max_generated_steps = len(token_scores)
        if flat_predictions.size(1) < max_generated_steps:
            pad_width = max_generated_steps - flat_predictions.size(1)
            pad_tokens = flat_predictions.new_full(
                (flat_predictions.size(0), pad_width),
                self.alphabet.padding_idx,  # type: ignore[attr-defined]
            )
            flat_predictions = torch.cat([flat_predictions, pad_tokens], dim=1)
        elif flat_predictions.size(1) > max_generated_steps:
            flat_predictions = flat_predictions[:, :max_generated_steps]

        log_probs_per_step = []
        for step_idx, step_scores in enumerate(token_scores):
            log_probs = functional.log_softmax(step_scores, dim=-1)
            step_tokens = flat_predictions[:, step_idx].unsqueeze(-1)
            log_probs_per_step.append(log_probs.gather(-1, step_tokens).squeeze(-1))

        stacked_log_probs = torch.stack(log_probs_per_step, dim=1)
        valid_mask = flat_predictions != self.alphabet.padding_idx  # type: ignore[attr-defined]
        stacked_log_probs = stacked_log_probs.masked_fill(~valid_mask, 0.0)

        sequence_scores = stacked_log_probs.sum(dim=1)
        return sequence_scores[: batch_size * num_return_sequences]

    def _create_generation_constraints(
        self,
        precursors: torch.Tensor,
    ) -> tuple[LogitsProcessorList, StoppingCriteriaList]:
        """
        Create Casanovo-style generation constraints.

        All constraints are enforced through LogitsProcessors which mask invalid
        tokens by setting their scores to -inf. This approach is more efficient
        than using StoppingCriteria as it prevents invalid sequences from being
        explored in the first place.

        Parameters
        ----------
        precursors : torch.Tensor of shape (batch_size, 3)
            Precursor information for each spectrum.

        Returns
        -------
        logits_processor : LogitsProcessorList
            List of logits processors for constraint enforcement.
        stopping_criteria : StoppingCriteriaList
            Empty list - all constraints are enforced via LogitsProcessors.
        """
        processors = [
            # Prevent generation of the padding token which leads to empty sequences in greedy decoding.
            PadTokenLogitsProcessor(pad_token_id=int(self.alphabet.padding_idx)),  # type: ignore[attr-defined]
            # Enforce minimum length before allowing EOS
            MinimumLengthLogitsProcessor(
                min_length=self.min_peptide_len,  # type: ignore[attr-defined]
                bos_token_id=self.alphabet.cls_idx,  # type: ignore[attr-defined]
                eos_token_id=self.alphabet.eos_idx,  # type: ignore[attr-defined]
            ),
            # Prevent invalid N-terminal modifications
            NTerminalModificationLogitsProcessor(
                n_term_indices=self.alphabet.possible_n_term_mod_tokens,  # type: ignore[attr-defined]
                bos_token_id=self.alphabet.cls_idx,  # type: ignore[attr-defined]
            ),
        ]

        processors.append(
            PrecursorMassLogitsProcessor(
                precursors=precursors,
                alphabet=self.alphabet,  # type: ignore[attr-defined]
                precursor_mass_tol=self.precursor_mass_tol,  # type: ignore[attr-defined]
                isotope_error_range=self.isotope_error_range,  # type: ignore[attr-defined]
                eos_token_id=self.alphabet.eos_idx,  # type: ignore[attr-defined]
            )
        )

        logits_processor = LogitsProcessorList(processors)

        # No stopping criteria needed - constraints are enforced by processors
        stopping_criteria = StoppingCriteriaList([])

        return logits_processor, stopping_criteria

    def _constrained_generation(
        self,
        encoder_outputs: BaseModelOutput,
        encoder_attention_mask: torch.Tensor,
        batch: BatchDict,
    ) -> InferenceOutput:
        """
        Perform constrained generation using beam search with optional constraints.

        Parameters
        ----------
        encoder_outputs : BaseModelOutput
            Encoder outputs containing hidden states.
        encoder_attention_mask : torch.Tensor
            Attention mask for encoder outputs.
        batch : BatchDict
            Batch dictionary containing the keys specified in BatchDict.

        Returns
        -------
        InferenceOutput
            Output container with generated sequences, confidence scores, and config.
        """
        batch_size = batch["spectra"].size(0)
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]
        spec_idx = batch["spec_idx"]

        # Start the generation with the CLS token
        decoder_start = torch.full((batch_size, 1), self.alphabet.cls_idx, dtype=torch.long, device=self.device)  # type: ignore[attr-defined]

        # Prepare generation arguments
        gen_kwargs = {
            "decoder_input_ids": decoder_start,
            "encoder_outputs": encoder_outputs,
            "encoder_attention_mask": encoder_attention_mask,
            "precursors": precursors,
            "generation_config": self.generation_config,  # type: ignore[attr-defined]
        }

        # Add min length, N-terminal modification, m/z constraints if enabled
        if self.use_constraints:  # type: ignore[attr-defined]
            logits_processor, stopping_criteria = self._create_generation_constraints(
                precursors=precursors,
            )
            gen_kwargs["logits_processor"] = logits_processor
            gen_kwargs["stopping_criteria"] = stopping_criteria

        beam_scorer: BeamSearchScorer | None = None
        if self.generation_config.num_beams > 1:  # type: ignore[attr-defined]
            beam_scorer = BeamSearchScorer(
                batch_size=batch_size,
                num_beams=self.generation_config.num_beams,  # type: ignore[attr-defined]
                device=self.device,
                length_penalty=self.generation_config.length_penalty,  # type: ignore[attr-defined]
                do_early_stopping=self.generation_config.early_stopping,  # type: ignore[attr-defined]
                num_beam_hyps_to_keep=self.generation_config.num_return_sequences,  # type: ignore[attr-defined]
                num_beam_groups=self.generation_config.num_beam_groups,  # type: ignore[attr-defined]
                max_length=self.generation_config.max_length,  # type: ignore[attr-defined]
            )
            gen_kwargs["beam_scorer"] = beam_scorer

        # Request HuggingFace to return sequence-level log-probabilities.
        gen_kwargs["return_dict_in_generate"] = True
        gen_kwargs.setdefault("output_scores", True)

        gen_output = self.generate(**gen_kwargs)  # type: ignore[attr-defined]

        # Extract sequences
        gen_ids = gen_output.sequences

        if self.generation_config.num_return_sequences > 1:  # type: ignore[attr-defined]
            gen_ids = einops.rearrange(gen_ids, "(b n) l -> b n l", n=self.generation_config.num_return_sequences)  # type: ignore[attr-defined]
        else:
            gen_ids = gen_ids.unsqueeze(1)

        gen_ids, _ = self._apply_stop_token_padding(gen_ids)

        # Extract final sequence scores for confidence
        beam_conf = self._compute_beam_confidence(
            gen_output=gen_output,
            batch_size=batch_size,
            precursors=precursors,
            predictions=gen_ids,
        )

        return InferenceOutput(
            prediction=gen_ids,
            conf=beam_conf,
            spec_idx=spec_idx,
            gt_tokens=gt_tokens,
            precursors=precursors,
            gen_config=self.generation_config.to_dict(),  # type: ignore[attr-defined]
        )

    def _validate_forward_inputs(
        self, encoder_outputs: BaseModelOutput | None, precursors: torch.Tensor | None
    ) -> None:
        """Validate the inputs to the forward method."""
        if encoder_outputs is None:
            raise ValueError("encoder_outputs must be provided.")
        if precursors is None:
            raise ValueError("precursors must be provided to condition generation.")
