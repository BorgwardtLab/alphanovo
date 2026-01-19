"""Mixin classes for the de novo peptide sequencing model."""

from typing import Any

import einops
import torch
import torch.distributed as dist
import torchmetrics
from alphabase.constants.atom import MASS_ISOTOPE
from lightning.pytorch import Trainer
from loguru import logger
from torch.nn import functional
from transformers.generation import LogitsProcessorList, StoppingCriteriaList  # type: ignore
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    NTerminalModificationLogitsProcessor,
    PadTokenLogitsProcessor,
    PrecursorMassLogitsProcessor,
)
from alphanovo.model.distributed import all_gather_variable_tensor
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

    def encode_inputs(
        self, spectra: torch.Tensor, context: torch.Tensor | None = None
    ) -> tuple[BaseModelOutput, torch.Tensor]:
        """
        Encode the input spectra.

        Parameters
        ----------
        spectra : torch.Tensor
            The input spectra to encode.
        context : torch.Tensor, optional
            Projected context vectors for conditioning.

        Returns
        -------
        tuple[BaseModelOutput, torch.Tensor]
            A tuple containing:
            - BaseModelOutput with the encoded representations
            - Attention mask tensor
        """
        memories, mem_masks = self.encoder(spectra, context=context)  # type: ignore[attr-defined]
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
            "context": model_kwargs.get("context"),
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

        if model_kwargs.get("context") is not None:
            model_kwargs["context"] = model_kwargs["context"].repeat_interleave(expand_size, dim=0)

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
        context: torch.Tensor | None = None,
    ) -> InferenceOutput:
        """
        Perform autoregressive greedy decoding.

        Parameters
        ----------
        encoder_outputs : BaseModelOutput
            Encoder outputs containing hidden states.
        encoder_attention_mask : torch.Tensor
            Attention mask for encoder outputs.
        batch : BatchDict
            Batch dictionary containing the keys specified in BatchDict.
        context : torch.Tensor, optional
            Projected context vectors for conditioning.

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
        decoder_input = torch.full((batch_size, 1), self.alphabet.cls_idx, dtype=torch.long, device=self.device)

        # Store all logits and probabilities for each position
        all_logits = []
        all_probs = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        # Decode autoregressively
        for _ in range(self.max_length):
            # Get logits for current sequence
            logits, _ = self.decoder(
                decoder_input, precursors, encoder_outputs.last_hidden_state, encoder_attention_mask, context=context
            )

            # Get logits and probs for the last position only
            current_logits = logits[:, -1, :]  # (batch_size, vocab_size)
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

        # Calculate confidence scores
        mask = greedy_prediction != self.alphabet.padding_idx
        conf = (probs_tensor * mask.float()).sum(dim=1) / mask.float().sum(dim=1)

        return InferenceOutput(
            logits=logits,
            conf=conf,
            prediction=greedy_prediction,
            spec_idx=spec_idx,
            gt_tokens=gt_tokens,
            precursors=precursors,
        )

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

        calc_mzs = self.alphabet.calc_mass_batch_from_tokens(flat_predictions, charges)

        matches = torch.zeros_like(calc_mzs, dtype=torch.bool)
        for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
            target_mz = precursor_mzs - isotope * MASS_ISOTOPE / charges
            # PPM error is referenced to the observed precursor m/z to stay consistent with vendor tooling.
            delta_mass_ppm = ((calc_mzs - target_mz) / precursor_mzs) * 1e6
            matches |= delta_mass_ppm.abs() <= self.precursor_mass_tol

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

        conf = torch.exp(scores)
        matches_precursor = self._compute_precursor_match_mask(predictions, precursors)
        penalty = (~matches_precursor).to(dtype=conf.dtype)
        return conf - penalty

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

        num_return_sequences = self.generation_config.num_return_sequences
        flat_predictions = einops.rearrange(predictions, "b n l -> (b n) l")

        # Drop the explicit BOS token if present - generate() prepends it to every sequence.
        if torch.all(flat_predictions[:, 0] == self.alphabet.cls_idx):
            flat_predictions = flat_predictions[:, 1:]

        max_generated_steps = len(token_scores)
        if flat_predictions.size(1) < max_generated_steps:
            pad_width = max_generated_steps - flat_predictions.size(1)
            pad_tokens = flat_predictions.new_full(
                (flat_predictions.size(0), pad_width),
                self.alphabet.padding_idx,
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
        valid_mask = flat_predictions != self.alphabet.padding_idx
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
            PadTokenLogitsProcessor(pad_token_id=self.alphabet.padding_idx, eos_token_id=self.alphabet.eos_idx),
            # Enforce minimum length before allowing EOS
            MinimumLengthLogitsProcessor(
                min_length=self.min_peptide_len,
                bos_token_id=self.alphabet.cls_idx,
                eos_token_id=self.alphabet.eos_idx,
            ),
            # Prevent invalid N-terminal modifications
            NTerminalModificationLogitsProcessor(
                n_term_indices=self.alphabet.possible_n_term_mod_tokens,
                bos_token_id=self.alphabet.cls_idx,
            ),
        ]

        processors.append(
            PrecursorMassLogitsProcessor(
                precursors=precursors,
                alphabet=self.alphabet,
                precursor_mass_tol=self.precursor_mass_tol,
                isotope_error_range=self.isotope_error_range,
                eos_token_id=self.alphabet.eos_idx,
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
        context: torch.Tensor | None = None,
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
        context : torch.Tensor, optional
            Projected context vectors for conditioning.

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
        decoder_start = torch.full((batch_size, 1), self.alphabet.cls_idx, dtype=torch.long, device=self.device)

        # Prepare generation arguments
        gen_kwargs = {
            "decoder_input_ids": decoder_start,
            "encoder_outputs": encoder_outputs,
            "encoder_attention_mask": encoder_attention_mask,
            "precursors": precursors,
            "context": context,
            "generation_config": self.generation_config,
        }

        # Add min length, N-terminal modification, m/z constraints if enabled
        if self.use_constraints:
            logits_processor, stopping_criteria = self._create_generation_constraints(
                precursors=precursors,
            )
            gen_kwargs["logits_processor"] = logits_processor
            gen_kwargs["stopping_criteria"] = stopping_criteria

        # Request HuggingFace to return sequence-level log-probabilities.
        gen_kwargs["return_dict_in_generate"] = True
        gen_kwargs.setdefault("output_scores", True)

        gen_output = self.generate(**gen_kwargs)

        # Extract sequences
        gen_ids = gen_output.sequences

        if self.generation_config.num_return_sequences > 1:
            gen_ids = einops.rearrange(gen_ids, "(b n) l -> b n l", n=self.generation_config.num_return_sequences)
        else:
            gen_ids = gen_ids.unsqueeze(1)

        gen_ids, _ = self.alphabet.trim_after_eos(gen_ids)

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
            gen_config=self.generation_config.to_dict(),
        )

    def _align_logits_with_targets(
        self, gt_tokens: torch.Tensor, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Align logits with ground truth targets by dropping the leading CLS token.

        Drops the leading CLS token from the ground truth tokens so that logits
        line up with predicted tokens for loss computation.

        Parameters
        ----------
        gt_tokens : torch.Tensor
            Ground truth token IDs of shape (batch_size, seq_len) including CLS token.
        logits : torch.Tensor
            Model logits of shape (batch_size, seq_len, vocab_size).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            A tuple containing:
            - val_targets: Ground truth tokens without the leading CLS token,
              shape (batch_size, seq_len - 1)
            - val_logits: Logits aligned to the target length,
              shape (batch_size, target_len, vocab_size)
        """
        # Drop the leading CLS token from the targets so logits line up with predicted tokens.
        val_targets = gt_tokens[:, 1:]
        target_len = val_targets.size(1)
        val_logits = logits[:, :target_len, :]
        return val_targets, val_logits

    def _validate_forward_inputs(
        self, encoder_outputs: BaseModelOutput | None, precursors: torch.Tensor | None
    ) -> None:
        """Validate the inputs to the forward method."""
        if encoder_outputs is None:
            raise ValueError("encoder_outputs must be provided.")
        if precursors is None:
            raise ValueError("precursors must be provided to condition generation.")


class TrainingStepLoggingMixin:
    """
    Mixin class providing custom step counter logging for training.

    This mixin provides methods to log custom step counters that enable
    consistent comparison across different training configurations (e.g.,
    gradient accumulation vs. multi-GPU gradient summing).

    The logged metrics can be used as custom X-axes in W&B/TensorBoard:
    - backward_step: Increments every backward pass (useful for comparing
      runs with different accumulate_grad_batches settings)
    - optimizer_step: The global optimizer step count
    - samples_seen: Total number of samples processed

    This class assumes the inheriting class has the following attributes:
    - trainer: PyTorch Lightning Trainer instance
    - log: PyTorch Lightning's log method

    Why not a callback?
    -------------------
    This logic is implemented as a mixin rather than a Lightning Callback because
    it requires access to the effective ``batch_size`` of the current step to
    compute ``samples_seen``. While callbacks have access to the raw ``batch``
    object, extracting the batch size requires knowledge of the specific data
    structure (e.g., ``BatchDict``, tuple, or custom object), which couples the
    callback to the data implementation. By keeping this in the model's
    ``training_step``, we can pass the known batch size directly.

    Example
    -------
    In W&B, change the X-axis from "Step" to "backward_step" to compare
    runs with different gradient accumulation settings on the same scale.
    """

    def _log_step_counters(self, batch_size: int) -> None:
        """
        Log custom step counters for training comparison.

        This method logs three metrics that can be used as X-axes in
        logging dashboards to compare runs with different training
        configurations.

        Parameters
        ----------
        batch_size : int
            The batch size of the current training step (per GPU).

        Notes
        -----
        - backward_step: Total number of backward passes across all
          accumulation steps. This is the same across all GPUs in DDP.
        - optimizer_step: The global optimizer step (increments after
          accumulate_grad_batches backward passes).
        - samples_seen: Total samples processed = backward_step * batch_size * world_size.
          This accounts for all GPUs processing data in parallel.
        """
        trainer: Trainer = self.trainer  # type: ignore[attr-defined]

        forward_step = trainer.fit_loop.total_batch_idx
        backward_step = forward_step * trainer.accumulate_grad_batches
        optimizer_step = trainer.global_step
        world_size = trainer.world_size
        samples_seen = forward_step * batch_size * world_size

        self.log_dict(  # type: ignore[attr-defined]
            {
                "train/forward_step": float(forward_step),
                "train/backward_step": float(backward_step),
                "train/optimizer_step": float(optimizer_step),
                "train/samples_seen": float(samples_seen),
                "train/batch_size": float(batch_size),
                "train/world_size": float(world_size),
            },
            on_step=True,
            on_epoch=False,
        )


class DistributedEvalMixin:
    """Mixin for handling distributed evaluation with deduplication.

    When using drop_last=False in DDP, some samples may be duplicated across
    ranks for padding. This mixin provides methods to:
    1. Store evaluation outputs during steps
    2. Determine sample ownership (first occurrence globally)
    3. Compute metrics only on owned samples to avoid double-counting

    Attributes (to be defined by the using class)
    ----------------------------------------------
    trainer : pl.Trainer
        The PyTorch Lightning trainer.
    device : torch.device
        The device the model is on.

    Notes
    -----
    The using class must initialize:
    - self._val_outputs: list[dict[str, torch.Tensor]] = []
    - self._test_outputs: list[dict[str, torch.Tensor]] = []
    """

    def _store_eval_outputs(
        self,
        outputs_list: list[dict[str, torch.Tensor]],
        output: InferenceOutput,
    ) -> None:
        """Store evaluation outputs for epoch-end deduplication.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            The list to append outputs to (_val_outputs or _test_outputs).
        output : InferenceOutput
            The inference output containing prediction, gt_tokens, precursors,
            conf, and spec_idx.
        """
        assert output.precursors is not None, "precursors required for validation/test outputs"
        outputs_list.append(
            {
                "spec_idx": output.spec_idx.detach().cpu(),
                "prediction": output.prediction.detach().cpu(),
                "gt_tokens": output.gt_tokens.detach().cpu(),
                "prec_mz": output.precursors[:, 2].detach().cpu(),
                "prec_charge": output.precursors[:, 1].detach().cpu(),
                "conf": output.conf.detach().cpu()
                if output.conf is not None
                else torch.zeros(output.gt_tokens.shape[0]),
            }
        )

    def _compute_ownership_mask(self, local_spec_idx: torch.Tensor) -> torch.Tensor:
        """Compute which samples this rank owns (first occurrence globally).

        In DDP with drop_last=False, samples may be duplicated across ranks.
        This method determines which samples this rank "owns" by finding
        the first global occurrence of each spec_idx.

        Parameters
        ----------
        local_spec_idx : torch.Tensor
            Spectrum indices for this rank's samples.

        Returns
        -------
        torch.Tensor
            Boolean mask indicating which local samples this rank owns.

        Notes
        -----
        A barrier is used before the ALLGATHER to synchronize all ranks. This is
        necessary because ranks may finish their validation batches at different
        times (e.g., due to different batch sizes from padding). Without this
        barrier, faster ranks would start the ALLGATHER while slower ranks are
        still processing, causing NCCL timeouts.
        """
        if self.trainer.world_size > 1:
            # Synchronize all ranks before the ALLGATHER to prevent timeout.
            # Ranks may finish validation at different times due to:
            # - Different batch sizes (last rank may have fewer samples from padding)
            # - GPU processing speed variations
            # Without this barrier, the ALLGATHER can timeout waiting for stragglers.
            dist.barrier()

            # Gather spec_idx from all ranks
            # Ensure local_spec_idx is on the correct device for all_gather
            local_spec_idx = local_spec_idx.to(self.device)
            all_spec_idx, sizes = all_gather_variable_tensor(
                local_spec_idx,
                self.trainer.world_size,
                self.device,
            )

            # Find first occurrence of each spec_idx in an *interleaved* global order.
            #
            # IMPORTANT: If we use the simple rank-concatenated order (rank0 then rank1
            # then rank2...), padding duplicates at the end of an epoch are almost
            # always "owned" by lower ranks. That creates severe load imbalance where
            # some ranks own 0 samples and race ahead into epoch-end collectives,
            # causing NCCL timeouts.
            #
            # Instead, we construct a global ordering that matches how batches are
            # effectively consumed across ranks: position 0 from rank0..rankN, then
            # position 1 from rank0..rankN, etc. This spreads ownership more evenly.
            world_size = self.trainer.world_size
            seen, interleaved_pos = self._build_interleaved_positions(
                all_spec_idx=all_spec_idx,
                sizes=sizes,
                world_size=world_size,
            )

            # Determine which local samples this rank owns.
            #
            # NOTE: `outputs_list` is stored on CPU (`detach().cpu()`), so downstream
            # indexing uses CPU tensors. Keep `owned_mask` on CPU to avoid
            # "indices should be either on cpu or on the same device" errors.
            rank = self.trainer.global_rank
            owned_mask = torch.zeros(len(local_spec_idx), dtype=torch.bool)
            for local_idx, spec_id in enumerate(local_spec_idx.tolist()):
                if seen[int(spec_id)] == interleaved_pos[rank][local_idx]:
                    owned_mask[local_idx] = True
        else:
            # Single GPU: deduplicate locally
            seen = set()
            owned_mask = torch.zeros(len(local_spec_idx), dtype=torch.bool)
            for i, spec_id in enumerate(local_spec_idx.tolist()):
                if spec_id not in seen:
                    seen.add(spec_id)
                    owned_mask[i] = True

        return owned_mask

    def _build_interleaved_positions(
        self, all_spec_idx: torch.Tensor, sizes: list[int], world_size: int
    ) -> tuple[dict[int, int], list[list[int]]]:
        """Create interleaved global positions and first-seen map."""
        per_rank: list[list[int]] = []
        offset = 0
        for sz in sizes:
            per_rank.append([int(x) for x in all_spec_idx[offset : offset + sz].tolist()])
            offset += sz

        max_len = max(sizes) if sizes else 0
        interleaved_pos: list[list[int]] = [[-1] * sz for sz in sizes]

        seen: dict[int, int] = {}
        global_pos = 0
        for i in range(max_len):
            for r in range(world_size):
                if i >= sizes[r]:
                    continue
                spec_id = per_rank[r][i]
                interleaved_pos[r][i] = global_pos
                if spec_id not in seen:
                    seen[spec_id] = global_pos
                global_pos += 1

        return seen, interleaved_pos

    def _concatenate_outputs(
        self, outputs_list: list[dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate outputs from multiple batches, padding sequences to max length.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            List of output dictionaries from validation/test steps.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            Tuple of (spec_idx, predictions, gt_tokens, prec_mz, prec_charge, conf).
        """
        local_spec_idx = torch.cat([o["spec_idx"] for o in outputs_list])

        # Find max sequence length across all batches for predictions and gt_tokens
        max_pred_len = max(o["prediction"].size(-1) for o in outputs_list)
        max_gt_len = max(o["gt_tokens"].size(-1) for o in outputs_list)

        # Pad predictions to max length before concatenating
        padded_predictions = []
        for o in outputs_list:
            pred = o["prediction"]
            if pred.size(-1) < max_pred_len:
                pad_size = max_pred_len - pred.size(-1)
                pred = functional.pad(pred, (0, pad_size), value=self.alphabet.padding_idx)
            padded_predictions.append(pred)
        local_predictions = torch.cat(padded_predictions)

        # Pad gt_tokens to max length before concatenating
        padded_gt_tokens = []
        for o in outputs_list:
            gt = o["gt_tokens"]
            if gt.size(-1) < max_gt_len:
                pad_size = max_gt_len - gt.size(-1)
                gt = functional.pad(gt, (0, pad_size), value=self.alphabet.padding_idx)
            padded_gt_tokens.append(gt)
        local_gt_tokens = torch.cat(padded_gt_tokens)

        local_prec_mz = torch.cat([o["prec_mz"] for o in outputs_list])
        local_prec_charge = torch.cat([o["prec_charge"] for o in outputs_list])
        local_conf = torch.cat([o["conf"] for o in outputs_list])

        return local_spec_idx, local_predictions, local_gt_tokens, local_prec_mz, local_prec_charge, local_conf

    def _log_metric_value(self, name: str, value: float | torch.Tensor | dict, prefix: str) -> None:
        """Log a metric value, handling different value types.

        Parameters
        ----------
        name : str
            Metric name.
        value : float | torch.Tensor | dict
            Metric value to log.
        prefix : str
            Metric name prefix ("val" or "test").
        """
        if isinstance(value, float) or (isinstance(value, torch.Tensor) and value.numel() == 1):
            self.log(  # type: ignore[attr-defined]
                name,
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
                prog_bar=False,
            )
        elif isinstance(value, dict):
            prefixed_value = {f"{prefix}/{k}": v for k, v in value.items()}
            self.log_dict(  # type: ignore[attr-defined]
                prefixed_value,
                on_step=False,
                on_epoch=True,
                sync_dist=False,
                prog_bar=False,
            )
        else:
            msg = f"Unknown metric value type: {type(value)} for metric {name}"
            raise ValueError(msg)

    def _validate_metric_reductions(self, metric: torchmetrics.Metric, state_names: list[str]) -> None:
        """Validate that all metric states use sum reduction.

        Parameters
        ----------
        metric : torchmetrics.Metric
            The metric to validate.
        state_names : list[str]
            Names of the metric's state variables.

        Raises
        ------
        ValueError
            If any state uses a reduction function other than "sum".
        """
        if not hasattr(metric, "_reductions"):
            return
        for state_name in state_names:
            reduction_fx = metric._reductions.get(state_name, "sum")
            if reduction_fx != "sum" and reduction_fx is not None:
                raise ValueError(
                    f"Metric {type(metric).__name__} state '{state_name}' "
                    f"uses '{reduction_fx}' reduction, but manual sync only supports 'sum'. "
                    f"Either change the metric's dist_reduce_fx to 'sum' or use sync_on_compute=True (but might cause "
                    f"innacurate results)."
                )

    def _sync_metric_states(self, metric: torch.nn.Module) -> None:
        """Manually sync all metric state tensors across ranks using ALLREDUCE.

        Why ``sync_on_compute=False``?
        -------------------------------
        We use manual synchronization instead of TorchMetrics' automatic sync
        (``sync_on_compute=True``) for several reasons:

        1. **Deduplication timing**: We need to deduplicate samples (remove
           padding duplicates) before metric updates, but after gathering
           across ranks. With automatic sync, TorchMetrics would sync during
           ``compute()`` before we can filter out duplicates.

        2. **Collective ordering**: TorchMetrics' automatic sync can cause
           NCCL hangs when some ranks skip ``update()`` calls (e.g., ranks
           with 0 owned samples after deduplication). Manual sync ensures all
           ranks participate in the same collectives.

        3. **Sum reduction only**: This manual sync assumes all metric states
           use ``dist_reduce_fx="sum"``. We validate this assumption below
           to catch any mismatched metrics early.

        Parameters
        ----------
        metric : torch.nn.Module
            A TorchMetrics metric with state tensors to sync.

        Raises
        ------
        ValueError
            If any metric state uses a reduction function other than "sum".
        """
        if self.trainer.world_size <= 1:
            return
        if not isinstance(metric, torchmetrics.Metric):
            return

        # Get all state keys from the metric (set by add_state)
        # TorchMetrics stores state names in _defaults dict
        if not hasattr(metric, "_defaults"):
            msg = f"Metric {type(metric).__name__} missing _defaults attribute"
            raise AttributeError(msg)
        state_names = list(metric._defaults.keys())

        self._validate_metric_reductions(metric, state_names)

        for state_name in state_names:
            if not hasattr(metric, state_name):
                msg = f"Metric {type(metric).__name__} missing state '{state_name}'"
                raise AttributeError(msg)
            state = metric.__getattribute__(state_name)
            if not isinstance(state, torch.Tensor):
                continue
            # Ensure tensor is on GPU for NCCL
            if not state.is_cuda:
                state = state.to(self.device)
                setattr(metric, state_name, state)
            # ALLREDUCE with SUM - aggregates across all ranks
            dist.all_reduce(state, op=dist.ReduceOp.SUM)

    def _process_epoch_end(
        self,
        outputs_list: list[dict[str, torch.Tensor]],
        metrics: torch.nn.ModuleDict,
        prefix: str,
    ) -> None:
        """Process epoch end: deduplicate and compute metrics.

        Parameters
        ----------
        outputs_list : list[dict[str, torch.Tensor]]
            Stored outputs from validation/test steps.
        metrics : torch.nn.ModuleDict
            The metrics to update and compute.
        prefix : str
            Metric name prefix ("val" or "test").

        Notes
        -----
        IMPORTANT (DDP): All ranks must execute the same collective operations in the
        same order. The key collective here is ``_compute_ownership_mask()``, which
        calls ``all_gather_variable_tensor()`` and performs ALLGATHER operations.

        We avoid triggering Lightning's ``sync_dist`` reductions during logging here.
        Instead, metrics are synchronized inside ``metric.compute()`` (TorchMetrics),
        and we log without ``sync_dist`` to keep the collective order consistent.
        """
        has_local_outputs = bool(outputs_list)

        # Concatenate local outputs if we have any
        if has_local_outputs:
            local_spec_idx, local_predictions, local_gt_tokens, local_prec_mz, local_prec_charge, local_conf = (
                self._concatenate_outputs(outputs_list)
            )
        else:
            # Create empty tensor for ranks with no outputs - they still need to
            # participate in the ALLGATHER collective in _compute_ownership_mask()
            local_spec_idx = torch.empty(0, dtype=torch.long)
            local_predictions = None
            local_gt_tokens = None
            local_prec_mz = None
            local_prec_charge = None
            local_conf = None

        # CRITICAL (DDP): ALL ranks must call _compute_ownership_mask() to participate
        # in the ALLGATHER collectives. Ranks with empty outputs pass an empty tensor.
        owned_mask = self._compute_ownership_mask(local_spec_idx)

        n_owned = int(owned_mask.sum().item()) if len(owned_mask) > 0 else 0
        n_total = len(local_spec_idx)
        if n_owned < n_total and n_total > 0:
            logger.debug(
                f"Rank {self.trainer.global_rank}: Processing {n_owned}/{n_total} "
                f"{prefix} samples (rest are padding duplicates)"
            )

        # IMPORTANT (DDP): With manual aggregation, we:
        # 1. Each rank updates metrics with only its owned (deduplicated) samples
        # 2. Manually ALLREDUCE all metric state to get global aggregates
        # 3. All ranks compute the same global value
        # 4. Only rank 0 logs (to avoid duplicate logging)
        #
        # This ensures accurate global metrics while avoiding TorchMetrics' internal
        # sync which can hang when some ranks skip update().
        owned_any = n_owned > 0 and has_local_outputs
        if owned_any:
            # These assertions help the type checker understand that has_local_outputs=True
            # guarantees these variables are not None (they're set in the if-branch above)
            assert local_predictions is not None
            assert local_gt_tokens is not None
            assert local_prec_mz is not None
            assert local_prec_charge is not None
            assert local_conf is not None
            peptides_pred = local_predictions[owned_mask].to(self.device)
            peptide_truth = local_gt_tokens[owned_mask].to(self.device)
            prec_mz = local_prec_mz[owned_mask].to(self.device)
            prec_charge = local_prec_charge[owned_mask].to(self.device)
            conf = local_conf[owned_mask].to(self.device)

        # Phase 1: Update metrics with local owned samples
        for metric in metrics.values():
            if owned_any:
                metric.update(
                    peptides_pred,
                    peptide_truth,
                    prec_mz if metric.prec_mz_required else None,
                    prec_charge if metric.prec_charge_required else None,
                    conf if metric.conf_required else None,
                )

        # Phase 2: Sync all metric states across ranks (ALLREDUCE)
        # This must happen AFTER all updates and BEFORE any compute()
        # All ranks participate, ensuring consistent collective ordering
        for metric in metrics.values():
            self._sync_metric_states(metric)

        # Phase 3: Compute and log (all ranks compute same value, only rank 0 logs)
        is_main_rank = self.trainer.global_rank == 0
        for name, metric in metrics.items():
            value = metric.compute()
            if is_main_rank:
                self._log_metric_value(name, value, prefix)

        # Reset for next epoch
        for v in metrics.values():
            v.reset()
        outputs_list.clear()
