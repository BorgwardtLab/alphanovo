"""AlphaNovo model implementation."""

from typing import Any

import einops
import lightning.pytorch as pl
import torch
from alphabase.constants.atom import MASS_ISOTOPE
from loguru import logger
from transformers import GenerationConfig, GenerationMixin, PretrainedConfig
from transformers.generation import LogitsProcessorList, StoppingCriteriaList  # type: ignore
from transformers.generation.beam_search import BeamSearchScorer
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.constraints import (
    MinimumLengthLogitsProcessor,
    NTerminalModificationLogitsProcessor,
    PrecursorMassLogitsProcessor,
)
from alphanovo.model.dataclasses import ForwardOutput, InferenceOutput
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.mixins import EncoderDecoderGenerationMixin
from alphanovo.model.schedulers import CosineWarmupScheduler
from alphanovo.tokenizers import Alphabet


class AlphaNovo(
    pl.LightningModule,
    DeNovoModel,
    EncoderDecoderGenerationMixin,
    GenerationMixin,  # type: ignore[reportUnsupportedBase]
):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the transformer
        model.
    n_layers : int
        The number of transformer layers.
    activation : str, optional
        The activation function to use in the Transformer layers.
    norm_first : bool, optional
        If True, normalization is applied before each sub-layer.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The remaining
        (``dim_model - dim_intensity``) are reserved for encoding the m/z value.
        If ``None``, the intensity will be projected up to ``dim_model`` using a
        linear layer, then summed with the m/z encoding for each peak.
    max_length : int
        The maximum peptide length to decode.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float, optional
        The maximum allowable precursor mass tolerance (in ppm) for correct
        predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a non-monoisotopic
        peak for fragmentation by not penalizing predicted precursor m/z's that
        fit the specified isotope error:
        `abs(calc_mz - (precursor_mz - isotope * MASS_ISOTOPE / precursor_charge))
        < precursor_mass_tol`
    min_peptide_len : int
        The minimum length of predicted peptides.
    n_beams : int
        Number of beams used during beam search decoding.
    top_match : int
        Number of PSMs to return for each spectrum.
    train_label_smoothing : float
        Smoothing factor when calculating the training loss.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the learning rate.
    log_train_metrics : bool
        Whether to log training metrics.
    log_val_metrics : bool
        Whether to log validation metrics.
    **kwargs : Dict
        Additional keyword arguments.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        activation: str = "gelu",
        cosine_schedule_period_iters: int = 600_000,
        dim_feedforward: int = 1024,
        dim_intensity: int | None = None,
        dim_model: int = 512,
        dropout: float = 0.0,
        isotope_error_range: tuple[int, int] = (0, 1),
        max_charge: int = 5,
        max_length: int = 100,
        min_peptide_len: int = 6,
        n_beams: int = 1,
        n_head: int = 8,
        n_layers: int = 9,
        num_return_sequences: int = 1,
        precursor_mass_tol: float = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float | None = None,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        *,
        alphabet: Alphabet | None = None,
        amsgrad: bool = False,
        betas: tuple[float, float] = (0.9, 0.999),
        do_sample: bool = False,
        eps: float = 1e-8,
        lr: float = 5e-4,
        norm_first: bool = True,
        use_constraints: bool = True,
        weight_decay: float = 1e-5,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.save_hyperparameters(ignore=["alphabet"])

        # Model architecture hyperparameters.
        self.dim_model = dim_model
        self.n_head = n_head
        self.dim_feedforward = dim_feedforward
        self.n_layers = n_layers
        self.activation = activation
        self.dropout = dropout
        self.dim_intensity = dim_intensity
        self.max_charge = max_charge

        # Generation/decoding hyperparameters.
        self.max_length = max_length
        self.min_peptide_len = min_peptide_len
        self.top_p = top_p
        self.top_k = top_k
        self.temperature = temperature
        self.num_return_sequences = num_return_sequences
        self.use_constraints = use_constraints

        # Optimizer hyperparameters.
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.amsgrad = amsgrad

        # Peptide validation and mass calculation.
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx

        if kwargs:
            logger.warning(f"Unknown keyword arguments: {kwargs}")

        # Model components (encoder, decoder, and loss functions).
        self.encoder = SpectrumEncoder(
            dim_model=self.dim_model,
            n_head=self.n_head,
            dim_feedforward=self.dim_feedforward,
            n_layers=self.n_layers,
            activation=self.activation,
            norm_first=norm_first,
            dropout=self.dropout,
            dim_intensity=self.dim_intensity,
        )
        self.decoder = PeptideDecoder(
            dim_model=self.dim_model,
            n_head=self.n_head,
            dim_feedforward=self.dim_feedforward,
            n_layers=self.n_layers,
            activation=self.activation,
            norm_first=norm_first,
            dropout=self.dropout,
            max_charge=self.max_charge,
            alphabet=self.alphabet,
        )
        self.softmax = torch.nn.Softmax(2)
        self.train_teacher_forcing_loss = torch.nn.CrossEntropyLoss(
            ignore_index=self.padding_idx, label_smoothing=train_label_smoothing
        )
        self.valid_greedy_loss = torch.nn.CrossEntropyLoss(ignore_index=self.padding_idx)

        # Evaluation metrics.
        # Wrap in ModuleDict so metrics are properly moved to device with the model
        self.val_metrics = torch.nn.ModuleDict(get_batchable_metrics("val", self.alphabet, self.max_length))
        self.test_metrics = torch.nn.ModuleDict(get_batchable_metrics("test", self.alphabet, self.max_length))

        # HuggingFace Transformers configuration.
        self.config = PretrainedConfig(
            is_encoder_decoder=True,
            pad_token_id=self.alphabet.padding_idx,
            bos_token_id=self.alphabet.cls_idx,
            eos_token_id=self.alphabet.eos_idx,
            vocab_size=self.alphabet.vocab_size,
        )
        self.generation_config = GenerationConfig(
            is_encoder_decoder=True,
            do_sample=do_sample,
            max_length=max_length,
            min_length=min_peptide_len,
            num_beams=n_beams,
            top_p=top_p,
            top_k=top_k,
            temperature=temperature,
            num_return_sequences=num_return_sequences,
            eos_token_id=self.alphabet.eos_idx,
            pad_token_id=self.alphabet.padding_idx,
            bos_token_id=self.alphabet.cls_idx,
        )
        self.generation_config.length_penalty = 1.0

    def _autoregressive_greedy_decode(
        self,
        encoder_outputs: BaseModelOutput,
        encoder_attention_mask: torch.Tensor,
        precursors: torch.Tensor,
        batch_size: int,
        target_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        batch_size : int
            Batch size.
        target_length : int, optional
            If provided, pad the outputs to this length for loss computation.

        Returns
        -------
        logits : torch.Tensor
            Logits for each position, shape (batch_size, target_length, vocab_size).
        greedy_prediction : torch.Tensor
            Greedy predictions, shape (batch_size, target_length).
        conf : torch.Tensor
            Confidence scores, shape (batch_size,).
        """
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
                decoder_input, precursors, encoder_outputs.last_hidden_state, encoder_attention_mask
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

        # Adjust to target length if specified (for loss computation with ground truth)
        if target_length is not None:
            current_length = greedy_prediction.size(1)
            if current_length < target_length:
                # Pad predictions with padding_idx
                pad_length = target_length - current_length
                greedy_prediction = torch.nn.functional.pad(greedy_prediction, (0, pad_length), value=self.padding_idx)

                # Pad logits with zeros (will be masked by ignore_index anyway)
                logits = torch.nn.functional.pad(logits, (0, 0, 0, pad_length), value=0.0)

                # Pad probs with ones (neutral for masked positions)
                probs_tensor = torch.stack(all_probs, dim=1)
                probs_tensor = torch.nn.functional.pad(probs_tensor, (0, pad_length), value=1.0)
            elif current_length > target_length:
                # Truncate to target length
                greedy_prediction = greedy_prediction[:, :target_length]
                logits = logits[:, :target_length, :]
                probs_tensor = torch.stack(all_probs, dim=1)[:, :target_length]
            else:
                probs_tensor = torch.stack(all_probs, dim=1)
        else:
            probs_tensor = torch.stack(all_probs, dim=1)  # (batch_size, seq_len)

        # Calculate confidence scores
        mask = greedy_prediction != self.padding_idx
        conf = (probs_tensor * mask.float()).sum(dim=1) / mask.float().sum(dim=1)

        return logits, greedy_prediction, conf

    def inference_step(self, batch: BatchDict, *, prediction_method: str = "greedy") -> InferenceOutput:
        """
        Perform inference on a batch of spectra.

        This method processes a batch through the encoder and performs either:
        1. Autoregressive greedy decoding to compute logits and confidence scores
        2. Autoregressive generation using beam search with constraints

        Parameters
        ----------
        batch : BatchDict
            A dict containing the keys specified in BatchDict, including:
            - spectra: Peak intensities and m/z values
            - precursors: Precursor m/z, charge, and mass
            - spec_idx: Spectrum indices
            - gt_tokens: Ground truth sequence tokens
        prediction_method : str, default="greedy"
            The prediction method to use. Either "greedy" for autoregressive greedy
            decoding or "constrained" for autoregressive generation using beam search
            with constraints.

        Returns
        -------
        InferenceOutput
            An object containing the inference results, including:
            - spec_idx: Spectrum indices
            - gt_tokens: Ground truth sequences
            - precursors: Precursor information
            - prediction: Predicted sequences (shape depends on prediction_method)
            - logits: Autoregressive logits (only if prediction_method="greedy")
            - conf: Confidence scores (only if prediction_method="greedy")
            - generate_prediction: Generation configuration (only if prediction_method="constrained")
        """
        if prediction_method not in ("greedy", "constrained"):
            raise ValueError(f"prediction_method must be 'greedy' or 'constrained', got '{prediction_method}'")

        spectra = batch["spectra"]
        precursors = batch["precursors"]
        spec_idx = batch["spec_idx"]
        gt_tokens = batch["gt_tokens"]  # Ground truth sequences

        encoder_outputs, encoder_attention_mask = self.encode_inputs(spectra)

        outputs = InferenceOutput(spec_idx=spec_idx, gt_tokens=gt_tokens, precursors=precursors)

        if prediction_method == "greedy":
            # Pass gt_tokens length for padding to enable loss computation
            target_length = gt_tokens.size(1) if gt_tokens is not None else None
            logits, prediction, conf = self._autoregressive_greedy_decode(
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                precursors=precursors,
                batch_size=spectra.size(0),
                target_length=target_length,
            )
            outputs.logits = logits
            outputs.conf = conf
            outputs.prediction = prediction

        elif prediction_method == "constrained":
            batch_size = spectra.size(0)
            # Start the generation with the CLS token
            decoder_start = torch.full((batch_size, 1), self.alphabet.cls_idx, dtype=torch.long, device=spectra.device)

            # Prepare generation arguments
            gen_kwargs = {
                "decoder_input_ids": decoder_start,
                "encoder_outputs": encoder_outputs,
                "encoder_attention_mask": encoder_attention_mask,
                "precursors": precursors,
                "generation_config": self.generation_config,
            }

            # Add min length, N-terminal modification, m/z constraints if enabled
            if self.use_constraints:
                logits_processor, stopping_criteria = self._create_generation_constraints(
                    precursors=precursors,
                )
                gen_kwargs["logits_processor"] = logits_processor
                gen_kwargs["stopping_criteria"] = stopping_criteria

            beam_scorer: BeamSearchScorer | None = None
            if self.generation_config.num_beams > 1:
                beam_scorer = BeamSearchScorer(
                    batch_size=batch_size,
                    num_beams=self.generation_config.num_beams,
                    device=spectra.device,
                    length_penalty=self.generation_config.length_penalty,
                    do_early_stopping=self.generation_config.early_stopping,
                    num_beam_hyps_to_keep=self.generation_config.num_return_sequences,
                    num_beam_groups=self.generation_config.num_beam_groups,
                    max_length=self.generation_config.max_length,
                )
                gen_kwargs["beam_scorer"] = beam_scorer

            # Request sequence scores via return dict
            gen_kwargs["return_dict_in_generate"] = True

            gen_output = self.generate(**gen_kwargs)

            # Extract sequences
            gen_ids = gen_output.sequences

            if self.generation_config.num_return_sequences > 1:
                gen_ids = einops.rearrange(gen_ids, "(b n) l -> b n l", n=self.generation_config.num_return_sequences)
            else:
                gen_ids = gen_ids.unsqueeze(1)

            # Extract final sequence scores for confidence
            beam_conf = self._compute_beam_confidence(
                gen_output=gen_output,
                batch_size=batch_size,
                precursors=precursors,
                predictions=gen_ids,
            )

            outputs.prediction = gen_ids
            outputs.conf = beam_conf
            outputs.generate_prediction = self.generation_config.to_dict()

        return outputs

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

        Returns
        -------
        torch.Tensor
            Confidence scores of shape (batch_size, num_return_sequences).
        """
        num_return_sequences = self.generation_config.num_return_sequences

        scores_1d = gen_output.sequences_scores
        if scores_1d is None:
            raise ValueError(
                "sequences_scores not available in generation output. Ensure GenerationConfig.output_scores=True "
                "when calling generate()."
            )

        if num_return_sequences > 1:
            scores = einops.rearrange(scores_1d, "(b n) -> b n", b=batch_size, n=num_return_sequences)
        else:
            scores = scores_1d[:batch_size].unsqueeze(1)

        matches_precursor = self._compute_precursor_match_mask(predictions, precursors)
        penalty = (~matches_precursor).to(dtype=scores.dtype)
        if torch.any(penalty):
            scores = scores - penalty

        return scores

    def forward(
        self,
        input_ids: torch.Tensor,  # decoded token ids, shape (batch, current_len)
        *,
        encoder_outputs: BaseModelOutput | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        precursors: torch.Tensor | None = None,  # shape (batch, 3) or (batch, 2) as you use it
        # NOTE: beam_scorer is not used in forward(). It exists solely to satisfy
        # HuggingFace's generate() validation, which checks that all model_kwargs
        # are accepted by either prepare_inputs_for_generation() or forward().
        beam_scorer: Any | None = None,
        **kwargs,
    ) -> ForwardOutput:
        """
        Forward method for the model.

        Note on beam_scorer parameter
        ------------------------------
        The `beam_scorer` parameter is not used in this method. It exists solely to satisfy
        HuggingFace Transformers' validation in `generate()`, which checks that all model_kwargs
        are accepted by either `prepare_inputs_for_generation()` or `forward()`.

        Our custom beam scorer (MeanLogitsBeamScorer) is passed to `generate()` and used
        internally by HuggingFace's beam search implementation. This pass-through parameter
        declaration prevents validation errors while keeping the custom scorer functional.
        """
        self._validate_forward_inputs(encoder_outputs, precursors)

        memory: torch.Tensor = encoder_outputs.last_hidden_state  # type: ignore[attr-defined]
        memory_key_padding_mask = encoder_attention_mask

        logits, _ = self.decoder(input_ids, precursors, memory, memory_key_padding_mask)
        return ForwardOutput(logits=logits)

    def training_step(
        self,
        batch: BatchDict,
        *_args,  # TODO: (types) unused args for interface compatibility
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : BatchDict
            A dict containing the keys specified in BatchDict.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]  # Ground truth sequences

        memories, mem_masks = self.encoder(spectra)
        logits, _ = self.decoder(gt_tokens, precursors, memories, mem_masks)

        loss = self.train_teacher_forcing_loss(
            einops.rearrange(logits[:, :-1, :], "b t v -> (b t) v"),
            einops.rearrange(gt_tokens, "b t -> (b t)"),
        )

        self.log(
            "train_teacher_forcing_loss",
            loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return loss

    """
    Note: this decorator is only required when running model.validate()
    _before_ model.fit() to get random weight performance as a sanity check
    TODO: maybe at some point investigate why this is necessary?
    Vague answer here https://github.com/Lightning-AI/torchmetrics/issues/1993
    """

    @torch.inference_mode()
    def validation_step(self, batch: BatchDict, batch_idx: int, *_args: Any) -> dict[str, torch.Tensor]:
        """
        A single validation step.

        Parameters
        ----------
        batch : BatchDict
            A dict containing the keys specified in BatchDict.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]  # Ground truth sequences

        outputs = self.inference_step(batch, prediction_method="greedy")

        valid_loss = self.valid_greedy_loss(
            einops.rearrange(outputs.logits, "b t v -> (b t) v"),
            einops.rearrange(gt_tokens, "b t -> (b t)"),
        )

        self.log(
            "valid_greedy_loss",
            valid_loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

        self._log_metrics(
            metrics=self.val_metrics,
            peptides_pred=outputs.prediction,
            peptide_truth=gt_tokens,
            prec_mz=precursors[:, 2],
            prec_charge=precursors[:, 1],
            conf=outputs.conf,
        )

        return {"valid_greedy_loss": valid_loss.detach(), "pred": outputs.prediction}

    @torch.inference_mode()
    def test_step(self, batch: BatchDict, batch_idx: int, *_args: Any) -> torch.Tensor:
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]  # Ground truth sequences
        outputs: InferenceOutput = self.inference_step(batch, prediction_method="greedy")
        self._log_metrics(
            metrics=self.test_metrics,
            peptides_pred=outputs.prediction,
            peptide_truth=gt_tokens,
            prec_mz=precursors[:, 2],
            prec_charge=precursors[:, 1],
            conf=outputs.conf,
        )
        return outputs

    def predict_step(
        self,
        batch: BatchDict,
        *_args: Any,
        prediction_method: str = "constrained",
    ) -> InferenceOutput:
        return self.inference_step(batch, prediction_method=prediction_method)

    def on_train_epoch_end(self) -> None:
        """Log the training loss at the end of each epoch."""

    def on_validation_epoch_end(self) -> None:
        """Log the validation metrics at the end of each epoch."""
        for v in self.val_metrics.values():
            v.reset()

    def on_test_epoch_end(self) -> None:
        """Log the test metrics at the end of each epoch."""
        for v in self.test_metrics.values():
            v.reset()

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for training.

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized Adam optimizer and its learning rate scheduler.
        """
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            amsgrad=self.amsgrad,
        )
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(optimizer, self.warmup_iters, self.cosine_schedule_period_iters)
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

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
            # Enforce minimum length before allowing EOS
            MinimumLengthLogitsProcessor(
                min_length=self.min_peptide_len,
                eos_token_id=self.alphabet.eos_idx,
                bos_token_id=self.alphabet.cls_idx,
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

    def _validate_forward_inputs(
        self, encoder_outputs: BaseModelOutput | None, precursors: torch.Tensor | None
    ) -> None:
        """Validate the inputs to the forward method."""
        if encoder_outputs is None:
            raise ValueError("encoder_outputs must be provided.")
        if precursors is None:
            raise ValueError("precursors must be provided to condition generation.")
