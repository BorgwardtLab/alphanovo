"""AlphaNovo model implementation."""

from pathlib import Path
from typing import Any, Literal, cast

import einops
import lightning.pytorch as pl
import torch
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from loguru import logger
from transformers import GenerationConfig, GenerationMixin, PretrainedConfig
from transformers.cache_utils import EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutput
from transformers.utils.generic import ModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.context import ContextConfig, build_context_components, project_context
from alphanovo.model.decoder import PeptideDecoder, PrecursorEncodingMode
from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.mixins import (
    DistributedEvalMixin,
    EncoderDecoderGenerationMixin,
    InferenceHelpersMixin,
    MultiObjectiveMixin,
    TrainingStepLoggingMixin,
)
from alphanovo.model.optimizers import AdamWConfig, OptimizerConfig, build_optimizer
from alphanovo.model.outputs import InferenceOutput
from alphanovo.model.schedulers import create_lr_scheduler
from alphanovo.tokenizers import (
    Alphabet,
    DecodeDirection,
    to_canonical_token_order,
    validate_decode_direction,
)
from alphanovo.utils.windows import PrecursorMatchMode, validate_precursor_match_mode

_CHECKPOINT_DECODE_DIRECTION_KEY = "alphanovo_decode_direction"


class AlphaNovo(
    pl.LightningModule,
    DeNovoModel,
    DistributedEvalMixin,
    EncoderDecoderGenerationMixin,
    InferenceHelpersMixin,
    MultiObjectiveMixin,
    TrainingStepLoggingMixin,
    GenerationMixin,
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
        The maximum allowable precursor mass tolerance (in ppm) for ppm-based
        precursor metrics and legacy compatibility.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a non-monoisotopic
        peak for fragmentation by not penalizing predicted precursor m/z's that
        fit the specified isotope error inside the precursor matching bounds.
    precursor_match_mode : {"ppm", "window"}
        Precursor matching rule used for constrained decoding and beam confidence
        penalties. Defaults to ``'ppm'``. ``'window'`` uses the per-spectrum
        isolation window and requires a complete window for every spectrum.
    min_peptide_len : int
        The minimum length of predicted peptides.
    n_beams : int
        Number of beams used during beam search decoding.
    num_return_sequences : int
        Number of sequences to return for each spectrum.
    train_label_smoothing : float
        Smoothing factor when calculating the training loss.
    optimizer_config : OptimizerConfig
        Optimizer configuration dataclass (``AdamWConfig`` or ``MuonConfig``).
    schedule_type : {"cosine", "linear", "polynomial", "inverse_sqrt"}
        Type of learning rate schedule.
    warmup_iters : float
        If < 1.0, fraction of total steps for warmup.
        If >= 1.0, absolute number of warmup steps.
    prediction_method : Literal["greedy", "constrained"], optional
        Default decoding strategy for inference, testing, and prediction. Either ``"greedy"`` or ``"constrained"``.
    decode_direction : DecodeDirection, optional
        Biological token order fixed for training and decoding this checkpoint.
    use_kv_cache : bool, optional
        Whether autoregressive inference uses an incremental decoder KV cache.
    context_config : ContextConfig
        Context conditioning configuration.
    **kwargs : Dict
        Additional keyword arguments.
    """

    call_super_init = True

    # TODO: Split model initialization into smaller helpers so the PLR0915 suppression can be removed.
    def __init__(  # noqa: PLR0913, PLR0915 # Too many arguments, too many statements
        self,
        activation: str = "gelu",
        dim_feedforward: int = 1024,
        dim_intensity: int | None = None,
        dim_model: int = 512,
        dropout: float = 0.0,
        token_dropout: float = 0.0,
        isotope_error_range: tuple[int, int] = (0, 1),
        max_charge: int = 5,
        max_length: int = 100,
        min_peptide_len: int = 6,
        n_beams: int = 1,
        n_head: int = 8,
        n_layers: int = 9,
        encoder_n_layers: int | None = None,
        decoder_n_layers: int | None = None,
        num_return_sequences: int = 1,
        precursor_mass_tol: float = 50,
        precursor_match_mode: PrecursorMatchMode = "ppm",
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float | None = None,
        train_label_smoothing: float = 0.01,
        context_config: ContextConfig = ContextConfig(),
        optimizer_config: OptimizerConfig = AdamWConfig(),
        rope_lambda_max: float = 1e4,
        rope_lambda_min: float = 1e-5,
        partial_rotary_factor: float = 1.0,
        *,
        prediction_method: Literal["greedy", "constrained"] = "greedy",
        decode_direction: DecodeDirection = "n_to_c",
        alphabet: Alphabet | None = None,
        do_sample: bool = False,
        varlen: bool = False,
        use_kv_cache: bool = True,
        enable_peak_features: bool = False,
        cross_attn_geometry_mode: Literal["parity", "multislope"] = "parity",
        final_layer_norm: bool = False,
        init_std: float | None = None,
        lr_scaling: bool = False,
        polynomial_power: float = 1.0,
        reference_batch_size: int = 256,
        scale_embeddings: bool = False,
        tie_embeddings: bool = False,
        use_constraints: bool = True,
        override_checkpoint_lr: bool = False,
        schedule_type: Literal["cosine", "linear", "polynomial", "inverse_sqrt"] = "cosine",
        warmup_iters: float = 0.1,
        precursor_encoding_mode: PrecursorEncodingMode = "sum",
        include_rt: bool = False,
        encoder_use_precursor_pseudo_peak: bool = False,
        encoder_pseudo_peak_charge2: bool = False,
        multi_objective_config: dict | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        decode_direction = validate_decode_direction(decode_direction)
        self.decode_direction = decode_direction
        self.alphabet = alphabet
        self.save_hyperparameters(ignore=["alphabet"])

        # Model architecture hyperparameters.
        self.dim_model = dim_model
        self.n_head = n_head
        self.dim_feedforward = dim_feedforward
        self.n_layers = n_layers
        self.encoder_n_layers = n_layers if encoder_n_layers is None else encoder_n_layers
        self.decoder_n_layers = n_layers if decoder_n_layers is None else decoder_n_layers
        self.activation = activation
        self.dropout = dropout
        self.token_dropout = token_dropout
        self.dim_intensity = dim_intensity
        self.max_charge = max_charge
        self.precursor_encoding_mode = precursor_encoding_mode
        self.include_rt = include_rt
        self.encoder_use_precursor_pseudo_peak = encoder_use_precursor_pseudo_peak
        self.encoder_pseudo_peak_charge2 = encoder_pseudo_peak_charge2
        self.varlen = varlen
        self.enable_peak_features = enable_peak_features
        self.cross_attn_geometry_mode = cross_attn_geometry_mode
        if self.encoder_pseudo_peak_charge2 and self.cross_attn_geometry_mode != "multislope":
            raise ValueError("encoder_pseudo_peak_charge2 requires cross_attn_geometry_mode='multislope'.")

        # Context conditioning hyperparameters.
        self.context_config = context_config
        self.context_dim = context_config.dim
        self.context_location = context_config.location
        self.context_dropout = context_config.dropout
        self.use_context = context_config.enabled

        # Generation/decoding hyperparameters.
        self.max_length = max_length
        self.min_peptide_len = min_peptide_len
        self.top_p = top_p
        self.top_k = top_k
        self.temperature = temperature
        self.num_return_sequences = num_return_sequences
        self.use_constraints = use_constraints
        self.train_label_smoothing = train_label_smoothing

        # Optimizer and scheduler hyperparameters.
        self.optimizer_config = optimizer_config
        self.override_checkpoint_lr = override_checkpoint_lr
        self.schedule_type = schedule_type
        self.warmup_iters = warmup_iters
        self.lr_scaling = lr_scaling
        self.reference_batch_size = reference_batch_size
        self.polynomial_power = polynomial_power

        # Peptide validation and mass calculation.
        self.precursor_mass_tol = precursor_mass_tol
        self.precursor_match_mode = validate_precursor_match_mode(precursor_match_mode)
        self.isotope_error_range = isotope_error_range
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx

        if kwargs:
            logger.warning(f"Unknown keyword arguments: {kwargs}")

        self.prediction_method = prediction_method

        self.context_projection, self.default_context = build_context_components(context_config, dim_model)

        use_context_encoder = self.use_context and self.context_location in ("encoder", "encoder_decoder")
        use_context_decoder = self.use_context and self.context_location in ("decoder", "encoder_decoder")

        # Model components (encoder, decoder, and loss functions).
        self.encoder = SpectrumEncoder(
            dim_model=self.dim_model,
            n_head=self.n_head,
            dim_feedforward=self.dim_feedforward,
            n_layers=self.encoder_n_layers,
            activation=self.activation,
            dropout=self.dropout,
            dim_intensity=self.dim_intensity,
            use_context=use_context_encoder,
            use_precursor_pseudo_peak=self.encoder_use_precursor_pseudo_peak,
            use_precursor_pseudo_peak_charge2=self.encoder_pseudo_peak_charge2,
            varlen=self.varlen,
            enable_peak_features=self.enable_peak_features,
            final_layer_norm=final_layer_norm,
            rope_lambda_max=rope_lambda_max,
            rope_lambda_min=rope_lambda_min,
            partial_rotary_factor=partial_rotary_factor,
        )
        self.decoder = PeptideDecoder(
            dim_model=self.dim_model,
            n_head=self.n_head,
            dim_feedforward=self.dim_feedforward,
            n_layers=self.decoder_n_layers,
            activation=self.activation,
            dropout=self.dropout,
            max_charge=self.max_charge,
            max_length=self.max_length,
            alphabet=self.alphabet,
            precursor_encoding_mode=self.precursor_encoding_mode,
            include_rt=self.include_rt,
            use_context=use_context_decoder,
            final_layer_norm=final_layer_norm,
            scale_embeddings=scale_embeddings,
            tie_embeddings=tie_embeddings,
            rope_lambda_max=rope_lambda_max,
            rope_lambda_min=rope_lambda_min,
            partial_rotary_factor=partial_rotary_factor,
            token_dropout=self.token_dropout,
            cross_attn_geometry_mode=self.cross_attn_geometry_mode,
            decode_direction=self.decode_direction,
        )
        self.softmax = torch.nn.Softmax(2)
        self.train_teacher_forcing_loss = torch.nn.CrossEntropyLoss(
            ignore_index=self.padding_idx,
            label_smoothing=train_label_smoothing,
            reduction="mean",
        )
        self.valid_greedy_loss = torch.nn.CrossEntropyLoss(ignore_index=self.padding_idx, reduction="mean")

        # Evaluation metrics.
        # Wrap in ModuleDict so metrics are properly moved to device with the model
        metric_match_kwargs = {
            "precursor_mass_tol": self.precursor_mass_tol,
            "precursor_match_mode": self.precursor_match_mode,
            "isotope_error_range": self.isotope_error_range,
        }
        self.val_metrics = torch.nn.ModuleDict(
            get_batchable_metrics("val", self.alphabet, self.max_length, **metric_match_kwargs)
        )
        self.test_metrics = torch.nn.ModuleDict(
            get_batchable_metrics("test", self.alphabet, self.max_length, **metric_match_kwargs)
        )

        self.use_kv_cache = use_kv_cache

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

        # Apply custom weight initialization if specified (BART-style: N(0, init_std))
        self.init_std = init_std
        if init_std is not None:
            self.apply(self._init_weights)
            logger.info(f"Applied custom weight initialization with std={init_std}")

        self._init_multi_objective(multi_objective_config)

    def _init_weights(self, module: torch.nn.Module) -> None:
        """Initialize weights using BART-style initialization.

        BART uses N(0, 0.02) for all weights. This method applies that initialization
        to Linear layers, Embedding layers, and LayerNorm layers.

        References
        ----------
        - BART: https://arxiv.org/abs/1910.13461
        - fairseq BART implementation

        Parameters
        ----------
        module : torch.nn.Module
            The module to initialize.
        """
        if self.init_std is None:
            return

        if isinstance(module, torch.nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.init_std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, torch.nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.init_std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, torch.nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _get_context(self, batch: BatchDict) -> torch.Tensor | None:
        """Return projected context vectors for a batch when enabled.

        Parameters
        ----------
        batch : BatchDict
            Batch containing optional context vectors.

        Returns
        -------
        torch.Tensor | None
            Projected context vectors of shape (batch, dim_model), or None when disabled.
        """
        if not self.use_context:
            return None
        return project_context(
            batch,
            config=self.context_config,
            projection=self.context_projection,
            default_context=self.default_context,
        )

    def inference_step(
        self,
        batch: BatchDict,
        *,
        prediction_method: Literal["greedy", "constrained"] = "greedy",
    ) -> InferenceOutput:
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
        prediction_method : Literal["greedy", "constrained"]
            The prediction method to use. Either ``"greedy"`` for autoregressive greedy
            decoding or ``"constrained"`` for beam-search generation with constraints.
            Defaults to ``"greedy"`` when omitted.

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
        context = self._get_context(batch)
        peak_features = batch.get("peak_features")

        encoder_outputs, encoder_attention_mask, encoder_mz = self.encode_inputs(
            batch["spectra"],
            precursors=batch["precursors"],
            context=context,
            peak_features=peak_features,
        )
        if prediction_method == "greedy":
            return self._autoregressive_greedy_decode(
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                batch=batch,
                context=context,
                encoder_mz=encoder_mz,
            )
        if prediction_method == "constrained":
            return self._constrained_generation(
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                batch=batch,
                context=context,
                encoder_mz=encoder_mz,
            )
        raise ValueError(f"prediction_method must be 'greedy' or 'constrained', got '{prediction_method}'")

    def forward(  # noqa: PLR0913
        self,
        input_ids: torch.Tensor,  # decoded token ids, shape (batch, current_len)
        *,
        encoder_outputs: BaseModelOutput | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        precursors: torch.Tensor | None = None,  # shape (batch, 3) or (batch, 2) as you use it
        encoder_mz: torch.Tensor | None = None,  # shape (batch, n_peaks+1)
        context: torch.Tensor | None = None,  # projected context vectors, shape (batch, dim_model)
        past_key_values: EncoderDecoderCache | None = None,
        step_mass_last: torch.Tensor | None = None,
        beam_scorer: Any | None = None,
        **kwargs,
    ) -> ModelOutput:
        """Run one decoder forward pass.

        Parameters
        ----------
        input_ids : torch.Tensor
            Decoder token ids of shape ``(B, L)``. On cached increments this
            contains only the newest token.
        encoder_outputs : BaseModelOutput, optional
            Encoded spectrum representations.
        encoder_attention_mask : torch.Tensor, optional
            Boolean encoder padding mask of shape ``(B, S)``.
        precursors : torch.Tensor, optional
            Precursor features of shape ``(B, 3)`` or ``(B, 4)``.
        encoder_mz : torch.Tensor, optional
            Encoder peak m/z values of shape ``(B, S)``.
        context : torch.Tensor, optional
            Projected context vectors of shape ``(B, D)``.
        past_key_values : EncoderDecoderCache, optional
            Mutable self- and cross-attention cache. An empty cache triggers
            prefill; a populated cache triggers a single-token increment.
        step_mass_last : torch.Tensor, optional
            Absolute cumulative mass of the newest token, shape ``(B, 1)``.
            Required for cached increments and unused otherwise.
        beam_scorer : Any, optional
            ``beam_scorer`` is not used in ``forward()``. It exists solely to
            satisfy Hugging Face's ``generate()`` validation, which checks that
            all ``model_kwargs`` are accepted by either
            ``prepare_inputs_for_generation()`` or ``forward()``.
        **kwargs : Any
            Additional Hugging Face generation arguments.

        Returns
        -------
        ModelOutput
            Decoder logits and, when supplied, the updated KV cache.

        Note on context parameter
        -------------------------
        The `context` parameter is the projected context vector, already transformed from
        raw context_dim to dim_model. It is prepared via `_get_context()`.
        """
        self._validate_forward_inputs(encoder_outputs, precursors)

        memory: torch.Tensor = cast("torch.Tensor", encoder_outputs.last_hidden_state)
        memory_key_padding_mask = encoder_attention_mask

        dec = self.decoder(
            input_ids,
            precursors,
            memory,
            memory_key_padding_mask,
            encoder_mz,
            context=context,
            past_key_values=past_key_values,
            step_mass_last=step_mass_last,
        )
        if past_key_values is not None:
            return ModelOutput(logits=dec.logits, past_key_values=past_key_values)
        return ModelOutput(logits=dec.logits)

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

        context = self._get_context(batch)
        peak_features = batch.get("peak_features")
        encoder_output = self.encoder(
            spectra,
            precursors=precursors,
            context=context,
            peak_features=peak_features,
        )
        need_fragment_retrieval_aux = (
            self._multi_objective_enabled
            and self._multi_objective_config["fragment_annotation"]["enabled"]
            and self._multi_objective_config["fragment_annotation"]["retrieval_enabled"]
        )
        need_composition_aux = self._multi_objective_enabled and self._multi_objective_config["composition"]["enabled"]
        need_decoder_aux = need_fragment_retrieval_aux or need_composition_aux
        decoder_output = self.decoder(
            gt_tokens,
            precursors,
            encoder_output.last_hidden_state,
            encoder_output.attention_mask,
            encoder_output.encoder_mz,
            context=context,
            packed_encoder=encoder_output.packed_encoder,
            return_aux_cache=need_decoder_aux,
        )
        logits = decoder_output.logits
        decoder_aux_cache = decoder_output.aux

        train_logits = logits[:, :-1, :]
        ce_loss = self.train_teacher_forcing_loss(
            einops.rearrange(train_logits, "b t v -> (b t) v"),
            einops.rearrange(gt_tokens, "b t -> (b t)"),
        )

        if self._multi_objective_enabled:
            aux_losses, mo_metrics = self._compute_multi_objective_losses(
                batch,
                encoder_output.last_hidden_state,
                encoder_output.attention_mask,
                encoder_output.encoder_mz,
                gt_tokens,
                precursors,
                decoder_aux_cache,
            )
            loss = self._combine_losses(ce_loss, aux_losses)
            for name, val in {**aux_losses, **mo_metrics}.items():
                self.log(f"train/{name}", val.detach(), on_step=True, sync_dist=True)
            self.log("train/ce_loss", ce_loss.detach(), on_step=True, sync_dist=True)
        else:
            loss = ce_loss

        self.log(
            "train/train_teacher_forcing_loss",
            loss.detach(),
            on_step=True,
            on_epoch=False,
            sync_dist=True,
            prog_bar=True,
        )

        self._log_step_counters(batch_size=spectra.size(0))

        return loss

    """
    Note: this decorator is only required when running model.validate()
    _before_ model.fit() to get random weight performance as a sanity check
    TODO: maybe at some point investigate why this is necessary?
    Vague answer here https://github.com/Lightning-AI/torchmetrics/issues/1993
    """

    @torch.inference_mode()
    def validation_step(self, batch: BatchDict, batch_idx: int, *_args: Any) -> dict[str, torch.Tensor | None]:
        """
        A single validation step.

        Parameters
        ----------
        batch : BatchDict
            A dict containing the keys specified in BatchDict.

        Returns
        -------
        dict[str, torch.Tensor | None]
            A dict with keys ``val/valid_greedy_loss`` (the validation greedy loss)
            ``pred`` (the canonical greedy prediction), and ``gt_tokens``
            (canonical ground truth for callbacks).
        """
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]  # Ground truth sequences

        outputs = self.inference_step(batch, prediction_method="greedy")

        if outputs.logits is None:
            msg = "Greedy inference must return logits for validation loss computation."
            raise RuntimeError(msg)
        if outputs.logits_decode_direction != self.decode_direction:
            raise RuntimeError(
                "Greedy logits use the wrong coordinate system: "
                f"logits_decode_direction={outputs.logits_decode_direction!r}, "
                f"model.decode_direction={self.decode_direction!r}."
            )

        val_targets, val_logits = self._align_logits_with_targets(gt_tokens, outputs.logits)

        valid_loss = self.valid_greedy_loss(
            einops.rearrange(val_logits, "b t v -> (b t) v"),
            einops.rearrange(val_targets, "b t -> (b t)"),
        )

        self.log(
            "val/valid_greedy_loss",
            valid_loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

        # Store outputs for deduplication at epoch end (needed for drop_last=False with DDP)
        outputs.precursors = precursors
        outputs.spec_idx = batch["spec_idx"]
        self._store_eval_outputs(self._val_outputs, outputs)

        return {
            "val/valid_greedy_loss": valid_loss,
            "pred": outputs.prediction,
            "gt_tokens": outputs.gt_tokens,
        }

    @torch.inference_mode()
    def test_step(self, batch: BatchDict, batch_idx: int, *_args: Any) -> InferenceOutput:
        precursors = batch["precursors"]
        outputs: InferenceOutput = self.inference_step(batch, prediction_method=self.prediction_method)

        # Store outputs for deduplication at epoch end (needed for drop_last=False with DDP)
        outputs.precursors = precursors
        outputs.spec_idx = batch["spec_idx"]
        self._store_eval_outputs(self._test_outputs, outputs)

        return outputs

    def predict_step(
        self,
        batch: BatchDict,
        *_args: Any,
    ) -> InferenceOutput:
        gt_tokens = batch.get("gt_tokens")
        inference_batch: BatchDict = {**batch, "gt_tokens": None}
        output = self.inference_step(inference_batch, prediction_method=self.prediction_method)
        output.gt_tokens = to_canonical_token_order(gt_tokens, self.decode_direction, self.alphabet)
        return output

    def on_train_epoch_end(self) -> None:
        """Hook called at the end of each training epoch.

        This method is intentionally empty. Training loss is logged per-step
        in training_step() rather than at epoch end.
        """

    def on_validation_epoch_end(self) -> None:
        """Deduplicate validation outputs and compute metrics at epoch end."""
        self._process_epoch_end(self._val_outputs, self.val_metrics, "val")

    def on_test_epoch_end(self) -> None:
        """Deduplicate test outputs and compute metrics at epoch end."""
        self._process_epoch_end(self._test_outputs, self.test_metrics, "test")

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """
        Initialize the optimizer and learning rate scheduler.

        This is called by PyTorch Lightning when preparing the model for training.
        The scheduler is configured here (not earlier) because
        ``trainer.estimated_stepping_batches`` is only accurate after the
        trainer is fully set up with the datamodule.

        Construction is delegated to :func:`~alphanovo.model.optimizers.build_optimizer`,
        which reads the stored ``optimizer_config`` (``AdamWConfig`` or ``MuonConfig``).

        If ``lr_scaling`` is enabled, learning rates are scaled linearly
        based on the effective batch size relative to the reference batch size.

        Returns
        -------
        OptimizerLRSchedulerConfig
            The initialized optimizer and its learning rate scheduler configuration.
        """
        lr_scale = 1.0
        if self.lr_scaling:
            effective_batch_size = self._compute_effective_batch_size()
            lr_scale = effective_batch_size / self.reference_batch_size
            logger.info(f"LR scaling: reference_batch_size={self.reference_batch_size}, scale={lr_scale:.4f}")

        optimizer = build_optimizer(self, self.optimizer_config, lr_scale=lr_scale)

        lr_scheduler = create_lr_scheduler(
            optimizer=optimizer,
            trainer=self.trainer,
            schedule_type=self.schedule_type,
            warmup_iters=self.warmup_iters,
            polynomial_power=self.polynomial_power,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": lr_scheduler, "interval": "step", "name": "lr"},
        }

    def validate_checkpoint_decode_direction(
        self,
        checkpoint: dict[str, Any],
        checkpoint_path: str | Path | None = None,
    ) -> None:
        """Ensure a checkpoint was trained in the configured decode direction.

        Parameters
        ----------
        checkpoint : dict[str, Any]
            Loaded Lightning checkpoint.
        checkpoint_path : str | pathlib.Path | None, optional
            Source path used to make validation errors actionable.

        Raises
        ------
        ValueError
            If the checkpoint direction differs from the model direction, or
            if a legacy checkpoint without direction metadata is loaded as
            C-to-N.
        """
        checkpoint_source = f" {str(checkpoint_path)!r}" if checkpoint_path is not None else ""
        checkpoint_direction = checkpoint.get(_CHECKPOINT_DECODE_DIRECTION_KEY)
        if checkpoint_direction is None:
            if self.decode_direction == "c_to_n":
                raise ValueError(
                    f"Checkpoint{checkpoint_source} has no {_CHECKPOINT_DECODE_DIRECTION_KEY!r} metadata and cannot "
                    "be loaded with model.decode_direction='c_to_n'. Legacy checkpoints are n_to_c."
                )
            logger.warning(
                "Checkpoint{} has no {!r} metadata; treating it as legacy n_to_c.",
                checkpoint_source,
                _CHECKPOINT_DECODE_DIRECTION_KEY,
            )
            return

        checkpoint_direction = validate_decode_direction(checkpoint_direction)
        if checkpoint_direction != self.decode_direction:
            raise ValueError(
                f"Checkpoint{checkpoint_source} decode_direction mismatch: "
                f"{_CHECKPOINT_DECODE_DIRECTION_KEY}={checkpoint_direction!r}, "
                f"model.decode_direction={self.decode_direction!r}."
            )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Store immutable direction metadata outside Lightning hyperparameters.

        Parameters
        ----------
        checkpoint : dict[str, Any]
            Lightning checkpoint being assembled.

        Notes
        -----
        Lightning merges ``load_from_checkpoint`` keyword overrides into the
        checkpoint's hyperparameter dictionary before ``on_load_checkpoint``.
        Top-level metadata remains unchanged and can therefore detect an
        explicit direction override that does not match the saved weights.
        """
        checkpoint[_CHECKPOINT_DECODE_DIRECTION_KEY] = self.decode_direction

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Validate checkpoint direction and optionally override optimizer LRs.

        When resuming with a different learning-rate schedule (e.g. switching
        from cosine decay to constant LR at the floor value), the checkpoint's
        optimizer state contains the old LRs.  This hook rewrites the
        ``lr`` / ``initial_lr`` fields in every optimizer param-group **and**
        the scheduler's ``base_lrs`` so the new scheduler drives the intended
        rates from step 0 of the resumed run.

        Direction validation always runs. LR rewriting is gated by
        ``override_checkpoint_lr``; when ``False`` (default), optimizer and
        scheduler state are left untouched.
        """
        self.validate_checkpoint_decode_direction(checkpoint)

        if not self.override_checkpoint_lr:
            return

        target_lrs = self.optimizer_config.checkpoint_lr_targets()
        base_lrs = self.optimizer_config.scheduler_base_lrs()

        for opt_state in checkpoint.get("optimizer_states", []):
            if "muon" in opt_state and "adamw" in opt_state:
                for pg in opt_state["muon"]["param_groups"]:
                    pg["lr"] = target_lrs["muon"]
                    pg["initial_lr"] = target_lrs["muon"]
                for pg in opt_state["adamw"]["param_groups"]:
                    pg["lr"] = target_lrs["adamw"]
                    pg["initial_lr"] = target_lrs["adamw"]
            else:
                for pg in opt_state.get("param_groups", []):
                    pg["lr"] = target_lrs["adamw"]
                    pg["initial_lr"] = target_lrs["adamw"]

        for sched_state in checkpoint.get("lr_schedulers", []):
            if "base_lrs" not in sched_state:
                continue
            sched_state["base_lrs"] = list(base_lrs)

        logger.info(f"Overrode checkpoint LRs with config values: {target_lrs}")

    def _compute_effective_batch_size(self) -> int:
        """Compute the effective batch size from trainer configuration.

        Returns
        -------
        int
            The effective batch size (batch_size * accumulate * devices * nodes).

        Raises
        ------
        RuntimeError
            If the trainer datamodule is missing.
        """
        datamodule = self.trainer.datamodule
        if datamodule is None:
            raise RuntimeError("Trainer datamodule is required to compute effective batch size for LR scaling.")
        batch_size = datamodule.train_batch_size

        accumulate = self.trainer.accumulate_grad_batches
        devices = self.trainer.num_devices
        nodes = self.trainer.num_nodes

        return batch_size * accumulate * devices * nodes
