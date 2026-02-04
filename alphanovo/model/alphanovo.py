"""AlphaNovo model implementation."""

from typing import Any, Literal

import einops
import lightning.pytorch as pl
import torch
from loguru import logger
from transformers import GenerationConfig, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.context import ContextConfig, build_context_components, project_context
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.mixins import (
    DistributedEvalMixin,
    EncoderDecoderGenerationMixin,
    InferenceHelpersMixin,
    TrainingStepLoggingMixin,
)
from alphanovo.model.outputs import ForwardOutput, InferenceOutput
from alphanovo.model.schedulers import create_lr_scheduler
from alphanovo.tokenizers import Alphabet


class AlphaNovo(
    pl.LightningModule,
    DeNovoModel,
    DistributedEvalMixin,
    EncoderDecoderGenerationMixin,
    InferenceHelpersMixin,
    TrainingStepLoggingMixin,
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
    schedule_type : {"cosine", "linear"}
        Type of learning rate schedule.
    warmup_iters : float
        If < 1.0, fraction of total steps for warmup.
        If >= 1.0, absolute number of warmup steps.
    prediction_method : Literal["greedy", "constrained"], optional
        Default decoding strategy for inference, testing, and prediction. Either ``"greedy"`` or ``"constrained"``.
    log_train_metrics : bool
        Whether to log training metrics.
    log_val_metrics : bool
        Whether to log validation metrics.
    context_config : ContextConfig
        Context conditioning configuration.
    **kwargs : Dict
        Additional keyword arguments.
    """

    def __init__(  # noqa: PLR0913, PLR0915 # Too many arguments, too many statements
        self,
        activation: str = "gelu",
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
        context_config: ContextConfig = ContextConfig(),
        *,
        prediction_method: Literal["greedy", "constrained"] = "greedy",
        alphabet: Alphabet | None = None,
        amsgrad: bool = False,
        betas: tuple[float, float] = (0.9, 0.999),
        do_sample: bool = False,
        eps: float = 1e-8,
        final_layer_norm: bool = False,
        init_std: float | None = None,
        lr: float = 5e-4,
        lr_scaling: bool = False,
        norm_first: bool = True,
        optimizer_type: Literal["adamw", "adafactor"] = "adamw",
        polynomial_power: float = 1.0,
        reference_batch_size: int = 256,
        scale_embeddings: bool = False,
        tie_embeddings: bool = False,
        use_constraints: bool = True,
        weight_decay: float = 1e-5,
        schedule_type: Literal["cosine", "linear", "polynomial", "inverse_sqrt"] = "cosine",
        warmup_iters: float = 0.1,
        precursor_encoding_mode: Literal["sum", "concat"] = "sum",
        include_rt: bool = False,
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
        self.precursor_encoding_mode = precursor_encoding_mode
        self.include_rt = include_rt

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

        # Optimizer hyperparameters.
        self.optimizer_type = optimizer_type
        self.schedule_type = schedule_type
        self.warmup_iters = warmup_iters
        self.lr = lr
        self.lr_scaling = lr_scaling
        self.reference_batch_size = reference_batch_size
        self.polynomial_power = polynomial_power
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

        self.prediction_method = prediction_method

        self.context_projection, self.default_context = build_context_components(context_config, dim_model)

        use_context_encoder = self.use_context and self.context_location in ("encoder", "encoder_decoder")
        use_context_decoder = self.use_context and self.context_location in ("decoder", "encoder_decoder")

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
            use_context=use_context_encoder,
            final_layer_norm=final_layer_norm,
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
            reverse=self.alphabet.reverse,
            precursor_encoding_mode=self.precursor_encoding_mode,
            include_rt=self.include_rt,
            use_context=use_context_decoder,
            final_layer_norm=final_layer_norm,
            scale_embeddings=scale_embeddings,
            tie_embeddings=tie_embeddings,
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
        self.val_metrics = torch.nn.ModuleDict(get_batchable_metrics("val", self.alphabet, self.max_length))
        self.test_metrics = torch.nn.ModuleDict(get_batchable_metrics("test", self.alphabet, self.max_length))

        # Storage for validation outputs to enable deduplication at epoch end
        self._val_outputs: list[dict[str, torch.Tensor]] = []
        self._test_outputs: list[dict[str, torch.Tensor]] = []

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
            When omitted, the model falls back to the default configured at initialization.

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

        encoder_outputs, encoder_attention_mask = self.encode_inputs(batch["spectra"], context=context)
        if prediction_method == "greedy":
            return self._autoregressive_greedy_decode(
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                batch=batch,
                context=context,
            )
        if prediction_method == "constrained":
            return self._constrained_generation(
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                batch=batch,
                context=context,
            )
        raise ValueError(f"prediction_method must be 'greedy' or 'constrained', got '{prediction_method}'")

    def forward(  # noqa: PLR0913
        self,
        input_ids: torch.Tensor,  # decoded token ids, shape (batch, current_len)
        *,
        encoder_outputs: BaseModelOutput | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        precursors: torch.Tensor | None = None,  # shape (batch, 3) or (batch, 2) as you use it
        context: torch.Tensor | None = None,  # projected context vectors, shape (batch, dim_model)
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

        Note on context parameter
        -------------------------
        The `context` parameter is the projected context vector, already transformed from
        raw context_dim to dim_model. It is prepared via `_get_context()`.
        """
        self._validate_forward_inputs(encoder_outputs, precursors)

        memory: torch.Tensor = encoder_outputs.last_hidden_state  # type: ignore[attr-defined]
        memory_key_padding_mask = encoder_attention_mask

        logits, _ = self.decoder(input_ids, precursors, memory, memory_key_padding_mask, context=context)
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

        context = self._get_context(batch)

        memories, mem_masks = self.encoder(spectra, context=context)
        logits, _ = self.decoder(gt_tokens, precursors, memories, mem_masks, context=context)

        loss = self.train_teacher_forcing_loss(
            einops.rearrange(logits[:, :-1, :], "b t v -> (b t) v"),
            einops.rearrange(gt_tokens, "b t -> (b t)"),
        )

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

        if outputs.logits is None:
            msg = "Greedy inference must return logits for validation loss computation."
            raise RuntimeError(msg)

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
        outputs.gt_tokens = gt_tokens
        outputs.precursors = precursors
        outputs.spec_idx = batch["spec_idx"]
        self._store_eval_outputs(self._val_outputs, outputs)

        return {"val/valid_greedy_loss": valid_loss, "pred": outputs.prediction}

    @torch.inference_mode()
    def test_step(self, batch: BatchDict, batch_idx: int, *_args: Any) -> InferenceOutput:
        precursors = batch["precursors"]
        gt_tokens = batch["gt_tokens"]  # Ground truth sequences
        outputs: InferenceOutput = self.inference_step(batch, prediction_method=self.prediction_method)

        # Store outputs for deduplication at epoch end (needed for drop_last=False with DDP)
        outputs.gt_tokens = gt_tokens
        outputs.precursors = precursors
        outputs.spec_idx = batch["spec_idx"]
        self._store_eval_outputs(self._test_outputs, outputs)

        return outputs

    def predict_step(
        self,
        batch: BatchDict,
        *_args: Any,
    ) -> InferenceOutput:
        return self.inference_step(batch, prediction_method=self.prediction_method)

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

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], dict[str, Any]]:
        """
        Initialize the optimizer and learning rate scheduler.

        This is called by PyTorch Lightning when preparing the model for training.
        The scheduler is configured here (not earlier) because trainer.estimated_stepping_batches
        is only accurate after the trainer is fully set up with the datamodule.

        Supports two optimizers:
        - AdamW: Standard optimizer with optional LR scaling
        - Adafactor: Memory-efficient optimizer used by T5 (uses relative_step for LR)

        If lr_scaling is enabled (AdamW only), the learning rate is scaled linearly based on the
        effective batch size relative to the reference batch size:
            scaled_lr = base_lr * (effective_batch_size / reference_batch_size)

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized optimizer and its learning rate scheduler.
        """
        if self.optimizer_type == "adafactor":
            return self._configure_adafactor()
        return self._configure_adamw()

    def _configure_adamw(self) -> tuple[list[torch.optim.Optimizer], dict[str, Any]]:
        """Configure AdamW optimizer with external LR scheduler."""
        # Compute effective learning rate with optional linear scaling
        effective_lr = self.lr
        if self.lr_scaling:
            effective_batch_size = self._compute_effective_batch_size()
            lr_scale = effective_batch_size / self.reference_batch_size
            effective_lr = self.lr * lr_scale
            logger.info(
                f"LR scaling: base_lr={self.lr}, effective_batch_size={effective_batch_size}, "
                f"reference_batch_size={self.reference_batch_size}, scale={lr_scale:.4f}, "
                f"effective_lr={effective_lr:.6f}"
            )

        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=effective_lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            amsgrad=self.amsgrad,
        )
        lr_scheduler = create_lr_scheduler(
            optimizer=optimizer,
            trainer=self.trainer,
            schedule_type=self.schedule_type,
            warmup_iters=self.warmup_iters,
            polynomial_power=self.polynomial_power,
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

    def _configure_adafactor(self) -> tuple[list[torch.optim.Optimizer], dict[str, Any]]:
        """Configure Adafactor optimizer with built-in LR scheduling.

        Adafactor is the optimizer used by T5. It has several key features:
        - Memory-efficient: stores only row/column sums of second moment
        - Built-in LR scaling based on parameter RMS
        - Optional relative_step mode with inverse sqrt decay

        References
        ----------
        - Adafactor paper: https://arxiv.org/abs/1804.04235
        - T5 paper: https://arxiv.org/abs/1910.10683
        """
        try:
            from transformers.optimization import Adafactor
        except ImportError as e:
            msg = "Adafactor requires transformers package. Install with: pip install transformers"
            raise ImportError(msg) from e

        # For T5-style training, use relative_step=True with warmup_init=True
        # This implements inverse sqrt LR decay after warmup
        use_relative_step = self.schedule_type == "inverse_sqrt"

        optimizer = Adafactor(
            self.parameters(),
            lr=None if use_relative_step else self.lr,  # None enables relative_step LR
            eps=(1e-30, 1e-3),  # Adafactor default
            clip_threshold=1.0,  # Adafactor default
            decay_rate=-0.8,  # Adafactor default
            beta1=None,  # Adafactor doesn't use first moment by default
            weight_decay=0.0,  # Adafactor handles weight decay differently
            scale_parameter=True,  # Scale LR by parameter RMS
            relative_step=use_relative_step,  # Use inverse sqrt decay
            warmup_init=use_relative_step,  # Warmup from 0 when using relative_step
        )
        logger.info(
            f"Adafactor optimizer: relative_step={use_relative_step}, lr={'auto' if use_relative_step else self.lr}"
        )

        if use_relative_step:
            # Adafactor handles its own LR scheduling when relative_step=True
            # Use AdafactorSchedule from transformers which is designed for this
            from transformers.optimization import AdafactorSchedule

            lr_scheduler = AdafactorSchedule(optimizer)
        else:
            # Use external scheduler
            lr_scheduler = create_lr_scheduler(
                optimizer=optimizer,
                trainer=self.trainer,
                schedule_type=self.schedule_type,
                warmup_iters=self.warmup_iters,
                polynomial_power=self.polynomial_power,
            )

        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

    def _compute_effective_batch_size(self) -> int:
        """Compute the effective batch size from trainer configuration.

        Returns
        -------
        int
            The effective batch size (batch_size * accumulate * devices * nodes).
        """
        # Get batch size from datamodule if available
        datamodule = self.trainer.datamodule
        if datamodule is not None:
            batch_size = datamodule.train_batch_size
        else:
            # Fallback when datamodule is not available
            batch_size = 1
            logger.warning("Could not determine batch size for LR scaling, using 1")

        accumulate = self.trainer.accumulate_grad_batches
        devices = self.trainer.num_devices
        nodes = self.trainer.num_nodes

        return batch_size * accumulate * devices * nodes
