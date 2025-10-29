"""AlphaNovo model implementation."""

from __future__ import annotations

from typing import Any

import einops
import lightning.pytorch as pl
import torch
from transformers import GenerationConfig, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler
from alphanovo.model.transformers import PeptideDecoder, SpectrumEncoder
from alphanovo.model.utils import ForwardOutput, InferenceOutput
from alphanovo.tokenizers import Alphabet


class AlphaNovo(pl.LightningModule, DeNovoModel, GenerationMixin):  # type: ignore[reportUnsupportedBase]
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
        `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge))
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
        Additional keyword arguments passed to the Adam optimizer.
    """

    # A bunch of properties that are required for the GenerationMixin to work
    base_model_prefix: str = "alphanovo"
    main_input_name: str = "spectra"
    _is_stateful: bool = True
    _supports_cache_class: bool = False  # TODO: add support for cache class

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        activation: str = "gelu",
        dropout: float = 0.0,
        dim_intensity: int | None = None,
        max_length: int = 100,
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        n_beams: int = 1,
        top_p: float | None = None,
        top_k: int = 50,
        temperature: float = 1.0,
        num_return_sequences: int = 1,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        *,
        norm_first: bool = True,
        reverse: bool = False,
        do_sample: bool = False,
        alphabet: Alphabet | None = None,
        lr: float = 5e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-5,
        ams_grad: bool = False,
        **kwargs: dict,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.save_hyperparameters(ignore=["alphabet"])

        # Model components (encoder, decoder, and loss functions).
        self.encoder = SpectrumEncoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            activation=activation,
            norm_first=norm_first,
            dropout=dropout,
            dim_intensity=dim_intensity,
        )
        self.decoder = PeptideDecoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            activation=activation,
            norm_first=norm_first,
            dropout=dropout,
            max_charge=max_charge,
            reverse=reverse,
            alphabet=self.alphabet,
        )
        self.softmax = torch.nn.Softmax(2)
        self.train_loss = torch.nn.CrossEntropyLoss(
            ignore_index=self.alphabet.padding_idx, label_smoothing=train_label_smoothing
        )
        self.valid_loss = torch.nn.CrossEntropyLoss(ignore_index=self.alphabet.padding_idx)
        self.test_loss = torch.nn.CrossEntropyLoss(ignore_index=self.alphabet.padding_idx)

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

        # Optimizer hyperparameters.
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.ams_grad = ams_grad

        # Peptide validation and mass calculation.
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.peptide_mass_calculator = self.decoder.alphabet
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx

        # Precomputed amino acid lookups.
        self.aa_neg_mass = [None] + [aa for aa, mass in self.peptide_mass_calculator.masses.items() if mass < 0]
        self.n_term = torch.tensor(
            [self.alphabet.tok_to_idx[aa] for aa in self.peptide_mass_calculator.masses if "@Any_N-term" in aa],
            dtype=torch.long,
        )

        # Evaluation metrics.
        self.val_metrics = get_batchable_metrics("val", self.alphabet, self.max_length)
        self.test_metrics = get_batchable_metrics("test", self.alphabet, self.max_length)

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

    def inference_step(
        self, batch: BatchDict, *, return_logits: bool = True, return_gen: bool = True
    ) -> InferenceOutput:
        """Common inference step."""
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        spec_idx = batch["spec_idx"]
        seq_tokens = batch["seq_tokens"]  # Ground truth sequences

        encoder_outputs, encoder_attention_mask = self.encode_inputs(spectra)

        outputs = InferenceOutput(spec_idx=spec_idx, seq_tokens=seq_tokens, precursors=precursors)
        if return_logits:
            logits, _ = self.decoder(seq_tokens, precursors, encoder_outputs.last_hidden_state, encoder_attention_mask)
            logits = logits[:, 1:, :]

            peptides_probs = self.softmax(logits)
            peptides_pred = torch.argmax(peptides_probs, dim=-1)
            max_probs = torch.max(peptides_probs, dim=-1).values
            mask = seq_tokens != self.padding_idx
            conf = (max_probs * mask.float()).sum(dim=1) / mask.float().sum(dim=1)
            outputs.logits = logits
            outputs.conf = conf
            outputs.argmax_pred = peptides_pred

        if return_gen:
            # Start the generation with the CLS token
            decoder_start = torch.full(
                (spectra.size(0), 1), self.alphabet.cls_idx, dtype=torch.long, device=spectra.device
            )

            gen_ids = self.generate(
                decoder_input_ids=decoder_start,
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                precursors=precursors,
                generation_config=self.generation_config,
            )

            if self.generation_config.num_return_sequences > 1:
                gen_ids = einops.rearrange(gen_ids, "(b n) l -> b n l", n=self.generation_config.num_return_sequences)
            else:
                gen_ids = gen_ids.unsqueeze(1)
            outputs.gen_pred = gen_ids
            outputs.gen_config = self.generation_config.to_dict()

        return outputs

    def get_encoder(self) -> SpectrumEncoder:
        """This is required for the GenerationMixin to work"""
        return self.encoder

    def get_decoder(self) -> PeptideDecoder:
        """This is required for the GenerationMixin to work"""
        return self.decoder

    def encode_inputs(self, spectra: torch.Tensor) -> tuple[BaseModelOutput, torch.Tensor]:
        memories, mem_masks = self.encoder(spectra)
        return BaseModelOutput(last_hidden_state=memories), mem_masks

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **model_kwargs: Any) -> dict[str, Any]:
        """Prepare the inputs for generation."""
        return {
            "input_ids": input_ids,
            "encoder_outputs": model_kwargs.get("encoder_outputs"),
            "encoder_attention_mask": model_kwargs.get("encoder_attention_mask"),
            "precursors": model_kwargs.get("precursors"),
        }

    def prepare_logits_for_generation(self, logits: torch.Tensor, cur_len: int, **kwargs: dict) -> torch.Tensor:
        """Prepare the logits for generation.
        So here we can e.g. disallow special tokens that shouldn't appear in the generated string by setting
        logits[..., self.special_tokens_ids] = -inf

        CHECK: do we need to [:, :-1, :] here?
        """
        return logits

    def _expand_inputs_for_generation(
        self, input_ids: torch.Tensor, expand_size: int = 1, **model_kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Expand the inputs for generation, needs to be implemented for GenerationMixin to work."""
        if self.config.is_encoder_decoder:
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

    def forward(
        self,
        input_ids: torch.Tensor,  # decoded token ids, shape (batch, current_len)
        *,
        encoder_outputs: BaseModelOutput | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        precursors: torch.Tensor | None = None,  # shape (batch, 3) or (batch, 2) as you use it
        **kwargs,
    ) -> ForwardOutput:
        """Forward method for the model."""
        self._validate_forward_inputs(encoder_outputs, precursors)

        memory: torch.Tensor = encoder_outputs.last_hidden_state  # type: ignore[attr-defined]
        if encoder_attention_mask is None:
            memory_key_padding_mask = torch.zeros(
                memory.shape[0], memory.shape[1], dtype=torch.bool, device=memory.device
            )
        else:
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
        seq_tokens = batch["seq_tokens"]  # Ground truth sequences

        memories, mem_masks = self.encoder(spectra)
        logits, _ = self.decoder(seq_tokens, precursors[:, :2], memories, mem_masks)

        loss = self.train_loss(
            einops.rearrange(logits[:, 1:, :], "b t v -> (b t) v"),
            einops.rearrange(seq_tokens, "b t -> (b t)"),
        )

        self.log(
            "train_loss",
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
        seq_tokens = batch["seq_tokens"]  # Ground truth sequences

        outputs = self.inference_step(batch, return_logits=True, return_gen=False)

        valid_loss = self.valid_loss(
            einops.rearrange(outputs.logits, "b t v -> (b t) v"),
            einops.rearrange(seq_tokens, "b t -> (b t)"),
        )

        self.log(
            "valid_loss",
            valid_loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )

        self._log_metrics(
            metrics=self.val_metrics,
            peptides_pred=outputs.argmax_pred,
            peptide_truth=seq_tokens,
            prec_mz=precursors[:, 2],
            prec_charge=precursors[:, 1],
            conf=outputs.conf,
        )

        return {"valid_loss": valid_loss.detach(), "pred": outputs.argmax_pred}

    @torch.inference_mode()
    def test_step(self, batch: BatchDict, batch_idx: int, *_args: Any) -> torch.Tensor:
        precursors = batch["precursors"]
        seq_tokens = batch["seq_tokens"]  # Ground truth sequences
        outputs: InferenceOutput = self.inference_step(batch, return_logits=True, return_gen=True)
        test_loss = self.test_loss(
            einops.rearrange(outputs.logits, "b t v -> (b t) v"),
            einops.rearrange(seq_tokens, "b t -> (b t)"),
        )
        self.log(
            "test_loss",
            test_loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=False,
        )
        self._log_metrics(
            metrics=self.test_metrics,
            peptides_pred=outputs.argmax_pred,
            peptide_truth=seq_tokens,
            prec_mz=precursors[:, 2],
            prec_charge=precursors[:, 1],
            conf=outputs.conf,
        )
        return test_loss

    def predict_step(
        self,
        batch: BatchDict,
        *_args: Any,
        return_gen: bool = True,
        return_logits: bool = False,
    ) -> InferenceOutput:
        return self.inference_step(batch, return_logits=return_logits, return_gen=return_gen)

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
            ams_grad=self.ams_grad,
        )
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(optimizer, self.warmup_iters, self.cosine_schedule_period_iters)
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

    def _validate_forward_inputs(
        self, encoder_outputs: BaseModelOutput | None, precursors: torch.Tensor | None
    ) -> None:
        """Validate the inputs to the forward method."""
        if encoder_outputs is None:
            raise ValueError("encoder_outputs must be provided.")
        if precursors is None:
            raise ValueError("precursors must be provided to condition generation.")
