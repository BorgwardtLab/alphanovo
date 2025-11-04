"""AlphaNovo model implementation."""

from typing import Any

import einops
import lightning.pytorch as pl
import torch
from transformers import GenerationConfig, GenerationMixin, PretrainedConfig
from transformers.generation import LogitsProcessorList, StoppingCriteriaList  # type: ignore
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.constraints import (
    KnapsackBeamSearchLogitsProcessor,
    MeanLogitsBeamScorer,
    MinimumLengthLogitsProcessor,
    NTerminalModificationLogitsProcessor,
    PeptideStoppingCriteria,
    PrecursorMassLogitsProcessor,
)
from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler
from alphanovo.model.transformers import PeptideDecoder, SpectrumEncoder
from alphanovo.model.utils import EncoderDecoderGenerationMixin, ForwardOutput, InferenceOutput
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
    use_mean_logits_scoring : bool
        Whether to use mean of logits for beam scoring instead of sum.
    **kwargs : Dict
        Additional keyword arguments passed to the Adam optimizer.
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
        reverse: bool = False,
        use_constraints: bool = True,
        use_mean_logits_scoring: bool = False,
        use_knapsack_beam_search: bool = False,
        weight_decay: float = 1e-5,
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
        self.use_constraints = use_constraints
        self.use_mean_logits_scoring = use_mean_logits_scoring
        self.use_knapsack_beam_search = use_knapsack_beam_search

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
            logits = logits[:, :-1, :]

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

            # Add custom beam scorer for mean logits scoring if enabled
            if self.use_mean_logits_scoring and self.generation_config.num_beams > 1:
                beam_scorer = MeanLogitsBeamScorer(
                    batch_size=spectra.size(0),
                    num_beams=self.generation_config.num_beams,
                    device=spectra.device,
                    length_penalty=self.generation_config.length_penalty,
                    do_early_stopping=self.generation_config.early_stopping,
                    num_beam_hyps_to_keep=self.generation_config.num_return_sequences,
                    max_length=self.generation_config.max_length,
                )
                gen_kwargs["beam_scorer"] = beam_scorer

            gen_ids = self.generate(**gen_kwargs)

            if self.generation_config.num_return_sequences > 1:
                gen_ids = einops.rearrange(gen_ids, "(b n) l -> b n l", n=self.generation_config.num_return_sequences)
            else:
                gen_ids = gen_ids.unsqueeze(1)
            outputs.gen_pred = gen_ids
            outputs.gen_config = self.generation_config.to_dict()

        return outputs

    def forward(
        self,
        input_ids: torch.Tensor,  # decoded token ids, shape (batch, current_len)
        *,
        encoder_outputs: BaseModelOutput | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        precursors: torch.Tensor | None = None,  # shape (batch, 3) or (batch, 2) as you use it
        # NOTE: beam_scorer is NOT used in forward(). It's a pass-through parameter that exists
        # solely to satisfy HuggingFace's generate() validation, which requires all model_kwargs
        # to be accepted by either prepare_inputs_for_generation() or forward(). Our custom
        # MeanLogitsBeamScorer is passed to generate() and used internally by HF's beam search.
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
            einops.rearrange(logits[:, :-1, :], "b t v -> (b t) v"),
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

        Parameters
        ----------
        precursors : torch.Tensor of shape (batch_size, 3)
            Precursor information for each spectrum.

        Returns
        -------
        logits_processor : LogitsProcessorList
            List of logits processors for constraint enforcement.
        stopping_criteria : StoppingCriteriaList
            List of stopping criteria for generation.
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
                n_term_indices=self.n_term,
                bos_token_id=self.alphabet.cls_idx,
            ),
        ]

        # Add knapsack beam search or standard precursor mass constraints
        if self.use_knapsack_beam_search:
            processors.append(
                KnapsackBeamSearchLogitsProcessor(
                    precursors=precursors,
                    alphabet=self.alphabet,
                    precursor_mass_tol=self.precursor_mass_tol,
                    isotope_error_range=self.isotope_error_range,
                    max_length=self.max_length,
                    min_peptide_len=self.min_peptide_len,
                    eos_token_id=self.alphabet.eos_idx,
                )
            )
        else:
            processors.append(
                # Enforce precursor mass constraints
                PrecursorMassLogitsProcessor(
                    precursors=precursors,
                    alphabet=self.alphabet,
                    precursor_mass_tol=self.precursor_mass_tol,
                    isotope_error_range=self.isotope_error_range,
                    aa_neg_mass=self.aa_neg_mass,
                    eos_token_id=self.alphabet.eos_idx,
                )
            )

        logits_processor = LogitsProcessorList(processors)

        stopping_criteria = StoppingCriteriaList(
            [
                PeptideStoppingCriteria(
                    precursors=precursors,
                    alphabet=self.alphabet,
                    min_peptide_len=self.min_peptide_len,
                    n_term_indices=self.n_term,
                    precursor_mass_tol=self.precursor_mass_tol,
                    isotope_error_range=self.isotope_error_range,
                    padding_idx=self.padding_idx,
                    eos_token_id=self.alphabet.eos_idx,
                )
            ]
        )

        return logits_processor, stopping_criteria

    def _validate_forward_inputs(
        self, encoder_outputs: BaseModelOutput | None, precursors: torch.Tensor | None
    ) -> None:
        """Validate the inputs to the forward method."""
        if encoder_outputs is None:
            raise ValueError("encoder_outputs must be provided.")
        if precursors is None:
            raise ValueError("precursors must be provided to condition generation.")
