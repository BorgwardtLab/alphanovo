"""A de novo peptide sequencing model."""

from __future__ import annotations

from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
import transformers
from depthcharge.components.encoders import FloatEncoder, PeakEncoder
from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel
from transformers.models.llama.modeling_llama import LlamaForCausalLM, LlamaModel

from alphanovo.dataset.batch_types import BatchDict
from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler
from alphanovo.tokenizers import Alphabet


class SpectrumDecoder(pl.LightningModule, DeNovoModel):
    """Decoder only transformer based on Llama."""

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_intensity: int | None = None,
        max_length: int = 100,
        max_charge: int = 5,
        n_peaks: int = 150,
        precursor_mass_tol: float = 50,
        isotope_error_range: tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        model_size_params: dict = {},
        model_params: dict = {},
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        model_name: str = "llama",
        alphabet: Alphabet | None = None,
        *,
        peak_encoder: bool = True,
        full_validation_inference: bool = True,
        **kwargs: dict,
    ):
        super().__init__()
        self.alphabet = alphabet
        self.save_hyperparameters(ignore=["alphabet"])

        # Data properties.
        self.max_length = max_length
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx
        self.opt_kwargs = kwargs
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters

        if model_params["peak_encoder"]:
            self.peak_encoder = PeakEncoder(
                dim_model=model_size_params["hidden_size"],
                dim_intensity=dim_intensity,
                learned_intensity_encoding=model_params["learned_intensity_encoding"],
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, model_size_params["hidden_size"])
        precursor_dim = model_size_params["hidden_size"] // 3
        self.mass_encoder = FloatEncoder(dim_model=precursor_dim)
        self.charge_encoder = torch.nn.Embedding(max_charge, precursor_dim)
        self.rt_encoder = FloatEncoder(dim_model=precursor_dim)

        self.precursor_projection = torch.nn.Linear(3 * precursor_dim, model_size_params["hidden_size"])

        ### Model init
        vocab_params = {
            "vocab_size": self.alphabet.vocab_size,
            "bos_token_id": self.alphabet.cls_idx,
            "eos_token_id": self.alphabet.eos_idx,
            "pad_token_id": self.alphabet.padding_idx,
        }
        if model_name == "llama":
            config = transformers.LlamaConfig(
                **vocab_params,
                **model_size_params,
                **model_params,
                **kwargs,
            )
            llama_model = LlamaModel(config)
            self.model = LlamaForCausalLM(
                config=transformers.LlamaConfig(
                    **vocab_params,
                    **model_size_params,
                    **model_params,
                    **kwargs,
                ),
            )
            self.model.model = llama_model

        elif model_name == "gpt2":
            self.model = GPT2LMHeadModel(
                config=transformers.GPT2Config(
                    **vocab_params,
                    **model_size_params,
                    **model_params,
                    **kwargs,
                ),
            )
        self.peptide_encoder = torch.nn.Embedding(self.alphabet.vocab_size, model_size_params["hidden_size"])
        self.full_validation_inference = full_validation_inference
        self.val_metrics = get_batchable_metrics("val", self.alphabet)
        self.test_metrics = get_batchable_metrics("test", self.alphabet)

    def embed_spectra(self, spectra: torch.Tensor, precursors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Should we add this information to the decoded sequence?
        zeros = ~spectra.sum(dim=2).bool()
        spectra_embeds_mask = [
            torch.zeros((spectra.shape[0], 1), dtype=torch.bool, device=zeros.device),
            zeros,
        ]
        spectra_embeds_mask = (~torch.cat(spectra_embeds_mask, dim=1)).int()

        peaks = self.peak_encoder(spectra)

        masses = self.mass_encoder(precursors[:, None, 0])  # Shape (batch_size, 1, precursor_dim)
        charges = self.charge_encoder(precursors[:, 1].int() - 1).unsqueeze(1)  # Shape (batch_size, 1, precursor_dim)
        rt_times = self.rt_encoder(precursors[:, None, 3])  # Shape (batch_size, 1, precursor_dim)

        precursor_concat = torch.cat([masses, charges, rt_times], dim=2)  # Shape (batch_size, 1, 3*precursor_dim)
        precursors = self.precursor_projection(precursor_concat)  # Shape (batch_size, 1, hidden_size)

        spectra_embeds = torch.cat(
            [peaks, precursors],
            dim=1,
        )
        return spectra_embeds, spectra_embeds_mask

    def forward(
        self,
        batch: BatchDict,
        *,
        compute_loss: bool = False,
    ) -> tuple[Any, torch.Tensor]:
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        peptides = batch["seq_tokens"]

        spectra_embeds, spectra_embeds_mask = self.embed_spectra(spectra, precursors)
        peptides_embeds = self.peptide_encoder(peptides)
        peptides_mask = (peptides != self.padding_idx).int()

        embeds = torch.cat(
            [
                spectra_embeds,
                peptides_embeds,
            ],
            dim=1,
        ).contiguous()
        # As per HF docs:
        # - 1 indicates the head is **not masked**,
        # - 0 indicates the head is **masked**.
        attention_mask = torch.cat(
            [
                spectra_embeds_mask,
                peptides_mask,
            ],
            dim=1,
        ).contiguous()

        if compute_loss:
            labels = torch.cat(
                [
                    torch.full(spectra_embeds.shape[:2], -100, device=self.device),
                    torch.where(peptides == self.padding_idx, -100, peptides),
                ],
                dim=1,
            )
            outputs = self.model(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                labels=labels,
            )
            return outputs, spectra_embeds_mask
        outputs = self.model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
        )
        return outputs, spectra_embeds_mask

    def training_step(
        self,
        batch: BatchDict,
        batch_idx: int,
    ) -> torch.Tensor:
        outputs, spectra_embeds_mask = self(
            batch,
            compute_loss=True,
        )
        self.log(
            "train_loss",
            outputs.loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return outputs.loss

    @torch.inference_mode
    def validation_step(self, batch: BatchDict, *args: Any) -> dict[str, Any]:
        outputs, spectra_embeds_mask = self(batch, compute_loss=True)
        pred, truth, logits = self._post_process_predictions(batch, outputs, spectra_embeds_mask)
        self.log(
            "valid_loss",
            outputs.loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        self._log_metrics(self.val_metrics, pred, truth)
        return {"loss": outputs.loss, "pred": pred}

    def test_step(self, batch: BatchDict, *args: Any) -> dict[str, Any]:
        outputs, spectra_embeds_mask = self(batch, compute_loss=True)
        pred, truth, logits = self._post_process_predictions(batch, outputs, spectra_embeds_mask)
        truth = torch.where(
            truth == self.alphabet.padding_idx,
            -100,
            truth,
        )
        self._log_metrics(self.test_metrics, pred, truth)
        self.log(
            "test_loss",
            outputs.loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return {"loss": outputs.loss, "pred": pred}

    def on_test_epoch_end(self) -> None:
        for v in self.test_metrics.values():
            v.reset()

    def predict_step(
        self, batch: BatchDict, *args: Any
    ) -> list[tuple[np.ndarray, float, float, str, float, np.ndarray]] | None:
        pass

    def on_train_epoch_end(self) -> None:
        pass

    def on_validation_epoch_end(self) -> None:
        for v in self.val_metrics.values():
            v.reset()

    def on_predict_batch_end(
        self,
        outputs: list[tuple[np.ndarray, list[str], torch.Tensor]],
        *args,
    ) -> None:
        pass

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], dict[str, Any]]:
        optimizer = torch.optim.AdamW(self.parameters(), **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer,
            self.warmup_iters,
            self.cosine_schedule_period_iters,
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}
