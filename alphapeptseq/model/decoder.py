"""A de novo peptide sequencing model."""

from typing import Any, Dict, List, Optional, Tuple

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from depthcharge.components.encoders import FloatEncoder, PeakEncoder
from torch.nn.utils.rnn import pad_sequence
from transformers.cache_utils import Cache
from transformers.models.gpt2.modeling_gpt2 import GPT2LMHeadModel
from transformers.models.llama.modeling_llama import (
    LlamaForCausalLM,
    LlamaModel,
)

from alphapeptseq.model.evaluate import get_metrics
from alphapeptseq.model.schedulers import CosineWarmupScheduler
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet, tokens


class CustomLlamaModel(LlamaModel):
    """We override the _update_causal_mask to avoid causally masking the spectral data."""

    def __init__(self, config: transformers.LlamaConfig, n_peaks: int):
        self.n_peaks = n_peaks
        super().__init__(config)

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool,
    ):
        causal_mask = super()._update_causal_mask(
            attention_mask,
            input_tensor,
            cache_position,
            past_key_values,
            output_attentions,
        )

        if attention_mask is not None:
            causal_mask[:, :, : self.n_peaks, : self.n_peaks] = torch.finfo(
                causal_mask.dtype
            ).min

        return causal_mask


class SpectrumDecoder(pl.LightningModule):
    """
    Decoder only transformer based on Llama
    """

    def __init__(
        self,
        dim_intensity: Optional[int] = None,
        max_length: int = 100,
        max_charge: int = 5,
        n_peaks: int = 150,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        model_size_params: Dict = None,
        model_params: Dict = None,
        peak_encoder: bool = True,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        model_name: str = "llama",
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Data properties.
        self.max_length = max_length
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.alphabet = Alphabet(tokens=tokens)
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx
        self.opt_kwargs = kwargs
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters

        self.val_metrics = get_metrics("val", self.alphabet)
        self.test_metrics = get_metrics("test", self.alphabet)

        if model_params["peak_encoder"]:
            self.peak_encoder = PeakEncoder(
                dim_model=model_size_params["hidden_size"],
                dim_intensity=dim_intensity,
                learned_intensity_encoding=model_params[
                    "learned_intensity_encoding"
                ],
            )
        else:
            self.peak_encoder = torch.nn.Linear(
                2, model_size_params["hidden_size"]
            )
        self.mass_encoder = FloatEncoder(
            dim_model=model_size_params["hidden_size"],
        )
        self.charge_encoder = torch.nn.Embedding(
            max_charge, model_size_params["hidden_size"]
        )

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
            llama_model = CustomLlamaModel(config, n_peaks=n_peaks)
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
        self.peptide_encoder = torch.nn.Embedding(
            self.alphabet.vocab_size, model_size_params["hidden_size"]
        )

    def embed_spectra(
        self, spectra: torch.Tensor, precursors: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Should we add this information to the decoded sequence?
        zeros = ~spectra.sum(dim=2).bool()
        spectra_embeds_mask = [
            torch.zeros(
                (spectra.shape[0], 1), dtype=torch.bool, device=zeros.device
            ),
            zeros,
        ]
        spectra_embeds_mask = (~torch.cat(spectra_embeds_mask, dim=1)).int()

        peaks = self.peak_encoder(spectra)
        masses = self.mass_encoder(precursors[:, None, 0])
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        precursors = masses + charges[:, None, :]

        spectra_embeds = torch.cat(
            [peaks, precursors],
            dim=1,
        )
        return spectra_embeds, spectra_embeds_mask

    def forward(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, List[str]],
        compute_loss: bool = False,
    ) -> List[List[Tuple[float, np.ndarray, str]]]:
        spectra, precursors, peptides = batch

        spectra_embeds, spectra_embeds_mask = self.embed_spectra(
            spectra, precursors
        )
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
                    torch.full(
                        spectra_embeds.shape[:2], -100, device=self.device
                    ),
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
        else:
            outputs = self.model(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
            )
            return outputs, spectra_embeds_mask

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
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
    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
        outputs, spectra_embeds_mask = self(batch, compute_loss=True)
        pred, truth, logits = self._post_process_predictions(
            batch, outputs, spectra_embeds_mask
        )
        self.log(
            "valid_loss",
            outputs.loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return {"loss": outputs.loss, "pred": pred}

    def test_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> torch.Tensor:
        outputs, spectra_embeds_mask = self(batch, compute_loss=True)
        pred, truth, logits = self._post_process_predictions(
            batch, outputs, spectra_embeds_mask
        )
        truth = torch.where(
            truth == self.alphabet.padding_idx,
            -100,
            truth,
        )
        self._log_test_metrics(pred, truth)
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
        for k, v in self.test_metrics.items():
            v.reset()

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]:
        pass

    def on_train_epoch_end(self) -> None:
        pass

    def on_validation_epoch_end(self) -> None:
        for k, v in self.val_metrics.items():
            v.reset()

    def on_predict_batch_end(
        self,
        outputs: List[Tuple[np.ndarray, List[str], torch.Tensor]],
        *args,
    ) -> None:
        pass

    def configure_optimizers(
        self,
    ) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        optimizer = torch.optim.AdamW(self.parameters(), **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer,
            self.warmup_iters,
            self.cosine_schedule_period_iters,
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

    def _log_valid_metrics(self, peptides_pred, peptide_truth):
        device = self.device

        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and "
                f"predicted ({len(peptides_pred)}) peptide counts"
            )

        peptide_truth_list = [seq for seq in peptide_truth]

        peptide_truth = pad_sequence(
            peptide_truth_list, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        peptides_pred = pad_sequence(
            peptides_pred, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        max_len = max(peptide_truth.shape[1], peptides_pred.shape[1])
        if peptide_truth.shape[1] < max_len:
            peptide_truth = F.pad(
                peptide_truth,
                (0, max_len - peptide_truth.shape[1]),
                value=self.padding_idx,
            )

        if peptides_pred.shape[1] < max_len:
            peptides_pred = F.pad(
                peptides_pred,
                (0, max_len - peptides_pred.shape[1]),
                value=self.padding_idx,
            )

        for k, m in self.val_metrics.items():
            m = m.to(device)
            m.update(peptides_pred, peptide_truth)
            step_value = m.compute()
            self.log(
                k,
                step_value,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=False,
            )

    def _log_test_metrics(self, peptides_pred, peptide_truth):
        device = self.device

        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and "
                f"predicted ({len(peptides_pred)}) peptide counts"
            )

        peptide_truth_list = [seq for seq in peptide_truth]

        peptide_truth = pad_sequence(
            peptide_truth_list, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        peptides_pred = pad_sequence(
            peptides_pred, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        max_len = max(peptide_truth.shape[1], peptides_pred.shape[1])
        if peptide_truth.shape[1] < max_len:
            peptide_truth = F.pad(
                peptide_truth,
                (0, max_len - peptide_truth.shape[1]),
                value=self.padding_idx,
            )

        if peptides_pred.shape[1] < max_len:
            peptides_pred = F.pad(
                peptides_pred,
                (0, max_len - peptides_pred.shape[1]),
                value=self.padding_idx,
            )

        for k, m in self.test_metrics.items():
            m = m.to(device)
            m.update(peptides_pred, peptide_truth)
            step_value = m.compute()
            self.log(
                k,
                step_value,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=False,
            )

    def _post_process_predictions(self, batch, outputs, spectra_embeds_mask):
        spectra, precursors, peptides = batch
        tokens = outputs.logits[:, spectra_embeds_mask.shape[1] :, :].argmax(
            dim=-1
        )
        # Create logits and set all spectral logits to -100
        logits = torch.full_like(
            outputs.logits[:, spectra_embeds_mask.shape[1] :, :], -100
        )
        logits = outputs.logits[:, spectra_embeds_mask.shape[1] :, :]
        return tokens, peptides, logits
