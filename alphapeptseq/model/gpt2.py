"""A de novo peptide sequencing model."""

from typing import Any, Dict, List, Optional, Tuple

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from depthcharge.components.encoders import FloatEncoder, PeakEncoder
from torch.nn.utils.rnn import pad_sequence
from transformers import GPT2Model

from alphapeptseq.model.evaluate import get_metrics
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet, tokens


class GPT2SpectrumDecoder(pl.LightningModule):
    """
    Decoder only transformer based on GPT2
    """

    def __init__(
        self,
        dim_intensity: Optional[int] = None,
        max_length: int = 100,
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        model_size_params: Dict = None,
        model_params: Dict = None,
        peak_encoder: bool = True,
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

        # Loss functions

        self.train_loss = torch.nn.CrossEntropyLoss(
            ignore_index=self.alphabet.padding_idx
        )
        self.valid_loss = torch.nn.CrossEntropyLoss(
            ignore_index=self.alphabet.padding_idx
        )
        self.test_loss = torch.nn.CrossEntropyLoss(
            ignore_index=self.alphabet.padding_idx
        )

        ### Model init
        vocab_params = {
            "vocab_size": self.alphabet.vocab_size,
            "bos_token_id": self.alphabet.cls_idx,
            "eos_token_id": self.alphabet.eos_idx,
            "pad_token_id": self.alphabet.padding_idx,
        }
        self.model = GPT2Model(
            config=transformers.GPT2Config(
                **vocab_params,
                **model_size_params,
                **model_params,
                **kwargs,
                use_cache=False,
                add_cross_attention=True,
            ),
        )
        self.lm_head = torch.nn.Linear(
            model_size_params["hidden_size"],
            self.alphabet.vocab_size,
            bias=False,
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
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        input_ids: torch.Tensor,
        sequence_mask: torch.Tensor,
    ) -> List[List[Tuple[float, np.ndarray, str]]]:
        # TODO: here we can prepend precursor mass and charge to condition generation effectively.
        spectra_embeds, spectra_embeds_mask = self.embed_spectra(
            spectra, precursors
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=sequence_mask,
            encoder_hidden_states=spectra_embeds,
            encoder_attention_mask=spectra_embeds_mask,
        )
        return self.lm_head(outputs.last_hidden_state)

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, List[str]],
        *args,
    ) -> torch.Tensor:
        spectra, precursors, peptides = batch
        sequence_mask = (peptides == self.padding_idx).int()

        # TODO/WIP: add the input_ids to the model
        input_ids = torch.full(
            (spectra.shape[0], 1), self.alphabet.cls_idx, device=self.device
        )
        logits = self(spectra, precursors, input_ids, sequence_mask)
        loss = self.train_loss(
            logits.view(-1, self.alphabet.vocab_size),
            peptides.flatten(),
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

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
        pass

    def test_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> torch.Tensor:
        pass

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
        pass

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

    def _post_process_predictions(self, batch, pred, truth):
        # TODO: move this to a separate method
        batch_size = batch[0].shape[0]
        pred_tokens = torch.argmax(
            pred.reshape(batch_size, -1, self.alphabet.vocab_size), dim=-1
        )

        if self.decoder.reverse:
            pred_tokens = pred_tokens.flip(dims=[1])
            truth = truth.flip(dims=[1])

        # Get the positions where the EOS token appears
        eos_positions = (
            pred_tokens == self.stop_token
        )  # Shape: (batch_size, sequence_length)

        # Check if EOS token is found in each sequence
        eos_found = eos_positions.any(dim=1)  # Shape: (batch_size,)

        # Get the index of the first EOS token in each sequence
        sequence_length = pred_tokens.size(1)
        eos_indices = torch.where(
            eos_found,
            eos_positions.float().argmax(dim=1),
            torch.full_like(
                eos_found, sequence_length
            ),  # If EOS not found, set index to sequence_length
        )  # Shape: (batch_size,)

        # Create a mask for tokens after the EOS token (excluding the EOS token)
        indices = (
            torch.arange(sequence_length)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .to(pred_tokens.device)
        )
        mask = indices > eos_indices.unsqueeze(
            1
        )  # Shape: (batch_size, sequence_length)

        # Replace tokens after EOS with PAD token
        pred_tokens_modified = pred_tokens.clone()
        pred_tokens_modified[mask] = self.padding_idx
        return pred_tokens_modified, truth
