"""A de novo peptide sequencing model."""

from typing import Any, Dict, List, Optional, Tuple

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from depthcharge.components.encoders import FloatEncoder, PeakEncoder
from torch.nn.utils.rnn import pad_sequence

from alphapeptseq.model.evaluate import get_metrics
from alphapeptseq.model.mixins import ModelMixin
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet, tokens


class LlamaSpectrumDecoder(pl.LightningModule, ModelMixin):
    """
    Decoder only transformer based on Llama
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

        self.train_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.valid_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.test_loss = torch.nn.CrossEntropyLoss(ignore_index=0)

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

        ### Model init
        vocab_params = {
            "vocab_size": self.alphabet.vocab_size,
            "bos_token_id": self.alphabet.cls_idx,
            "eos_token_id": self.alphabet.eos_idx,
            "pad_token_id": self.alphabet.padding_idx,
        }

        self.model = transformers.LlamaForCausalLM(
            transformers.LlamaConfig(
                **vocab_params, **model_size_params, **model_params, **kwargs
            )
        )

    def forward(
        self,
        spectra: torch.Tensor, # shape: (batch_size, spectra_len, 2)
        precursors: torch.Tensor, # shape: (batch_size, 1, hidden_size)
        peptides: Optional[torch.Tensor] = None, # shape: (batch_size, seq_len)
        as_tokens: bool = False,
    ) -> List[List[Tuple[float, np.ndarray, str]]]:
        batch_size = spectra.shape[0]

        # Encode the spectra and precursors
        peaks = self.peak_encoder(spectra)  # (batch_size, spectra_len, hidden_size)
        masses = self.mass_encoder(precursors[:, None, 0])  # (batch_size, 1, hidden_size)
        charges = self.charge_encoder(precursors[:, 1].long() - 1)  # (batch_size, hidden_size)
        precursors_embeds = masses + charges[:, None, :]  # (batch_size, 1, hidden_size)

        # Concatenate spectra and precursor embeddings
        spectra_embeds = torch.cat([peaks, precursors_embeds], dim=1)  # (batch_size, spectra_len + 1, hidden_size)
        spectra_length = spectra_embeds.size(1)

        # Prepare the peptide input IDs (shifted right for teacher forcing)
        # Insert the start token at the beginning
        start_tokens = torch.full((batch_size, 1), self.alphabet.cls_idx, device=peptides.device, dtype=peptides.dtype)
        input_ids = torch.cat([start_tokens, peptides[:, :-1]], dim=1)  # (batch_size, seq_len)

        # Get embeddings for the peptide input IDs using get_input_embeddings()
        peptide_embeddings = self.model.get_input_embeddings()(input_ids)  # (batch_size, seq_len, hidden_size)

        # Concatenate spectra embeddings and peptide embeddings
        inputs_embeds = torch.cat([spectra_embeds, peptide_embeddings], dim=1)  # (batch_size, total_seq_len, hidden_size)

        # Create attention mask (1 for valid tokens, 0 for padding)
        spectra_attention_mask = torch.ones((batch_size, spectra_length), device=peptides.device, dtype=torch.long)
        peptide_attention_mask = (input_ids != self.padding_idx).long()
        attention_mask = torch.cat([spectra_attention_mask, peptide_attention_mask], dim=1)  # (batch_size, total_seq_len)
        print(attention_mask.shape)
        # Prepare labels, setting -100 for spectra positions to ignore them in loss computation
        ignore_labels = torch.full((batch_size, spectra_length), -100, device=peptides.device, dtype=peptides.dtype)
        labels = torch.cat([ignore_labels, peptides], dim=1)  # (batch_size, total_seq_len)

        # Forward pass through the model
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )

        # preds = self.model.generate(
        #     inputs_embeds=condition_tokens,
        #     attention_mask=mask,
        #     generation_config=transformers.generation.GenerationConfig(
        #         max_new_tokens=self.max_length,
        #         min_new_tokens=1,
        #     ),
        # )
        return outputs

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        spectra, precursors, peptides = batch

        # Forward pass through the model
        outputs = self(spectra, precursors, peptides)

        # Retrieve the loss from the model's outputs
        loss = outputs.loss

        # Log the training loss
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        return loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
        spectra, precursors, peptides = batch
        outputs = self(spectra, precursors, peptides)
        loss = outputs.loss
        self.log(
            "valid_loss",
            loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return loss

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
