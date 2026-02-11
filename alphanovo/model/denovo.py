from typing import Any

import torch
from loguru import logger
from torch.nn import functional as F  # noqa: N812
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.types import BatchDict


class DeNovoModel:
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def _log_metrics(  # noqa: PLR0913 # Too many arguments
        self,
        prefix: str,
        metrics: dict[str, Any],  # TODO: (types) clarify type
        peptides_pred: torch.Tensor,
        peptide_truth: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
        conf: torch.Tensor,
        *,
        on_step: bool = False,
        on_epoch: bool = True,
        sync_dist: bool = True,
        prog_bar: bool = False,
    ) -> None:
        """Log metrics for peptide predictions.

        Notes
        -----
        For proper distributed training support, tensors are kept on their
        original device during metric updates. TorchMetrics handles
        synchronization across GPUs automatically using the dist_reduce_fx
        parameter set in each metric's state variables.

        Parameters
        ----------
        prefix : str
            Prefix to add to metric names to distinguish between training/validation/test.
        metrics : dict[str, Any]
            Dictionary of metrics to update and log.
        peptides_pred : torch.Tensor
            Predicted peptide sequences.
        peptide_truth : torch.Tensor
            Ground truth peptide sequences.
        prec_mz : torch.Tensor
            Precursor m/z values.
        prec_charge : torch.Tensor
            Precursor charge states.
        conf : torch.Tensor
            Confidence scores.
        on_step : bool, optional
            Whether to log at each step.
        on_epoch : bool, optional
            Whether to log at each epoch.
        sync_dist : bool, optional
            Whether to synchronize across distributed processes.
        prog_bar : bool, optional
            Whether to display in progress bar.
        """
        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and predicted ({len(peptides_pred)}) peptide counts"
            )

        if peptides_pred.numel() == 0 or peptide_truth.numel() == 0:
            logger.info("Skipping metrics calculation: predictions or truth is empty")
            return

        if (peptides_pred == self.alphabet.padding_idx).all() or (peptide_truth == self.alphabet.padding_idx).all():
            # This can happen when the model first gets random weights
            logger.info("Skipping metrics calculation: predictions or truth contains only padding tokens")
            return

        peptide_truth_list = list(peptide_truth)

        peptide_truth = pad_sequence(peptide_truth_list, batch_first=True, padding_value=self.padding_idx)

        peptides_pred = pad_sequence(peptides_pred, batch_first=True, padding_value=self.padding_idx)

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

        for name, metric in metrics.items():
            metric.update(
                peptides_pred,
                peptide_truth,
                prec_mz if metric.prec_mz_required else None,
                prec_charge if metric.prec_charge_required else None,
                conf if metric.conf_required else None,
            )
            value = metric.compute()
            if isinstance(value, float) or (isinstance(value, torch.Tensor) and value.numel() == 1):
                self.log(
                    f"{prefix}/{name}",
                    value,
                    on_step=on_step,
                    on_epoch=on_epoch,
                    sync_dist=sync_dist,
                    prog_bar=prog_bar,
                )
            elif isinstance(value, dict):
                # Add prefix to all dictionary keys so they appear as val/key or test/key
                prefixed_value = {f"{prefix}/{k}": v for k, v in value.items()}
                self.log_dict(
                    prefixed_value,
                    on_step=on_step,
                    on_epoch=on_epoch,
                    sync_dist=sync_dist,
                    prog_bar=prog_bar,
                )
            else:
                raise ValueError(f"Unknown metric value type: {type(value)} for metric {name}")

    def _post_process_predictions(
        self, batch: BatchDict, outputs: Any, spectra_embeds_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Post-process model outputs to obtain decoded tokens and logits.

        Parameters
        ----------
        batch : BatchDict
            The batched inputs produced by `Collator` containing the keys specified in BatchDict.
        outputs : Any
            The raw outputs returned by the underlying HF model.
        spectra_embeds_mask : torch.Tensor
            Boolean mask indicating which positions correspond to the spectral
            embeddings (i.e. non-peptide tokens).
        """

        peptides = batch["gt_tokens"]
        tokens = outputs.logits[:, spectra_embeds_mask.shape[1] :, :].argmax(dim=-1)
        # Create logits and set all spectral logits to -100
        logits = torch.full_like(outputs.logits[:, spectra_embeds_mask.shape[1] :, :], -100)
        logits = outputs.logits[:, spectra_embeds_mask.shape[1] :, :]
        return tokens, peptides, logits
