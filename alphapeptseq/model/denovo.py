import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class DeNovoModel:
    def __init__(self):
        pass

    def _log_metrics(
        self,
        metrics,
        peptides_pred,
        peptide_truth,
        prec_mz,
        prec_charge,
        conf,
        on_step: bool = True,
        on_epoch: bool = True,
        sync_dist: bool = True,
        prog_bar: bool = False,
    ):
        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and "
                f"predicted ({len(peptides_pred)}) peptide counts"
            )

        if peptides_pred is None or peptide_truth is None:
            raise ValueError("Predictions or truth is None")

        if peptides_pred.numel() == 0 or peptide_truth.numel() == 0:
            raise ValueError(
                "Skipping metrics calculation: predictions or truth is empty"
            )
            return

        if (peptides_pred == self.alphabet.padding_idx).all() or (
            peptide_truth == self.alphabet.padding_idx
        ).all():
            raise ValueError(
                "Skipping metrics calculation: predictions or truth contains only padding tokens"
            )
            return

        peptide_truth_list = [seq for seq in peptide_truth]

        peptide_truth = pad_sequence(
            peptide_truth_list, batch_first=True, padding_value=self.padding_idx
        )

        peptides_pred = pad_sequence(
            peptides_pred, batch_first=True, padding_value=self.padding_idx
        )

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
                peptides_pred.cpu(),
                peptide_truth.cpu(),
                prec_mz.cpu() if metric.prec_mz_required else None,
                prec_charge.cpu() if metric.prec_charge_required else None,
                conf.cpu() if metric.conf_required else None,
            )
            value = metric.compute()
            if (
                isinstance(value, float)
                or isinstance(value, torch.Tensor)
                and value.numel() == 1
            ):
                self.log(
                    name,
                    value,
                    on_step=on_step,
                    on_epoch=on_epoch,
                    sync_dist=sync_dist,
                    prog_bar=prog_bar,
                )
            elif isinstance(value, dict):
                self.log_dict(
                    value,
                    on_step=on_step,
                    on_epoch=on_epoch,
                    sync_dist=sync_dist,
                    prog_bar=prog_bar,
                )
            else:
                raise ValueError(
                    f"Unknown metric value type: {type(value)} for metric {name}"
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
