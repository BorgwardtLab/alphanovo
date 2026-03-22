"""Multi-objective training mixin for AlphaNovo."""

import torch
from loguru import logger
from torch import Tensor

from alphanovo.model.ema import EMAModel
from alphanovo.model.hungarian import build_cost_matrix, compute_detection_loss, hungarian_match
from alphanovo.model.losses.charge_prediction import ChargeHead
from alphanovo.model.losses.contrastive import ContrastiveLoss
from alphanovo.model.losses.fragment_annotation import FragmentAnnotationHead
from alphanovo.model.losses.kendall_weighting import KendallUncertaintyWeighting
from alphanovo.model.losses.masked_peak import MaskedPeakPrediction
from alphanovo.model.losses.precursor_mass import PrecursorMassHead
from alphanovo.model.peptide_encoder import PeptideEncoder
from alphanovo.model.precursor_head import PrecursorDetectionHead


class MultiObjectiveMixin:
    """Mixin that adds multi-objective auxiliary losses to the training loop.

    Call :meth:`_init_multi_objective` at the end of ``__init__`` and
    :meth:`_compute_multi_objective_losses` inside ``training_step``.
    """

    def _init_multi_objective(self, config: dict | None) -> None:
        """Initialize multi-objective loss heads gated by config.

        Parameters
        ----------
        config : dict or None
            The ``training.multi_objective`` config section resolved to a
            plain dict, or None to disable.
        """
        if config is None or not config["enabled"]:
            self._mo_enabled = False
            return

        self._mo_enabled = True
        self._mo_config = config

        enabled_losses = self._count_enabled_losses(config)
        n_tasks = 1 + enabled_losses  # CE loss + aux losses
        self.loss_weighter = KendallUncertaintyWeighting(n_tasks=n_tasks)
        logger.info(f"Multi-objective training enabled with {n_tasks} tasks (1 CE + {enabled_losses} auxiliary)")

        if config["contrastive"]["enabled"]:
            cont_cfg = config["contrastive"]
            self.peptide_encoder = PeptideEncoder(
                dim_model=self.dim_model,
                n_head=self.n_head,
                dim_feedforward=self.dim_feedforward,
                n_layers=cont_cfg["peptide_encoder_layers"],
                activation=self.activation,
                dropout=self.dropout,
                max_charge=self.max_charge,
                max_length=self.max_length,
                vocab_embedding=self.decoder.aa_encoder,
                token_masses=self.decoder.token_masses,
                rope_lambda_max=self.hparams.rope_lambda_max,
                rope_lambda_min=self.hparams.rope_lambda_min,
            )
            self.contrastive_loss = ContrastiveLoss(
                self.dim_model,
                proj_dim=cont_cfg["proj_dim"],
                max_length=self.max_length,
            )
            logger.info("  Contrastive loss: enabled")

        if config["fragment_annotation"]["enabled"]:
            frag_cfg = config["fragment_annotation"]
            self.fragment_annotation_head = FragmentAnnotationHead(
                self.dim_model,
                noise_weight=frag_cfg["noise_weight"],
            )
            logger.info("  Fragment annotation loss: enabled")

        if config["precursor_mass"]["enabled"]:
            pm_cfg = config["precursor_mass"]
            self.precursor_mass_head = PrecursorMassHead(
                self.dim_model,
                n_bins=pm_cfg["n_bins"],
                min_mass=pm_cfg["min_mass"],
                max_mass=pm_cfg["max_mass"],
                sigma=pm_cfg["sigma"],
                trim_fraction=pm_cfg["trim_fraction"],
            )
            logger.info("  Precursor mass loss: enabled")

        if config["charge_prediction"]["enabled"]:
            self.charge_head = ChargeHead(self.dim_model, max_charge=self.max_charge)
            logger.info("  Charge prediction loss: enabled")

        if config["masked_peak"]["enabled"]:
            self.masked_peak_predictor = MaskedPeakPrediction(self.dim_model)
            self.ema_encoder = EMAModel(self.encoder, decay=config["masked_peak"]["ema_decay"])
            logger.info("  Masked peak prediction loss: enabled")

        if config["precursor_detection"]["enabled"]:
            det_cfg = config["precursor_detection"]
            self.precursor_detection_head = PrecursorDetectionHead(
                dim_model=self.dim_model,
                n_head=self.n_head,
                dim_feedforward=self.dim_feedforward,
                n_queries=det_cfg["n_queries"],
                n_layers=det_cfg["n_layers"],
                n_bins=det_cfg["n_bins"],
                max_charge=self.max_charge,
                min_mz=det_cfg["min_mz"],
                max_mz=det_cfg["max_mz"],
                dropout=self.dropout,
                activation=self.activation,
                rope_lambda_max=self.hparams.rope_lambda_max,
                rope_lambda_min=self.hparams.rope_lambda_min,
            )
            logger.info("  Precursor detection loss: enabled")

    def _count_enabled_losses(self, config: dict) -> int:
        """Count the number of enabled auxiliary losses."""
        count = 0
        for key in (
            "contrastive",
            "fragment_annotation",
            "precursor_mass",
            "charge_prediction",
            "masked_peak",
            "precursor_detection",
        ):
            if config[key]["enabled"]:
                count += 1
        return count

    def _compute_multi_objective_losses(  # noqa: PLR0913
        self,
        batch: dict,
        memories: Tensor,
        mem_masks: Tensor,
        encoder_mz: Tensor,
        gt_tokens: Tensor,
        precursors: Tensor,
        logits: Tensor,
    ) -> dict[str, Tensor]:
        """Compute all enabled auxiliary losses.

        Parameters
        ----------
        batch : dict
            The full training batch.
        memories : Tensor
            Encoder output of shape ``(B, P+1, D)``.
        mem_masks : Tensor
            Boolean padding mask of shape ``(B, P+1)``.
        encoder_mz : Tensor
            Peak m/z values of shape ``(B, P+1)``.
        gt_tokens : Tensor
            Ground-truth token indices of shape ``(B, L)``.
        precursors : Tensor
            Precursor info of shape ``(B, 3+)``.
        logits : Tensor
            Decoder logits of shape ``(B, L, V)``.

        Returns
        -------
        dict[str, Tensor]
            Mapping of loss name to scalar tensor.
        """
        config = self._mo_config
        losses: dict[str, Tensor] = {}
        spectrum_embed = memories[:, 0]

        if config["contrastive"]["enabled"]:
            pep_out = self.peptide_encoder(gt_tokens, precursors)
            pep_embed = pep_out[:, 0]
            losses["contrastive"] = self.contrastive_loss(spectrum_embed, pep_embed, gt_tokens, precursors[:, 1])

        if config["fragment_annotation"]["enabled"]:
            losses["fragment_annotation"] = self.fragment_annotation_head(memories[:, 1:], batch["fragment_types"])

        if config["precursor_mass"]["enabled"]:
            loss, _ = self.precursor_mass_head(spectrum_embed, precursors[:, 0])
            losses["precursor_mass"] = loss

        if config["charge_prediction"]["enabled"]:
            losses["charge_prediction"] = self.charge_head(spectrum_embed, precursors[:, 1])

        if config["masked_peak"]["enabled"]:
            context = self._get_context(batch)
            peak_features = batch["peak_features"] if "peak_features" in batch else None  # noqa: SIM401
            with torch.no_grad():
                teacher_mem, _, _, _ = self.ema_encoder(batch["spectra"], context=context, peak_features=peak_features)
            mask_ratio = config["masked_peak"]["mask_ratio"]
            b, p = memories.shape[:2]
            mask = torch.rand(b, p, device=memories.device) < mask_ratio
            mask[:, 0] = False
            losses["masked_peak"] = self.masked_peak_predictor(memories, teacher_mem, mask, mem_masks)

        if config["precursor_detection"]["enabled"]:
            losses.update(self._compute_detection_loss(memories, mem_masks, encoder_mz, precursors))

        return losses

    def _compute_detection_loss(
        self,
        memories: Tensor,
        mem_masks: Tensor,
        encoder_mz: Tensor,
        precursors: Tensor,
    ) -> dict[str, Tensor]:
        """Compute precursor detection loss if past the stage-2 threshold.

        Returns an empty dict if training hasn't progressed past the
        ``stage2_start_fraction`` threshold.
        """
        config = self._mo_config
        fraction = config["stage2_start_fraction"]
        current_step = self.global_step
        total_steps = self.trainer.estimated_stepping_batches
        if total_steps > 0 and (current_step / total_steps) < fraction:
            return {}

        det_cfg = config["precursor_detection"]
        preds = self.precursor_detection_head(memories, mem_masks, encoder_mz)

        gt_mz = precursors[:, 2].unsqueeze(-1)
        gt_charge = precursors[:, 1].unsqueeze(-1)

        cost = build_cost_matrix(
            preds["mz_logits"],
            preds["charge_logits"],
            preds["confidence"],
            gt_mz,
            gt_charge,
            self.precursor_detection_head.bin_centers,
        )
        matches = hungarian_match(cost)
        det_losses = compute_detection_loss(
            preds,
            gt_mz,
            gt_charge,
            matches,
            self.precursor_detection_head.bin_edges,
            sigma=det_cfg["hl_gauss_sigma"],
            no_object_weight=det_cfg["no_object_weight"],
        )

        weight = det_cfg["loss_weight"]
        total = sum(det_losses.values()) * weight
        return {"precursor_detection": total}

    def _combine_losses(
        self,
        ce_loss: Tensor,
        aux_losses: dict[str, Tensor],
    ) -> Tensor:
        """Combine CE loss with auxiliary losses via Kendall weighting.

        Parameters
        ----------
        ce_loss : Tensor
            Cross-entropy decoder loss (scalar).
        aux_losses : dict[str, Tensor]
            Auxiliary losses from :meth:`_compute_multi_objective_losses`.

        Returns
        -------
        Tensor
            Combined scalar loss.
        """
        all_losses = [ce_loss] + [aux_losses[k] for k in sorted(aux_losses)]
        return self.loss_weighter(all_losses)

    def _update_ema(self) -> None:
        """Update EMA encoder parameters if masked peak is enabled."""
        if self._mo_enabled and self._mo_config["masked_peak"]["enabled"]:
            self.ema_encoder.update(self.encoder)
