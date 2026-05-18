"""Multi-objective training mixin for AlphaNovo."""

import torch
from loguru import logger
from torch import Tensor, nn

from alphanovo.model.decoder import DecoderCrossAttentionCache
from alphanovo.model.ema import EMAModel
from alphanovo.model.hungarian import build_cost_matrix, compute_detection_loss, hungarian_match
from alphanovo.model.losses.charge_prediction import ChargeHead
from alphanovo.model.losses.contrastive import ContrastiveLoss
from alphanovo.model.losses.fragment_annotation import FragmentAnnotationHead
from alphanovo.model.losses.precursor_mass import PrecursorMassHead
from alphanovo.model.losses.spectrum_consistency import SpectrumConsistencyLoss
from alphanovo.model.peptide_encoder import PeptideEncoder
from alphanovo.model.pooling import MaskedMeanPooler, QueryPooler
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
        logger.info("Multi-objective training enabled (fixed loss weights)")

        if config["contrastive"]["enabled"]:
            self._init_contrastive_objective(config["contrastive"])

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

        if config["spectrum_consistency"]["enabled"]:
            sc_cfg = config["spectrum_consistency"]
            self.spectrum_consistency_loss = SpectrumConsistencyLoss(
                dim_model=self.dim_model,
                projector_hidden_dim=sc_cfg["projector_hidden_dim"],
                projector_out_dim=sc_cfg["projector_out_dim"],
                predictor_hidden_dim=sc_cfg["predictor_hidden_dim"],
            )
            self._ema_source = nn.ModuleDict(
                {
                    "encoder": self.encoder,
                    "projector": self.spectrum_consistency_loss.projector,
                }
            )
            self.ema_teacher = EMAModel(self._ema_source, decay=sc_cfg["ema_decay"])
            logger.info("  Spectrum consistency loss: enabled")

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

    def _init_contrastive_objective(self, config: dict) -> None:
        """Initialize the contrastive objective modules."""
        self.peptide_encoder = PeptideEncoder(
            dim_model=self.dim_model,
            n_head=self.n_head,
            dim_feedforward=self.dim_feedforward,
            n_layers=config["peptide_encoder_layers"],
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
            proj_dim=config["proj_dim"],
            max_length=self.max_length,
            logit_bias_init=config["logit_bias_init"],
            use_projection=config["use_projection"],
        )
        if config["pooling"] == "mean":
            self.spectrum_pooler = MaskedMeanPooler()
            self.peptide_pooler = MaskedMeanPooler()
        elif config["pooling"] == "query":
            self.spectrum_pooler = QueryPooler(self.dim_model)
            self.peptide_pooler = QueryPooler(self.dim_model)
        elif config["pooling"] != "cls":
            msg = f"Unknown contrastive pooling mode: {config['pooling']}"
            raise ValueError(msg)
        logger.info("  Contrastive loss: enabled")

    def _compute_multi_objective_losses(  # noqa: PLR0913
        self,
        batch: dict,
        memories: Tensor,
        mem_masks: Tensor,
        encoder_mz: Tensor,
        gt_tokens: Tensor,
        precursors: Tensor,
        logits: Tensor,
        decoder_aux_cache: DecoderCrossAttentionCache | None = None,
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
        peak_memory, peak_mask, _peak_mz = self._real_peak_memory(memories, mem_masks, encoder_mz)

        if config["contrastive"]["enabled"]:
            pep_out = self.peptide_encoder(gt_tokens, precursors)
            cont_cfg = config["contrastive"]
            contrastive_spectrum_embed = spectrum_embed
            if cont_cfg["pooling"] == "cls":
                peptide_embed = pep_out[:, 0]
            else:
                peptide_mask = self._build_peptide_pool_mask(gt_tokens)
                contrastive_spectrum_embed = self._pool_contrastive_sequence(
                    peak_memory,
                    peak_mask,
                    self.spectrum_pooler,
                )
                peptide_embed = self._pool_contrastive_sequence(
                    pep_out[:, 1:],
                    peptide_mask,
                    self.peptide_pooler,
                )
            losses["contrastive"] = self.contrastive_loss(
                contrastive_spectrum_embed,
                peptide_embed,
                gt_tokens,
                precursors[:, 1],
            )

        if config["fragment_annotation"]["enabled"]:
            losses["fragment_annotation"] = self.fragment_annotation_head(peak_memory, batch["fragment_types"])

        if config["precursor_mass"]["enabled"]:
            loss, _ = self.precursor_mass_head(spectrum_embed, precursors[:, 0])
            losses["precursor_mass"] = loss

        if config["charge_prediction"]["enabled"]:
            losses["charge_prediction"] = self.charge_head(spectrum_embed, precursors[:, 1])

        if config["spectrum_consistency"]["enabled"]:
            losses["spectrum_consistency"] = self._compute_spectrum_consistency(batch)

        if config["precursor_detection"]["enabled"]:
            det_memories, det_masks, det_encoder_mz = self._memory_without_precursor_pseudo_peak(
                memories,
                mem_masks,
                encoder_mz,
            )
            losses.update(self._compute_detection_loss(det_memories, det_masks, det_encoder_mz, precursors))

        return losses

    def _build_peptide_pool_mask(self, gt_tokens: Tensor) -> Tensor:
        """Build the peptide pooling mask for non-residue tokens.

        Parameters
        ----------
        gt_tokens : Tensor
            Token indices of shape ``(B, L)`` including special tokens.

        Returns
        -------
        Tensor
            Boolean mask of shape ``(B, L)`` with ``True`` for PAD, CLS,
            and EOS positions.
        """
        return (
            (gt_tokens == self.alphabet.padding_idx)
            | (gt_tokens == self.alphabet.cls_idx)
            | (gt_tokens == self.alphabet.eos_idx)
        )

    def _pool_contrastive_sequence(self, sequence: Tensor, pad_mask: Tensor, pooler: nn.Module) -> Tensor:
        """Pool a token sequence into one contrastive embedding.

        Parameters
        ----------
        sequence : Tensor
            Sequence embeddings of shape ``(B, L, D)``.
        pad_mask : Tensor
            Boolean mask of shape ``(B, L)`` with ``True`` for positions
            excluded from pooling.
        pooler : nn.Module
            Pooling module to apply.

        Returns
        -------
        Tensor
            Pooled embeddings of shape ``(B, D)``.
        """
        return pooler(sequence, pad_mask)

    def _real_peak_memory(
        self,
        memories: Tensor,
        mem_masks: Tensor,
        encoder_mz: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Return encoder tensors corresponding only to observed peaks."""
        peak_start = self.encoder.peak_token_start_idx
        peak_memory = memories[:, peak_start:]
        peak_mask = mem_masks[:, peak_start:]
        peak_mz = encoder_mz[:, peak_start:] if encoder_mz is not None else None
        return peak_memory, peak_mask, peak_mz

    def _memory_without_precursor_pseudo_peak(
        self,
        memories: Tensor,
        mem_masks: Tensor,
        encoder_mz: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Drop the encoder precursor pseudo-peak while preserving CLS."""
        if not self.encoder.use_precursor_pseudo_peak:
            return memories, mem_masks, encoder_mz

        peak_memory, peak_mask, peak_mz = self._real_peak_memory(memories, mem_masks, encoder_mz)
        return (
            torch.cat([memories[:, :1], peak_memory], dim=1),
            torch.cat([mem_masks[:, :1], peak_mask], dim=1),
            torch.cat([encoder_mz[:, :1], peak_mz], dim=1),
        )

    def _compute_spectrum_consistency(self, batch: dict) -> Tensor:
        """Compute BYOL-style spectrum consistency loss.

        The teacher encodes the dataloader-augmented spectrum.  The
        student encodes the same spectrum with additional peaks zeroed
        out.  Loss is computed on the CLS token projections.
        """
        config = self._mo_config["spectrum_consistency"]
        spectra = batch["spectra"]
        drop_ratio = config["drop_ratio"]
        min_surviving = config["min_surviving_peaks"]

        padding_mask = ~spectra.sum(dim=2).bool()
        valid_counts = (~padding_mask).sum(dim=1)
        drop_mask = (torch.rand_like(padding_mask, dtype=torch.float) < drop_ratio) & ~padding_mask

        for i in range(drop_mask.shape[0]):
            floor = min(min_surviving, valid_counts[i].item())
            surviving = valid_counts[i] - drop_mask[i].sum()
            if surviving < floor:
                deficit = int(floor - surviving)
                dropped_idx = drop_mask[i].nonzero(as_tuple=False).squeeze(-1)
                restore = dropped_idx[torch.randperm(dropped_idx.shape[0], device=dropped_idx.device)[:deficit]]
                drop_mask[i, restore] = False

        student_spectra = spectra.clone()
        student_spectra[drop_mask] = 0.0

        context = self._get_context(batch)
        peak_features = batch["peak_features"] if self.enable_peak_features else None

        with torch.no_grad():
            teacher_cls = self.ema_teacher.ema_model["encoder"](
                spectra,
                precursors=batch["precursors"],
                context=context,
                peak_features=peak_features,
            )[0][:, 0]
            teacher_z = self.ema_teacher.ema_model["projector"](teacher_cls)

        student_cls = self.encoder(
            student_spectra,
            precursors=batch["precursors"],
            context=context,
            peak_features=peak_features,
        )[0][:, 0]

        return self.spectrum_consistency_loss(student_cls, teacher_z)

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

        total = sum(det_losses.values())
        return {"precursor_detection": total}

    def _combine_losses(
        self,
        ce_loss: Tensor,
        aux_losses: dict[str, Tensor],
    ) -> Tensor:
        """Combine CE loss with weighted auxiliary losses.

        Each auxiliary loss is scaled by the ``weight`` field in its
        config section.  CE loss always has weight 1.0.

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
        total = ce_loss
        for name, loss in aux_losses.items():
            w = self._mo_config[name]["weight"]
            total = total + w * loss
        return total

    def _update_ema(self) -> None:
        """Update EMA teacher parameters if spectrum consistency is enabled."""
        if self._mo_enabled and self._mo_config["spectrum_consistency"]["enabled"]:
            self.ema_teacher.update(self._ema_source)
