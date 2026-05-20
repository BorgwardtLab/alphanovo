"""Multi-objective training mixin for AlphaNovo."""

import copy
import warnings
from typing import cast

import torch
from loguru import logger
from torch import Tensor, nn

from alphanovo.model.decoder import DecoderCrossAttentionCache
from alphanovo.model.ema import EMAModel
from alphanovo.model.hungarian import build_cost_matrix, compute_detection_loss, hungarian_match
from alphanovo.model.losses.charge_prediction import ChargeHead
from alphanovo.model.losses.composition import (
    CompositionHead,
    build_composition_targets,
    build_remaining_composition_targets,
    masked_smooth_l1_composition_loss,
)
from alphanovo.model.losses.contrastive import ContrastiveCorruptionBatch, ContrastiveLoss
from alphanovo.model.losses.fragment_annotation import FragmentAnnotationHead, FragmentRetrievalInputs
from alphanovo.model.losses.precursor_mass import PrecursorMassHead
from alphanovo.model.losses.spectrum_consistency import SpectrumConsistencyLoss
from alphanovo.model.peptide_corruptions import PeptideCorruptionOptions, generate_peptide_corruptions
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

        config = self._normalize_multi_objective_config(config)
        self._mo_enabled = True
        self._mo_config = config
        self._fragment_annotation_metrics: dict[str, Tensor] = {}
        self._composition_metrics: dict[str, Tensor] = {}
        logger.info("Multi-objective training enabled (fixed loss weights)")

        if config["contrastive"]["enabled"]:
            self._init_contrastive_objective(config["contrastive"])

        if config["fragment_annotation"]["enabled"]:
            frag_cfg = config["fragment_annotation"]
            self.fragment_annotation_head = FragmentAnnotationHead(
                self.dim_model,
                open_set_margin=frag_cfg["open_set_margin"],
                retrieval_enabled=frag_cfg["retrieval_enabled"],
                retrieval_temperature=frag_cfg["retrieval_temperature"],
                retrieval_prior_scale=frag_cfg["retrieval_prior_scale"],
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

        if config["composition"]["enabled"]:
            self._init_composition_objective(config["composition"])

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
        if config["corruptions"]["enabled"]:
            special_token_ids = torch.tensor(sorted(self.alphabet.special_indices), dtype=torch.long)
            candidate_mask = torch.ones(self.alphabet.vocab_size, dtype=torch.bool)
            candidate_mask[special_token_ids] = False
            candidate_token_ids = torch.arange(self.alphabet.vocab_size, dtype=torch.long)[candidate_mask]
            self.register_buffer("_contrastive_corruption_special_token_ids", special_token_ids, persistent=False)
            self.register_buffer("_contrastive_corruption_candidate_token_ids", candidate_token_ids, persistent=False)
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

    def _init_composition_objective(self, config: dict) -> None:
        """Initialize composition supervision modules."""
        pooling = config["pooling"]
        if pooling == "mean":
            self.composition_pooler = MaskedMeanPooler()
        elif pooling == "query":
            self.composition_pooler = QueryPooler(self.dim_model)
        elif pooling != "cls":
            raise ValueError(f"Unknown composition pooling mode: {pooling}")

        self.encoder_composition_head = CompositionHead(self.dim_model, self.alphabet.vocab_size)
        self.decoder_composition_head = CompositionHead(self.dim_model, self.alphabet.vocab_size)

        special_indices = {
            self.alphabet.tok_to_idx[token]
            for token in self.alphabet.SPECIAL_TOKENS
            if token in self.alphabet.tok_to_idx
        }
        special_token_ids = torch.tensor(sorted(special_indices), dtype=torch.long)
        dim_mask = torch.ones(self.alphabet.vocab_size, dtype=torch.bool)
        dim_mask[special_token_ids] = False
        self.register_buffer("_composition_special_token_ids", special_token_ids, persistent=False)
        self.register_buffer("_composition_dim_mask", dim_mask, persistent=False)
        logger.info("  Composition loss: enabled")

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
        self._fragment_annotation_metrics = {}
        self._composition_metrics = {}
        spectrum_embed = memories[:, 0]
        peak_memory, peak_mask, _peak_mz = self._real_peak_memory(memories, mem_masks, encoder_mz)

        if config["contrastive"]["enabled"]:
            losses["contrastive"] = self._compute_contrastive_loss(
                spectrum_embed,
                peak_memory,
                peak_mask,
                gt_tokens,
                precursors,
            )

        if config["fragment_annotation"]["enabled"]:
            retrieval_inputs = None
            if config["fragment_annotation"]["retrieval_enabled"]:
                if decoder_aux_cache is None:
                    raise ValueError("fragment retrieval is enabled but decoder aux cache was not provided.")
                retrieval_inputs = FragmentRetrievalInputs(
                    cross_tgt=decoder_aux_cache.cross_tgt,
                    memory=decoder_aux_cache.memory,
                    step_mass=decoder_aux_cache.step_mass,
                    memory_padding_mask=mem_masks,
                    encoder_mz=encoder_mz,
                    fragment_numbers=batch["fragment_numbers"],
                    gt_tokens=gt_tokens,
                    decoder_layer=self.decoder.layers[-1],
                    mass_basis=self.decoder.mass_basis,
                    peak_token_start_idx=self.encoder.peak_token_start_idx,
                    padding_idx=self.alphabet.padding_idx,
                    cls_idx=self.alphabet.cls_idx,
                    eos_idx=self.alphabet.eos_idx,
                    reverse=self.decoder.reverse,
                )
            fragment_losses = self.fragment_annotation_head(
                peak_memory,
                batch["fragment_types"],
                batch["fragment_charges"],
                batch["fragment_numbers"],
                retrieval_inputs=retrieval_inputs,
            )
            losses.update(fragment_losses)
            self._fragment_annotation_metrics = self.fragment_annotation_head.last_metrics

        if config["precursor_mass"]["enabled"]:
            loss, _ = self.precursor_mass_head(spectrum_embed, precursors[:, 0])
            losses["precursor_mass"] = loss

        if config["charge_prediction"]["enabled"]:
            losses["charge_prediction"] = self.charge_head(spectrum_embed, precursors[:, 1])

        if config["composition"]["enabled"]:
            losses["composition"] = self._compute_composition_loss(
                memories,
                mem_masks,
                gt_tokens,
                decoder_aux_cache,
            )

        if config["spectrum_consistency"]["enabled"]:
            losses["spectrum_consistency"] = self._compute_spectrum_consistency(batch)

        if config["precursor_detection"]["enabled"]:
            det_memories, det_masks, det_encoder_mz = self._memory_without_precursor_pseudo_peaks(
                memories,
                mem_masks,
                encoder_mz,
            )
            losses.update(self._compute_detection_loss(det_memories, det_masks, det_encoder_mz, precursors))

        return losses

    def _compute_contrastive_loss(
        self,
        spectrum_embed: Tensor,
        peak_memory: Tensor,
        peak_mask: Tensor,
        gt_tokens: Tensor,
        precursors: Tensor,
    ) -> Tensor:
        """Compute contrastive loss with optional peptide corruptions."""
        cont_cfg = self._mo_config["contrastive"]
        pep_out = self.peptide_encoder(gt_tokens, precursors)
        peptide_pool_metrics = None

        if cont_cfg["pooling"] == "cls":
            contrastive_spectrum_embed = spectrum_embed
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
            if cont_cfg["pooling"] == "query":
                peptide_pool_metrics = (
                    self.peptide_pooler.attention_entropy,
                    self.peptide_pooler.attention_max_weight,
                )

        contrastive_tokens = self._pad_contrastive_tokens(gt_tokens)
        corruptions = None
        corrupt_cfg = cont_cfg["corruptions"]
        if corrupt_cfg["enabled"] and corrupt_cfg["k"] > 0:
            corruptions = self._encode_contrastive_corruptions(
                gt_tokens,
                precursors,
                cont_cfg,
                peptide_pool_metrics,
            )
            corruptions = ContrastiveCorruptionBatch(
                peptide_embed=corruptions.peptide_embed,
                tokens=self._pad_contrastive_tokens(corruptions.tokens),
                changed=corruptions.changed,
                fallback=corruptions.fallback,
            )
        if corruptions is None:
            return self.contrastive_loss(
                contrastive_spectrum_embed, peptide_embed, contrastive_tokens, precursors[:, 1]
            )
        return self.contrastive_loss(
            contrastive_spectrum_embed,
            peptide_embed,
            contrastive_tokens,
            precursors[:, 1],
            corruptions=corruptions,
        )

    def _pad_contrastive_tokens(self, tokens: Tensor) -> Tensor:
        """Pad contrastive token labels to the model maximum sequence length."""
        return cast("Tensor", self.alphabet.pad_to_length(tokens, self.max_length))

    def _encode_contrastive_corruptions(
        self,
        gt_tokens: Tensor,
        precursors: Tensor,
        cont_cfg: dict,
        peptide_pool_metrics: tuple[Tensor, Tensor] | None,
    ) -> ContrastiveCorruptionBatch:
        """Generate and encode corrupted peptides for contrastive negatives."""
        corrupt_cfg = cont_cfg["corruptions"]
        corruptions = generate_peptide_corruptions(
            gt_tokens,
            PeptideCorruptionOptions(
                k=corrupt_cfg["k"],
                types=corrupt_cfg["types"],
                special_token_ids=self._contrastive_corruption_special_token_ids,
                candidate_token_ids=self._contrastive_corruption_candidate_token_ids,
                token_masses=self.decoder.token_masses,
                mass_tolerance_da=corrupt_cfg["mass_tolerance_da"],
                ensure_changed=corrupt_cfg["ensure_changed"],
            ),
        )
        batch_size, n_corruptions, seq_len = corruptions.tokens.shape
        flat_tokens = corruptions.tokens.reshape(batch_size * n_corruptions, seq_len)
        corrupted_pep_out = self.peptide_encoder(flat_tokens, precursors.repeat_interleave(n_corruptions, dim=0))
        if cont_cfg["pooling"] == "cls":
            peptide_embed = corrupted_pep_out[:, 0]
        else:
            peptide_embed = self._pool_contrastive_sequence(
                corrupted_pep_out[:, 1:],
                self._build_peptide_pool_mask(flat_tokens),
                self.peptide_pooler,
            )
            if cont_cfg["pooling"] == "query":
                if peptide_pool_metrics is None:
                    raise ValueError("query pooling metrics must be cached before encoding corruptions.")
                self.peptide_pooler.attention_entropy = peptide_pool_metrics[0]
                self.peptide_pooler.attention_max_weight = peptide_pool_metrics[1]
        return ContrastiveCorruptionBatch(
            peptide_embed=peptide_embed,
            tokens=corruptions.tokens,
            changed=corruptions.changed,
            fallback=corruptions.fallback,
        )

    @staticmethod
    def _normalize_multi_objective_config(config: dict) -> dict:
        """Upgrade legacy multi-objective configs to the current fragment schema."""
        normalized = copy.deepcopy(config)
        comp_cfg = normalized.setdefault("composition", {})
        comp_defaults = {
            "enabled": False,
            "weight": 0.1,
            "pooling": "mean",
            "smooth_l1_beta": 1.0,
        }
        for key, value in comp_defaults.items():
            if key not in comp_cfg:
                comp_cfg[key] = value

        contrastive_cfg = normalized["contrastive"]
        corruption_cfg = contrastive_cfg.setdefault("corruptions", {})
        corruption_defaults = {
            "enabled": False,
            "k": 1,
            "types": ["swap", "substitution", "mass_preserving", "local_shuffle", "shuffle"],
            "ensure_changed": True,
            "mass_tolerance_da": 0.01,
        }
        for key, value in corruption_defaults.items():
            if key not in corruption_cfg:
                corruption_cfg[key] = value

        frag_cfg = normalized["fragment_annotation"]
        if not frag_cfg["enabled"]:
            return normalized
        required_keys = [
            "ion_weight",
            "charge_weight",
            "open_set_weight",
            "open_set_margin",
            "retrieval_enabled",
            "retrieval_weight",
            "retrieval_temperature",
            "retrieval_prior_scale",
        ]
        missing_keys = [k for k in required_keys if k not in frag_cfg]
        if missing_keys:
            raise ValueError(
                f"fragment_annotation config is missing required keys: {missing_keys}. "
                "Update your training config to include them."
            )

        if "noise_weight" in frag_cfg:
            warnings.warn(
                "fragment_annotation.noise_weight is ignored by the open-set fragment head.",
                stacklevel=2,
            )

        return normalized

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

    def _log_contrastive_diagnostics(self) -> None:
        """Log scalar contrastive diagnostics from the latest forward pass."""
        cl = self.contrastive_loss
        self.log("train/contrastive_logit_scale", cl.logit_scale.exp().detach(), on_step=True, sync_dist=True)
        self.log("train/contrastive_logit_bias", cl.logit_bias.detach(), on_step=True, sync_dist=True)
        self.log("train/contrastive_pos_cosine", cl.mean_positive_cosine, on_step=True, sync_dist=True)
        self.log("train/contrastive_mean_pos_per_row", cl.mean_positives_per_row, on_step=True, sync_dist=True)
        self.log("train/contrastive_frac_multi_pos", cl.frac_multi_positive_rows, on_step=True, sync_dist=True)
        self.log("train/contrastive_pos_logit_mean", cl.pos_logit_mean, on_step=True, sync_dist=True)
        self.log("train/contrastive_neg_logit_mean", cl.neg_logit_mean, on_step=True, sync_dist=True)
        self.log("train/contrastive_regular_neg_logit_mean", cl.regular_neg_logit_mean, on_step=True, sync_dist=True)
        self.log(
            "train/contrastive_corrupted_neg_logit_mean", cl.corrupted_neg_logit_mean, on_step=True, sync_dist=True
        )
        self.log("train/contrastive_corrupted_neg_loss_mean", cl.corrupted_neg_loss_mean, on_step=True, sync_dist=True)
        self.log("train/contrastive_corruptions_used", cl.corruptions_used, on_step=True, sync_dist=True)
        self.log(
            "train/contrastive_corruption_unchanged_fraction",
            cl.corruption_unchanged_fraction,
            on_step=True,
            sync_dist=True,
        )
        self.log(
            "train/contrastive_corruption_fallback_fraction",
            cl.corruption_fallback_fraction,
            on_step=True,
            sync_dist=True,
        )
        self.log(
            "train/contrastive_corruption_accidental_match_fraction",
            cl.corruption_accidental_match_fraction,
            on_step=True,
            sync_dist=True,
        )
        if self._mo_config["contrastive"]["pooling"] == "query":
            self._log_contrastive_query_pool_diagnostics()

    def _log_contrastive_query_pool_diagnostics(self) -> None:
        """Log query-pooler diagnostics for contrastive pooling."""
        self.log(
            "train/contrastive_spectrum_pool_entropy",
            self.spectrum_pooler.attention_entropy,
            on_step=True,
            sync_dist=True,
        )
        self.log(
            "train/contrastive_spectrum_pool_max_weight",
            self.spectrum_pooler.attention_max_weight,
            on_step=True,
            sync_dist=True,
        )
        self.log(
            "train/contrastive_peptide_pool_entropy",
            self.peptide_pooler.attention_entropy,
            on_step=True,
            sync_dist=True,
        )
        self.log(
            "train/contrastive_peptide_pool_max_weight",
            self.peptide_pooler.attention_max_weight,
            on_step=True,
            sync_dist=True,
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

    def _memory_without_precursor_pseudo_peaks(
        self,
        memories: Tensor,
        mem_masks: Tensor,
        encoder_mz: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Drop all encoder precursor pseudo-peaks while preserving CLS."""
        if not self.encoder.use_precursor_pseudo_peak:
            return memories, mem_masks, encoder_mz

        peak_memory, peak_mask, peak_mz = self._real_peak_memory(memories, mem_masks, encoder_mz)
        return (
            torch.cat([memories[:, :1], peak_memory], dim=1),
            torch.cat([mem_masks[:, :1], peak_mask], dim=1),
            torch.cat([encoder_mz[:, :1], peak_mz], dim=1),
        )

    def _pool_composition_memory(self, memories: Tensor, mem_masks: Tensor, pooling: str) -> Tensor:
        """Pool encoder memory for total-composition supervision."""
        if pooling == "cls":
            return memories[:, 0]
        if pooling in ("mean", "query"):
            return self.composition_pooler(memories, mem_masks)
        raise ValueError(f"Unknown composition pooling mode: {pooling}")

    def _compute_composition_loss(
        self,
        memories: Tensor,
        mem_masks: Tensor,
        gt_tokens: Tensor,
        decoder_aux_cache: DecoderCrossAttentionCache | None,
    ) -> Tensor:
        """Compute encoder total-composition and decoder remaining-composition loss."""
        config = self._mo_config["composition"]
        beta = float(config["smooth_l1_beta"])

        pooled_memory = self._pool_composition_memory(memories, mem_masks, config["pooling"])
        total_targets = build_composition_targets(
            gt_tokens,
            self.alphabet.vocab_size,
            self._composition_special_token_ids,
        )
        encoder_pred = self.encoder_composition_head(pooled_memory)
        encoder_loss = masked_smooth_l1_composition_loss(
            encoder_pred,
            total_targets,
            self._composition_dim_mask,
            beta=beta,
        )

        if decoder_aux_cache is None:
            raise ValueError("composition loss is enabled but decoder aux cache was not provided.")
        if decoder_aux_cache.hidden_states is None:
            raise ValueError("composition loss is enabled but decoder hidden states were not cached.")
        if decoder_aux_cache.tokens is None:
            raise ValueError("composition loss is enabled but decoder tokens were not cached.")

        decoder_tokens = decoder_aux_cache.tokens
        decoder_hidden = decoder_aux_cache.hidden_states[:, : decoder_tokens.shape[1]]
        if decoder_hidden.shape[:2] != decoder_tokens.shape:
            raise ValueError(
                "Decoder composition hidden states must align with decoder tokens, got "
                f"{tuple(decoder_hidden.shape[:2])} and {tuple(decoder_tokens.shape)}"
            )

        remaining_targets, position_mask = build_remaining_composition_targets(
            decoder_tokens,
            self.alphabet.vocab_size,
            self._composition_special_token_ids,
            self.alphabet.padding_idx,
        )
        decoder_pred = self.decoder_composition_head(decoder_hidden)
        decoder_loss = masked_smooth_l1_composition_loss(
            decoder_pred,
            remaining_targets,
            self._composition_dim_mask,
            beta=beta,
            position_mask=position_mask,
        )

        self._composition_metrics = {
            "composition_encoder": encoder_loss,
            "composition_decoder": decoder_loss,
        }
        return encoder_loss + decoder_loss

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
            w = self._aux_loss_weight(name)
            total = total + w * loss
        return total

    def _aux_loss_weight(self, name: str) -> float:
        """Return the configured scalar weight for one auxiliary loss."""
        fragment_weights = {
            "fragment_ion": "ion_weight",
            "fragment_charge": "charge_weight",
            "fragment_open_set": "open_set_weight",
            "fragment_retrieval": "retrieval_weight",
        }
        if name in fragment_weights:
            frag_cfg = self._mo_config["fragment_annotation"]
            active_fragment_weights = {
                loss_name: cfg_key
                for loss_name, cfg_key in fragment_weights.items()
                if loss_name != "fragment_retrieval" or bool(frag_cfg["retrieval_enabled"])
            }
            total_component_weight = sum(float(frag_cfg[key]) for key in active_fragment_weights.values())
            if total_component_weight <= 0.0:
                return 0.0
            component_weight = float(frag_cfg[fragment_weights[name]])
            return float(frag_cfg["weight"]) * component_weight / total_component_weight

        return float(self._mo_config[name]["weight"])

    def _update_ema(self) -> None:
        """Update EMA teacher parameters if spectrum consistency is enabled."""
        if self._mo_enabled and self._mo_config["spectrum_consistency"]["enabled"]:
            self.ema_teacher.update(self._ema_source)
