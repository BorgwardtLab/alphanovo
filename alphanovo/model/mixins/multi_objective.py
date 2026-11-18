"""Auxiliary objectives for AlphaNovo training.

The mixin adds fixed-weight losses alongside the autoregressive peptide
loss: a SigLIP-style spectrum/peptide contrastive objective, per-peak fragment
annotation objectives, and amino-acid composition supervision. The contrastive
branch follows the sigmoid in-batch contrastive formulation from SigLIP, adapted
to peptide identity plus charge as the positive-pair key; the fragment branch
uses alphabase fragment taxonomy to supervise ion family, charge, open-set peaks,
and optional retrieval from decoder cross-attention; the composition branch adds
encoder-level total composition and decoder-level remaining composition targets.
"""

from typing import cast

import torch
from loguru import logger
from torch import Tensor, nn

from alphanovo.model.decoder import DecoderAuxCache
from alphanovo.model.losses.composition import (
    CompositionHead,
    build_composition_targets,
    build_remaining_composition_targets,
    masked_smooth_l1_composition_loss,
)
from alphanovo.model.losses.contrastive import ContrastiveCorruptionBatch, ContrastiveLoss
from alphanovo.model.losses.fragment_annotation import FragmentAnnotationHead, FragmentRetrievalInputs
from alphanovo.model.peptide_corruptions import PeptideCorruptionOptions, generate_peptide_corruptions
from alphanovo.model.peptide_encoder import PeptideEncoder
from alphanovo.model.pooling import MaskedMeanPooler, QueryPooler
from alphanovo.tokenizers import DecodeDirection


class MultiObjectiveMixin:
    """Mixin that wires auxiliary objective heads into the training loop.

    Call `_init_multi_objective` at the end of `__init__` and
    `_compute_multi_objective_losses` inside `training_step`. The owning module is
    responsible for adding the weighted auxiliary losses to the main CE loss and
    logging the returned diagnostics.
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
            self._multi_objective_enabled = False
            return

        self._validate_multi_objective_config(config)
        self._multi_objective_enabled = True
        self._multi_objective_config = config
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

        if config["composition"]["enabled"]:
            self._init_composition_objective(config["composition"])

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
            vocab_embedding=self.decoders["n_to_c"].aa_encoder,
            token_masses=self.decoders["n_to_c"].token_masses,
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
        self.decoder_composition_heads = nn.ModuleDict(
            {direction: CompositionHead(self.dim_model, self.alphabet.vocab_size) for direction in self.decoders}
        )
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
        tokens_by_direction: dict[DecodeDirection, Tensor],
        precursors: Tensor,
        decoder_aux_caches: dict[DecodeDirection, DecoderAuxCache | None],
    ) -> tuple[dict[str, Tensor], dict[str, Tensor | None]]:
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
        tokens_by_direction : dict[DecodeDirection, Tensor]
            Ground-truth tokens in each decoder's model order.
        precursors : Tensor
            Precursor info of shape ``(B, 3+)``.
        decoder_aux_caches : dict[DecodeDirection, DecoderAuxCache or None]
            Direction-specific decoder auxiliary tensors.

        Returns
        -------
        tuple[dict[str, Tensor], dict[str, Tensor | None]]
            Mapping of loss name to scalar tensor, and a dict of per-step
            metrics namespaced as ``<loss>/<metric>``. A missing peak population
            has a ``None`` diagnostic.
        """
        config = self._multi_objective_config
        losses: dict[str, Tensor] = {}
        metrics: dict[str, Tensor | None] = {}
        spectrum_embed = memories[:, 0]
        peak_memory, peak_mask, _peak_mz = self._real_peak_memory(memories, mem_masks, encoder_mz)

        if config["contrastive"]["enabled"]:
            contrastive_loss, contrastive_metrics = self._compute_contrastive_loss(
                spectrum_embed,
                peak_memory,
                peak_mask,
                tokens_by_direction["n_to_c"],
                precursors,
            )
            losses["contrastive"] = contrastive_loss
            metrics.update({f"contrastive/{k}": v for k, v in contrastive_metrics.items()})

        if config["fragment_annotation"]["enabled"]:
            retrieval_inputs: tuple[FragmentRetrievalInputs, ...] = ()
            if config["fragment_annotation"]["retrieval_enabled"]:
                direction_inputs = []
                for direction, tokens in tokens_by_direction.items():
                    decoder_aux_cache = decoder_aux_caches[direction]
                    if decoder_aux_cache is None:
                        raise ValueError("fragment retrieval is enabled but a decoder aux cache was not provided.")
                    decoder = self.decoders[direction]
                    direction_inputs.append(
                        FragmentRetrievalInputs(
                            cross_tgt=decoder_aux_cache.cross_tgt,
                            memory=decoder_aux_cache.memory,
                            step_mass=decoder_aux_cache.step_mass,
                            memory_padding_mask=mem_masks,
                            encoder_mz=encoder_mz,
                            fragment_numbers=batch["fragment_numbers"],
                            gt_tokens=tokens,
                            decoder_layer=decoder.layers[-1],
                            mass_basis=decoder.mass_basis,
                            peak_token_start_idx=self.encoder.peak_token_start_idx,
                            padding_idx=self.alphabet.padding_idx,
                            cls_idx=self.alphabet.cls_idx,
                            eos_idx=self.alphabet.eos_idx,
                            decode_direction=decoder.decode_direction,
                        )
                    )
                retrieval_inputs = tuple(direction_inputs)
            fragment_losses, fragment_metrics = self.fragment_annotation_head(
                peak_memory,
                batch["fragment_types"],
                batch["fragment_charges"],
                retrieval_inputs=retrieval_inputs,
            )
            losses.update(fragment_losses)
            # Reserve the same reduction slots on ranks without labeled or open-set peaks.
            for name in ("ion_accuracy", "charge_accuracy", "open_set_support_gap"):
                metrics[f"fragment/{name}"] = None
            metrics.update({f"fragment/{k}": v for k, v in fragment_metrics.items()})

        if config["composition"]["enabled"]:
            composition_loss, composition_metrics = self._compute_composition_loss(
                memories,
                mem_masks,
                tokens_by_direction,
                decoder_aux_caches,
            )
            losses["composition"] = composition_loss
            metrics.update({f"composition/{k}": v for k, v in composition_metrics.items()})

        return losses, metrics

    def _compute_contrastive_loss(
        self,
        spectrum_embed: Tensor,
        peak_memory: Tensor,
        peak_mask: Tensor,
        gt_tokens: Tensor,
        precursors: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute contrastive loss with optional peptide corruptions."""
        cont_cfg = self._multi_objective_config["contrastive"]
        pep_out = self.peptide_encoder(gt_tokens, precursors)
        pool_metrics: dict[str, Tensor] = {}

        if cont_cfg["pooling"] == "cls":
            contrastive_spectrum_embed = spectrum_embed
            peptide_embed = pep_out[:, 0]
        else:
            peptide_mask = self._build_peptide_pool_mask(gt_tokens)
            contrastive_spectrum_embed, spectrum_pool_metrics = self._pool_contrastive_sequence(
                peak_memory,
                peak_mask,
                self.spectrum_pooler,
            )
            peptide_embed, peptide_pool_metrics = self._pool_contrastive_sequence(
                pep_out[:, 1:],
                peptide_mask,
                self.peptide_pooler,
            )
            pool_metrics = {
                **{f"spectrum_pool_{k}": v for k, v in spectrum_pool_metrics.items()},
                **{f"peptide_pool_{k}": v for k, v in peptide_pool_metrics.items()},
            }

        contrastive_tokens = self._pad_contrastive_tokens(gt_tokens)
        corruptions = None
        corrupt_cfg = cont_cfg["corruptions"]
        if corrupt_cfg["enabled"] and corrupt_cfg["k"] > 0:
            corruptions = self._encode_contrastive_corruptions(gt_tokens, precursors, cont_cfg)
            corruptions = ContrastiveCorruptionBatch(
                peptide_embed=corruptions.peptide_embed,
                tokens=self._pad_contrastive_tokens(corruptions.tokens),
                changed=corruptions.changed,
                fallback=corruptions.fallback,
            )
        if corruptions is None:
            loss, metrics = self.contrastive_loss(
                contrastive_spectrum_embed, peptide_embed, contrastive_tokens, precursors[:, 1]
            )
        else:
            loss, metrics = self.contrastive_loss(
                contrastive_spectrum_embed,
                peptide_embed,
                contrastive_tokens,
                precursors[:, 1],
                corruptions=corruptions,
            )
        return loss, {**metrics, **pool_metrics}

    def _pad_contrastive_tokens(self, tokens: Tensor) -> Tensor:
        """Pad contrastive token labels to the model maximum sequence length."""
        return cast("Tensor", self.alphabet.pad_to_length(tokens, self.max_length))

    def _encode_contrastive_corruptions(
        self,
        gt_tokens: Tensor,
        precursors: Tensor,
        cont_cfg: dict,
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
                token_masses=self.decoders["n_to_c"].token_masses,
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
            peptide_embed, _ = self._pool_contrastive_sequence(
                corrupted_pep_out[:, 1:],
                self._build_peptide_pool_mask(flat_tokens),
                self.peptide_pooler,
            )
        return ContrastiveCorruptionBatch(
            peptide_embed=peptide_embed,
            tokens=corruptions.tokens,
            changed=corruptions.changed,
            fallback=corruptions.fallback,
        )

    @staticmethod
    def _validate_multi_objective_config(config: dict) -> None:
        """Validate that the fragment-annotation head has all required config keys."""
        frag_cfg = config["fragment_annotation"]
        if not frag_cfg["enabled"]:
            return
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

    def _pool_contrastive_sequence(
        self, sequence: Tensor, pad_mask: Tensor, pooler: nn.Module
    ) -> tuple[Tensor, dict[str, Tensor]]:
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
        tuple[Tensor, dict[str, Tensor]]
            Pooled embeddings of shape ``(B, D)`` and the pooler's metrics dict.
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

    def _pool_composition_memory(self, memories: Tensor, mem_masks: Tensor, pooling: str) -> Tensor:
        """Pool encoder memory for total-composition supervision."""
        if pooling == "cls":
            return memories[:, 0]
        if pooling in ("mean", "query"):
            pooled, _ = self.composition_pooler(memories, mem_masks)
            return pooled
        raise ValueError(f"Unknown composition pooling mode: {pooling}")

    def _compute_composition_loss(
        self,
        memories: Tensor,
        mem_masks: Tensor,
        tokens_by_direction: dict[DecodeDirection, Tensor],
        decoder_aux_caches: dict[DecodeDirection, DecoderAuxCache | None],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute encoder total-composition and decoder remaining-composition loss."""
        config = self._multi_objective_config["composition"]
        beta = float(config["smooth_l1_beta"])

        pooled_memory = self._pool_composition_memory(memories, mem_masks, config["pooling"])
        total_targets = build_composition_targets(
            tokens_by_direction["n_to_c"],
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

        decoder_losses = {
            direction: self._compute_decoder_composition_loss(direction, cache, beta)
            for direction, cache in decoder_aux_caches.items()
        }
        decoder_loss = torch.stack(tuple(decoder_losses.values())).mean()
        metrics = {"encoder": encoder_loss}
        metrics.update({f"decoder_{direction}": direction_loss for direction, direction_loss in decoder_losses.items()})
        return encoder_loss + decoder_loss, metrics

    def _compute_decoder_composition_loss(
        self,
        direction: DecodeDirection,
        decoder_aux_cache: DecoderAuxCache | None,
        beta: float,
    ) -> Tensor:
        """Compute remaining-composition loss for one decoder."""
        if decoder_aux_cache is None:
            raise ValueError("composition loss is enabled but a decoder aux cache was not provided.")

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
        decoder_pred = self.decoder_composition_heads[direction](decoder_hidden)
        return masked_smooth_l1_composition_loss(
            decoder_pred,
            remaining_targets,
            self._composition_dim_mask,
            beta=beta,
            position_mask=position_mask,
        )

    def _combine_losses(
        self,
        ce_loss: Tensor,
        aux_losses: dict[str, Tensor],
    ) -> Tensor:
        """Combine CE loss with weighted auxiliary losses.

        The contrastive and composition losses are scaled by the ``weight``
        field in their own config section. The fragment losses share
        ``fragment_annotation.weight``, distributed across the active
        components in proportion to their normalized component weights
        (see ``_aux_loss_weight``). CE loss always has weight 1.0.

        Parameters
        ----------
        ce_loss : Tensor
            Cross-entropy decoder loss (scalar).
        aux_losses : dict[str, Tensor]
            Auxiliary losses from `_compute_multi_objective_losses`.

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
            frag_cfg = self._multi_objective_config["fragment_annotation"]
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

        return float(self._multi_objective_config[name]["weight"])
