"""Open-set fragment annotation head for labeled ion-family and charge supervision."""

import warnings
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F  # noqa: N812
from alphabase.peptide.fragment import FRAGMENT_TYPES, SERIES_MAPPING, UNANNOTATED_TYPE
from torch import Tensor, nn

from alphanovo.model.rope import (
    aggregate_grouped_head_scores,
    apply_multislope_cross_attn_rope,
    apply_rope_split,
    negate_rope,
)

ION_FAMILIES = tuple(SERIES_MAPPING.keys())
IGNORE_INDEX = -100
UNLABELED_FRAGMENT_TYPE = UNANNOTATED_TYPE
UNLABELED_FRAGMENT_CHARGE = UNANNOTATED_TYPE
UNLABELED_FRAGMENT_NUMBER = UNANNOTATED_TYPE
N_TERM_RAW_TYPES = frozenset(SERIES_MAPPING[s] for s in ION_FAMILIES if FRAGMENT_TYPES[s].direction_id == 1)
C_TERM_RAW_TYPES = frozenset(SERIES_MAPPING[s] for s in ION_FAMILIES if FRAGMENT_TYPES[s].direction_id == -1)
RETRIEVAL_GROUP_NAMES = ("nterm_charge1", "nterm_charge2", "cterm_charge1", "cterm_charge2")

N_TERM_ION_CLASSES = [idx for idx, family in enumerate(ION_FAMILIES) if FRAGMENT_TYPES[family].direction_id == 1]
C_TERM_ION_CLASSES = [idx for idx, family in enumerate(ION_FAMILIES) if FRAGMENT_TYPES[family].direction_id == -1]
if len(N_TERM_ION_CLASSES) + len(C_TERM_ION_CLASSES) != len(ION_FAMILIES):
    raise RuntimeError(
        "alphabase SERIES_MAPPING contains an ion family that is neither N- nor C-terminal "
        f"(direction_id not in {{-1, 1}}); cannot build N/C-term retrieval priors. "
        f"Families: {ION_FAMILIES}, N-term classes: {N_TERM_ION_CLASSES}, C-term classes: {C_TERM_ION_CLASSES}."
    )

_RAW_TO_ION_CLASS = {SERIES_MAPPING[family]: idx for idx, family in enumerate(ION_FAMILIES)}
_VALID_RAW_FRAGMENT_TYPES = frozenset((*_RAW_TO_ION_CLASS.keys(), UNLABELED_FRAGMENT_TYPE))
_VALID_RAW_FRAGMENT_CHARGES = frozenset((1, 2, UNLABELED_FRAGMENT_CHARGE))
_LEGACY_FRAGMENT_HEAD_KEYS = ("head.weight", "head.bias", "class_weights")


@dataclass(frozen=True)
class FragmentRetrievalInputs:
    """Auxiliary inputs required for decoder-conditioned fragment retrieval."""

    cross_tgt: Tensor
    memory: Tensor
    step_mass: Tensor
    memory_padding_mask: Tensor
    encoder_mz: Tensor
    fragment_numbers: Tensor
    gt_tokens: Tensor
    decoder_layer: nn.Module
    mass_basis: nn.Module
    peak_token_start_idx: int
    padding_idx: int
    cls_idx: int
    eos_idx: int
    reverse: bool = False


def map_fragment_types(raw_labels: Tensor) -> Tensor:
    """Map raw fragment types to ion-family class indices.

    Parameters
    ----------
    raw_labels : Tensor
        Integer tensor of raw fragment type codes. ``255`` and ``-100`` are
        treated as unlabeled/ignored positions.

    Returns
    -------
    Tensor
        Ion-family targets in ``[0, 5]`` with unlabeled entries set to ``-100``.

    Raises
    ------
    ValueError
        If any fragment type is outside the known set.
    """
    result = torch.full(
        raw_labels.shape,
        fill_value=IGNORE_INDEX,
        dtype=torch.long,
        device=raw_labels.device,
    )

    for raw_val, class_idx in _RAW_TO_ION_CLASS.items():
        result[raw_labels == raw_val] = class_idx

    ignore_mask = (raw_labels == IGNORE_INDEX) | (raw_labels == UNLABELED_FRAGMENT_TYPE)
    result[ignore_mask] = IGNORE_INDEX

    unknown = ~ignore_mask & (result == IGNORE_INDEX)
    if unknown.any():
        bad_vals = raw_labels[unknown].unique().tolist()
        raise ValueError(f"Unknown fragment type values: {bad_vals}. Valid: {sorted(_VALID_RAW_FRAGMENT_TYPES)}")

    return result


def map_fragment_charges(raw_charges: Tensor) -> Tensor:
    """Map raw fragment charges to ``[0, 1]`` targets for ``{1+, 2+}``.

    Parameters
    ----------
    raw_charges : Tensor
        Integer tensor of raw fragment charge values. ``255`` and ``-100`` are
        treated as unlabeled/ignored positions.

    Returns
    -------
    Tensor
        Charge targets in ``[0, 1]`` with unlabeled entries set to ``-100``.

    Raises
    ------
    ValueError
        If any fragment charge is outside the known set.
    """
    result = torch.full(
        raw_charges.shape,
        fill_value=IGNORE_INDEX,
        dtype=torch.long,
        device=raw_charges.device,
    )
    result[raw_charges == 1] = 0
    result[raw_charges == 2] = 1

    ignore_mask = (raw_charges == IGNORE_INDEX) | (raw_charges == UNLABELED_FRAGMENT_CHARGE)
    result[ignore_mask] = IGNORE_INDEX

    unknown = ~ignore_mask & (result == IGNORE_INDEX)
    if unknown.any():
        bad_vals = raw_charges[unknown].unique().tolist()
        raise ValueError(f"Unknown fragment charge values: {bad_vals}. Valid: {sorted(_VALID_RAW_FRAGMENT_CHARGES)}")

    return result


def build_fragment_annotation_targets(
    raw_types: Tensor,
    raw_charges: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build factorized ion-family and charge targets from raw annotations.

    Parameters
    ----------
    raw_types : Tensor
        Raw fragment type codes of shape ``(B, P)``.
    raw_charges : Tensor
        Raw fragment charge codes of shape ``(B, P)``.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor]
        ``(ion_targets, charge_targets, labeled_mask, open_set_mask)``.
        Only peaks with known ion family and charge in ``{1, 2}`` are labeled.
        Peaks with ``fragment_type == 255`` are flagged in ``open_set_mask``.

    Raises
    ------
    ValueError
        If the tensor shapes differ or if padding masks are inconsistent.
    """
    if raw_types.shape != raw_charges.shape:
        raise ValueError(
            f"raw_types and raw_charges must have the same shape, got {raw_types.shape} and {raw_charges.shape}"
        )

    padding_mask = raw_types == IGNORE_INDEX
    if not torch.equal(padding_mask, raw_charges == IGNORE_INDEX):
        raise ValueError("Fragment type and charge padding masks must match.")

    ion_targets = map_fragment_types(raw_types)
    charge_targets = map_fragment_charges(raw_charges)
    labeled_mask = (ion_targets != IGNORE_INDEX) & (charge_targets != IGNORE_INDEX)

    ion_targets = torch.where(labeled_mask, ion_targets, torch.full_like(ion_targets, IGNORE_INDEX))
    charge_targets = torch.where(labeled_mask, charge_targets, torch.full_like(charge_targets, IGNORE_INDEX))
    open_set_mask = raw_types == UNLABELED_FRAGMENT_TYPE

    return ion_targets, charge_targets, labeled_mask, open_set_mask


class FragmentAnnotationHead(nn.Module):
    """Predict per-peak ion family, charge, and open-set support.

    Parameters
    ----------
    dim_model : int
        Input embedding dimensionality.
    open_set_margin : float
        Margin added inside the spectrum-local open-set ranking loss.
    """

    def __init__(
        self,
        dim_model: int,
        open_set_margin: float = 0.0,
        *,
        retrieval_enabled: bool = False,
        retrieval_temperature: float = 1.0,
        retrieval_prior_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(dim_model, dim_model),
            nn.GELU(),
        )
        self.ion_head = nn.Linear(dim_model, len(ION_FAMILIES))
        self.charge_head = nn.Linear(dim_model, 2)
        self.open_set_head = nn.Linear(dim_model, 1)
        self.open_set_margin = open_set_margin
        self.retrieval_enabled = retrieval_enabled
        self.retrieval_temperature = retrieval_temperature
        self.retrieval_prior_scale = retrieval_prior_scale
        self.last_metrics: dict[str, Tensor] = {}

    def forward(
        self,
        peak_embeddings: Tensor,
        raw_types: Tensor,
        raw_charges: Tensor,
        raw_numbers: Tensor | None = None,
        *,
        retrieval_inputs: FragmentRetrievalInputs | None = None,
    ) -> dict[str, Tensor]:
        """Compute factorized fragment-annotation losses.

        Parameters
        ----------
        peak_embeddings : Tensor
            Encoder peak embeddings of shape ``(B, P, D)``.
        raw_types : Tensor
            Raw fragment type codes of shape ``(B, P)``.
        raw_charges : Tensor
            Raw fragment charge codes of shape ``(B, P)``.

        Returns
        -------
        dict[str, Tensor]
            Scalar losses keyed as ``fragment_ion``, ``fragment_charge``, and
            ``fragment_open_set``.
        """
        features = self.trunk(peak_embeddings)
        ion_logits = self.ion_head(features)
        charge_logits = self.charge_head(features)
        open_set_logits = self.open_set_head(features).squeeze(-1)

        ion_targets, charge_targets, labeled_mask, open_set_mask = build_fragment_annotation_targets(
            raw_types,
            raw_charges,
        )

        losses = {
            "fragment_ion": self._masked_cross_entropy(ion_logits, ion_targets),
            "fragment_charge": self._masked_cross_entropy(charge_logits, charge_targets),
            "fragment_open_set": self._open_set_ranking_loss(open_set_logits, labeled_mask, open_set_mask),
        }
        retrieval_metrics: dict[str, Tensor] = {}
        if self.retrieval_enabled and retrieval_inputs is not None:
            if raw_numbers is None:
                raise ValueError("fragment retrieval requires raw fragment_numbers.")
            retrieval_loss, retrieval_metrics = self._fragment_retrieval_loss(
                ion_logits=ion_logits,
                charge_logits=charge_logits,
                raw_types=raw_types,
                raw_charges=raw_charges,
                raw_numbers=raw_numbers,
                retrieval_inputs=retrieval_inputs,
            )
            losses["fragment_retrieval"] = retrieval_loss
        self.last_metrics = self._compute_metrics(
            ion_logits,
            charge_logits,
            open_set_logits,
            ion_targets,
            charge_targets,
            labeled_mask,
            open_set_mask,
        )
        self.last_metrics.update(retrieval_metrics)
        return losses

    @staticmethod
    def _zero_like(*tensors: Tensor) -> Tensor:
        """Return a scalar zero with gradient connectivity to the provided tensors."""
        total = tensors[0].sum() * 0.0
        for tensor in tensors[1:]:
            total = total + tensor.sum() * 0.0
        return total

    def _masked_cross_entropy(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Run cross-entropy only when at least one labeled peak is present."""
        if (targets != IGNORE_INDEX).any():
            return F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        return self._zero_like(logits)

    def _open_set_ranking_loss(
        self,
        open_set_logits: Tensor,
        labeled_mask: Tensor,
        open_set_mask: Tensor,
    ) -> Tensor:
        """Rank labeled peaks above unlabeled peaks within each spectrum."""
        n_labeled = labeled_mask.sum(dim=1)
        n_unlabeled = open_set_mask.sum(dim=1)

        if n_labeled.max() == 0 or n_unlabeled.max() == 0:
            return self._zero_like(open_set_logits)

        lab_idx, lab_valid = self._compact_candidate_indices(labeled_mask)
        unl_idx, unl_valid = self._compact_candidate_indices(open_set_mask)

        pos_scores = open_set_logits.gather(1, lab_idx)
        neg_scores = open_set_logits.gather(1, unl_idx)

        pairwise = F.softplus(self.open_set_margin + neg_scores.unsqueeze(1) - pos_scores.unsqueeze(2))

        valid_pairs = lab_valid.unsqueeze(2) & unl_valid.unsqueeze(1)
        n_valid = valid_pairs.sum(dim=(1, 2)).float()
        has_pairs = n_valid > 0

        if not has_pairs.any():
            return self._zero_like(open_set_logits)

        spectrum_means = (pairwise * valid_pairs).sum(dim=(1, 2))[has_pairs] / n_valid[has_pairs]
        return spectrum_means.mean()

    @staticmethod
    def _compact_candidate_indices(candidate_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Pack per-spectrum candidate peaks into a dense left-aligned index tensor."""
        if candidate_mask.ndim != 2:
            raise ValueError(f"candidate_mask must be 2D, got shape {tuple(candidate_mask.shape)}")
        if not candidate_mask.any():
            raise ValueError("candidate_mask must contain at least one valid candidate.")

        max_candidates = int(candidate_mask.sum(dim=1).max().item())
        candidate_order = torch.argsort(candidate_mask.to(dtype=torch.int64), dim=1, descending=True, stable=True)
        candidate_idx = candidate_order[:, :max_candidates]
        candidate_valid = candidate_mask.gather(1, candidate_idx)
        return candidate_idx, candidate_valid

    @staticmethod
    def _is_nterm_type(raw_types: Tensor) -> Tensor:
        """Return a boolean mask for N-terminal ion families ``{a,b,c}``."""
        mask = torch.zeros_like(raw_types, dtype=torch.bool)
        for raw_val in N_TERM_RAW_TYPES:
            mask |= raw_types == raw_val
        return mask

    @staticmethod
    def _is_cterm_type(raw_types: Tensor) -> Tensor:
        """Return a boolean mask for C-terminal ion families ``{x,y,z}``."""
        mask = torch.zeros_like(raw_types, dtype=torch.bool)
        for raw_val in C_TERM_RAW_TYPES:
            mask |= raw_types == raw_val
        return mask

    def _compute_metrics(  # noqa: PLR0913
        self,
        ion_logits: Tensor,
        charge_logits: Tensor,
        open_set_logits: Tensor,
        ion_targets: Tensor,
        charge_targets: Tensor,
        labeled_mask: Tensor,
        open_set_mask: Tensor,
    ) -> dict[str, Tensor]:
        """Compute training diagnostics on labeled and unlabeled peaks."""
        metrics: dict[str, Tensor] = {}

        if labeled_mask.any():
            ion_pred = ion_logits.argmax(dim=-1)
            charge_pred = charge_logits.argmax(dim=-1)
            metrics["fragment_ion_accuracy"] = (ion_pred[labeled_mask] == ion_targets[labeled_mask]).float().mean()
            metrics["fragment_charge_accuracy"] = (
                (charge_pred[labeled_mask] == charge_targets[labeled_mask]).float().mean()
            )

            two_plus_mask = labeled_mask & (charge_targets == 1)
            for family_idx, family_name in enumerate(ION_FAMILIES):
                family_mask = two_plus_mask & (ion_targets == family_idx)
                if family_mask.any():
                    metrics[f"fragment_charge_2plus_recall_{family_name}"] = (
                        (charge_pred[family_mask] == 1).float().mean()
                    )

        if labeled_mask.any() and open_set_mask.any():
            metrics["fragment_open_set_support_gap"] = (
                open_set_logits[labeled_mask].mean() - open_set_logits[open_set_mask].mean()
            )

        return metrics

    def _fragment_retrieval_loss(  # noqa: PLR0913, PLR0915, C901
        self,
        *,
        ion_logits: Tensor,
        charge_logits: Tensor,
        raw_types: Tensor,
        raw_charges: Tensor,
        raw_numbers: Tensor,
        retrieval_inputs: FragmentRetrievalInputs,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute grouped bag-of-positives retrieval loss from real cross-attention scores."""
        if retrieval_inputs.reverse:
            raise NotImplementedError("fragment retrieval currently supports forward decoding only.")

        cross_tgt = retrieval_inputs.cross_tgt
        peak_memory = retrieval_inputs.memory[:, retrieval_inputs.peak_token_start_idx :]
        peak_mask = retrieval_inputs.memory_padding_mask[:, retrieval_inputs.peak_token_start_idx :]
        peak_mz = retrieval_inputs.encoder_mz[:, retrieval_inputs.peak_token_start_idx :]
        if peak_memory.shape[:2] != raw_types.shape:
            raise ValueError(
                "Fragment retrieval expects real-peak annotations aligned with decoder memory, "
                f"got peak_memory {tuple(peak_memory.shape)} and raw_types {tuple(raw_types.shape)}."
            )

        layer = retrieval_inputs.decoder_layer
        projection_dtype = layer.cross_q.weight.dtype
        if layer.cross_k.weight.dtype != projection_dtype:
            raise RuntimeError("Fragment retrieval expects cross_q and cross_k to share the same dtype.")
        q_input = cross_tgt.to(dtype=projection_dtype)
        k_input = peak_memory.to(dtype=projection_dtype)
        q = layer.cross_q(q_input).view(cross_tgt.shape[0], cross_tgt.shape[1], layer.n_head, layer.head_dim)
        k = layer.cross_k(k_input).view(peak_memory.shape[0], peak_memory.shape[1], layer.n_head, layer.head_dim)
        rope_q = retrieval_inputs.mass_basis(retrieval_inputs.step_mass)
        rope_q_neg = negate_rope(rope_q)
        rope_k = retrieval_inputs.mass_basis(peak_mz)
        if layer.cross_attn_geometry_mode == "parity":
            q, k = apply_rope_split(q, k, rope_q, rope_q_neg, rope_k_pos=rope_k)
        elif layer.cross_attn_geometry_mode == "multislope":
            rope_k_charge2 = retrieval_inputs.mass_basis(2.0 * peak_mz)
            head_group_ids = cast("Tensor", layer.cross_attn_head_group_ids)
            q, k = apply_multislope_cross_attn_rope(
                q,
                k,
                rope_q,
                rope_q_neg,
                rope_k,
                rope_k_charge2,
                head_group_ids,
            )
        else:
            raise ValueError(f"Unknown cross-attention geometry mode: {layer.cross_attn_geometry_mode}")

        prior_scores = self._build_group_priors(ion_logits, charge_logits)
        residue_counts = (
            (retrieval_inputs.gt_tokens != retrieval_inputs.padding_idx)
            & (retrieval_inputs.gt_tokens != retrieval_inputs.cls_idx)
            & (retrieval_inputs.gt_tokens != retrieval_inputs.eos_idx)
        ).sum(dim=1)
        max_cleavage_steps = int((residue_counts - 1).clamp_min(0).max().item())
        if max_cleavage_steps == 0:
            return self._zero_like(cross_tgt, peak_memory), {}

        annotated_peak_mask = (
            ~peak_mask
            & (raw_types != IGNORE_INDEX)
            & (raw_charges != IGNORE_INDEX)
            & (raw_numbers != IGNORE_INDEX)
            & (raw_types != UNLABELED_FRAGMENT_TYPE)
            & (raw_charges != UNLABELED_FRAGMENT_CHARGE)
            & (raw_numbers != UNLABELED_FRAGMENT_NUMBER)
        )
        if not annotated_peak_mask.any():
            return self._zero_like(cross_tgt, peak_memory), {}

        candidate_idx, candidate_valid = self._compact_candidate_indices(annotated_peak_mask)
        q_spec = q[:, 2 : 2 + max_cleavage_steps]
        k_spec = k.gather(
            1,
            candidate_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, layer.n_head, layer.head_dim),
        )
        prior_spec = prior_scores.gather(
            1,
            candidate_idx.unsqueeze(-1).expand(-1, -1, prior_scores.shape[-1]),
        )
        cand_types = raw_types.gather(1, candidate_idx)
        cand_charges = raw_charges.gather(1, candidate_idx)
        cand_numbers = raw_numbers.gather(1, candidate_idx)

        head_scores = torch.einsum("bqhd,bahd->bqah", q_spec, k_spec) / (layer.head_dim**0.5)
        group_head_mask = cast("Tensor", layer.retrieval_group_head_mask)
        content_scores = aggregate_grouped_head_scores(head_scores, group_head_mask)
        group_scores = (
            content_scores + self.retrieval_prior_scale * prior_spec[:, None, :, :]
        ) / self.retrieval_temperature
        group_scores = group_scores.masked_fill(~candidate_valid[:, None, :, None], float("-inf"))
        content_scores = content_scores.masked_fill(~candidate_valid[:, None, :, None], float("-inf"))

        cleavage_steps = torch.arange(1, max_cleavage_steps + 1, device=cross_tgt.device, dtype=raw_numbers.dtype).view(
            1, max_cleavage_steps, 1
        )
        valid_queries = cleavage_steps.squeeze(-1) <= (residue_counts - 1).unsqueeze(1)
        complement_steps = residue_counts.view(-1, 1, 1) - cleavage_steps
        nterm_mask = self._is_nterm_type(cand_types)
        cterm_mask = self._is_cterm_type(cand_types)
        positive_masks = torch.stack(
            (
                (cand_numbers[:, None, :] == cleavage_steps) & nterm_mask[:, None, :] & (cand_charges[:, None, :] == 1),
                (cand_numbers[:, None, :] == cleavage_steps) & nterm_mask[:, None, :] & (cand_charges[:, None, :] == 2),
                (cand_numbers[:, None, :] == complement_steps)
                & cterm_mask[:, None, :]
                & (cand_charges[:, None, :] == 1),
                (cand_numbers[:, None, :] == complement_steps)
                & cterm_mask[:, None, :]
                & (cand_charges[:, None, :] == 2),
            ),
            dim=-1,
        )
        supervised = positive_masks.any(dim=2) & valid_queries.unsqueeze(-1)
        if not supervised.any():
            return self._zero_like(cross_tgt, peak_memory), {}

        positive_scores = group_scores.masked_fill(~positive_masks, float("-inf"))
        pos_logsumexp = torch.logsumexp(positive_scores, dim=2)
        denom_logsumexp = torch.logsumexp(group_scores, dim=2)
        retrieval_loss = -(pos_logsumexp[supervised] - denom_logsumexp[supervised]).mean()

        pred_idx = group_scores.argmax(dim=2)
        pred_positive = positive_masks.gather(2, pred_idx.unsqueeze(2)).squeeze(2)
        pred_idx_content = content_scores.argmax(dim=2)
        pred_positive_content = positive_masks.gather(2, pred_idx_content.unsqueeze(2)).squeeze(2)

        metrics: dict[str, Tensor] = {}
        for group_idx, group_name in enumerate(RETRIEVAL_GROUP_NAMES):
            group_supervised = supervised[:, :, group_idx]
            if group_supervised.any():
                metrics[f"fragment_retrieval_recall_at1_{group_name}"] = (
                    pred_positive[:, :, group_idx][group_supervised].float().mean()
                )
                metrics[f"fragment_retrieval_recall_at1_content_only_{group_name}"] = (
                    pred_positive_content[:, :, group_idx][group_supervised].float().mean()
                )

        metrics["fragment_retrieval_recall_at1"] = pred_positive[supervised].float().mean()
        metrics["fragment_retrieval_recall_at1_content_only"] = pred_positive_content[supervised].float().mean()
        metrics["fragment_retrieval_supervised_group_count"] = supervised.sum().to(dtype=torch.float32)
        return retrieval_loss, metrics

    @staticmethod
    def _build_group_priors(ion_logits: Tensor, charge_logits: Tensor) -> Tensor:
        """Convert ion-family and charge logits into grouped N/C-term charge priors.

        N- and C-terminal ion-family columns are selected by ``direction_id`` rather than by a
        fixed slice, so the priors stay correct if ``alphabase.SERIES_MAPPING`` is reordered or
        gains families.
        """
        ion_log_probs = F.log_softmax(ion_logits, dim=-1)
        charge_log_probs = F.log_softmax(charge_logits, dim=-1)
        nterm_prior = torch.logsumexp(ion_log_probs[..., N_TERM_ION_CLASSES], dim=-1)
        cterm_prior = torch.logsumexp(ion_log_probs[..., C_TERM_ION_CLASSES], dim=-1)
        return torch.stack(
            (
                nterm_prior + charge_log_probs[..., 0],
                nterm_prior + charge_log_probs[..., 1],
                cterm_prior + charge_log_probs[..., 0],
                cterm_prior + charge_log_probs[..., 1],
            ),
            dim=-1,
        )

    def _load_from_state_dict(  # noqa: PLR0913
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,  # noqa: FBT001
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Ignore legacy closed-set fragment-head weights when loading old checkpoints."""
        legacy_keys = [prefix + key for key in _LEGACY_FRAGMENT_HEAD_KEYS if prefix + key in state_dict]
        if legacy_keys:
            warnings.warn(
                "Ignoring legacy closed-set fragment annotation head weights while loading checkpoint.",
                stacklevel=2,
            )
            for key in legacy_keys:
                state_dict.pop(key, None)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
