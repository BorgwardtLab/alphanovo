"""Open-set, factorized fragment-annotation supervision for encoder peak embeddings.

Each peak is supervised to recover its fragment-ion identity, predicted
independently as an ion family (``a/b/c``/``x/y/z``) and a fragment charge
(``1+`` or ``2+``). The label set is open: peaks that are noise or otherwise
unexplained are dropped from the family/charge losses (via ``ignore_index``)
rather than forced into a "noise" class.

A separate **support score** -- a learned scalar per peak (the ``open_set_head``
output, not the peak intensity) -- ranks annotated peaks above unannotated ones.
It is trained by a pairwise margin loss that compares peaks only within the same
spectrum, so the score is a spectrum-local ordering and needs no global threshold.

An optional retrieval objective links these per-peak predictions to the decoder's
cross-attention: at each cleavage step its attention should score the peaks
matching that prefix's fragment ions above the rest, grouped by terminus and
charge.
"""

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
from alphanovo.tokenizers import DecodeDirection, validate_decode_direction

ION_FAMILIES = tuple(SERIES_MAPPING.keys())
IGNORE_INDEX = -100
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
    decode_direction: DecodeDirection = "n_to_c"


def _map_fragment_types(raw_labels: Tensor) -> Tensor:
    """Map raw fragment types to ion-family class indices.

    Codes are assumed to be in the known set; this is enforced once at the data
    boundary by :func:`validate_fragment_annotation_fields`, so unknown codes that
    reach here simply map to ``-100`` rather than raising.

    Parameters
    ----------
    raw_labels : Tensor
        Integer tensor of raw fragment type codes. ``255`` and ``-100`` are
        treated as unlabeled/ignored positions.

    Returns
    -------
    Tensor
        Ion-family targets in ``[0, 5]`` with unlabeled entries set to ``-100``.
    """
    result = torch.full(
        raw_labels.shape,
        fill_value=IGNORE_INDEX,
        dtype=torch.long,
        device=raw_labels.device,
    )

    for raw_val, class_idx in _RAW_TO_ION_CLASS.items():
        result[raw_labels == raw_val] = class_idx

    ignore_mask = (raw_labels == IGNORE_INDEX) | (raw_labels == UNANNOTATED_TYPE)
    result[ignore_mask] = IGNORE_INDEX
    return result


def _map_fragment_charges(raw_charges: Tensor) -> Tensor:
    """Map raw fragment charges to ``[0, 1]`` targets for ``{1+, 2+}``.

    Codes are assumed to be in the known set; this is enforced once at the data
    boundary by :func:`validate_fragment_annotation_fields`.

    Parameters
    ----------
    raw_charges : Tensor
        Integer tensor of raw fragment charge values. ``255`` and ``-100`` are
        treated as unlabeled/ignored positions.

    Returns
    -------
    Tensor
        Charge targets in ``[0, 1]`` with unlabeled entries set to ``-100``.
    """
    result = torch.full(
        raw_charges.shape,
        fill_value=IGNORE_INDEX,
        dtype=torch.long,
        device=raw_charges.device,
    )
    result[raw_charges == 1] = 0
    result[raw_charges == 2] = 1

    ignore_mask = (raw_charges == IGNORE_INDEX) | (raw_charges == UNANNOTATED_TYPE)
    result[ignore_mask] = IGNORE_INDEX
    return result


def build_fragment_annotation_targets(
    raw_types: Tensor,
    raw_charges: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build factorized ion-family and charge targets from raw annotations.

    Inputs are assumed validated at the data boundary by
    :func:`validate_fragment_annotation_fields` (known codes, matching padding
    masks), so this routine performs no device-to-host synchronization.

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
        If the tensor shapes differ.
    """
    if raw_types.shape != raw_charges.shape:
        raise ValueError(
            f"raw_types and raw_charges must have the same shape, got {raw_types.shape} and {raw_charges.shape}"
        )

    ion_targets = _map_fragment_types(raw_types)
    charge_targets = _map_fragment_charges(raw_charges)
    labeled_mask = (ion_targets != IGNORE_INDEX) & (charge_targets != IGNORE_INDEX)

    ion_targets = torch.where(labeled_mask, ion_targets, torch.full_like(ion_targets, IGNORE_INDEX))
    charge_targets = torch.where(labeled_mask, charge_targets, torch.full_like(charge_targets, IGNORE_INDEX))
    open_set_mask = raw_types == UNANNOTATED_TYPE

    return ion_targets, charge_targets, labeled_mask, open_set_mask


class FragmentAnnotationHead(nn.Module):
    """Predict per-peak ion family, charge, and open-set support.

    Parameters
    ----------
    dim_model : int
        Input embedding dimensionality.
    open_set_margin : float
        Margin added inside the spectrum-local open-set ranking loss.
    retrieval_enabled : bool, default False
        Keyword-only. Enables the retrieval objective branch in ``forward``;
        when False, retrieval inputs are ignored.
    retrieval_temperature : float, default 1.0
        Keyword-only. Temperature dividing the combined retrieval group scores.
    retrieval_prior_scale : float, default 1.0
        Keyword-only. Scale applied to the fragment annotation prior before it
        is added to the content scores in the retrieval branch.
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

    def forward(
        self,
        peak_embeddings: Tensor,
        raw_types: Tensor,
        raw_charges: Tensor,
        *,
        retrieval_inputs: tuple[FragmentRetrievalInputs, ...] = (),
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Compute factorized fragment-annotation losses.

        Parameters
        ----------
        peak_embeddings : Tensor
            Encoder peak embeddings of shape ``(B, P, D)``.
        raw_types : Tensor
            Raw fragment type codes of shape ``(B, P)``.
        raw_charges : Tensor
            Raw fragment charge codes of shape ``(B, P)``.
        retrieval_inputs : tuple[FragmentRetrievalInputs, ...]
            Direction-specific inputs for fragment-retrieval auxiliary losses.

        Returns
        -------
        tuple[dict[str, Tensor], dict[str, Tensor]]
            Scalar losses keyed as ``fragment_ion``, ``fragment_charge``, and
            ``fragment_open_set`` (plus ``fragment_retrieval`` when enabled), and
            a dict of per-step diagnostics (un-prefixed keys).
        """
        features = self.trunk(peak_embeddings)
        ion_logits = self.ion_head(features)
        charge_logits = self.charge_head(features)
        open_set_logits = self.open_set_head(features).squeeze(-1)

        ion_targets, charge_targets, labeled_mask, open_set_mask = build_fragment_annotation_targets(
            raw_types,
            raw_charges,
        )
        lab_max, unl_max = torch.stack([labeled_mask.sum(dim=1).max(), open_set_mask.sum(dim=1).max()]).tolist()

        losses = {
            "fragment_ion": self._masked_cross_entropy(ion_logits, ion_targets),
            "fragment_charge": self._masked_cross_entropy(charge_logits, charge_targets),
            "fragment_open_set": self._open_set_ranking_loss(
                open_set_logits, labeled_mask, open_set_mask, lab_max, unl_max
            ),
        }
        retrieval_losses = {}
        if self.retrieval_enabled and retrieval_inputs:
            retrieval_sizes = self._retrieval_sizes(retrieval_inputs[0], raw_types, raw_charges)
            retrieval_losses = {
                inputs.decode_direction: self._fragment_retrieval_loss(
                    ion_logits=ion_logits,
                    charge_logits=charge_logits,
                    raw_types=raw_types,
                    raw_charges=raw_charges,
                    retrieval_inputs=inputs,
                    retrieval_sizes=retrieval_sizes,
                )
                for inputs in retrieval_inputs
            }
            losses["fragment_retrieval"] = torch.stack(tuple(retrieval_losses.values())).mean()
        metrics = self._compute_metrics(
            ion_logits,
            charge_logits,
            open_set_logits,
            ion_targets,
            charge_targets,
            labeled_mask,
            open_set_mask,
            lab_max,
            unl_max,
        )
        metrics.update({f"retrieval_{direction}": loss for direction, loss in retrieval_losses.items()})
        return losses, metrics

    @staticmethod
    def _zero_like(*tensors: Tensor) -> Tensor:
        """Return a scalar zero with gradient connectivity to the provided tensors."""
        total = tensors[0].sum() * 0.0
        for tensor in tensors[1:]:
            total = total + tensor.sum() * 0.0
        return total

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
        """Mean of ``values`` over ``True`` positions of ``mask`` without a host sync.

        Equivalent to ``values[mask].mean()`` when ``mask`` has at least one
        ``True`` entry, and returns ``0`` (rather than ``NaN``) on an empty mask.
        ``values`` must be finite where ``mask`` is ``True`` (the ``values * weight``
        product would otherwise turn a masked-out infinity into ``NaN``).
        """
        weight = mask.to(values.dtype)
        return (values * weight).sum() / weight.sum().clamp_min(1)

    def _masked_cross_entropy(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Cross-entropy over labeled peaks, computed without a host sync.

        Uses ``reduction="sum"`` divided by the labeled count rather than
        ``reduction="mean"`` guarded by ``(targets != IGNORE_INDEX).any()``. The
        two are arithmetically identical when at least one peak is labeled, and on
        an all-ignored batch the summed loss is ``0`` (not ``NaN``), so dividing by
        ``count.clamp_min(1)`` returns ``0`` with intact gradient connectivity.
        """
        flat_targets = targets.reshape(-1)
        ce_sum = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            flat_targets,
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        count = (flat_targets != IGNORE_INDEX).sum()
        return ce_sum / count.clamp_min(1)

    def _open_set_ranking_loss(
        self,
        open_set_logits: Tensor,
        labeled_mask: Tensor,
        open_set_mask: Tensor,
        lab_max: int,
        unl_max: int,
    ) -> Tensor:
        """Rank labeled peaks above unlabeled peaks within each spectrum.

        For every (labeled, unlabeled) peak pair *inside the same spectrum*, apply
        ``softplus(margin + neg_score - pos_score)`` to the support scores in
        ``open_set_logits``; minimizing it drives each labeled peak's score above each
        unlabeled peak's. Pairs never cross the batch dimension, so the head learns a
        spectrum-local ordering rather than a globally calibrated threshold. This is a
        ranking objective, not a binary annotated/noise classifier.

        ``lab_max`` and ``unl_max`` are the maximum per-spectrum labeled and
        open-set candidate counts, supplied by the caller's single coalesced host
        read so this method performs no device-to-host synchronization.
        """
        if lab_max == 0 or unl_max == 0:
            return self._zero_like(open_set_logits)

        lab_idx, lab_valid = self._compact_candidate_indices(labeled_mask, lab_max)
        unl_idx, unl_valid = self._compact_candidate_indices(open_set_mask, unl_max)

        pos_scores = open_set_logits.gather(1, lab_idx)
        neg_scores = open_set_logits.gather(1, unl_idx)

        pairwise = F.softplus(self.open_set_margin + neg_scores.unsqueeze(1) - pos_scores.unsqueeze(2))

        valid_pairs = lab_valid.unsqueeze(2) & unl_valid.unsqueeze(1)
        n_valid = valid_pairs.sum(dim=(1, 2)).float()
        has_pairs = n_valid > 0

        spectrum_means = (pairwise * valid_pairs).sum(dim=(1, 2)) / n_valid.clamp_min(1)
        return (spectrum_means * has_pairs).sum() / has_pairs.sum().clamp_min(1)

    @staticmethod
    def _compact_candidate_indices(candidate_mask: Tensor, max_candidates: int) -> tuple[Tensor, Tensor]:
        """Pack per-spectrum candidate peaks into a dense left-aligned index tensor.

        ``max_candidates`` is the dense width, read on the host once by the caller;
        passing it in keeps this routine free of the ``.item()``/``.any()`` syncs.
        """
        if candidate_mask.ndim != 2:
            raise ValueError(f"candidate_mask must be 2D, got shape {tuple(candidate_mask.shape)}")

        candidate_order = torch.argsort(candidate_mask.to(dtype=torch.int64), dim=1, descending=True, stable=True)
        candidate_idx = candidate_order[:, :max_candidates]
        candidate_valid = candidate_mask.gather(1, candidate_idx)
        return candidate_idx, candidate_valid

    @staticmethod
    def _is_nterm_type(raw_types: Tensor) -> Tensor:
        """Return a boolean mask for N-terminal ion families ``{a,b,c}``."""
        return torch.isin(raw_types, torch.tensor(sorted(N_TERM_RAW_TYPES), device=raw_types.device))

    @staticmethod
    def _is_cterm_type(raw_types: Tensor) -> Tensor:
        """Return a boolean mask for C-terminal ion families ``{x,y,z}``."""
        return torch.isin(raw_types, torch.tensor(sorted(C_TERM_RAW_TYPES), device=raw_types.device))

    def _compute_metrics(  # noqa: PLR0913
        self,
        ion_logits: Tensor,
        charge_logits: Tensor,
        open_set_logits: Tensor,
        ion_targets: Tensor,
        charge_targets: Tensor,
        labeled_mask: Tensor,
        open_set_mask: Tensor,
        lab_max: int,
        unl_max: int,
    ) -> dict[str, Tensor]:
        """Compute training diagnostics on labeled and unlabeled peaks.

        Branches are gated on the host-side ``lab_max``/``unl_max`` counts (so the
        emitted key set matches the legacy ``.any()`` guards) and the values use
        masked means, so no further device-to-host synchronization is performed here.
        """
        metrics: dict[str, Tensor] = {}

        if lab_max > 0:
            ion_pred = ion_logits.argmax(dim=-1)
            charge_pred = charge_logits.argmax(dim=-1)
            metrics["ion_accuracy"] = self._masked_mean((ion_pred == ion_targets).float(), labeled_mask)
            metrics["charge_accuracy"] = self._masked_mean((charge_pred == charge_targets).float(), labeled_mask)

        if lab_max > 0 and unl_max > 0:
            metrics["open_set_support_gap"] = self._masked_mean(open_set_logits, labeled_mask) - self._masked_mean(
                open_set_logits, open_set_mask
            )

        return metrics

    def _retrieval_sizes(
        self,
        retrieval_inputs: FragmentRetrievalInputs,
        raw_types: Tensor,
        raw_charges: Tensor,
    ) -> tuple[int, int]:
        """Read compact retrieval widths from the device once for all decoders."""
        raw_numbers = retrieval_inputs.fragment_numbers
        _, peak_mask, _ = self._retrieval_peak_inputs(retrieval_inputs)
        residue_counts = self._retrieval_residue_counts(retrieval_inputs)
        annotated_peak_mask = self._annotated_peak_mask(peak_mask, raw_types, raw_charges, raw_numbers)
        sizes = torch.stack(
            [
                (residue_counts - 1).clamp_min(0).max().long(),
                annotated_peak_mask.sum(dim=1).max().long(),
            ]
        ).tolist()
        return int(sizes[0]), int(sizes[1])

    def _fragment_retrieval_loss(  # noqa: PLR0913
        self,
        *,
        ion_logits: Tensor,
        charge_logits: Tensor,
        raw_types: Tensor,
        raw_charges: Tensor,
        retrieval_inputs: FragmentRetrievalInputs,
        retrieval_sizes: tuple[int, int],
    ) -> Tensor:
        """Compute grouped bag-of-positives retrieval loss from real cross-attention scores."""
        raw_numbers = retrieval_inputs.fragment_numbers
        cross_tgt = retrieval_inputs.cross_tgt
        peak_memory, peak_mask, peak_mz = self._retrieval_peak_inputs(retrieval_inputs)
        self._validate_retrieval_alignment(peak_memory, raw_types, raw_charges, raw_numbers)

        q, k = self._project_retrieval_qk(retrieval_inputs, peak_memory, peak_mz)
        prior_scores = self._build_group_priors(ion_logits, charge_logits)
        residue_counts = self._retrieval_residue_counts(retrieval_inputs)
        annotated_peak_mask = self._annotated_peak_mask(peak_mask, raw_types, raw_charges, raw_numbers)

        max_cleavage_steps, max_candidates = retrieval_sizes
        if max_cleavage_steps == 0 or max_candidates == 0:
            return self._zero_like(cross_tgt, peak_memory)

        candidate_idx, candidate_valid = self._compact_candidate_indices(annotated_peak_mask, max_candidates)
        q_spec, k_spec = self._gather_retrieval_qk(
            q, k, candidate_idx, max_cleavage_steps, retrieval_inputs.decoder_layer
        )
        prior_spec, cand_types, cand_charges, cand_numbers = self._gather_retrieval_candidates(
            raw_types, raw_charges, raw_numbers, prior_scores, candidate_idx
        )

        group_scores = self._retrieval_group_scores(
            q_spec, k_spec, prior_spec, candidate_valid, retrieval_inputs.decoder_layer
        )
        positive_masks, supervised = self._retrieval_positive_masks(
            cand_types,
            cand_charges,
            cand_numbers,
            residue_counts,
            max_cleavage_steps,
            retrieval_inputs.decode_direction,
        )
        return self._bag_of_positives_loss(group_scores, positive_masks, supervised)

    @staticmethod
    def _retrieval_peak_inputs(retrieval_inputs: FragmentRetrievalInputs) -> tuple[Tensor, Tensor, Tensor]:
        """Slice decoder memory inputs down to real peak positions."""
        peak_start = retrieval_inputs.peak_token_start_idx
        return (
            retrieval_inputs.memory[:, peak_start:],
            retrieval_inputs.memory_padding_mask[:, peak_start:],
            retrieval_inputs.encoder_mz[:, peak_start:],
        )

    @staticmethod
    def _validate_retrieval_alignment(
        peak_memory: Tensor,
        raw_types: Tensor,
        raw_charges: Tensor,
        raw_numbers: Tensor,
    ) -> None:
        """Validate that per-peak annotations align with real-peak decoder memory."""
        peak_shape = peak_memory.shape[:2]
        if peak_shape != raw_types.shape or peak_shape != raw_charges.shape or peak_shape != raw_numbers.shape:
            raise ValueError(
                "Fragment retrieval expects real-peak annotations aligned with decoder memory, "
                f"got peak_memory {tuple(peak_memory.shape)}, raw_types {tuple(raw_types.shape)}, "
                f"raw_charges {tuple(raw_charges.shape)}, and raw_numbers {tuple(raw_numbers.shape)}."
            )

    @staticmethod
    def _project_retrieval_qk(
        retrieval_inputs: FragmentRetrievalInputs,
        peak_memory: Tensor,
        peak_mz: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project decoder queries and peak keys, then apply retrieval RoPE geometry."""
        cross_tgt = retrieval_inputs.cross_tgt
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
            return apply_rope_split(q, k, rope_q, rope_q_neg, rope_k_pos=rope_k)
        if layer.cross_attn_geometry_mode == "multislope":
            rope_k_charge2 = retrieval_inputs.mass_basis(2.0 * peak_mz)
            head_group_ids = cast("Tensor", layer.cross_attn_head_group_ids)
            return apply_multislope_cross_attn_rope(
                q,
                k,
                rope_q,
                rope_q_neg,
                rope_k,
                rope_k_charge2,
                head_group_ids,
            )
        raise ValueError(f"Unknown cross-attention geometry mode: {layer.cross_attn_geometry_mode}")

    @staticmethod
    def _retrieval_residue_counts(retrieval_inputs: FragmentRetrievalInputs) -> Tensor:
        """Count non-special peptide tokens for each spectrum."""
        return (
            (retrieval_inputs.gt_tokens != retrieval_inputs.padding_idx)
            & (retrieval_inputs.gt_tokens != retrieval_inputs.cls_idx)
            & (retrieval_inputs.gt_tokens != retrieval_inputs.eos_idx)
        ).sum(dim=1)

    @staticmethod
    def _annotated_peak_mask(peak_mask: Tensor, raw_types: Tensor, raw_charges: Tensor, raw_numbers: Tensor) -> Tensor:
        """Return real peaks with complete fragment type, charge, and number annotations."""
        return (
            ~peak_mask
            & (raw_types != IGNORE_INDEX)
            & (raw_charges != IGNORE_INDEX)
            & (raw_numbers != IGNORE_INDEX)
            & (raw_types != UNANNOTATED_TYPE)
            & (raw_charges != UNANNOTATED_TYPE)
            & (raw_numbers != UNANNOTATED_TYPE)
        )

    @staticmethod
    def _gather_retrieval_qk(
        q: Tensor,
        k: Tensor,
        candidate_idx: Tensor,
        max_cleavage_steps: int,
        layer: nn.Module,
    ) -> tuple[Tensor, Tensor]:
        """Gather supervised decoder queries and candidate peak keys."""
        q_spec = q[:, 2 : 2 + max_cleavage_steps]
        k_spec = k.gather(
            1,
            candidate_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, layer.n_head, layer.head_dim),
        )
        return q_spec, k_spec

    @staticmethod
    def _gather_retrieval_candidates(
        raw_types: Tensor,
        raw_charges: Tensor,
        raw_numbers: Tensor,
        prior_scores: Tensor,
        candidate_idx: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Gather per-candidate priors and raw annotations."""
        prior_spec = prior_scores.gather(
            1,
            candidate_idx.unsqueeze(-1).expand(-1, -1, prior_scores.shape[-1]),
        )
        cand_types = raw_types.gather(1, candidate_idx)
        cand_charges = raw_charges.gather(1, candidate_idx)
        cand_numbers = raw_numbers.gather(1, candidate_idx)
        return prior_spec, cand_types, cand_charges, cand_numbers

    def _retrieval_group_scores(
        self,
        q_spec: Tensor,
        k_spec: Tensor,
        prior_spec: Tensor,
        candidate_valid: Tensor,
        layer: nn.Module,
    ) -> Tensor:
        """Combine grouped content scores with fragment annotation priors."""
        head_scores = torch.einsum("bqhd,bahd->bqah", q_spec, k_spec) / (cast("int", layer.head_dim) ** 0.5)
        group_head_mask = cast("Tensor", layer.retrieval_group_head_mask)
        content_scores = aggregate_grouped_head_scores(head_scores, group_head_mask)
        group_scores = (
            content_scores + self.retrieval_prior_scale * prior_spec[:, None, :, :]
        ) / self.retrieval_temperature
        return group_scores.masked_fill(~candidate_valid[:, None, :, None], float("-inf"))

    def _retrieval_positive_masks(  # noqa: PLR0913
        self,
        cand_types: Tensor,
        cand_charges: Tensor,
        cand_numbers: Tensor,
        residue_counts: Tensor,
        max_cleavage_steps: int,
        decode_direction: DecodeDirection = "n_to_c",
    ) -> tuple[Tensor, Tensor]:
        """Build per-query positive candidate masks for each retrieval group."""
        decode_direction = validate_decode_direction(decode_direction)
        cleavage_steps = torch.arange(
            1,
            max_cleavage_steps + 1,
            device=cand_numbers.device,
            dtype=cand_numbers.dtype,
        ).view(1, max_cleavage_steps, 1)
        valid_queries = cleavage_steps.squeeze(-1) <= (residue_counts - 1).unsqueeze(1)
        complement_steps = residue_counts.view(-1, 1, 1) - cleavage_steps
        nterm_numbers = cleavage_steps if decode_direction == "n_to_c" else complement_steps
        cterm_numbers = complement_steps if decode_direction == "n_to_c" else cleavage_steps
        nterm_mask = self._is_nterm_type(cand_types)
        cterm_mask = self._is_cterm_type(cand_types)
        positive_masks = torch.stack(
            (
                (cand_numbers[:, None, :] == nterm_numbers) & nterm_mask[:, None, :] & (cand_charges[:, None, :] == 1),
                (cand_numbers[:, None, :] == nterm_numbers) & nterm_mask[:, None, :] & (cand_charges[:, None, :] == 2),
                (cand_numbers[:, None, :] == cterm_numbers) & cterm_mask[:, None, :] & (cand_charges[:, None, :] == 1),
                (cand_numbers[:, None, :] == cterm_numbers) & cterm_mask[:, None, :] & (cand_charges[:, None, :] == 2),
            ),
            dim=-1,
        )
        supervised = positive_masks.any(dim=2) & valid_queries.unsqueeze(-1)
        return positive_masks, supervised

    @staticmethod
    def _bag_of_positives_loss(group_scores: Tensor, positive_masks: Tensor, supervised: Tensor) -> Tensor:
        """Reduce grouped bag-of-positives retrieval scores to a scalar loss."""
        positive_scores = group_scores.masked_fill(~positive_masks, float("-inf"))
        supervised_scores = supervised.unsqueeze(2)
        safe_positive_scores = torch.where(supervised_scores, positive_scores, torch.zeros_like(positive_scores))
        safe_group_scores = torch.where(supervised_scores, group_scores, torch.zeros_like(group_scores))
        pos_logsumexp = torch.logsumexp(safe_positive_scores, dim=2)
        denom_logsumexp = torch.logsumexp(safe_group_scores, dim=2)
        per_query_loss = denom_logsumexp - pos_logsumexp
        weights = supervised.to(per_query_loss.dtype)
        return (per_query_loss * weights).sum() / weights.sum().clamp_min(1)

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
