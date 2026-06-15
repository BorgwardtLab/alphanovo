"""Distributed multi-positive SigLIP-style sigmoid contrastive loss.

Positive pairs are exact token-sequence and charge-state matches. Positive
terms are averaged per row so duplicate peptide matches do not scale the
positive signal; negative terms are summed per row, matching the original
SigLIP treatment of in-batch negatives.

Optional peptide corruptions add extra peptide columns to the contrastive table.
They are treated as negatives unless their token sequence and charge match the
row's ground-truth peptide, in which case they are filtered out as accidental
false negatives rather than counted as either positives or negatives.
"""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.distributed.nn.functional import all_gather as all_gather_autograd


def all_gather_with_grad(tensor: Tensor) -> Tensor:
    """Gather tensors across ranks with gradient support.

    Falls back to a no-op when not running in distributed mode.

    Parameters
    ----------
    tensor : Tensor
        Local tensor of shape ``(B, ...)``.

    Returns
    -------
    Tensor
        Concatenated tensor of shape ``(B * world_size, ...)``.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    return torch.cat(all_gather_autograd(tensor), dim=0)


def all_gather_no_grad(tensor: Tensor) -> Tensor:
    """Gather tensors across ranks without gradients.

    Parameters
    ----------
    tensor : Tensor
        Local tensor of shape ``(B, ...)``. Must have the same shape
        on every rank.

    Returns
    -------
    Tensor
        Concatenated tensor of shape ``(B * world_size, ...)``.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return torch.cat(gathered, dim=0)


def build_positive_mask(
    local_tokens: Tensor,
    local_charge: Tensor,
    all_tokens: Tensor,
    all_charge: Tensor,
) -> Tensor:
    """Build a positive-pair mask from token sequences and charge states.

    Parameters
    ----------
    local_tokens : Tensor
        Token indices on this rank, shape ``(B_local, L)``.
    local_charge : Tensor
        Charge states on this rank, shape ``(B_local,)``.
    all_tokens : Tensor
        Token indices gathered from all ranks, shape ``(B_global, L)``.
    all_charge : Tensor
        Charge states gathered from all ranks, shape ``(B_global,)``.

    Returns
    -------
    Tensor
        Boolean mask of shape ``(B_local, B_global)``, True where
        sequence AND charge match.
    """
    tokens_match = (local_tokens.unsqueeze(1) == all_tokens.unsqueeze(0)).all(dim=-1)
    charge_match = local_charge.unsqueeze(1) == all_charge.unsqueeze(0)
    return tokens_match & charge_match


def build_contrastive_pair_masks(
    local_tokens: Tensor,
    local_charge: Tensor,
    all_tokens: Tensor,
    all_charge: Tensor,
    all_is_true_peptide: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build positive and filtered false-negative masks.

    Parameters
    ----------
    local_tokens : Tensor
        Ground-truth token indices on this rank, shape ``(B_local, L)``.
    local_charge : Tensor
        Charge states on this rank, shape ``(B_local,)``.
    all_tokens : Tensor
        Peptide-column token indices gathered from all ranks, shape
        ``(N_global, L)``.
    all_charge : Tensor
        Peptide-column charge states gathered from all ranks, shape
        ``(N_global,)``.
    all_is_true_peptide : Tensor
        Boolean mask of shape ``(N_global,)``. True marks original
        ground-truth peptide columns; False marks corrupted columns.

    Returns
    -------
    tuple of Tensor
        Positive mask and filtered-corruption mask, each of shape
        ``(B_local, N_global)``.
    """
    token_charge_match = build_positive_mask(local_tokens, local_charge, all_tokens, all_charge)
    true_column = all_is_true_peptide.bool().unsqueeze(0)
    pos = token_charge_match & true_column
    filtered_corrupt = token_charge_match & ~true_column
    return pos, filtered_corrupt


@dataclass(frozen=True)
class ContrastiveCorruptionBatch:
    """Corrupted peptide columns for contrastive negatives.

    Attributes
    ----------
    peptide_embed : Tensor
        Encoded corrupted peptide representations. Shape is either
        ``(B, k, D)`` or flattened ``(B * k, D)``.
    tokens : Tensor
        Corrupted peptide token ids. Shape is either ``(B, k, L)`` or
        flattened ``(B * k, L)``.
    changed : Tensor or None
        Optional ``(B, k)`` mask indicating corruptions that differ from the
        source peptide.
    fallback : Tensor or None
        Optional ``(B, k)`` mask indicating corruptions produced by a fallback
        corruption type after the requested type left a row unchanged.
    """

    peptide_embed: Tensor
    tokens: Tensor
    changed: Tensor | None = None
    fallback: Tensor | None = None


@dataclass(frozen=True)
class _PreparedCorruptions:
    peptide_embed: Tensor
    tokens: Tensor
    changed: Tensor | None
    fallback: Tensor | None
    k: int


@dataclass(frozen=True)
class _LocalColumns:
    tokens: Tensor
    charge: Tensor
    is_true: Tensor


@dataclass(frozen=True)
class _DiagnosticInputs:
    cos_sim: Tensor
    logits: Tensor
    neg_loss_terms: Tensor
    pos: Tensor
    neg: Tensor
    regular_neg: Tensor
    corrupted_neg: Tensor
    filtered_corrupt: Tensor
    pos_counts: Tensor
    column_is_corrupted: Tensor
    corruptions: _PreparedCorruptions | None


class ContrastiveLoss(nn.Module):
    """Distributed multi-positive SigLIP-style sigmoid contrastive loss.

    Projects spectrum and peptide embeddings into a shared space and
    computes a pairwise sigmoid loss. Positive pairs are identified by
    exact token-sequence + charge-state match across all ranks. Positive
    terms are averaged within each row, while negative terms are summed
    as in the original SigLIP objective.

    Parameters
    ----------
    dim_model : int
        Input embedding dimensionality.
    proj_dim : int
        Projection dimensionality for the shared space.  Ignored when
        ``use_projection`` is False.
    max_length : int
        Expected token sequence length for cross-rank gathering. Callers
        should pad or truncate token labels to this length before invoking
        the loss in distributed training.
    logit_bias_init : float
        Initial value for the learned logit bias.
    use_projection : bool
        If True (default), project embeddings to ``proj_dim`` before
        computing cosine similarity. If False, L2-normalize the raw
        ``dim_model``-dimensional embeddings directly.
    """

    def __init__(
        self,
        dim_model: int,
        proj_dim: int = 128,
        max_length: int = 100,
        logit_bias_init: float = -2.71,
        *,
        use_projection: bool = True,
    ) -> None:
        super().__init__()
        self.use_projection = use_projection
        if use_projection:
            self.spectrum_proj = nn.Linear(dim_model, proj_dim)
            self.peptide_proj = nn.Linear(dim_model, proj_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor([logit_bias_init]))
        self.max_length = max_length

    def forward(
        self,
        spectrum_embed: Tensor,
        peptide_embed: Tensor,
        gt_tokens: Tensor,
        charge: Tensor,
        corruptions: ContrastiveCorruptionBatch | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute the distributed SigLIP contrastive loss.

        Parameters
        ----------
        spectrum_embed : Tensor
            Local spectrum representations of shape ``(B, D)``.
        peptide_embed : Tensor
            Local peptide representations of shape ``(B, D)``.
        gt_tokens : Tensor
            Local ground-truth token indices of shape ``(B, L)``. In
            distributed training, callers must provide the same ``L`` on
            every rank, normally ``max_length``.
        charge : Tensor
            Local charge states of shape ``(B,)``, integer-valued.
        corruptions : ContrastiveCorruptionBatch, optional
            Local corrupted peptide embeddings, token indices, and generation
            diagnostics. Corrupted columns are appended to the peptide table as
            negatives, except accidental token+charge matches to a ground-truth
            row are filtered as false negatives.

        Returns
        -------
        tuple[Tensor, dict[str, Tensor]]
            Scalar loss and a dict of per-step diagnostics (un-prefixed keys).
        """
        prepared_corruptions = self._prepare_corruptions(corruptions, peptide_embed.shape[0])
        s, p_local = self._project_local_embeddings(spectrum_embed, peptide_embed, prepared_corruptions)
        p_all = all_gather_with_grad(p_local)

        self._validate_token_width(gt_tokens, "gt_tokens")
        local_columns = self._build_local_columns(gt_tokens, charge.long(), prepared_corruptions)
        tokens_all = all_gather_no_grad(local_columns.tokens)
        charge_all = all_gather_no_grad(local_columns.charge)
        column_is_true_all = all_gather_no_grad(local_columns.is_true).bool()

        cos_sim = s @ p_all.T
        z = self.logit_scale.exp().clamp(max=100.0) * cos_sim + self.logit_bias
        pos, filtered_corrupt = build_contrastive_pair_masks(
            gt_tokens,
            charge.long(),
            tokens_all,
            charge_all,
            column_is_true_all,
        )
        neg = ~pos & ~filtered_corrupt
        column_is_corrupted = ~column_is_true_all
        regular_neg = neg & column_is_true_all.unsqueeze(0)
        corrupted_neg = neg & column_is_corrupted.unsqueeze(0)

        pos_counts = pos.sum(dim=1)
        loss_pos = (F.softplus(-z) * pos.float()).sum(dim=1) / pos_counts.clamp(min=1).to(z.dtype)
        neg_loss_terms = F.softplus(z)
        loss_neg = (neg_loss_terms * neg.float()).sum(dim=1)
        loss = (loss_pos + loss_neg).mean()

        metrics = self._update_diagnostics(
            _DiagnosticInputs(
                cos_sim=cos_sim,
                logits=z,
                neg_loss_terms=neg_loss_terms,
                pos=pos,
                neg=neg,
                regular_neg=regular_neg,
                corrupted_neg=corrupted_neg,
                filtered_corrupt=filtered_corrupt,
                pos_counts=pos_counts,
                column_is_corrupted=column_is_corrupted,
                corruptions=prepared_corruptions,
            )
        )
        metrics["logit_scale"] = self.logit_scale.exp()
        metrics["logit_bias"] = self.logit_bias
        return loss, metrics

    def _validate_token_width(self, tokens: Tensor, name: str) -> None:
        """Validate token columns before distributed all-gather."""
        if tokens.dim() != 2:
            raise ValueError(f"{name} must be a 2D token tensor, got {tokens.dim()}D.")
        if dist.is_initialized() and dist.get_world_size() > 1 and tokens.shape[1] != self.max_length:
            raise ValueError(
                f"{name} must be padded to max_length={self.max_length} before distributed contrastive "
                f"gathering, got length {tokens.shape[1]}."
            )

    def _prepare_corruptions(
        self,
        corruptions: ContrastiveCorruptionBatch | None,
        batch_size: int,
    ) -> _PreparedCorruptions | None:
        """Flatten corrupted peptide tensors to local peptide-table columns."""
        if corruptions is None:
            return None

        peptide_embed = corruptions.peptide_embed
        tokens = corruptions.tokens
        if peptide_embed.dim() == 3:
            k = peptide_embed.shape[1]
            peptide_embed = peptide_embed.reshape(-1, peptide_embed.shape[-1])
        else:
            k = peptide_embed.shape[0] // batch_size
        if tokens.dim() == 3:
            tokens = tokens.reshape(-1, tokens.shape[-1])

        expected_corruptions = batch_size * k
        if peptide_embed.shape[0] != expected_corruptions:
            raise ValueError("corruption peptide embeddings are inconsistent with the local batch size")
        if tokens.shape[0] != expected_corruptions:
            raise ValueError("corruption tokens are inconsistent with the local batch size")

        return _PreparedCorruptions(
            peptide_embed=peptide_embed,
            tokens=tokens,
            changed=corruptions.changed,
            fallback=corruptions.fallback,
            k=k,
        )

    def _project_local_embeddings(
        self,
        spectrum_embed: Tensor,
        peptide_embed: Tensor,
        corruptions: _PreparedCorruptions | None,
    ) -> tuple[Tensor, Tensor]:
        """Project and normalize local spectrum and peptide embeddings."""
        if self.use_projection:
            s = F.normalize(self.spectrum_proj(spectrum_embed), dim=-1)
            p = F.normalize(self.peptide_proj(peptide_embed), dim=-1)
            if corruptions is None:
                return s, p
            p_corrupt = F.normalize(self.peptide_proj(corruptions.peptide_embed), dim=-1)
            return s, torch.cat([p, p_corrupt], dim=0)

        s = F.normalize(spectrum_embed, dim=-1)
        p = F.normalize(peptide_embed, dim=-1)
        if corruptions is None:
            return s, p
        p_corrupt = F.normalize(corruptions.peptide_embed, dim=-1)
        return s, torch.cat([p, p_corrupt], dim=0)

    def _build_local_columns(
        self,
        tokens_fixed: Tensor,
        charge: Tensor,
        corruptions: _PreparedCorruptions | None,
    ) -> _LocalColumns:
        """Build local peptide-column tokens, charges, and true-column mask."""
        if corruptions is None:
            return _LocalColumns(
                tokens=tokens_fixed,
                charge=charge,
                is_true=torch.ones(tokens_fixed.shape[0], dtype=torch.long, device=tokens_fixed.device),
            )

        self._validate_token_width(corruptions.tokens, "corruptions.tokens")
        return _LocalColumns(
            tokens=torch.cat([tokens_fixed, corruptions.tokens], dim=0),
            charge=torch.cat([charge, charge.repeat_interleave(corruptions.k)], dim=0),
            is_true=torch.cat(
                [
                    torch.ones(tokens_fixed.shape[0], dtype=torch.long, device=tokens_fixed.device),
                    torch.zeros(corruptions.tokens.shape[0], dtype=torch.long, device=tokens_fixed.device),
                ],
                dim=0,
            ),
        )

    def _update_diagnostics(self, inputs: _DiagnosticInputs) -> dict[str, Tensor]:
        """Compute scalar diagnostics from the current forward pass."""
        with torch.no_grad():
            pos_float = inputs.pos.float()
            neg_float = inputs.neg.float()
            regular_neg_float = inputs.regular_neg.float()
            corrupted_neg_float = inputs.corrupted_neg.float()
            metrics = {
                "pos_cosine": (inputs.cos_sim * pos_float).sum() / pos_float.sum().clamp(min=1.0),
                "mean_pos_per_row": inputs.pos_counts.float().mean(),
                "frac_multi_pos": (inputs.pos_counts > 1).float().mean(),
                "pos_logit_mean": (inputs.logits * pos_float).sum() / pos_float.sum().clamp(min=1.0),
                "neg_logit_mean": (inputs.logits * neg_float).sum() / neg_float.sum().clamp(min=1.0),
                "regular_neg_logit_mean": (inputs.logits * regular_neg_float).sum()
                / regular_neg_float.sum().clamp(min=1.0),
                "corrupted_neg_logit_mean": (inputs.logits * corrupted_neg_float).sum()
                / corrupted_neg_float.sum().clamp(min=1.0),
                "corrupted_neg_loss_mean": (inputs.neg_loss_terms * corrupted_neg_float).sum(dim=1).mean(),
            }
            metrics.update(self._update_corruption_diagnostics(inputs))
            return metrics

    def _update_corruption_diagnostics(self, inputs: _DiagnosticInputs) -> dict[str, Tensor]:
        """Compute corruption-specific diagnostics."""
        device = inputs.logits.device
        if inputs.corruptions is None:
            corruptions_used = torch.tensor(0.0, device=device)
            unchanged_fraction = torch.tensor(0.0, device=device)
            fallback_fraction = torch.tensor(0.0, device=device)
        else:
            corruptions_used = torch.tensor(float(inputs.corruptions.k), device=device)
            if inputs.corruptions.changed is None:
                unchanged_fraction = torch.tensor(0.0, device=device)
            else:
                unchanged_fraction = 1.0 - inputs.corruptions.changed.float().mean()
            if inputs.corruptions.fallback is None:
                fallback_fraction = torch.tensor(0.0, device=device)
            else:
                fallback_fraction = inputs.corruptions.fallback.float().mean()
        corrupted_pair_count = inputs.column_is_corrupted.float().sum().mul(inputs.logits.shape[0]).clamp(min=1.0)
        return {
            "corruptions_used": corruptions_used,
            "corruption_unchanged_fraction": unchanged_fraction,
            "corruption_fallback_fraction": fallback_fraction,
            "corruption_accidental_match_fraction": inputs.filtered_corrupt.float().sum() / corrupted_pair_count,
        }
