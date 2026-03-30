"""Distributed multi-positive SigLIP-style sigmoid contrastive loss.

Positive pairs are averaged per row so duplicate peptide matches do not
scale the positive signal. Negative pairs are summed per row, matching
the original SigLIP treatment of in-batch negatives.
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.autograd import Function


class _AllGatherWithGrad(Function):
    """all_gather that propagates gradients back to every rank.

    On the forward pass each rank contributes its local tensor; the
    output is the concatenation across all ranks. On the backward pass
    every rank receives gradient for the *full* gathered tensor (because
    every rank's loss touches every gathered embedding). We all_reduce
    the full gradient so each rank accumulates contributions from all
    other ranks' losses, then slice out the local chunk.
    """

    @staticmethod
    def forward(ctx: "torch.autograd.function.FunctionCtx", tensor: Tensor) -> Tensor:
        world_size = dist.get_world_size()
        gathered = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor)
        ctx.rank = dist.get_rank()
        ctx.batch_size = tensor.shape[0]
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx: "torch.autograd.function.FunctionCtx", grad_output: Tensor) -> Tensor:
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM)
        start = ctx.rank * ctx.batch_size
        return grad_output[start : start + ctx.batch_size]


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
    return _AllGatherWithGrad.apply(tensor)


def pad_to_fixed_length(tokens: Tensor, max_length: int) -> Tensor:
    """Right-pad token tensor to a fixed sequence length.

    Parameters
    ----------
    tokens : Tensor
        Token indices of shape ``(B, L)`` where ``L <= max_length``.
    max_length : int
        Target sequence length.

    Returns
    -------
    Tensor
        Padded tensor of shape ``(B, max_length)``.
    """
    pad_amount = max_length - tokens.shape[1]
    if pad_amount > 0:
        return F.pad(tokens, (0, pad_amount), value=0)
    return tokens[:, :max_length]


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
        Fixed token sequence length for cross-rank gathering. Sequences
        shorter than this are zero-padded; longer are truncated.
    logit_bias_init : float
        Initial value for the learned logit bias.
    use_projection : bool
        If True (default), project embeddings to ``proj_dim`` before
        computing cosine similarity.  If False, L2-normalize the raw
        ``dim_model``-dimensional embeddings directly (ContraNovo-style).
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
        nan = torch.tensor(float("nan"))
        self.mean_positive_cosine = nan.clone()
        self.mean_positives_per_row = nan.clone()
        self.frac_multi_positive_rows = nan.clone()
        self.pos_logit_mean = nan.clone()
        self.neg_logit_mean = nan.clone()

    def forward(
        self,
        spectrum_embed: Tensor,
        peptide_embed: Tensor,
        gt_tokens: Tensor,
        charge: Tensor,
    ) -> Tensor:
        """Compute the distributed SigLIP contrastive loss.

        Parameters
        ----------
        spectrum_embed : Tensor
            Local spectrum representations of shape ``(B, D)``.
        peptide_embed : Tensor
            Local peptide representations of shape ``(B, D)``.
        gt_tokens : Tensor
            Local ground-truth token indices of shape ``(B, L)``.
            Padded to ``max_length`` before cross-rank gathering.
        charge : Tensor
            Local charge states of shape ``(B,)``, integer-valued.

        Returns
        -------
        Tensor
            Scalar loss.
        """
        if self.use_projection:
            s = F.normalize(self.spectrum_proj(spectrum_embed), dim=-1)
            p = F.normalize(self.peptide_proj(peptide_embed), dim=-1)
        else:
            s = F.normalize(spectrum_embed, dim=-1)
            p = F.normalize(peptide_embed, dim=-1)

        p_all = all_gather_with_grad(p)

        tokens_fixed = pad_to_fixed_length(gt_tokens, self.max_length)
        tokens_all = all_gather_no_grad(tokens_fixed)
        charge_all = all_gather_no_grad(charge.long())

        cos_sim = s @ p_all.T
        scale = self.logit_scale.exp().clamp(max=100.0)
        z = scale * cos_sim + self.logit_bias

        pos = build_positive_mask(tokens_fixed, charge.long(), tokens_all, charge_all)
        pos_float = pos.float()
        neg_float = (~pos).float()

        pos_counts = pos.sum(dim=1)
        n_pos = pos_counts.clamp(min=1).to(z.dtype)
        loss_pos = (F.softplus(-z) * pos_float).sum(dim=1) / n_pos
        loss_neg = (F.softplus(z) * neg_float).sum(dim=1)
        loss = (loss_pos + loss_neg).mean()

        with torch.no_grad():
            pos_total = pos_float.sum().clamp(min=1.0)
            neg_total = neg_float.sum().clamp(min=1.0)
            self.mean_positive_cosine = (cos_sim * pos_float).sum() / pos_total
            self.mean_positives_per_row = pos_counts.float().mean()
            self.frac_multi_positive_rows = (pos_counts > 1).float().mean()
            self.pos_logit_mean = (z * pos_float).sum() / pos_total
            self.neg_logit_mean = (z * neg_float).sum() / neg_total

        return loss
