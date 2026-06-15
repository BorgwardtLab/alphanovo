"""Pooling modules for sequence-level contrastive embeddings."""

import torch
from torch import Tensor, nn


class MaskedMeanPooler(nn.Module):
    """Mean-pool valid sequence embeddings into one vector.

    Parameters
    ----------
    x : Tensor
        Sequence embeddings of shape ``(B, L, D)``.
    pad_mask : Tensor
        Boolean mask of shape ``(B, L)`` with ``True`` at padded positions.

    Returns
    -------
    tuple[Tensor, dict[str, Tensor]]
        Pooled embeddings of shape ``(B, D)`` and an empty metrics dict (mean
        pooling exposes no attention diagnostics).
    """

    def forward(self, x: Tensor, pad_mask: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Pool non-masked positions by arithmetic mean."""
        valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
        summed = (x * valid).sum(dim=1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return summed / denom, {}


class QueryPooler(nn.Module):
    """Pool sequence embeddings with a learned query vector.

    Parameters
    ----------
    dim_model : int
        Embedding dimensionality of the sequence tokens.
    """

    def __init__(self, dim_model: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim_model))

    def forward(self, x: Tensor, pad_mask: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Pool non-masked positions with learned-query attention.

        Parameters
        ----------
        x : Tensor
            Sequence embeddings of shape ``(B, L, D)``.
        pad_mask : Tensor
            Boolean mask of shape ``(B, L)`` with ``True`` at padded positions.

        Returns
        -------
        tuple[Tensor, dict[str, Tensor]]
            Pooled embeddings of shape ``(B, D)`` and a metrics dict with the
            mean attention ``entropy`` and ``max_weight``.

        Raises
        ------
        ValueError
            If any row is fully masked.
        """
        if pad_mask.all(dim=1).any():
            raise ValueError("QueryPooler received a fully masked sequence")

        scores = x @ self.query
        scores = scores.masked_fill(pad_mask, float("-inf"))
        attn = torch.softmax(scores, dim=1)

        with torch.no_grad():
            attn_safe = attn.clamp_min(torch.finfo(attn.dtype).tiny)
            metrics = {
                "entropy": -(attn * attn_safe.log()).sum(dim=1).mean(),
                "max_weight": attn.max(dim=1).values.mean(),
            }

        pooled = (attn.unsqueeze(-1) * x).sum(dim=1)
        return pooled, metrics
