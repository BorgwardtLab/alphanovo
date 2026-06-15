"""Composition supervision heads and target builders.

Composition targets are token-count vectors: they represent the multiset of
non-special peptide tokens and intentionally ignore sequence order. Encoder
composition supervision predicts the full peptide multiset from pooled encoder
state, while decoder composition supervision predicts the remaining multiset at
each decoder prefix position.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class CompositionHead(nn.Module):
    """Predict peptide token-count vectors from hidden states.

    The output is a count vector over vocabulary tokens, not an ordered peptide
    sequence. Special-token dimensions can be masked out by the loss.

    Parameters
    ----------
    dim_model : int
        Input hidden-state dimensionality.
    vocab_size : int
        Number of output token-count dimensions.
    """

    def __init__(self, dim_model: int, vocab_size: int) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(dim_model, dim_model),
            nn.GELU(),
            nn.Linear(dim_model, vocab_size),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        """Predict token counts for each hidden state.

        Parameters
        ----------
        hidden : Tensor
            Hidden states with final dimension ``dim_model``.

        Returns
        -------
        Tensor
            Predicted counts with final dimension ``vocab_size``.
        """
        return self.head(hidden)


def build_composition_targets(
    tokens: Tensor,
    vocab_size: int,
    special_token_ids: Tensor,
) -> Tensor:
    """Build full-peptide multiset targets as token-count vectors.

    The target counts non-special token occurrences across the whole sequence;
    token order does not affect the result.

    Parameters
    ----------
    tokens : Tensor
        Token ids of shape ``(B, L)``.
    vocab_size : int
        Vocabulary size for one-hot count vectors.
    special_token_ids : Tensor
        Token ids excluded from composition targets.

    Returns
    -------
    Tensor
        Count vectors of shape ``(B, vocab_size)``.
    """
    if tokens.ndim != 2:
        raise ValueError(f"Expected tokens with shape (B, L), got {tuple(tokens.shape)}")

    special_token_ids = special_token_ids.to(device=tokens.device)
    non_special = ~torch.isin(tokens, special_token_ids)
    one_hot = F.one_hot(tokens, num_classes=vocab_size).to(dtype=torch.float32)
    return (one_hot * non_special.unsqueeze(-1)).sum(dim=1)


def build_remaining_composition_targets(
    tokens: Tensor,
    vocab_size: int,
    special_token_ids: Tensor,
    padding_idx: int,
) -> tuple[Tensor, Tensor]:
    """Build remaining-multiset targets at each decoder prefix position.

    Target at decoder position ``t`` is the full non-special token-count vector
    minus the non-special token counts already consumed in ``tokens[:, :t]``.
    This supervises which residue multiset remains to be generated, not the
    order of those residues.

    Parameters
    ----------
    tokens : Tensor
        Decoder token ids of shape ``(B, L)`` in the decoder's actual order.
    vocab_size : int
        Vocabulary size for one-hot count vectors.
    special_token_ids : Tensor
        Token ids excluded from composition targets.
    padding_idx : int
        Padding token id used to mask invalid decoder positions.

    Returns
    -------
    tuple[Tensor, Tensor]
        Remaining count targets of shape ``(B, L, vocab_size)`` and a boolean
        position mask of shape ``(B, L)``.
    """
    if tokens.ndim != 2:
        raise ValueError(f"Expected tokens with shape (B, L), got {tuple(tokens.shape)}")

    special_token_ids = special_token_ids.to(device=tokens.device)
    non_special = ~torch.isin(tokens, special_token_ids)
    per_token_counts = F.one_hot(tokens, num_classes=vocab_size).to(dtype=torch.float32)
    per_token_counts = per_token_counts * non_special.unsqueeze(-1)

    total_counts = per_token_counts.sum(dim=1)
    prefix_counts = per_token_counts.cumsum(dim=1)
    prefix_counts_before = F.pad(prefix_counts[:, :-1], (0, 0, 1, 0), value=0.0)
    remaining = total_counts.unsqueeze(1) - prefix_counts_before
    position_mask = (tokens != padding_idx) & non_special
    return remaining, position_mask


def masked_smooth_l1_composition_loss(
    prediction: Tensor,
    target: Tensor,
    dim_mask: Tensor,
    *,
    beta: float,
    position_mask: Tensor | None = None,
) -> Tensor:
    """Compute SmoothL1 loss between predicted and target count vectors.

    The loss is applied only on selected vocabulary dimensions and, for decoder
    composition supervision, selected prefix positions.

    Parameters
    ----------
    prediction : Tensor
        Predicted counts with final dimension ``vocab_size``.
    target : Tensor
        Target counts with the same shape as ``prediction``.
    dim_mask : Tensor
        Boolean mask of shape ``(vocab_size,)``. ``True`` dimensions contribute
        to the loss.
    beta : float
        SmoothL1 transition point.
    position_mask : Tensor, optional
        Boolean mask matching ``prediction.shape[:-1]``. ``True`` positions
        contribute to the loss.

    Returns
    -------
    Tensor
        Scalar masked loss.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match, got {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if beta <= 0.0:
        raise ValueError("composition smooth_l1_beta must be > 0")

    dim_mask = dim_mask.to(device=prediction.device, dtype=torch.bool)
    if dim_mask.shape != (prediction.shape[-1],):
        raise ValueError(f"dim_mask must have shape ({prediction.shape[-1]},), got {tuple(dim_mask.shape)}")

    losses = F.smooth_l1_loss(
        prediction,
        target.to(device=prediction.device, dtype=prediction.dtype),
        reduction="none",
        beta=beta,
    )

    dim_view = [1] * losses.ndim
    dim_view[-1] = -1
    losses = losses * dim_mask.view(dim_view).to(dtype=losses.dtype)
    active_positions = torch.tensor(losses.numel() // losses.shape[-1], device=losses.device, dtype=losses.dtype)

    if position_mask is not None:
        if position_mask.shape != prediction.shape[:-1]:
            raise ValueError(
                "position_mask must match prediction without the vocabulary dimension, got "
                f"{tuple(position_mask.shape)} and {tuple(prediction.shape[:-1])}"
            )
        position_mask = position_mask.to(device=prediction.device, dtype=torch.bool)
        losses = losses * position_mask.unsqueeze(-1).to(dtype=losses.dtype)
        active_positions = position_mask.sum().to(dtype=losses.dtype)

    denom = (active_positions * dim_mask.sum().to(dtype=losses.dtype)).clamp_min(1.0)
    return losses.sum() / denom
