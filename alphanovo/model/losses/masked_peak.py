"""Masked peak prediction (self-supervised pretext task)."""

import torch
from torch import Tensor, nn


class MaskedPeakPrediction(nn.Module):
    """Predict masked peak embeddings from context (student-teacher).

    Parameters
    ----------
    dim_model : int
        Embedding dimensionality.
    """

    def __init__(self, dim_model: int) -> None:
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(dim_model, dim_model),
            nn.GELU(),
            nn.Linear(dim_model, dim_model),
        )

    def forward(
        self,
        student_embeddings: Tensor,
        teacher_embeddings: Tensor,
        mask: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute MSE loss at masked positions.

        Parameters
        ----------
        student_embeddings : Tensor
            Student encoder output of shape ``(B, P, D)``.
        teacher_embeddings : Tensor
            Teacher (EMA) encoder output of shape ``(B, P, D)``.
            Detached inside this method.
        mask : Tensor
            Boolean mask of shape ``(B, P)``, True = masked position.
        padding_mask : Tensor, optional
            Boolean mask of shape ``(B, P)``, True = padding.

        Returns
        -------
        Tensor
            Scalar MSE loss over valid masked positions. Returns 0 if
            no valid masked positions exist.
        """
        teacher_embeddings = teacher_embeddings.detach()

        valid_mask = mask.clone()
        if padding_mask is not None:
            valid_mask = valid_mask & ~padding_mask

        if not valid_mask.any():
            return torch.tensor(0.0, device=student_embeddings.device, requires_grad=True)

        predicted = self.predictor(student_embeddings)
        diff = predicted[valid_mask] - teacher_embeddings[valid_mask]
        return (diff**2).mean()
