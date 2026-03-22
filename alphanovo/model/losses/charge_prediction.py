"""Charge state prediction head."""

import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class ChargeHead(nn.Module):
    """Predict precursor charge state from spectrum embedding.

    Parameters
    ----------
    dim_model : int
        Input embedding dimensionality.
    max_charge : int
        Maximum charge state (classes are 1..max_charge).
    """

    def __init__(self, dim_model: int, max_charge: int = 10) -> None:
        super().__init__()
        self.max_charge = max_charge
        self.head = nn.Linear(dim_model, max_charge)

    def forward(self, spectrum_embed: Tensor, gt_charge: Tensor) -> Tensor:
        """Compute cross-entropy loss for charge prediction.

        Parameters
        ----------
        spectrum_embed : Tensor
            Spectrum-level embedding of shape ``(B, D)``.
        gt_charge : Tensor
            Ground-truth charge values of shape ``(B,)``.

        Returns
        -------
        Tensor
            Scalar loss.
        """
        targets = (gt_charge.long() - 1).clamp(0, self.max_charge - 1)
        return F.cross_entropy(self.head(spectrum_embed), targets)
