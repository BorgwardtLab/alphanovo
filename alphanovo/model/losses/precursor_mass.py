"""Precursor mass prediction head using HL-Gauss."""

import torch
from torch import Tensor, nn

from alphanovo.model.hl_gauss import hl_gauss_target, make_bin_edges


class PrecursorMassHead(nn.Module):
    """Predict precursor neutral mass via histogram regression.

    Parameters
    ----------
    dim_model : int
        Input embedding dimensionality.
    n_bins : int
        Number of histogram bins.
    min_mass : float
        Lower bound of the mass range.
    max_mass : float
        Upper bound of the mass range.
    sigma : float
        Gaussian kernel width for soft targets.
    trim_fraction : float
        Fraction of lowest-loss examples to keep (outlier trimming).
    """

    def __init__(  # noqa: PLR0913
        self,
        dim_model: int,
        n_bins: int = 256,
        min_mass: float = 300.0,
        max_mass: float = 5000.0,
        sigma: float = 10.0,
        trim_fraction: float = 0.9,
    ) -> None:
        super().__init__()
        self.sigma = sigma
        self.trim_fraction = trim_fraction

        self.mlp = nn.Sequential(
            nn.Linear(dim_model, dim_model),
            nn.GELU(),
            nn.Linear(dim_model, n_bins),
        )

        edges = make_bin_edges(min_mass, max_mass, n_bins)
        centers = (edges[:-1] + edges[1:]) / 2
        self.register_buffer("bin_edges", edges)
        self.register_buffer("bin_centers", centers)

    def forward(
        self,
        spectrum_embed: Tensor,
        gt_mass: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute trimmed HL-Gauss loss for precursor mass.

        Parameters
        ----------
        spectrum_embed : Tensor
            Spectrum-level embedding of shape ``(B, D)``.
        gt_mass : Tensor
            Ground-truth neutral masses of shape ``(B,)``.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``(loss, logits)`` where loss is a scalar and logits have
            shape ``(B, n_bins)``.
        """
        logits = self.mlp(spectrum_embed)
        targets = hl_gauss_target(gt_mass, self.bin_edges, self.sigma)
        per_example = -(targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1)

        k = max(1, int(per_example.shape[0] * self.trim_fraction))
        sorted_losses, _ = per_example.sort()
        loss = sorted_losses[:k].mean()

        return loss, logits
