"""HL-Gauss (Histogram Loss with Gaussian targets) utilities.

Shared by PrecursorMassHead and PrecursorDetectionHead for regression
via classification over discretised bins with soft Gaussian targets.

References
----------
- Imani & White (2018): "Improving Regression Performance with
  Distributional Losses".
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


def make_bin_edges(min_val: float, max_val: float, n_bins: int) -> Tensor:
    """Create evenly spaced bin edges.

    Parameters
    ----------
    min_val : float
        Lower bound of the first bin.
    max_val : float
        Upper bound of the last bin.
    n_bins : int
        Number of bins.

    Returns
    -------
    Tensor
        Bin edges of shape ``(n_bins + 1,)``.
    """
    return torch.linspace(min_val, max_val, n_bins + 1)


def hl_gauss_target(values: Tensor, bin_edges: Tensor, sigma: float) -> Tensor:
    """Compute soft Gaussian targets over histogram bins.

    For each value, the target for bin *i* is the probability mass of a
    Gaussian centred on *value* falling between ``bin_edges[i]`` and
    ``bin_edges[i+1]``.

    Parameters
    ----------
    values : Tensor
        Regression targets of shape ``(*batch,)``.
    bin_edges : Tensor
        Bin edges of shape ``(n_bins + 1,)``.
    sigma : float
        Standard deviation of the Gaussian kernel.

    Returns
    -------
    Tensor
        Soft targets of shape ``(*batch, n_bins)`` that sum to 1 along
        the last dimension.
    """
    edges = bin_edges.to(values.device)
    z = (edges - values.unsqueeze(-1)) / sigma
    cdf = torch.special.ndtr(z)
    targets = cdf[..., 1:] - cdf[..., :-1]
    return targets / targets.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def hl_gauss_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Cross-entropy loss between logits and soft histogram targets.

    Parameters
    ----------
    logits : Tensor
        Raw logits of shape ``(*batch, n_bins)``.
    targets : Tensor
        Soft targets of shape ``(*batch, n_bins)``, summing to 1.

    Returns
    -------
    Tensor
        Scalar mean loss.
    """
    return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def hl_gauss_expectation(logits: Tensor, bin_centers: Tensor) -> Tensor:
    """Compute expected value from logits and bin centres.

    Parameters
    ----------
    logits : Tensor
        Raw logits of shape ``(*batch, n_bins)``.
    bin_centers : Tensor
        Bin centre values of shape ``(n_bins,)``.

    Returns
    -------
    Tensor
        Expected values of shape ``(*batch,)``.
    """
    probs = F.softmax(logits, dim=-1)
    return (probs * bin_centers.to(logits.device)).sum(dim=-1)
