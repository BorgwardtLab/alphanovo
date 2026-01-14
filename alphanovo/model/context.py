"""Context conditioning configuration utilities."""

from dataclasses import dataclass
from typing import Literal

import torch

from alphanovo.dataset.types import BatchDict

ContextLocation = Literal["encoder", "decoder", "both"]


@dataclass(frozen=True, slots=True)
class ContextConfig:
    """Configuration for context conditioning.

    Parameters
    ----------
    enabled : bool
        Whether to enable context conditioning.
    dim : int
        Dimension of input context vectors.
    location : {"encoder", "decoder", "both"}
        Where to inject context conditioning.
    dropout : float
        Dropout probability applied to context during training.
    """

    enabled: bool = False
    dim: int = 16
    location: ContextLocation = "decoder"
    dropout: float = 0.1


def build_context_components(
    config: ContextConfig,
    dim_model: int,
) -> tuple[torch.nn.Linear | None, torch.nn.Parameter | None]:
    """Create context projection components based on configuration.

    Parameters
    ----------
    config : ContextConfig
        Configuration for context conditioning.
    dim_model : int
        Model dimension for projection output.

    Returns
    -------
    tuple[torch.nn.Linear | None, torch.nn.Parameter | None]
        Projection layer and default context parameter when enabled, otherwise (None, None).
    """
    if not config.enabled:
        return None, None
    projection = torch.nn.Linear(config.dim, dim_model)
    default_context = torch.nn.Parameter(torch.zeros(dim_model))
    return projection, default_context


def project_context(
    batch: BatchDict,
    *,
    config: ContextConfig,
    projection: torch.nn.Linear | None,
    default_context: torch.nn.Parameter | None,
) -> torch.Tensor | None:
    """Project context vectors to model dimension with default fallback and dropout.

    Parameters
    ----------
    batch : BatchDict
        Batch containing optional ``context`` vectors of shape (batch, context_dim).
    config : ContextConfig
        Context conditioning configuration.
    projection : torch.nn.Linear | None
        Projection layer from ``context_dim`` to ``dim_model``.
    default_context : torch.nn.Parameter | None
        Default context vector of shape (dim_model,) used when context is missing.

    Returns
    -------
    torch.Tensor | None
        Projected context vectors of shape (batch, dim_model), or None when disabled.
    """
    raw_context = batch["context"]
    projected = projection(raw_context.to(projection.weight.device))

    if not (projection.training and config.dropout > 0):
        return projected

    batch_size = raw_context.shape[0]
    default_expanded = default_context.expand(batch_size, -1)
    dropout_mask = torch.rand(batch_size, device=projected.device) < config.dropout
    return torch.where(dropout_mask.unsqueeze(-1), default_expanded, projected)
