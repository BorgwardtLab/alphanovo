"""Context conditioning configuration utilities."""

from dataclasses import dataclass
from typing import Literal

import torch

from alphanovo.dataset.types import BatchDict

ContextLocation = Literal["encoder", "decoder", "encoder_decoder"]


@dataclass(slots=True)
class ContextConfig:
    """Configuration for context conditioning.

    Parameters
    ----------
    enabled : bool
        Whether to enable context conditioning.
    dim : int
        Dimension of input context vectors.
    location : {"encoder", "decoder", "encoder_decoder"}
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
) -> torch.Tensor:
    """Project context vectors to model dimension with dropout.

    Only call this function when context conditioning is enabled. The caller
    should gate invocation via ``_get_context()`` or check ``config.enabled``.

    Parameters
    ----------
    batch : BatchDict
        Batch containing ``context`` vectors of shape (batch, context_dim).
        Must be present; raises KeyError if missing.
    config : ContextConfig
        Context conditioning configuration.
    projection : torch.nn.Linear
        Projection layer from ``context_dim`` to ``dim_model``.
    default_context : torch.nn.Parameter
        Default context vector of shape (dim_model,) used for dropout replacement.

    Returns
    -------
    torch.Tensor
        Projected context vectors of shape (batch, dim_model).
    """
    raw_context = batch["context"]
    projected = projection(raw_context.to(projection.weight.device))

    if not (projection.training and config.dropout > 0):
        return projected

    batch_size = raw_context.shape[0]
    default_expanded = default_context.expand(batch_size, -1)
    dropout_mask = torch.rand(batch_size, device=projected.device) < config.dropout
    return torch.where(dropout_mask.unsqueeze(-1), default_expanded, projected)
