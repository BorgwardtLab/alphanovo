"""Exponential Moving Average (EMA) model wrapper."""

import copy

import torch
from torch import nn


class EMAModel(nn.Module):
    """Maintain an exponential moving average of model parameters.

    Parameters
    ----------
    model : nn.Module
        Source model whose parameters will be tracked.
    decay : float
        EMA decay factor. Higher values mean slower updates.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        super().__init__()
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.requires_grad_(requires_grad=False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters from the source model.

        Parameters
        ----------
        model : nn.Module
            Source model with updated parameters.
        """
        for ema_p, src_p in zip(self.ema_model.parameters(), model.parameters(), strict=False):
            ema_p.mul_(self.decay).add_(src_p, alpha=1 - self.decay)
        for ema_b, src_b in zip(self.ema_model.buffers(), model.buffers(), strict=False):
            ema_b.copy_(src_b)

    def forward(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> tuple:
        """Delegate to the EMA model."""
        return self.ema_model(*args, **kwargs)
