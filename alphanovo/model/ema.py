"""Exponential Moving Average (EMA) model wrapper."""

import copy
from typing import Any

import torch
from torch import nn


class EMAModel(nn.Module):
    """Maintain an exponential moving average of model parameters.

    The inner model is kept permanently in eval mode so that dropout
    and batch-norm produce deterministic outputs even when the parent
    module is set to training mode (e.g. by Lightning at each epoch).

    Parameters
    ----------
    model : nn.Module
        Source model whose parameters will be tracked.  Can be any
        ``nn.Module``, including ``nn.ModuleDict``.
    decay : float
        EMA decay factor. Higher values mean slower updates.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        super().__init__()
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.requires_grad_(requires_grad=False)
        self.ema_model.eval()

    def train(self, mode: bool = True) -> "EMAModel":  # noqa: FBT001, FBT002
        """Override to keep the inner EMA model in eval mode."""
        super().train(mode)
        self.ema_model.eval()
        return self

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

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate to the EMA model."""
        return self.ema_model(*args, **kwargs)
