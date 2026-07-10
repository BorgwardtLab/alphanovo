"""Per-run test-time adapter parameters."""

import torch
from torch import Tensor, nn


class RunAdapter(nn.Module):
    """Two zero-initialized shifts used for episodic test-time optimization.

    Parameters
    ----------
    dim_model : int
        Width of the encoder and decoder embeddings.
    """

    def __init__(self, dim_model: int) -> None:
        super().__init__()
        self.encoder_shift = nn.Parameter(torch.zeros(dim_model))
        self.decoder_shift = nn.Parameter(torch.zeros(dim_model))

    def reset_parameters(self) -> None:
        """Reset both shifts to zero in place."""
        with torch.no_grad():
            self.encoder_shift.zero_()
            self.decoder_shift.zero_()

    def anchor_loss(self) -> Tensor:
        """Return the mean-square L2 anchor over both shifts."""
        return 0.5 * (self.encoder_shift.square().mean() + self.decoder_shift.square().mean())
