"""Kendall uncertainty weighting for multi-task learning.

References
----------
- Kendall, Gal & Cipolla (2018): "Multi-Task Learning Using
  Uncertainty to Weigh Losses for Scene Geometry and Semantics".
"""

import torch
from torch import Tensor, nn


class KendallUncertaintyWeighting(nn.Module):
    """Learnable multi-task loss weighting via homoscedastic uncertainty.

    Parameters
    ----------
    n_tasks : int
        Number of tasks to weight.
    """

    def __init__(self, n_tasks: int) -> None:
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses: list[Tensor]) -> Tensor:
        """Combine task losses with learned uncertainty weights.

        Parameters
        ----------
        losses : list[Tensor]
            List of scalar losses, one per task.

        Returns
        -------
        Tensor
            Scalar weighted total loss.

        Raises
        ------
        ValueError
            If the number of losses does not match ``n_tasks``.
        """
        if len(losses) != self.log_vars.shape[0]:
            raise ValueError(f"Expected {self.log_vars.shape[0]} losses, got {len(losses)}")
        total = torch.tensor(0.0, device=self.log_vars.device)
        for loss, log_var in zip(losses, self.log_vars, strict=False):
            precision = torch.exp(-log_var)
            total = total + loss * precision / 2 + log_var / 2
        return total
