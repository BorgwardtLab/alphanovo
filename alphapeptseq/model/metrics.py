import torch
import torchmetrics


class PeptideRecovery(torchmetrics.Metric):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim
        self.add_state("matches", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        # Compare the predictions and targets
        match = (preds == target).float()
        # Only if all the rows match, we count the match
        self.matches += match.all(dim=self.dim).sum()
        # Sum up the total number of elements, which is the number of peptides (batch size)
        self.total += match.shape[0]

    def compute(self):
        return self.matches / self.total if self.total > 0 else torch.tensor(0.0)
