import numpy as np
import torch


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm-up followed by cosine shaped decay.

    The warmup and cosine phases are sequential (not multiplicative), ensuring
    the peak learning rate equals the base learning rate regardless of the
    ratio between warmup_iters and decay_iters.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    decay_iters : int
        The total number of iterations for training. The cosine decay spans
        from warmup_iters to decay_iters.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        decay_iters: int,
    ):
        self.warmup_iters = warmup_iters
        self.decay_iters = decay_iters
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch: int) -> float:
        if epoch <= self.warmup_iters:
            # Linear warmup from 0 to 1
            if self.warmup_iters == 0:
                return 1.0
            return epoch / self.warmup_iters
        progress = (epoch - self.warmup_iters) / self.decay_iters
        return 0.5 * (1 + np.cos(np.pi * progress))
