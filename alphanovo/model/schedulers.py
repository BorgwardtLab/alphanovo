import numpy as np
import torch


class LinearWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm-up followed by constant learning rate.

    The warmup phase linearly increases the learning rate from start_factor to 1.0.
    After warmup, the learning rate remains constant at 1.0 (the base learning rate).

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    start_factor : float
        The initial learning rate factor. The learning rate starts at
        base_lr * start_factor and increases linearly to base_lr during warmup.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        start_factor: float = 0.01,
    ):
        self.warmup_iters = warmup_iters
        self.start_factor = start_factor
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch: int) -> float:
        if epoch <= self.warmup_iters:
            # Linear warmup from start_factor to 1.0
            if self.warmup_iters == 0:
                return 1.0
            progress = epoch / self.warmup_iters
            return self.start_factor + (1.0 - self.start_factor) * progress
        # After warmup, keep constant at 1.0
        return 1.0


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
