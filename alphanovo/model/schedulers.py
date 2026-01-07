from typing import Literal

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger


def compute_schedule_params(
    trainer: pl.Trainer,
    warmup_iters: float,
) -> tuple[int, int]:
    """Compute warmup and decay iterations from trainer state.

    This function should be called from configure_optimizers() where
    trainer.estimated_stepping_batches is accurate.

    Parameters
    ----------
    trainer : pl.Trainer
        The Lightning trainer (must be during/after fit setup).
    warmup_iters : float
        If < 1.0, interpreted as fraction of total steps.
        If >= 1.0, interpreted as absolute number of warmup steps.

    Returns
    -------
    tuple[int, int]
        (warmup_iters, post_warmup_iters)

    Example
    -------
    >>> from unittest.mock import MagicMock
    >>> trainer = MagicMock()
    >>> trainer.estimated_stepping_batches = 1000
    >>> warmup, decay = compute_schedule_params(trainer, warmup_iters=0.1)
    >>> warmup
    100
    >>> decay
    900
    """
    total_iters = trainer.estimated_stepping_batches

    if warmup_iters < 1.0:
        warmup = int(warmup_iters * total_iters)
    else:
        warmup = int(warmup_iters)
        if warmup > total_iters:
            raise ValueError(
                f"Warmup iterations ({warmup}) cannot exceed total iterations ({total_iters}). "
                f"Adjust warmup_iters in config or increase dataset size/max_epochs."
            )

    post_warmup_iters = int(total_iters - warmup)

    logger.info(
        f"Schedule params (from trainer): total_iters={total_iters}, "
        f"warmup={warmup}, decay={post_warmup_iters}, world_size={trainer.world_size}"
    )
    return warmup, post_warmup_iters


def create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    trainer: pl.Trainer,
    schedule_type: Literal["cosine", "linear"],
    warmup_iters: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create a learning rate scheduler using trainer's estimated stepping batches.

    This function should be called from configure_optimizers() where
    trainer state is fully initialized.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        The optimizer to schedule.
    trainer : pl.Trainer
        The Lightning trainer.
    schedule_type : {"cosine", "linear"}
        Type of learning rate schedule.
    warmup_iters : float
        If < 1.0, fraction of total steps for warmup.
        If >= 1.0, absolute number of warmup steps.

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler
        The configured learning rate scheduler.
    """
    warmup, post_warmup_iters = compute_schedule_params(trainer, warmup_iters)

    if schedule_type == "cosine":
        return CosineWarmupScheduler(optimizer, warmup_iters=warmup, decay_iters=post_warmup_iters)
    if schedule_type == "linear":
        return LinearWarmupScheduler(optimizer, warmup_iters=warmup)
    raise ValueError(f"Unknown schedule_type: {schedule_type}")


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
        start_factor: float = 0.33,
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
