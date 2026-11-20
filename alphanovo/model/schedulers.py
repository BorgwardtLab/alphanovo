from dataclasses import dataclass
from typing import Literal

import lightning.pytorch as pl
import numpy as np
import torch
from loguru import logger


@dataclass(frozen=True)
class SchedulerConfig:
    """Configure a learning rate schedule.

    Parameters
    ----------
    schedule_type : {"cosine", "linear", "polynomial", "inverse_sqrt"}
        Type of learning rate schedule.
    warmup_iters : float, optional
        Values below 1.0 specify a fraction of total steps. Values of 1.0 or
        more specify an absolute number of warmup steps. Defaults to 0.1.
    polynomial_power : float, optional
        Power for polynomial decay. Defaults to 1.0 for linear decay.
    end_lr_factor : float or None, optional
        Final learning rate as a fraction of the peak. ``None`` selects the
        schedule's default of 0.1 for cosine and 0.0 for polynomial decay.
    """

    schedule_type: Literal["cosine", "linear", "polynomial", "inverse_sqrt"]
    warmup_iters: float = 0.1
    polynomial_power: float = 1.0
    end_lr_factor: float | None = None

    def __post_init__(self) -> None:
        if self.end_lr_factor is not None:
            assert 0.0 <= self.end_lr_factor <= 1.0, f"end_lr_factor must be in [0, 1], got {self.end_lr_factor}"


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
    if total_iters <= 0:
        raise ValueError(
            f"Cannot build LR schedule: estimated_stepping_batches={total_iters}. "
            f"Set training.max_steps or use a map-style dataset with known length."
        )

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
        f"Schedule params (from trainer): total_iters={total_iters}, warmup={warmup}, decay={post_warmup_iters}"
    )
    return warmup, post_warmup_iters


def create_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    trainer: pl.Trainer,
    config: SchedulerConfig,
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
    config : SchedulerConfig
        Schedule type, warmup duration, and decay settings.

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler
        The configured learning rate scheduler.
    """
    warmup, post_warmup_iters = compute_schedule_params(trainer, config.warmup_iters)

    if config.schedule_type == "cosine":
        return CosineWarmupScheduler(
            optimizer,
            warmup_iters=warmup,
            decay_iters=post_warmup_iters,
            end_lr_factor=0.1 if config.end_lr_factor is None else config.end_lr_factor,
        )
    if config.schedule_type == "linear":
        return LinearWarmupScheduler(optimizer, warmup_iters=warmup)
    if config.schedule_type == "polynomial":
        return PolynomialWarmupScheduler(
            optimizer,
            warmup_iters=warmup,
            decay_iters=post_warmup_iters,
            power=config.polynomial_power,
            end_lr_factor=0.0 if config.end_lr_factor is None else config.end_lr_factor,
        )
    if config.schedule_type == "inverse_sqrt":
        return InverseSqrtWarmupScheduler(optimizer, warmup_iters=warmup)
    raise ValueError(f"Unknown schedule_type: {config.schedule_type}")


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

    def get_lr(self) -> list[float | torch.Tensor]:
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
        The number of iterations for the cosine decay phase (post-warmup);
        the decay spans from warmup_iters to warmup_iters + decay_iters.
    end_lr_factor : float
        The minimum learning rate as a fraction of the peak. Default 0.1
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        decay_iters: int,
        end_lr_factor: float = 0.1,
    ):
        assert 0.0 <= end_lr_factor <= 1.0, f"end_lr_factor must be in [0, 1], got {end_lr_factor}"
        self.warmup_iters = warmup_iters
        self.decay_iters = decay_iters
        self.end_lr_factor = end_lr_factor
        super().__init__(optimizer)

    def get_lr(self) -> list[float | torch.Tensor]:
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch: int) -> float:
        if epoch <= self.warmup_iters:
            # Linear warmup from 0 to 1
            if self.warmup_iters == 0:
                return 1.0
            return epoch / self.warmup_iters
        progress = (epoch - self.warmup_iters) / self.decay_iters
        cosine = 0.5 * (1 + np.cos(np.pi * progress))
        return self.end_lr_factor + (1.0 - self.end_lr_factor) * cosine


class PolynomialWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm-up followed by polynomial decay.

    This schedule is used by BART and many fairseq models. After warmup, the
    learning rate decays according to: lr = base_lr * (1 - progress)^power

    With power=1.0, this is linear decay (BART default).
    With power>1.0, the decay is faster initially and slower near the end.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    decay_iters : int
        The number of iterations for the polynomial decay phase.
    power : float
        The power of the polynomial. Default 1.0 (linear decay, BART-style).
    end_lr_factor : float
        The final learning rate as a fraction of peak. Default 0.0.

    References
    ----------
    - BART: https://arxiv.org/abs/1910.13461
    - fairseq polynomial_decay_schedule
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        decay_iters: int,
        power: float = 1.0,
        end_lr_factor: float = 0.0,
    ):
        assert 0.0 <= end_lr_factor <= 1.0, f"end_lr_factor must be in [0, 1], got {end_lr_factor}"
        self.warmup_iters = warmup_iters
        self.decay_iters = decay_iters
        self.power = power
        self.end_lr_factor = end_lr_factor
        super().__init__(optimizer)

    def get_lr(self) -> list[float | torch.Tensor]:
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch: int) -> float:
        if epoch <= self.warmup_iters:
            # Linear warmup from 0 to 1
            if self.warmup_iters == 0:
                return 1.0
            return epoch / self.warmup_iters

        if self.decay_iters == 0:
            return self.end_lr_factor

        # Polynomial decay from 1.0 to end_lr_factor
        progress = min((epoch - self.warmup_iters) / self.decay_iters, 1.0)
        return (1.0 - self.end_lr_factor) * ((1.0 - progress) ** self.power) + self.end_lr_factor


class InverseSqrtWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler with linear warm-up followed by inverse square root decay.

    This schedule is used by T5 and other models from Google Research. After warmup,
    the learning rate decays according to: lr = base_lr / sqrt(step)

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    timescale : float
        Timescale for the inverse sqrt decay. Default 1.0 means decay starts
        immediately after warmup. Larger values slow the decay.

    References
    ----------
    - T5: https://arxiv.org/abs/1910.10683
    - Attention Is All You Need: https://arxiv.org/abs/1706.03762
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        timescale: float = 1.0,
    ):
        self.warmup_iters = warmup_iters
        self.timescale = timescale
        super().__init__(optimizer)

    def get_lr(self) -> list[float | torch.Tensor]:
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch: int) -> float:
        if epoch <= self.warmup_iters:
            # Linear warmup from 0 to 1
            if self.warmup_iters == 0:
                return 1.0
            return epoch / self.warmup_iters

        # Inverse square root decay after warmup
        # lr = 1 / sqrt((step - warmup) / timescale + 1)
        decay_step = (epoch - self.warmup_iters) / self.timescale + 1
        return 1.0 / np.sqrt(decay_step)
