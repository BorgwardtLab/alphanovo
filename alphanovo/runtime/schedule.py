"""Runtime training schedule values."""

from dataclasses import dataclass


@dataclass
class TrainingSchedule:
    """Trainer schedule values resolved from training configuration."""

    max_steps: int
    val_check_interval: int | float
