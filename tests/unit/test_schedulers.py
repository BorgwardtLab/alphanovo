from unittest.mock import MagicMock

import pytest
import torch

from alphanovo.model.schedulers import (
    CosineWarmupScheduler,
    InverseSqrtWarmupScheduler,
    PolynomialWarmupScheduler,
    SchedulerConfig,
    create_lr_scheduler,
)


@pytest.mark.parametrize("scheduler_type", [CosineWarmupScheduler, PolynomialWarmupScheduler])
@pytest.mark.parametrize("end_lr_factor", [-0.1, 1.1, float("nan")])
def test_warmup_schedulers_reject_invalid_end_lr_factor(scheduler_type, end_lr_factor):
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)

    with pytest.raises(AssertionError, match=r"end_lr_factor must be in \[0, 1\]"):
        scheduler_type(optimizer, warmup_iters=10, decay_iters=90, end_lr_factor=end_lr_factor)


@pytest.mark.parametrize("end_lr_factor", [-0.1, 1.1, float("nan")])
def test_scheduler_config_rejects_invalid_end_lr_factor(end_lr_factor):
    with pytest.raises(AssertionError, match=r"end_lr_factor must be in \[0, 1\]"):
        SchedulerConfig(schedule_type="cosine", end_lr_factor=end_lr_factor)


@pytest.mark.parametrize(("schedule_type", "expected_end_lr_factor"), [("cosine", 0.1), ("polynomial", 0.0)])
def test_create_lr_scheduler_uses_schedule_specific_end_lr_factor(schedule_type, expected_end_lr_factor):
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)
    trainer = MagicMock(estimated_stepping_batches=100)

    scheduler = create_lr_scheduler(
        optimizer, trainer, SchedulerConfig(schedule_type=schedule_type, end_lr_factor=None)
    )

    assert scheduler.get_lr_factor(epoch=100) == pytest.approx(expected_end_lr_factor)


@pytest.mark.parametrize("power", [0.5, 1.0, 2.0])
def test_polynomial_scheduler_power_variations(power: float) -> None:
    """Test polynomial scheduler with different power values."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)

    warmup_iters = 10
    decay_iters = 90
    scheduler = PolynomialWarmupScheduler(
        optimizer,
        warmup_iters=warmup_iters,
        decay_iters=decay_iters,
        power=power,
    )

    # Verify warmup phase increases linearly
    for i in range(1, warmup_iters + 1):
        expected_factor = i / warmup_iters
        actual_factor = scheduler.get_lr_factor(i)
        assert abs(actual_factor - expected_factor) < 1e-6, f"Warmup at {i}: {actual_factor} != {expected_factor}"

    # Verify decay phase uses polynomial decay
    # At end of warmup, factor should be 1.0
    assert abs(scheduler.get_lr_factor(warmup_iters) - 1.0) < 1e-6

    # At end of decay, factor should be close to 0.0
    end_factor = scheduler.get_lr_factor(warmup_iters + decay_iters)
    assert abs(end_factor) < 1e-6, f"End factor should be ~0, got {end_factor}"


def test_polynomial_scheduler_boundary_conditions() -> None:
    """Test polynomial scheduler handles edge cases correctly."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)

    # Test with zero warmup
    scheduler = PolynomialWarmupScheduler(optimizer, warmup_iters=0, decay_iters=100, power=1.0)
    assert scheduler.get_lr_factor(0) == 1.0, "Zero warmup should start at factor 1.0"

    # Test with zero decay
    scheduler = PolynomialWarmupScheduler(optimizer, warmup_iters=10, decay_iters=0, power=1.0)
    assert scheduler.get_lr_factor(10) == 1.0, "End of warmup should be 1.0"
    assert scheduler.get_lr_factor(11) == 0.0, "Zero decay should go directly to end_lr_factor"


def test_inverse_sqrt_scheduler_warmup_phase() -> None:
    """Test inverse sqrt scheduler warmup phase increases linearly."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)

    warmup_iters = 100
    scheduler = InverseSqrtWarmupScheduler(optimizer, warmup_iters=warmup_iters)

    # Verify warmup phase increases linearly
    for i in range(1, warmup_iters + 1):
        expected_factor = i / warmup_iters
        actual_factor = scheduler.get_lr_factor(i)
        assert abs(actual_factor - expected_factor) < 1e-6, f"Warmup at {i}: {actual_factor} != {expected_factor}"

    # At end of warmup, factor should be 1.0
    assert abs(scheduler.get_lr_factor(warmup_iters) - 1.0) < 1e-6


def test_inverse_sqrt_scheduler_decay_phase() -> None:
    """Test inverse sqrt scheduler decay phase follows 1/sqrt(step)."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)

    warmup_iters = 100
    scheduler = InverseSqrtWarmupScheduler(optimizer, warmup_iters=warmup_iters)

    # Test decay at several points after warmup
    test_points = [warmup_iters + 1, warmup_iters + 10, warmup_iters + 100, warmup_iters + 1000]
    for epoch in test_points:
        decay_step = (epoch - warmup_iters) + 1  # timescale=1.0 default
        expected_factor = 1.0 / (decay_step**0.5)
        actual_factor = scheduler.get_lr_factor(epoch)
        assert abs(actual_factor - expected_factor) < 1e-6, f"Decay at {epoch}: {actual_factor} != {expected_factor}"


def test_inverse_sqrt_scheduler_boundary_conditions() -> None:
    """Test inverse sqrt scheduler handles edge cases correctly."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)

    # Test with zero warmup
    scheduler = InverseSqrtWarmupScheduler(optimizer, warmup_iters=0)
    assert scheduler.get_lr_factor(0) == 1.0, "Zero warmup should start at factor 1.0"

    # Decay should start immediately
    assert scheduler.get_lr_factor(1) < 1.0, "Decay should start at step 1"


@pytest.mark.parametrize("timescale", [0.5, 1.0, 2.0])
def test_inverse_sqrt_scheduler_timescale_variations(timescale: float) -> None:
    """Test inverse sqrt scheduler with different timescale values."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1.0)

    warmup_iters = 10
    scheduler = InverseSqrtWarmupScheduler(optimizer, warmup_iters=warmup_iters, timescale=timescale)

    # Larger timescale means slower decay
    decay_step = 100
    epoch = warmup_iters + decay_step
    expected_factor = 1.0 / ((decay_step / timescale + 1) ** 0.5)
    actual_factor = scheduler.get_lr_factor(epoch)
    assert abs(actual_factor - expected_factor) < 1e-6, (
        f"Timescale {timescale} at {epoch}: {actual_factor} != {expected_factor}"
    )
