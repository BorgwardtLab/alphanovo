from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch

from alphanovo.model.schedulers import CosineWarmupScheduler, PolynomialWarmupScheduler


def test_plot_cosine_warmup_scheduler() -> None:
    """Test that visualizes the cosine warmup scheduler's learning rate schedule."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=5e-4)

    warmup_iters = 50
    cosine_period = 261
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_iters=warmup_iters,
        decay_iters=cosine_period,
    )

    lrs = []
    for _ in range(cosine_period):
        optimizer.step()
        lrs.append(scheduler.get_lr()[0])
        scheduler.step()

    plt.figure(figsize=(10, 6))
    plt.plot(lrs, label="Learning Rate")
    plt.axvline(x=warmup_iters, color="r", linestyle="--", label="End of Warmup")
    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")
    plt.title("Cosine Warmup Scheduler")
    plt.legend()
    plt.grid(visible=True)
    out_path = Path("./logs/test_logs")
    out_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path / "cosine_warmup_schedule.pdf")
    plt.close()


def test_plot_polynomial_warmup_scheduler() -> None:
    """Test that visualizes the polynomial warmup scheduler's learning rate schedule."""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=5e-4)

    warmup_iters = 50
    decay_iters = 211  # Total 261 iterations
    scheduler = PolynomialWarmupScheduler(
        optimizer,
        warmup_iters=warmup_iters,
        decay_iters=decay_iters,
        power=1.0,  # Linear decay (BART default)
    )

    total_iters = warmup_iters + decay_iters
    lrs = []
    for _ in range(total_iters):
        optimizer.step()
        lrs.append(scheduler.get_lr()[0])
        scheduler.step()

    plt.figure(figsize=(10, 6))
    plt.plot(lrs, label="Learning Rate")
    plt.axvline(x=warmup_iters, color="r", linestyle="--", label="End of Warmup")
    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")
    plt.title("Polynomial Warmup Scheduler (power=1.0, BART-style)")
    plt.legend()
    plt.grid(visible=True)
    out_path = Path("./logs/test_logs")
    out_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path / "polynomial_warmup_schedule.pdf")
    plt.close()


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
