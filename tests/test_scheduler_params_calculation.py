"""Tests for scheduler configuration passed from ModelRunner to models.

These tests verify that scheduler configuration parameters (schedule_type, warmup_iters,
linear_start_factor) are correctly passed from the runner to the model. The actual
schedule computation now happens in the model's configure_optimizers() using
Lightning's trainer.estimated_stepping_batches for accurate step counts.
"""

import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.runner import ModelRunner
from alphanovo.model.schedulers import CosineWarmupScheduler, LinearWarmupScheduler


def test_model_runner_passes_scheduler_config(test_config, alphabet):
    """
    Tests that ModelRunner passes scheduler configuration params to AlphaNovo.

    The scheduler is now configured in the model's configure_optimizers() method
    using trainer.estimated_stepping_batches, not pre-computed in the runner.
    """
    config = test_config()
    config.training.schedule_type = "cosine"
    config.training.warmup_iters = 0.05
    config.training.linear.start_factor = 0.01
    config.model.name = "alphanovo"

    mock_datamodule = MagicMock()
    mock_train_dataset = MagicMock()
    mock_train_dataset.__len__.return_value = 1000
    mock_datamodule.train_dataset = mock_train_dataset

    mock_trainer = MagicMock()
    mock_trainer.num_devices = 1
    mock_trainer.num_nodes = 1

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer
    runner.alphabet = alphabet

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        runner.initialize_model()

    # Verify scheduler config params are passed (not scheduler_factory)
    call_kwargs = mock_alphanovo_init.call_args[1]
    assert "schedule_type" in call_kwargs, "schedule_type should be passed to model"
    assert "warmup_iters" in call_kwargs, "warmup_iters should be passed to model"
    assert "linear_start_factor" in call_kwargs, "linear_start_factor should be passed to model"

    assert call_kwargs["schedule_type"] == "cosine"
    assert call_kwargs["warmup_iters"] == 0.05
    assert call_kwargs["linear_start_factor"] == 0.01


def test_linear_scheduler_config_passed(test_config, alphabet):
    """
    Tests that linear schedule configuration is correctly passed to the model.
    """
    config = test_config()
    config.training.schedule_type = "linear"
    config.training.warmup_iters = 100
    config.training.linear.start_factor = 0.1
    config.model.name = "alphanovo"

    mock_datamodule = MagicMock()
    mock_train_dataset = MagicMock()
    mock_train_dataset.__len__.return_value = 1000
    mock_datamodule.train_dataset = mock_train_dataset

    mock_trainer = MagicMock()
    mock_trainer.num_devices = 1
    mock_trainer.num_nodes = 1

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer
    runner.alphabet = alphabet

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        runner.initialize_model()

    call_kwargs = mock_alphanovo_init.call_args[1]
    assert call_kwargs["schedule_type"] == "linear"
    assert call_kwargs["warmup_iters"] == 100
    assert call_kwargs["linear_start_factor"] == 0.1


def test_model_init_params_structure_compliance():
    """
    Tests that model initialization methods pass scheduler config params.
    """
    # Check that initialization methods pass scheduler config parameters
    for method_name in ["_initialize_casanovo_model", "_initialize_alphanovo_model"]:
        method = getattr(ModelRunner, method_name)
        source = inspect.getsource(method)
        assert "schedule_type" in source, f"{method_name} should pass schedule_type"
        assert "warmup_iters" in source, f"{method_name} should pass warmup_iters"
        assert "linear_start_factor" in source, f"{method_name} should pass linear_start_factor"


def _collect_learning_rates(scheduler, total_iters):
    """Collect learning rates from a scheduler over iterations."""
    lrs = []
    for _ in range(total_iters):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.step()
    return lrs


def _create_and_save_plot(
    schedule_type,
    warmup_iters,
    total_iters,
    learning_rate,
    lrs,
):
    """Create and save learning rate schedule plot."""
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.plot(range(len(lrs)), lrs, linewidth=2)
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Learning Rate", fontsize=12)
    ax.set_title(
        f"Learning Rate: {schedule_type.capitalize()}\nTotal iters: {total_iters}, Warmup: {warmup_iters}",
        fontsize=14,
    )
    ax.grid(visible=True, linestyle="--", alpha=0.3, color="grey")
    ax.set_facecolor("#f5f5f5")
    if warmup_iters > 0:
        ax.axvline(x=warmup_iters, color="r", linestyle="--", alpha=0.7, label="End of Warmup")
        ax.legend()
    plt.tight_layout()
    out_path = Path("./logs/test_logs")
    out_path.mkdir(parents=True, exist_ok=True)
    warmup_str = f"w{warmup_iters}"
    plt.savefig(
        out_path / f"lr_schedule_{schedule_type}_{warmup_str}_total{total_iters}.pdf",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


@pytest.mark.skip(reason="Skipping test_plot_learning_rate_schedules because it's slow.")
@pytest.mark.parametrize("schedule_type", ["cosine", "linear"])
@pytest.mark.parametrize("warmup_iters", [10, 50, 100])
@pytest.mark.parametrize("total_iters", [200, 500, 1000])
def test_plot_learning_rate_schedules(schedule_type, warmup_iters, total_iters):
    """
    Plot learning rate schedules as a function of iterations.

    Creates plots similar to PyTorch documentation style, showing how the
    learning rate changes over training iterations for both cosine and linear
    schedulers. The plots are saved to the test logs directory.

    Parameters
    ----------
    schedule_type : str
        Type of learning rate schedule ("cosine" or "linear").
    warmup_iters : int
        Number of warmup iterations.
    total_iters : int
        Total number of training iterations.
    """
    if warmup_iters >= total_iters:
        pytest.skip("warmup_iters must be less than total_iters")

    learning_rate = 5e-4
    decay_iters = total_iters - warmup_iters
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=learning_rate)

    if schedule_type == "cosine":
        scheduler = CosineWarmupScheduler(optimizer, warmup_iters=warmup_iters, decay_iters=decay_iters)
    else:
        scheduler = LinearWarmupScheduler(optimizer, warmup_iters=warmup_iters, start_factor=0.01)

    lrs = _collect_learning_rates(scheduler, total_iters)

    _create_and_save_plot(
        schedule_type,
        warmup_iters,
        total_iters,
        learning_rate,
        lrs,
    )

    assert len(lrs) == total_iters, f"Expected {total_iters} learning rate values, got {len(lrs)}"
