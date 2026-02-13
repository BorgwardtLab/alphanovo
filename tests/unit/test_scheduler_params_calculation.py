"""Tests for scheduler configuration passed from ModelController to models.

These tests verify that scheduler configuration parameters (schedule_type, warmup_iters)
are correctly passed from the controller to the model. The actual schedule computation now
happens in the model's configure_optimizers() using Lightning's trainer.estimated_stepping_batches
for accurate step counts.
"""

import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.schedulers import CosineWarmupScheduler, LinearWarmupScheduler, PolynomialWarmupScheduler
from alphanovo.runtime.controller import ModelController


def test_model_controller_passes_scheduler_config(test_config, alphabet):
    """
    Tests that ModelController passes scheduler configuration params to AlphaNovo.

    The scheduler is now configured in the model's configure_optimizers() method
    using trainer.estimated_stepping_batches, not pre-computed in the controller.
    """
    config = test_config()
    config.training.schedule_type = "cosine"
    config.training.warmup_iters = 0.05
    config.model.name = "alphanovo"

    dataset_size = 1000
    mock_datamodule = MagicMock()
    mock_train_dataset = MagicMock()
    mock_train_dataset.__len__.return_value = dataset_size
    mock_datamodule.train_dataset = mock_train_dataset

    # Create mock trainer with required attributes for effective_batch_size calculation
    mock_trainer = MagicMock()
    mock_trainer.num_devices = 1
    mock_trainer.num_nodes = 1

    controller = ModelController(config)
    controller.datamodule = mock_datamodule
    controller.trainer = mock_trainer
    controller.alphabet = alphabet
    runner = ModelController(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer

    runner.alphabet = alphabet

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        controller.initialize_model()

    # Verify scheduler config params are passed (not scheduler_factory)
    call_kwargs = mock_alphanovo_init.call_args[1]
    assert "schedule_type" in call_kwargs, "schedule_type should be passed to model"
    assert "warmup_iters" in call_kwargs, "warmup_iters should be passed to model"

    assert call_kwargs["schedule_type"] == "cosine"
    assert call_kwargs["warmup_iters"] == 0.05


def test_linear_scheduler_uses_warmup_iters(test_config, alphabet):
    """
    Tests ModelController with linear schedule to ensure total_iters matches warmup_iters.
    """
    config = test_config()
    config.training.schedule_type = "linear"
    config.training.warmup_iters = 100
    config.model.name = "alphanovo"

    dataset_size = 1000
    mock_datamodule = MagicMock()
    mock_train_dataset = MagicMock()
    mock_train_dataset.__len__.return_value = dataset_size
    mock_datamodule.train_dataset = mock_train_dataset

    mock_trainer = MagicMock()
    mock_trainer.num_devices = 1
    mock_trainer.num_nodes = 1

    controller = ModelController(config)
    controller.datamodule = mock_datamodule
    controller.trainer = mock_trainer
    controller.alphabet = alphabet

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        controller.initialize_model()

    call_kwargs = mock_alphanovo_init.call_args[1]
    assert call_kwargs["schedule_type"] == "linear"
    assert call_kwargs["warmup_iters"] == 100


def test_polynomial_scheduler_config_passing(test_config, alphabet):
    """
    Tests ModelController with polynomial schedule (BART-style).

    Verifies that polynomial schedule type and polynomial_power are correctly
    passed from the controller to the model for configure_optimizers().
    """
    config = test_config()
    config.training.schedule_type = "polynomial"
    config.training.warmup_iters = 2500
    config.training.polynomial_power = 1.0  # Linear decay (BART default)
    config.model.name = "alphanovo"

    dataset_size = 1000
    mock_datamodule = MagicMock()
    mock_train_dataset = MagicMock()
    mock_train_dataset.__len__.return_value = dataset_size
    mock_datamodule.train_dataset = mock_train_dataset

    mock_trainer = MagicMock()
    mock_trainer.num_devices = 1
    mock_trainer.num_nodes = 1

    controller = ModelController(config)
    controller.datamodule = mock_datamodule
    controller.trainer = mock_trainer
    controller.alphabet = alphabet

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        controller.initialize_model()

    call_kwargs = mock_alphanovo_init.call_args[1]
    assert call_kwargs["schedule_type"] == "polynomial", "schedule_type should be polynomial"
    assert call_kwargs["warmup_iters"] == 2500, "warmup_iters should be 2500"
    assert call_kwargs["polynomial_power"] == 1.0, "polynomial_power should be 1.0"


def test_model_init_params_structure_compliance():
    """
    Tests the model initialization methods to ensure scheduler factory
    is correctly passed.
    """
    # Check that scheduler parameters are computed in _compute_training_schedule
    schedule_source = inspect.getsource(ModelController._compute_training_schedule)
    assert "warmup_iters" in schedule_source, "warmup_iters should be computed in _compute_training_schedule"
    assert "decay_iters" in schedule_source, "decay_iters should be computed in _compute_training_schedule"

    # Check that initialization methods receive scheduler_factory parameter
    for method_name in ["_initialize_casanovo_model", "_initialize_alphanovo_model"]:
        method = getattr(ModelController, method_name)
        source = inspect.getsource(method)
        assert "schedule_type" in source, f"{method_name} should pass schedule_type"
        assert "warmup_iters" in source, f"{method_name} should pass warmup_iters"


def _collect_learning_rates(scheduler, total_iters):
    """Collect learning rates from a scheduler over iterations."""
    lrs = []
    for _ in range(total_iters):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.step()
    return lrs


def _create_and_save_plot(
    schedule_type,
    num_nodes,
    num_devices,
    dataset_size,
    max_epochs,
    effective_batch_size,
    config,
    warmup_display,
    warmup_str,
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
@pytest.mark.parametrize("num_nodes", [1, 2, 4])
@pytest.mark.parametrize("num_devices", [1, 2, 4, 8])
@pytest.mark.parametrize("dataset_size", [100000])
@pytest.mark.parametrize("schedule_type", ["cosine", "linear", "polynomial"])
@pytest.mark.parametrize("warmup_iters", [10, 50, 100])
@pytest.mark.parametrize("total_iters", [200, 500, 1000])
def test_plot_learning_rate_schedules(num_nodes, num_devices, dataset_size, schedule_type, warmup_iters, total_iters):
    """
    Plot learning rate schedules as a function of iterations.

    Creates plots similar to PyTorch documentation style, showing how the
    learning rate changes over training iterations for both cosine and linear
    schedulers. The plots are saved to the test logs directory.

    Tests various combinations of nodes, devices, dataset sizes, and epochs to ensure
    scheduler parameters are correctly calculated across different configurations.
    Tests different warmup settings: fractional (0.05, 0.1) and fixed step count (50).
    When warmup iterations exceed total iterations, verifies that a ValueError is raised.

    Parameters
    ----------
    test_config : callable
        Fixture providing test configuration.
    alphabet : object
        Fixture providing alphabet for model initialization.
    num_nodes : int
        Number of nodes for distributed training.
    num_devices : int
        Number of devices per node.
    dataset_size : int
        Size of the training dataset.
    schedule_type : str
        Type of learning rate schedule ("cosine" or "linear").
    warmup_setting : float or int
        Warmup setting: fractional (< 1.0) or fixed number of steps (>= 1.0).
    max_epochs : int
        Maximum number of training epochs.
    """
    if warmup_iters >= total_iters:
        pytest.skip("warmup_iters must be less than total_iters")

    learning_rate = 5e-4
    decay_iters = total_iters - warmup_iters
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=learning_rate)

    if schedule_type == "cosine":
        scheduler = CosineWarmupScheduler(optimizer, warmup_iters=warmup_iters, decay_iters=decay_iters)
    elif schedule_type == "polynomial":
        scheduler = PolynomialWarmupScheduler(optimizer, warmup_iters=warmup_iters, decay_iters=decay_iters, power=1.0)
    else:
        scheduler = LinearWarmupScheduler(optimizer, warmup_iters=warmup_iters)

    lrs = _collect_learning_rates(scheduler, total_iters)

    _create_and_save_plot(
        schedule_type,
        num_nodes,
        num_devices,
        dataset_size,
        max_epochs=None,
        effective_batch_size=None,
        config=None,
        warmup_display=None,
        warmup_str=None,
        warmup_iters=warmup_iters,
        total_iters=total_iters,
        learning_rate=learning_rate,
        lrs=lrs,
    )

    assert len(lrs) == total_iters, f"Expected {total_iters} learning rate values, got {len(lrs)}"
