"""Two critical tests to prevent the scheduler parameter override bug from recurring."""

import inspect
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import pytest
import torch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.casanovo import Casanovo
from alphanovo.runner import ModelRunner


def test_model_runner_with_fractional_scheduler_params(test_config, alphabet):
    """
    Tests ModelRunner with real config containing fractional scheduler parameters.
    Verifies that the model receives calculated values, not raw config fractions.
    """
    config = test_config()
    config.training.schedule_type = "cosine"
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

    expected_total_iters = math.ceil(
        dataset_size
        * config.training.max_epochs
        / (
            config.loaders.train.batch_size
            * config.training.accumulate_grad_batches
            * mock_trainer.num_devices
            * mock_trainer.num_nodes
        )
    )
    expected_warmup_iters = 0.05 * expected_total_iters
    expected_cosine_period = expected_total_iters - expected_warmup_iters

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer

    runner.alphabet = alphabet

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        runner.initialize_model()

    scheduler_factory = mock_alphanovo_init.call_args[1]["scheduler_factory"]
    actual_cosine = scheduler_factory.keywords["decay_iters"]
    actual_warmup = scheduler_factory.keywords["warmup_iters"]

    assert actual_cosine == expected_cosine_period, (
        f"Expected decay_iters={expected_cosine_period}, got {actual_cosine}"
    )
    assert actual_warmup == expected_warmup_iters, f"Expected warmup_iters={expected_warmup_iters}, got {actual_warmup}"

    assert actual_cosine != 1.0, "Model received config fraction (1.0) instead of calculated value!"
    assert actual_warmup != 0.05, "Model received config fraction (0.05) instead of calculated value!"


def test_linear_scheduler_uses_warmup_iters(test_config, alphabet):
    """
    Tests ModelRunner with linear schedule to ensure total_iters matches warmup_iters.
    """
    config = test_config()
    config.training.schedule_type = "linear"
    config.model.name = "alphanovo"

    dataset_size = 1000
    mock_datamodule = MagicMock()
    mock_train_dataset = MagicMock()
    mock_train_dataset.__len__.return_value = dataset_size
    mock_datamodule.train_dataset = mock_train_dataset

    mock_trainer = MagicMock()
    mock_trainer.num_devices = 1
    mock_trainer.num_nodes = 1

    expected_total_iters = math.ceil(
        dataset_size
        * config.training.max_epochs
        / (
            config.loaders.train.batch_size
            * config.training.accumulate_grad_batches
            * mock_trainer.num_devices
            * mock_trainer.num_nodes
        )
    )
    expected_warmup_iters = (
        config.training.warmup_iters * expected_total_iters
        if config.training.warmup_iters < 1.0
        else config.training.warmup_iters
    )
    expected_warmup_iters = int(expected_warmup_iters)
    expected_non_warmup_iters = int(expected_total_iters - expected_warmup_iters)
    expected_linear_total_iters = expected_warmup_iters + expected_non_warmup_iters

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer
    runner.alphabet = alphabet

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        runner.initialize_model()

    scheduler_factory = mock_alphanovo_init.call_args[1]["scheduler_factory"]

    # Create scheduler and verify it works correctly
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=config.training.learning_rate)
    scheduler = scheduler_factory(optimizer)

    # Verify the scheduler runs for the expected number of iterations
    lrs = []
    for _ in range(expected_linear_total_iters):
        lrs.append(scheduler.get_last_lr()[0])
        scheduler.step()

    # Verify warmup phase: LR should increase from start_factor to 1.0
    if expected_warmup_iters > 0:
        warmup_start_lr = lrs[0]
        warmup_end_lr = lrs[int(expected_warmup_iters) - 1] if expected_warmup_iters > 1 else lrs[0]
        expected_start_factor = config.training.linear.start_factor
        assert abs(warmup_start_lr - config.training.learning_rate * expected_start_factor) < 1e-6, (
            f"Warmup should start at {config.training.learning_rate * expected_start_factor}, got {warmup_start_lr}"
        )
        assert abs(warmup_end_lr - config.training.learning_rate) < 1e-6, (
            f"Warmup should end at {config.training.learning_rate}, got {warmup_end_lr}"
        )

    # Verify constant phase: LR should stay at 1.0 after warmup
    # Note: warmup includes last_epoch from 0 to warmup_iters (inclusive),
    # so constant phase starts at last_epoch = warmup_iters + 1
    if expected_non_warmup_iters > 0:
        constant_start_idx = int(expected_warmup_iters) + 1
        constant_lr = lrs[constant_start_idx] if constant_start_idx < len(lrs) else lrs[-1]
        assert abs(constant_lr - config.training.learning_rate) < 1e-6, (
            f"After warmup, LR should be constant at {config.training.learning_rate}, got {constant_lr}"
        )

    assert len(lrs) == expected_linear_total_iters, (
        f"Expected {expected_linear_total_iters} learning rate values, got {len(lrs)}"
    )


def test_loaded_model_params_structure_compliance():
    """
    Tests the model initialization methods to ensure scheduler factory
    is correctly passed.
    """
    # Check that scheduler parameters are computed in _compute_training_schedule
    schedule_source = inspect.getsource(ModelRunner._compute_training_schedule)
    assert "warmup_iters" in schedule_source, "warmup_iters should be computed in _compute_training_schedule"
    assert "decay_iters" in schedule_source, "decay_iters should be computed in _compute_training_schedule"

    # Check that initialization methods receive scheduler_factory parameter
    for method_name in ["_initialize_casanovo_model", "_initialize_alphanovo_model"]:
        method = getattr(ModelRunner, method_name)
        sig = inspect.signature(method)
        assert "scheduler_factory" in sig.parameters, f"{method_name} should receive scheduler_factory parameter"


def _setup_mock_runner(
    test_config, alphabet, num_nodes, num_devices, dataset_size, schedule_type, warmup_setting, max_epochs
):
    """Set up mock datamodule, trainer, and ModelRunner for testing."""
    mock_datamodule = MagicMock()
    mock_train_dataset = MagicMock()
    mock_train_dataset.__len__.return_value = dataset_size
    mock_datamodule.train_dataset = mock_train_dataset

    mock_trainer = MagicMock(num_devices=num_devices, num_nodes=num_nodes)

    config = test_config()
    config.training.schedule_type = schedule_type
    config.training.warmup_iters = warmup_setting
    config.training.max_epochs = max_epochs
    config.model.name = "alphanovo"

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer
    runner.alphabet = alphabet

    return runner, config


def _collect_learning_rates(scheduler_factory, config, total_iters):
    """Create scheduler and collect learning rates over iterations."""
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=config.training.learning_rate)
    scheduler = scheduler_factory(optimizer)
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
    lrs,
):
    """Create and save learning rate schedule plot."""
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    ax.plot(range(total_iters), lrs, linewidth=2)
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Learning Rate", fontsize=12)
    ax.set_title(
        f"Learning Rate: {schedule_type.capitalize()}\nNodes: {num_nodes}, Devices: {num_devices}, Dataset: {dataset_size}, Epochs: {max_epochs}, Effective Batch Size: {effective_batch_size} (batch={config.loaders.train.batch_size}, acc={config.training.accumulate_grad_batches}), Warmup: {warmup_display}",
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
    plt.savefig(
        out_path
        / f"lr_schedule_{schedule_type}_n{num_nodes}_d{num_devices}_ds{dataset_size}_e{max_epochs}_{warmup_str}_iterations.pdf",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


@pytest.mark.skip(reason="Skipping test_plot_learning_rate_schedules because it's slow.")
@pytest.mark.parametrize("num_nodes", [1, 2, 4])
@pytest.mark.parametrize("num_devices", [1, 2, 4, 8])
@pytest.mark.parametrize("dataset_size", [100000])
@pytest.mark.parametrize("schedule_type", ["cosine", "linear"])
@pytest.mark.parametrize("warmup_setting", [0.05, 0.1, 50])
@pytest.mark.parametrize("max_epochs", [1, 5, 10])
def test_plot_learning_rate_schedules(
    test_config, alphabet, num_nodes, num_devices, dataset_size, schedule_type, warmup_setting, max_epochs
):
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
    runner, config = _setup_mock_runner(
        test_config, alphabet, num_nodes, num_devices, dataset_size, schedule_type, warmup_setting, max_epochs
    )

    total_iters = math.ceil(dataset_size * config.training.max_epochs / runner.effective_batch_size)
    expected_warmup_iters = warmup_setting * total_iters if warmup_setting < 1.0 else warmup_setting

    if warmup_setting >= 1.0 and expected_warmup_iters > total_iters:
        with pytest.raises(ValueError, match=r"Warmup iterations.*cannot exceed total iterations"):
            runner.initialize_model()
        return

    with patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init:
        runner.initialize_model()

    scheduler_factory = mock_alphanovo_init.call_args[1]["scheduler_factory"]
    lrs = _collect_learning_rates(scheduler_factory, config, total_iters)

    warmup_iters = (
        scheduler_factory.keywords.get("warmup_iters", expected_warmup_iters)
        if hasattr(scheduler_factory, "keywords")
        else expected_warmup_iters
    )
    warmup_display = f"{warmup_setting:.0%}" if warmup_setting < 1.0 else f"{int(warmup_setting)} steps"
    warmup_str = f"w{int(warmup_setting * 100)}pct" if warmup_setting < 1.0 else f"w{int(warmup_setting)}"
    effective_batch_size = (
        config.loaders.train.batch_size * config.training.accumulate_grad_batches * num_devices * num_nodes
    )

    _create_and_save_plot(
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
        lrs,
    )

    assert len(lrs) == total_iters, f"Expected {total_iters} learning rate values, got {len(lrs)}"
