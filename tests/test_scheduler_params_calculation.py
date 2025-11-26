"""Two critical tests to prevent the scheduler parameter override bug from recurring."""

import inspect
import math
from unittest.mock import MagicMock, patch

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.casanovo import Casanovo
from alphanovo.model.runner import ModelRunner


def test_model_runner_with_fractional_scheduler_params(test_config, alphabet):
    """
    Tests ModelRunner with real config containing fractional scheduler parameters.
    Verifies that the model receives calculated values, not raw config fractions.
    """
    config = test_config()
    # Force cosine schedule type for this test as we check for cosine params
    config.training.schedule_type = "cosine"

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
    expected_cosine_period = 1.0 * expected_total_iters
    expected_warmup_iters = 0.05 * expected_total_iters

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer

    # Create a Mock alphabet with necessary attributes for model initialization
    runner.alphabet = alphabet

    # Mock both Casanovo and AlphaNovo since we don't know which the config will use
    with (
        patch.object(runner, "_get_n_devices", return_value=1),
        patch.object(Casanovo, "__init__", return_value=None) as mock_casanovo_init,
        patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init,
    ):
        runner.initialize_model()

    # Check which model was initialized
    if mock_casanovo_init.called:
        call_kwargs = mock_casanovo_init.call_args[1]
    elif mock_alphanovo_init.called:
        call_kwargs = mock_alphanovo_init.call_args[1]
    else:
        raise AssertionError("Neither Casanovo nor AlphaNovo __init__ was called")

    # Scheduler parameters are now encapsulated in the scheduler_factory
    scheduler_factory = call_kwargs["scheduler_factory"]
    actual_cosine = scheduler_factory.keywords["cosine_schedule_period_iters"]
    actual_warmup = scheduler_factory.keywords["warmup_iters"]

    assert actual_cosine == expected_cosine_period, (
        f"Expected cosine_schedule_period_iters={expected_cosine_period}, got {actual_cosine}"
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
    expected_linear_total_iters = max(1, math.ceil(expected_warmup_iters))

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule
    runner.trainer = mock_trainer
    runner.alphabet = alphabet

    with (
        patch.object(runner, "_get_n_devices", return_value=1),
        patch.object(Casanovo, "__init__", return_value=None) as mock_casanovo_init,
        patch.object(AlphaNovo, "__init__", return_value=None) as mock_alphanovo_init,
    ):
        runner.initialize_model()

    if mock_casanovo_init.called:
        call_kwargs = mock_casanovo_init.call_args[1]
    elif mock_alphanovo_init.called:
        call_kwargs = mock_alphanovo_init.call_args[1]
    else:
        raise AssertionError("Neither Casanovo nor AlphaNovo __init__ was called")

    scheduler_factory = call_kwargs["scheduler_factory"]
    actual_total_iters = scheduler_factory.keywords["total_iters"]

    assert actual_total_iters == expected_linear_total_iters, (
        f"Expected LinearLR total_iters={expected_linear_total_iters}, got {actual_total_iters}"
    )
    assert actual_total_iters > 0, "LinearLR total_iters must be positive"


def test_loaded_model_params_structure_compliance():
    """
    Tests the model initialization methods to ensure scheduler factory
    is correctly passed.
    """
    # Check that scheduler parameters are computed in _compute_training_schedule
    schedule_source = inspect.getsource(ModelRunner._compute_training_schedule)
    assert "warmup_iters" in schedule_source, "warmup_iters should be computed in _compute_training_schedule"
    assert "cosine_schedule_period_iters" in schedule_source, (
        "cosine_schedule_period_iters should be computed in _compute_training_schedule"
    )

    # Check that initialization methods receive scheduler_factory parameter
    for method_name in ["_initialize_casanovo_model", "_initialize_alphanovo_model"]:
        method = getattr(ModelRunner, method_name)
        sig = inspect.signature(method)
        assert "scheduler_factory" in sig.parameters, f"{method_name} should receive scheduler_factory parameter"
