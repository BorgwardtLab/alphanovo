"""Tests for scheduler configuration passed from ModelController to models.

These tests verify that scheduler configuration parameters (schedule_type, warmup_iters)
are correctly passed from the controller to the model. The actual schedule computation now
happens in the model's configure_optimizers() using Lightning's trainer.estimated_stepping_batches
for accurate step counts.
"""

import inspect
from unittest.mock import MagicMock, patch

from alphanovo.model.alphanovo import AlphaNovo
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
    for method_name in ["_initialize_alphanovo_model"]:
        method = getattr(ModelController, method_name)
        source = inspect.getsource(method)
        assert "schedule_type" in source, f"{method_name} should pass schedule_type"
        assert "warmup_iters" in source, f"{method_name} should pass warmup_iters"
