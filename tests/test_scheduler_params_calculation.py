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

    actual_cosine = call_kwargs["cosine_schedule_period_iters"]
    actual_warmup = call_kwargs["warmup_iters"]

    assert actual_cosine == expected_cosine_period, (
        f"Expected cosine_schedule_period_iters={expected_cosine_period}, got {actual_cosine}"
    )
    assert actual_warmup == expected_warmup_iters, f"Expected warmup_iters={expected_warmup_iters}, got {actual_warmup}"

    assert actual_cosine != 1.0, "Model received config fraction (1.0) instead of calculated value!"
    assert actual_warmup != 0.05, "Model received config fraction (0.05) instead of calculated value!"


def test_loaded_model_params_structure_compliance():
    """
    Tests the model initialization methods to ensure scheduler parameters
    are correctly passed from the computed values, not overridden by config fractions.
    """

    # Check that scheduler parameters are computed in _compute_training_schedule
    schedule_source = inspect.getsource(ModelRunner._compute_training_schedule)
    assert "warmup_iters" in schedule_source, "warmup_iters should be computed in _compute_training_schedule"
    assert "cosine_schedule_period_iters" in schedule_source, (
        "cosine_schedule_period_iters should be computed in _compute_training_schedule"
    )

    # Check Casanovo model initialization receives computed scheduler params
    casanovo_source = inspect.getsource(ModelRunner._initialize_casanovo_model)
    assert "warmup_iters" in casanovo_source, "Casanovo should receive warmup_iters parameter"
    assert "cosine_schedule_period_iters" in casanovo_source, (
        "Casanovo should receive cosine_schedule_period_iters parameter"
    )

    # Verify scheduler params are passed as function arguments, not from config
    lines = casanovo_source.split("\n")
    for line in lines:
        # Check that scheduler params are assigned from function arguments, not config
        if '"warmup_iters"' in line or "'warmup_iters'" in line:
            assert "warmup_iters" in line, "warmup_iters should be in the line"
            assert "self.config" not in line, "warmup_iters should use computed value from argument, not config"
        if '"cosine_schedule_period_iters"' in line or "'cosine_schedule_period_iters'" in line:
            assert "cosine_schedule_period_iters" in line, "cosine_schedule_period_iters should be in the line"
            assert "self.config" not in line, (
                "cosine_schedule_period_iters should use computed value from argument, not config"
            )

    # Check AlphaNovo model initialization receives computed scheduler params
    alphanovo_source = inspect.getsource(ModelRunner._initialize_alphanovo_model)
    assert "warmup_iters" in alphanovo_source, "AlphaNovo should receive warmup_iters parameter"
    assert "cosine_schedule_period_iters" in alphanovo_source, (
        "AlphaNovo should receive cosine_schedule_period_iters parameter"
    )
