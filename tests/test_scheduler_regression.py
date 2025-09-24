"""Two critical tests to prevent the scheduler parameter override bug from recurring."""

import math
from unittest.mock import Mock, patch

from hydra import compose, initialize

from alphanovo.model.casanovo import Casanovo
from alphanovo.model.runner import ModelRunner


def test_model_runner_with_fractional_scheduler_params():
    """
    Tests ModelRunner with real config containing fractional scheduler parameters.
    Verifies that the model receives calculated values, not raw config fractions.
    """
    with initialize(version_base="1.3", config_path="../config"):
        config = compose(config_name="config")

        config.training.cosine_schedule_period_iters = 1.0  # FRACTION
        config.training.warmup_iters = 0.05
        config.training.max_epochs = 2
        config.loaders.train.batch_size = 32
        config.training.accumulate_grad_batches = 4

        config.logs.wandb.enable = False
        config.logs.system_resource_logger = False
        config.logs.model_summary.enable = False
        config.logs.memory_usage.enable = False
        config.training.checkpoint.save_top_k = None

    dataset_size = 1000
    mock_datamodule = Mock()
    mock_train_dataset = Mock()
    mock_train_dataset.__len__ = Mock(return_value=dataset_size)
    mock_datamodule.train_dataset = mock_train_dataset

    expected_total_iters = math.ceil(
        dataset_size
        * config.training.max_epochs
        / (config.loaders.train.batch_size * config.training.accumulate_grad_batches)
    )
    expected_cosine_period = 1.0 * expected_total_iters
    expected_warmup_iters = 0.05 * expected_total_iters

    runner = ModelRunner(config)
    runner.datamodule = mock_datamodule

    from alphanovo.tokenizers import Alphabet

    runner.alphabet = Mock(spec=Alphabet)

    with (
        patch.object(runner, "_get_n_devices", return_value=1),
        patch.object(Casanovo, "__init__", return_value=None) as mock_casanovo_init,
    ):
        runner.initialize_model()

    assert mock_casanovo_init.called
    call_kwargs = mock_casanovo_init.call_args[1]

    actual_cosine = call_kwargs["cosine_schedule_period_iters"]
    actual_warmup = call_kwargs["warmup_iters"]

    assert actual_cosine == expected_cosine_period, (
        f"Expected cosine_schedule_period_iters={expected_cosine_period}, got {actual_cosine}"
    )
    assert actual_warmup == expected_warmup_iters, f"Expected warmup_iters={expected_warmup_iters}, got {actual_warmup}"

    assert actual_cosine != 1.0, "BUG: Model received config fraction (1.0) instead of calculated value!"
    assert actual_warmup != 0.05, "BUG: Model received config fraction (0.05) instead of calculated value!"

    print(f"✓ Calculated scheduler params correctly: cosine={actual_cosine}, warmup={actual_warmup}")


def test_loaded_model_params_structure_compliance():
    """
    Tests the actual source code structure to ensure loaded_model_params
    never contains scheduler parameters.
    """
    import inspect

    source = inspect.getsource(ModelRunner.initialize_model)

    lines = source.split("\n")
    loaded_model_params_start = None
    loaded_model_params_end = None

    for i, line in enumerate(lines):
        if "loaded_model_params = {" in line:
            loaded_model_params_start = i
        elif loaded_model_params_start is not None and line.strip() == "}":
            loaded_model_params_end = i
            break

    assert loaded_model_params_start is not None, "Could not find loaded_model_params definition in source"
    assert loaded_model_params_end is not None, "Could not find end of loaded_model_params definition"

    loaded_params_lines = lines[loaded_model_params_start : loaded_model_params_end + 1]
    loaded_params_content = "\n".join(loaded_params_lines)

    forbidden_patterns = [
        '"warmup_iters"',
        "'warmup_iters'",
        '"cosine_schedule_period_iters"',
        "'cosine_schedule_period_iters'",
    ]

    for pattern in forbidden_patterns:
        assert pattern not in loaded_params_content, (
            f"BUG DETECTED: Found {pattern} in loaded_model_params!\n"
            f"This will cause the scheduler parameter override bug.\n"
            f"loaded_model_params content:\n{loaded_params_content}"
        )

    allowed_patterns = ['"lr"', '"weight_decay"', '"train_label_smoothing"']
    for pattern in allowed_patterns:
        assert pattern in loaded_params_content, f"Test setup error: Expected {pattern} in loaded_model_params"
