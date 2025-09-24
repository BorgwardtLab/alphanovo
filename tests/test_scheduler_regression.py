"""Two critical tests to prevent the scheduler parameter override bug from recurring."""

import math
from unittest.mock import Mock, patch

from alphanovo.model.casanovo import Casanovo
from alphanovo.model.runner import ModelRunner


def test_model_runner_with_fractional_scheduler_params(test_config):
    """
    Tests ModelRunner with real config containing fractional scheduler parameters.
    Verifies that the model receives calculated values, not raw config fractions.
    """
    config = test_config()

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
    import ast
    import inspect

    import pytest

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

    dict_str = loaded_params_content.split("=", 1)[1].strip()
    try:
        expr = ast.parse(dict_str, mode="eval")
    except SyntaxError as parse_error:
        pytest.fail(f"Could not parse loaded_model_params dict: {parse_error}\nSnippet:\n{dict_str}")

    assert isinstance(expr.body, ast.Dict), "Expected a dict literal for loaded_model_params"

    loaded_keys = {k.value for k in expr.body.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}

    forbidden = {"warmup_iters", "cosine_schedule_period_iters"}
    overlap = forbidden & loaded_keys
    assert not overlap, (
        f"BUG DETECTED: Found forbidden scheduler keys in loaded_model_params: {sorted(overlap)}\n"
        f"This will cause the scheduler parameter override bug.\n"
        f"loaded_model_params keys: {sorted(loaded_keys)}\n"
        f"loaded_model_params snippet:\n{dict_str}"
    )

    expected = {"lr", "weight_decay", "train_label_smoothing"}
    missing = expected - loaded_keys
    assert not missing, (
        f"Test setup error: Missing expected keys in loaded_model_params: {sorted(missing)}\n"
        f"loaded_model_params keys: {sorted(loaded_keys)}\n"
        f"loaded_model_params snippet:\n{dict_str}"
    )
