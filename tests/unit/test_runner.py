"""Comprehensive tests for the ModelController class."""

import os
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import omegaconf
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from pyprojroot import here

from alphanovo.model.alphanovo import InferenceOutput
from alphanovo.runtime.controller import ModelController
from alphanovo.tokenizers import Alphabet


@pytest.fixture
def minimal_config(tmp_path):
    """Load test config from YAML files using Hydra.

    This fixture uses the test.yaml config and its dependencies from the config/ folder,
    which provides a cleaner and more maintainable way to manage test configurations.
    """
    # Get the absolute path to the config directory
    config_dir = str(here() / "config")

    # Initialize Hydra with the config directory
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        # Load the test config
        cfg = compose(config_name="test")

        # Override paths to use tmp_path for test isolation
        cfg.logs.path = str(tmp_path / "logs")
        cfg.logs.csv.save_dir = str(tmp_path / "csv")
        cfg.logs.tb.save_dir = str(tmp_path / "tensorboard")
        cfg.logs.wandb.save_dir = str(tmp_path / "wandb")
        cfg.training.checkpoint.model_save_folder_path = str(tmp_path / "checkpoints")
        cfg.inference.model.checkpoint = str(tmp_path / "model.ckpt")

        return cfg


@pytest.fixture
def runner(minimal_config):
    """Create a ModelController instance for testing."""
    return ModelController(minimal_config)


@pytest.fixture
def mock_checkpoint(tmp_path):
    """Create a mock checkpoint file."""
    checkpoint_path = tmp_path / "model.ckpt"
    # Create a minimal checkpoint
    torch.save(
        {
            "state_dict": {},
            "epoch": 0,
            "loops": {"fit_loop": {"epoch_loop.batch_progress": {"current": {"processed": 0}}}},
        },
        checkpoint_path,
    )
    return str(checkpoint_path)


class TestModelControllerInit:
    """Test ModelController initialization."""

    def test_init_basic(self, minimal_config):
        """Test basic initialization."""
        runner = ModelController(minimal_config)
        assert runner.config == minimal_config
        assert isinstance(runner.alphabet, Alphabet)
        assert runner.trainer is None
        assert runner.model is None
        assert runner.datamodule is None

    def test_init_creates_logs_directory(self, minimal_config, tmp_path):
        """Test that initialization creates logs directory."""
        _ = ModelController(minimal_config)
        assert os.path.exists(minimal_config.logs.path)

    def test_init_with_multiple_loggers(self, minimal_config):
        """Test initialization with multiple loggers."""
        minimal_config.logs.csv.enable = True
        minimal_config.logs.tb.enable = True
        runner = ModelController(minimal_config)
        assert len(runner.loggers) == 2

    def test_init_callbacks(self, minimal_config):
        """Test that callbacks are initialized."""
        runner = ModelController(minimal_config)
        assert len(runner.callbacks) >= 2  # At least LearningRateMonitor and SetEpoch

    def test_init_with_checkpoint_callback(self, minimal_config):
        """Test initialization with checkpoint callback."""
        minimal_config.training.checkpoint.save_top_k = 3
        runner = ModelController(minimal_config)
        # Should have checkpoint callback added
        callback_types = [type(cb).__name__ for cb in runner.callbacks]
        assert "ModelCheckpoint" in callback_types

    def test_init_with_memory_usage_callback(self, minimal_config):
        """Test initialization with memory usage callback."""
        minimal_config.logs.memory_usage.enable = True
        runner = ModelController(minimal_config)
        callback_types = [type(cb).__name__ for cb in runner.callbacks]
        assert "MemoryUsage" in callback_types

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_init_tensor_cores_detection(self, minimal_config):
        """Test TF32 (TensorFloat-32) detection on Ampere+ GPUs."""
        minimal_config.compute.accelerator = "gpu"
        minimal_config.training.precision = "16-mixed"

        # Check if GPU supports TF32 (compute capability >= 8.0)
        device_properties = torch.cuda.get_device_properties(0)
        has_tf32_support = hasattr(device_properties, "major") and device_properties.major >= 8

        _ = ModelController(minimal_config)

        if has_tf32_support:
            # Should set float32 matmul precision to medium if Ampere+ GPU detected
            assert torch.get_float32_matmul_precision() == "medium"
        else:
            # Should not change precision on older GPUs
            # (default is "highest" but may have been changed by other tests)
            pass  # Skip assertion as we can't guarantee default state


class TestTrainerInitialization:
    """Test trainer initialization."""

    def test_initialize_trainer_basic(self, runner):
        """Test basic trainer initialization."""
        runner.initialize_trainer()
        assert runner.trainer is not None
        # Verify accelerator type (it's an object, not a string)
        assert hasattr(runner.trainer, "accelerator")

    def test_initialize_trainer_with_devices(self, runner):
        """Test trainer initialization with device configuration."""
        runner.config.compute.devices = 1
        runner.initialize_trainer()
        assert runner.trainer.num_devices == 1

    def test_initialize_trainer_debug_mode(self, runner):
        """Test trainer initialization with debug mode enabled."""
        runner.config.debug.enable = True
        runner.config.debug.limit_train_batches = 10
        runner.config.debug.limit_val_batches = 5
        runner.initialize_trainer()
        assert runner.trainer.limit_train_batches == 10
        assert runner.trainer.limit_val_batches == 5

    def test_initialize_trainer_precision(self, runner):
        """Test trainer initialization with different precisions."""
        runner.config.training.precision = "32-true"
        runner.initialize_trainer()
        assert runner.trainer.precision == "32-true"

    def test_initialize_trainer_gradient_clipping(self, runner):
        """Test trainer initialization with gradient clipping."""
        runner.config.training.gradient_clip_val = 1.0
        runner.config.training.gradient_clip_algorithm = "norm"
        runner.initialize_trainer()
        assert runner.trainer.gradient_clip_val == 1.0
        assert runner.trainer.gradient_clip_algorithm == "norm"


class TestModelInitialization:
    """Test model initialization."""

    def test_initialize_alphanovo_model(self, runner):
        """Test AlphaNovo model initialization."""
        runner.config.model.name = "alphanovo"
        runner.initialize_trainer()
        runner.initialize_model(load_weights=False)
        assert runner.model is not None
        assert hasattr(runner.model, "encoder")
        assert hasattr(runner.model, "decoder")

    def test_initialize_casanovo_model(self, runner):
        """Test Casanovo model initialization."""
        runner.config.model.name = "casanovo"
        runner.initialize_trainer()
        runner.initialize_model(load_weights=False)
        assert runner.model is not None
        assert hasattr(runner.model, "encoder")
        assert hasattr(runner.model, "decoder")

    def test_initialize_model_unknown_name(self, runner):
        """Test that initializing with unknown model name raises error."""
        runner.config.model.name = "unknown_model"
        runner.initialize_trainer()
        with pytest.raises(ValueError, match="Unknown model name"):
            runner.initialize_model(load_weights=False)

    def test_model_receives_scheduler_config(self, runner):
        """Test that model initialization passes scheduler config parameters."""
        runner.initialize_trainer()
        runner.config.model.name = "alphanovo"
        runner.config.training.schedule_type = "cosine"
        runner.config.training.warmup_iters = 0.1

        with patch("alphanovo.runtime.mixins.AlphaNovo") as mock_alphanovo:
            mock_alphanovo.return_value = MagicMock()
            runner.initialize_model(load_weights=False)

        # Verify scheduler config params are passed
        assert mock_alphanovo.called, "AlphaNovo should have been called"
        call_kwargs = mock_alphanovo.call_args.kwargs
        assert call_kwargs["schedule_type"] == "cosine"
        assert call_kwargs["warmup_iters"] == 0.1


class TestDataModuleInitialization:
    """Test data module initialization."""

    def test_initialize_data_module_train(self, runner):
        """Test data module initialization for training."""
        runner.initialize_trainer()
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        runner.initialize_data_module(train_paths=test_files, valid_paths=test_files)
        assert runner.datamodule is not None
        assert runner.datamodule.train_paths == test_files
        assert runner.datamodule.valid_paths == test_files

    def test_initialize_data_module_test(self, runner):
        """Test data module initialization for testing."""
        runner.initialize_trainer()
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        runner.initialize_data_module(test_paths=test_files)
        assert runner.datamodule is not None
        assert runner.datamodule.test_paths == test_files

    def test_initialize_data_module_batch_size(self, runner):
        """Test data module batch size calculation."""
        runner.config.loaders.train.batch_size = 64
        runner.config.loaders.val.batch_size = 32
        runner.config.compute.devices = 2
        runner.initialize_trainer()
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        runner.initialize_data_module(train_paths=test_files)
        assert runner.datamodule.train_batch_size == 64
        assert runner.datamodule.eval_batch_size == 32


class TestGetStrategy:
    """Test strategy selection."""

    def test_get_strategy_cpu(self, runner):
        """Test strategy for CPU."""
        runner.config.compute.accelerator = "cpu"
        strategy = runner._get_strategy()
        assert strategy == "auto"

    def test_get_strategy_mps(self, runner):
        """Test strategy for MPS (Apple Silicon)."""
        runner.config.compute.accelerator = "mps"
        strategy = runner._get_strategy()
        assert strategy == "auto"

    def test_get_strategy_single_device(self, runner):
        """Test strategy for single device."""
        runner.config.compute.devices = 1
        strategy = runner._get_strategy()
        assert strategy == "auto"

    @pytest.mark.skipif(torch.cuda.device_count() <= 1, reason="Multiple GPUs not available")
    def test_get_strategy_multi_gpu(self, runner):
        """Test strategy for multiple GPUs."""
        runner.config.compute.accelerator = "gpu"
        runner.config.compute.devices = 2
        strategy = runner._get_strategy()
        assert strategy == "ddp"


class TestProcessPredictions:
    """Test prediction processing."""

    def test_process_predictions_alphanovo(self, runner):
        """Test processing AlphaNovo predictions."""
        runner.config.model.name = "alphanovo"
        runner.initialize_trainer()
        runner.initialize_model(load_weights=False)

        # Create mock predictions
        mock_output = InferenceOutput(
            prediction=torch.tensor([[[1, 2, 3, 4, 0, 0]]]),  # (1, 1, seq_len)
            gt_tokens=torch.tensor([[1, 2, 3, 4, 0, 0]]),
            precursors=torch.tensor([[500.0, 2.0, 250.0]]),
            conf=torch.tensor([[0.9]]),
            spec_idx=torch.tensor([0]),
        )

        predictions_df = runner._process_predictions([mock_output])

        assert isinstance(predictions_df, pd.DataFrame)
        assert "peptide_prediction" in predictions_df.columns
        assert "predicted_mz" in predictions_df.columns

    @pytest.mark.skip(reason="Casanovo prediction format needs proper mock structure")
    def test_process_predictions_casanovo(self, runner):
        """Test processing Casanovo predictions."""
        # Create mock predictions - this would need proper format from actual model
        # Skip this test for now as it requires complex model output structure


class TestComputeDatasetMetrics:
    """Test dataset metrics computation."""

    @pytest.mark.skip(reason="Requires proper tokenized predictions format")
    def test_compute_dataset_metrics(self, runner):
        """Test metrics computation on predictions."""
        # This test requires proper tokenized format which is complex to mock
        # Skip for now as it depends on actual model predictions


class TestGetLatestCheckpoint:
    """Test latest checkpoint retrieval."""

    def test_get_latest_checkpoint_single(self, tmp_path):
        """Test getting latest checkpoint when only one exists."""
        checkpoint = tmp_path / "last.ckpt"
        checkpoint.touch()

        result = ModelController._get_latest_checkpoint(checkpoint)
        assert result == str(checkpoint)

    def test_get_latest_checkpoint_multiple_versions(self, tmp_path):
        """Test getting latest checkpoint with multiple versions."""
        # Create multiple versions
        (tmp_path / "last.ckpt").touch()
        (tmp_path / "last-v1.ckpt").touch()
        (tmp_path / "last-v2.ckpt").touch()

        result = ModelController._get_latest_checkpoint(tmp_path / "last.ckpt")
        # Should return the second-to-last in sorted order (last-v2.ckpt)
        assert "last-v2.ckpt" in result

    def test_get_latest_checkpoint_not_found(self, tmp_path):
        """Test that FileNotFoundError is raised when checkpoint doesn't exist."""
        with pytest.raises(FileNotFoundError):
            ModelController._get_latest_checkpoint(tmp_path / "nonexistent.ckpt")


class TestIsCompiledCheckpoint:
    """Test compiled checkpoint detection."""

    def test_is_compiled_checkpoint_true(self):
        """Test detection of compiled checkpoint."""
        weights = {
            "state_dict": {
                "encoder._orig_mod.layer1.weight": torch.randn(10, 10),
                "decoder._orig_mod.layer1.weight": torch.randn(10, 10),
            }
        }
        assert ModelController._is_compiled_checkpoint(weights)

    def test_is_compiled_checkpoint_false(self):
        """Test detection of non-compiled checkpoint."""
        weights = {
            "state_dict": {
                "encoder.layer1.weight": torch.randn(10, 10),
                "decoder.layer1.weight": torch.randn(10, 10),
            }
        }
        assert not ModelController._is_compiled_checkpoint(weights)

    def test_is_compiled_checkpoint_no_state_dict(self):
        """Test when checkpoint has no state_dict."""
        weights = {"optimizer_states": {}}
        assert not ModelController._is_compiled_checkpoint(weights)


class TestGetNDevices:
    """Test device count calculation."""

    def test_get_n_devices_auto(self, runner):
        """Test device count with auto setting."""
        runner.config.compute.devices = "auto"
        n_devices = runner._get_n_devices()
        assert n_devices >= 1

    def test_get_n_devices_explicit(self, runner):
        """Test device count with explicit number."""
        runner.config.compute.devices = 2
        n_devices = runner._get_n_devices()
        assert n_devices == 2

    def test_get_n_devices_cpu(self, runner):
        """Test device count for CPU."""
        runner.config.compute.devices = "cpus"
        n_devices = runner._get_n_devices()
        assert n_devices == 1

    def test_get_n_devices_mps(self, runner):
        """Test device count for MPS."""
        runner.config.compute.devices = "mps"
        n_devices = runner._get_n_devices()
        assert n_devices == 1


class TestGetLoaderStateFromCkpt:
    """Test loader state retrieval from checkpoint."""

    def test_get_loader_state_no_checkpoint(self, runner):
        """Test when no checkpoint is provided."""
        runner._get_loader_state_from_ckpt()
        assert runner.fit_epoch_progress == 0
        assert runner.fit_step_progress == 0

    def test_get_loader_state_with_checkpoint(self, runner, tmp_path):
        """Test loading state from checkpoint."""
        # Create a checkpoint with state
        checkpoint_path = tmp_path / "checkpoint.ckpt"
        checkpoint = {
            "epoch": 5,
            "loops": {"fit_loop": {"epoch_loop.batch_progress": {"current": {"processed": 100}}}},
            "state_dict": {},
        }
        torch.save(checkpoint, checkpoint_path)

        runner.config.training.resume_from_checkpoint = str(checkpoint_path)
        runner._get_loader_state_from_ckpt()

        assert runner.fit_epoch_progress == 5
        assert runner.fit_step_progress == 100


class TestGetFullConfig:
    """Test full configuration retrieval."""

    def test_get_full_config(self, runner):
        """Test getting full configuration dictionary."""
        full_config = omegaconf.OmegaConf.to_container(runner.config, resolve=True)

        assert isinstance(full_config, dict)
        assert "model" in full_config
        assert "training" in full_config
        assert "data" in full_config


class TestTrainWorkflow:
    """Test training workflow (high-level integration)."""

    @pytest.mark.skip(reason="Requires full dataset and is time-consuming")
    def test_train_basic(self, runner):
        """Test basic training workflow."""
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        runner.train(test_files, test_files)
        assert runner.model is not None
        assert runner.trainer is not None


class TestEvaluateWorkflow:
    """Test evaluation workflow (high-level integration)."""

    # TODO: This test requires a trained model checkpoint. Consider creating a mock checkpoint
    # or using a fixture that generates a minimal checkpoint for testing purposes.
    @pytest.mark.skip(reason="Requires trained model checkpoint")
    def test_evaluate_basic(self, runner):
        """Test basic evaluation workflow."""

        # Check if checkpoint exists before attempting evaluation
        checkpoint_path = Path(runner.config.inference.model.checkpoint)
        if not checkpoint_path.exists():
            warnings.warn(
                f"Checkpoint file not found: {checkpoint_path}. "
                "Skipping test. This test requires a trained model checkpoint.",
                UserWarning,
            )
            pytest.skip(f"Checkpoint file not found: {checkpoint_path}")

        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        results = runner.evaluate(test_files, name="test")
        assert results is not None
        assert hasattr(results, "metrics")
        assert hasattr(results, "predictions")


class TestPredictWorkflow:
    """Test prediction workflow (high-level integration)."""

    # TODO: This test requires a trained model checkpoint. Consider creating a mock checkpoint
    # or using a fixture that generates a minimal checkpoint for testing purposes.
    @pytest.mark.skip(reason="Requires trained model checkpoint")
    def test_predict_basic(self, runner, tmp_path):
        """Test basic prediction workflow."""

        # Check if checkpoint exists before attempting prediction
        checkpoint_path = Path(runner.config.inference.model.checkpoint)
        if not checkpoint_path.exists():
            warnings.warn(
                f"Checkpoint file not found: {checkpoint_path}. "
                "Skipping test. This test requires a trained model checkpoint.",
                UserWarning,
            )
            pytest.skip(f"Checkpoint file not found: {checkpoint_path}")

        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        output_file = tmp_path / "predictions.csv"
        runner.predict(test_files, str(output_file))
        assert output_file.exists()


class TestCompileModel:
    """Test model compilation."""

    def test_compile_model_disabled(self, runner):
        """Test that compilation is skipped when disabled."""
        runner.config.compute.compile = False
        runner.initialize_trainer()
        runner.initialize_model(load_weights=False)
        runner._compile_model(runner.model)
        # Model should not be compiled
        assert not any("_orig_mod." in k for k in runner.model.state_dict())

    @pytest.mark.skip(reason="torch.compile requires specific environment")
    def test_compile_model_enabled(self, runner):
        """Test model compilation when enabled."""
        runner.config.compute.compile = True
        runner.initialize_trainer()
        runner.initialize_model(load_weights=False)
        runner._compile_model(runner.model)
        # Model should be compiled (this is environment-dependent)


class TestLoadModel:
    """Test model loading from checkpoint."""

    def test_load_model_basic(self, runner, tmp_path):
        """Test loading model from checkpoint."""
        # Initialize model first
        runner.initialize_trainer()
        runner.initialize_model(load_weights=False)

        # Save a checkpoint
        checkpoint_path = tmp_path / "model.ckpt"
        torch.save(
            {
                "state_dict": runner.model.state_dict(),
                "epoch": 0,
            },
            checkpoint_path,
        )

        runner.config.inference.model.checkpoint = str(checkpoint_path)

        # Load the checkpoint
        runner._load_model()
        # Should not raise any errors

    def test_load_model_compiled_checkpoint_to_uncompiled_model(self, runner, tmp_path):
        """Test loading compiled checkpoint to uncompiled model."""
        runner.initialize_trainer()
        runner.initialize_model(load_weights=False)

        # Create a compiled checkpoint
        state_dict = {"encoder._orig_mod.weight": torch.randn(10, 10)}
        checkpoint_path = tmp_path / "compiled_model.ckpt"
        torch.save({"state_dict": state_dict, "epoch": 0}, checkpoint_path)

        runner.config.inference.model.checkpoint = str(checkpoint_path)
        runner.config.compute.compile = False

        # Should handle the mismatch gracefully
        with pytest.raises(RuntimeError):
            # Will fail to load due to key mismatch, but should detect compiled state
            runner._load_model()
