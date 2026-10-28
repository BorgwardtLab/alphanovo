"""Comprehensive tests for the ModelController class."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import omegaconf
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.pytorch.strategies import DDPStrategy
from pyprojroot import here

from alphanovo.model.alphanovo import InferenceOutput
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.runtime.controller import ModelController
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import format_metrics


@pytest.fixture
def controller(minimal_config):
    """Create a ModelController instance for testing."""
    checkpoint_path = here() / "tests/test_data/tiny_alphanovo.ckpt"
    minimal_config.inference.model.checkpoint = str(checkpoint_path)
    return ModelController(minimal_config)


@pytest.fixture
def checkpoint_metadata(controller):
    return {
        "alphanovo_decoder_directions": ("n_to_c", "c_to_n"),
        "alphanovo_alphabet": controller.alphabet.checkpoint_state(),
    }


class TestInferenceConfig:
    """Test the dedicated inference root config (config/inference.yaml)."""

    def test_inference_root_applies_inference_mode_overrides(self):
        config_dir = str(here() / "config")
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="inference")

        assert cfg.model.n_beams == 10
        assert cfg.model.num_return_sequences == 20
        assert cfg.model.prediction_method == "constrained"
        assert cfg.model.use_constraints is False
        assert cfg.inference.precursor_match_mode == "window"
        assert cfg.inference.deterministic is False
        assert cfg.preprocessing.min_intensity == 0.0
        assert cfg.training.multi_objective.enabled is False
        assert cfg.logs.wandb.enable is False
        assert cfg.logs.comet.enable is False

    def test_inference_config_has_no_unused_context_override(self):
        config_dir = str(here() / "config")
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="inference")

        assert "context_path" not in cfg.inference

    def test_test_inference_config_disables_speclib_export(self):
        config_dir = str(here() / "config")
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="test")

        assert cfg.inference.save_speclib is False
        assert "context_path" not in cfg.inference

    def test_inference_overrides_yield_to_cli(self):
        config_dir = str(here() / "config")
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="inference", overrides=["model.n_beams=5"])

        assert cfg.model.n_beams == 5

    def test_training_root_is_unaffected(self):
        config_dir = str(here() / "config")
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="train")

        assert cfg.training.multi_objective.enabled is True
        assert cfg.model.prediction_method != "constrained"
        assert cfg.model.use_constraints is True
        assert cfg.inference.precursor_match_mode == "ppm"


class TestModelControllerInit:
    """Test ModelController initialization."""

    def test_init_basic(self, minimal_config):
        """Test basic initialization."""
        controller = ModelController(minimal_config)
        assert controller.config == minimal_config
        assert isinstance(controller.alphabet, Alphabet)
        assert controller.trainer is None
        assert controller.model is None
        assert controller.datamodule is None

    def test_init_creates_logs_directory(self, minimal_config, tmp_path):
        """Test that initialization creates logs directory."""
        _ = ModelController(minimal_config)
        assert os.path.exists(minimal_config.logs.path)

    def test_init_with_multiple_loggers(self, minimal_config):
        """Test initialization with multiple loggers."""
        minimal_config.logs.csv.enable = True
        minimal_config.logs.tb.enable = True
        controller = ModelController(minimal_config)
        assert len(controller.loggers) == 2

    def test_init_callbacks(self, minimal_config):
        """Test that callbacks are initialized."""
        controller = ModelController(minimal_config)
        # SetEpoch is always added; LearningRateMonitor is added when loggers are enabled
        assert len(controller.callbacks) >= 1  # At least SetEpoch
        callback_types = [type(cb).__name__ for cb in controller.callbacks]
        assert "SetEpoch" in callback_types

    def test_init_with_checkpoint_callback(self, minimal_config):
        """Test initialization with checkpoint callback."""
        minimal_config.training.checkpoint.save_top_k = 3
        controller = ModelController(minimal_config)
        # Should have checkpoint callback added
        callback_types = [type(cb).__name__ for cb in controller.callbacks]
        assert "ModelCheckpoint" in callback_types

    def test_checkpoint_monitor_uses_val_pep_recall(self, minimal_config):
        """Test best checkpoint callback monitors validation peptide recall."""
        minimal_config.training.checkpoint.save_top_k = 3
        controller = ModelController(minimal_config)

        checkpoint_callbacks = [cb for cb in controller.callbacks if type(cb).__name__ == "ModelCheckpoint"]
        monitored_callbacks = [cb for cb in checkpoint_callbacks if cb.monitor is not None]

        assert len(monitored_callbacks) == 1
        assert monitored_callbacks[0].monitor == "val/pep_recall"
        assert monitored_callbacks[0].mode == "max"

    def test_init_with_memory_usage_callback(self, minimal_config):
        """Test initialization with memory usage callback."""
        minimal_config.logs.memory_usage.enable = True
        controller = ModelController(minimal_config)
        callback_types = [type(cb).__name__ for cb in controller.callbacks]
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

    def test_initialize_trainer_basic(self, controller):
        """Test basic trainer initialization."""
        controller.initialize_trainer()
        assert controller.trainer is not None
        # Verify accelerator type (it's an object, not a string)
        assert hasattr(controller.trainer, "accelerator")

    @pytest.mark.parametrize("inference_deterministic", [False, True])
    def test_determinism_follows_trainer_purpose(self, controller, inference_deterministic):
        controller.config.inference.deterministic = inference_deterministic
        controller.config.training.deterministic = not inference_deterministic

        with patch("alphanovo.runtime.controller.pl.Trainer") as trainer:
            controller._initialize_inference_trainer()
            assert trainer.call_args.kwargs["deterministic"] is inference_deterministic
            controller._initialize_training_trainer()
            assert trainer.call_args.kwargs["deterministic"] is not inference_deterministic

    def test_release_inference_data_drops_datamodule_and_rebuilds_trainer(self, controller):
        controller._initialize_inference_trainer()
        old_trainer = controller.trainer
        controller.datamodule = object()

        controller.release_inference_data()

        assert controller.datamodule is None
        assert controller.trainer is not None
        assert controller.trainer is not old_trainer

    def test_initialize_trainer_with_devices(self, controller):
        """Test trainer initialization with device configuration."""
        controller.config.compute.devices = 1
        controller.initialize_trainer()
        assert controller.trainer.num_devices == 1

    def test_initialize_trainer_debug_mode(self, controller):
        """Test trainer initialization with debug mode enabled."""
        controller.config.debug.enable = True
        controller.config.debug.limit_train_batches = 10
        controller.config.debug.limit_val_batches = 5
        controller.initialize_trainer()
        assert controller.trainer.limit_train_batches == 10
        assert controller.trainer.limit_val_batches == 5

    def test_initialize_trainer_precision(self, controller):
        """Test trainer initialization with different precisions."""
        controller.config.training.precision = "32-true"
        controller.initialize_trainer()
        assert controller.trainer.precision == "32-true"

    def test_initialize_trainer_gradient_clipping(self, controller):
        """Test trainer initialization with gradient clipping."""
        controller.config.training.gradient_clip_val = 1.0
        controller.config.training.gradient_clip_algorithm = "norm"
        controller.initialize_trainer()
        assert controller.trainer.gradient_clip_val == 1.0
        assert controller.trainer.gradient_clip_algorithm == "norm"


class TestModelInitialization:
    """Test model initialization."""

    def test_load_model_uses_cpu_map_location(self, controller, checkpoint_metadata):
        """Test checkpoint loading deserializes tensors onto CPU first."""
        controller.initialize_model(load_weights=False)
        state_dict = controller.model.state_dict()

        with patch(
            "alphanovo.runtime.mixins.torch.load",
            return_value={
                "state_dict": state_dict,
                **checkpoint_metadata,
            },
        ) as mock_load:
            controller._load_model()

        assert mock_load.call_args.kwargs["map_location"] == "cpu"

    def test_initialize_data_module_allows_test_only_in_memory_fragment_annotation(self, controller):
        """Test test-only inference can use in-memory datasets with fragment heads present."""
        controller.config.training.multi_objective.enabled = True
        controller.config.training.multi_objective.fragment_annotation.enabled = True
        controller.config.data.dataset_type = "in_memory"

        controller.initialize_data_module(test_paths=str(here() / "tests/test_data/Homo_sapiens.hdf"))
        controller.datamodule.setup(stage="test")

        assert controller.datamodule.test_dataset is not None

    def test_initialize_model_unknown_name(self, controller):
        """Test that initializing with unknown model name raises error."""
        controller.config.model.name = "unknown_model"
        controller.initialize_trainer()
        with pytest.raises(ValueError, match="Unknown model name"):
            controller.initialize_model(load_weights=False)

    def test_model_receives_scheduler_config(self, controller):
        """Test that model initialization passes scheduler config parameters."""
        controller.initialize_trainer()
        controller.config.model.name = "alphanovo"
        controller.config.training.schedule_type = "cosine"
        controller.config.training.warmup_iters = 0.1
        controller.config.training.polynomial_power = 0.75

        with patch("alphanovo.runtime.mixins.AlphaNovo") as mock_alphanovo:
            mock_alphanovo.return_value = MagicMock()
            controller.initialize_model(load_weights=False)

        # Verify scheduler config params are passed
        assert mock_alphanovo.called, "AlphaNovo should have been called"
        call_kwargs = mock_alphanovo.call_args.kwargs
        assert call_kwargs["schedule_type"] == "cosine"
        assert call_kwargs["warmup_iters"] == 0.1
        assert call_kwargs["polynomial_power"] == 0.75
        assert call_kwargs["precursor_match_mode"] == controller.config.inference.precursor_match_mode
        assert call_kwargs["gradient_cosine_interval"] == controller.config.training.gradient_cosine_interval

    def test_non_default_decode_direction_selects_inference_decoder_only(self, controller):
        controller.config.model.decode_direction = "c_to_n"

        controller.initialize_model(load_weights=False)
        controller.initialize_data_module()

        assert controller.model.decode_direction == "c_to_n"
        assert controller.model.decoder is controller.model.decoders["c_to_n"]


class TestDataModuleInitialization:
    """Test data module initialization."""

    def test_streaming_datamodule_normalizes_singleton_test_path(self):
        """Streaming datamodules should unwrap singleton split-path lists."""
        datamodule = DeNovoDataModule(
            test_paths=["validation"],
            dataset_type="streaming",
            preprocessing=MagicMock(),
            alphabet=Alphabet(),
            hf_shuffle_buffer_size=1,
            precursor_match_mode="window",
        )

        assert datamodule.test_paths == "validation"

    def test_fragment_loss_loads_all_training_fragment_fields(self, controller):
        controller.config.data.dataset_type = "streaming"
        with omegaconf.open_dict(controller.config.data):
            controller.config.data.hf_streaming = {"shuffle_buffer_size": 100, "precursor_input": "observed"}
        controller.config.training.multi_objective.enabled = True
        controller.config.training.multi_objective.fragment_annotation.enabled = True

        controller.initialize_data_module(train_paths="train", valid_paths="validation")

        assert controller.datamodule.train_peak_field_columns == (
            "fragment_types",
            "fragment_charges",
            "fragment_numbers",
        )

    def test_validation_alone_does_not_require_fragment_fields(self, controller):
        controller.config.training.multi_objective.enabled = True
        controller.config.training.multi_objective.fragment_annotation.enabled = True

        controller.initialize_data_module(valid_paths=["validation.hdf"])

        assert controller.datamodule.train_peak_field_columns == ()

    def test_initialize_data_module_train(self, controller):
        """Test data module initialization for training."""
        controller.initialize_trainer()
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        controller.initialize_data_module(train_paths=test_files, valid_paths=test_files)
        assert controller.datamodule is not None
        assert controller.datamodule.train_paths == test_files
        assert controller.datamodule.valid_paths == test_files

    def test_initialize_data_module_test(self, controller):
        """Test data module initialization for testing."""
        controller.initialize_trainer()
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        controller.initialize_data_module(test_paths=test_files)
        assert controller.datamodule is not None
        assert controller.datamodule.test_paths == test_files

    def test_initialize_data_module_batch_size(self, controller):
        """Test data module batch size calculation."""
        controller.config.loaders.train_batch_size = 64
        controller.config.loaders.val_batch_size = 32
        controller.config.compute.devices = 2
        controller.initialize_trainer()
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        controller.initialize_data_module(train_paths=test_files)
        assert controller.datamodule.train_batch_size == 64
        assert controller.datamodule.eval_batch_size == 32

    def test_initialize_data_module_hf_uses_data_hf_streaming_config(self, test_config):
        """HF datamodule wiring reads the shuffle buffer and precursor_input option from data.hf_streaming."""
        config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=default"])
        config.logs.wandb.enable = False
        config.logs.comet.enable = False

        controller = ModelController(config)
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]

        with patch("alphanovo.runtime.mixins.DeNovoDataModule") as mock_datamodule:
            controller.initialize_data_module(train_paths=test_files, valid_paths=test_files)

        call_kwargs = mock_datamodule.call_args.kwargs
        assert call_kwargs["dataset_type"] == "streaming"
        assert call_kwargs["hf_shuffle_buffer_size"] == int(config.data.hf_streaming.shuffle_buffer_size)
        assert call_kwargs["precursor_input"] == "observed"


class TestGetStrategy:
    """Test strategy selection."""

    def test_get_strategy_cpu(self, controller):
        """Test strategy for CPU."""
        controller.config.compute.accelerator = "cpu"
        strategy = controller._get_strategy()
        assert strategy == "auto"

    def test_get_strategy_mps(self, controller):
        """Test strategy for MPS (Apple Silicon)."""
        controller.config.compute.accelerator = "mps"
        strategy = controller._get_strategy()
        assert strategy == "auto"

    def test_get_strategy_single_device(self, controller):
        """Test strategy for single device."""
        controller.config.compute.devices = 1
        strategy = controller._get_strategy()
        assert strategy == "auto"

    @pytest.mark.skipif(torch.cuda.device_count() <= 1, reason="Multiple GPUs not available")
    def test_get_strategy_multi_gpu(self, controller):
        """Test strategy for multiple GPUs."""
        controller.config.compute.accelerator = "gpu"
        controller.config.compute.devices = 2
        strategy = controller._get_strategy()
        assert isinstance(strategy, DDPStrategy)


class TestPredictionBlocks:
    """Test prediction processing."""

    def test_prediction_blocks_alphanovo(self, controller):
        """Test processing AlphaNovo predictions."""
        controller.config.model.name = "alphanovo"
        controller.initialize_trainer()
        controller.initialize_model(load_weights=False)

        # Create mock predictions
        mock_output = InferenceOutput(
            prediction=torch.tensor([[[1, 2, 3, 4, 0, 0]]]),  # (1, 1, seq_len)
            gt_tokens=torch.tensor([[1, 2, 3, 4, 0, 0]]),
            precursors=torch.tensor([[500.0, 2.0, 250.0]]),
            conf=torch.tensor([[0.9]]),
            spec_idx=torch.tensor([0]),
        )

        predictions_df = next(controller._split_prediction_blocks([mock_output], 1))

        assert isinstance(predictions_df, pd.DataFrame)
        assert "peptide_prediction" in predictions_df.columns
        assert "predicted_mz" in predictions_df.columns

    def test_prediction_blocks_preserve_isolation_windows_per_beam(self, controller):
        """Each beam of a spectrum must carry that spectrum's isolation window.

        Window-mode dataset metrics read these columns back off the DataFrame, so dropping
        them during beam expansion leaves window scoring with no windows at all.
        """
        controller.config.model.name = "alphanovo"
        controller.initialize_trainer()
        controller.initialize_model(load_weights=False)

        mock_output = InferenceOutput(
            prediction=torch.tensor([[[1, 2, 3, 0], [1, 2, 4, 0]]]),
            gt_tokens=torch.tensor([[1, 2, 3, 0]]),
            precursors=torch.tensor([[500.0, 2.0, 250.0]]),
            isolation_windows=torch.tensor([[250.1, 0.4, 0.6]]),
            conf=torch.tensor([[0.9, 0.8]]),
            spec_idx=torch.tensor([0]),
            chosen_direction=torch.tensor([[0, 1]]),
            head_confidence=torch.tensor([[0.7, float("nan")]]),
        )

        predictions_df = next(controller._split_prediction_blocks([mock_output], 1))

        assert predictions_df["isolation_window_target_mz"].tolist() == pytest.approx([250.1, 250.1])
        assert predictions_df["isolation_window_lower_offset"].tolist() == pytest.approx([0.4, 0.4])
        assert predictions_df["isolation_window_upper_offset"].tolist() == pytest.approx([0.6, 0.6])
        assert predictions_df["chosen_direction"].tolist() == ["n_to_c", "c_to_n"]
        assert predictions_df["head_confidence"].tolist() == pytest.approx([0.7, float("nan")], nan_ok=True)

    def test_prediction_blocks_sort_and_deduplicate_by_spec_idx(self, controller):
        """Duplicate spectra should collapse to the highest-score row per beam."""
        controller.config.model.name = "alphanovo"
        controller.initialize_trainer()
        controller.initialize_model(load_weights=False)

        mock_output = InferenceOutput(
            prediction=torch.tensor(
                [
                    [[1, 2, 3, 4, 0, 0]],
                    [[5, 6, 7, 8, 0, 0]],
                    [[9, 10, 11, 12, 0, 0]],
                ]
            ),
            gt_tokens=torch.tensor(
                [
                    [1, 2, 3, 4, 0, 0],
                    [5, 6, 7, 8, 0, 0],
                    [9, 10, 11, 12, 0, 0],
                ]
            ),
            precursors=torch.tensor(
                [
                    [500.0, 2.0, 250.0],
                    [600.0, 2.0, 300.0],
                    [500.0, 2.0, 250.0],
                ]
            ),
            conf=torch.tensor([[0.1], [0.2], [0.9]]),
            spec_idx=torch.tensor([5, 2, 5]),
        )

        predictions_df = next(controller._split_prediction_blocks([mock_output], 2))

        assert predictions_df["spec_idx"].tolist() == [2, 5]
        assert predictions_df["score"].tolist() == pytest.approx([0.2, 0.9])
        assert predictions_df["beam_rank"].tolist() == [0, 0]

    def test_prediction_exports_exact_producing_model_masses(self, controller):
        producer = Alphabet()
        mass = producer.idx_to_mass[producer.tok_to_idx["M"]] + 1e-9
        producer.idx_to_mass[producer.tok_to_idx["M"]] = mass
        controller.model = SimpleNamespace(alphabet=producer)
        output = InferenceOutput(
            prediction=torch.tensor([[producer.cls_idx, producer.tok_to_idx["M"], producer.eos_idx]]),
            spec_idx=torch.tensor([7]),
            conf=torch.tensor([0.9]),
            precursors=torch.tensor([[500.0, 2.0, 250.0]]),
            source_file=["run.raw"],
            source_spectrum_id=["0007"],
        )
        predictions = controller._process_predictions([output])
        assert predictions["pred_masses"].tolist() == [[mass]]
        assert predictions["source_spectrum_id"].tolist() == ["0007"]
        assert "truth" not in predictions

    def test_dataset_metrics_use_independent_reference_psms(self, controller, tmp_path):
        reference = tmp_path / "reference.mgf"
        reference.write_text(
            "BEGIN IONS\nTITLE=0007\nSOURCE_FILE=run.raw\nSEQ=PEPTIDE\nEND IONS\n"
            "BEGIN IONS\nTITLE=0007\nSOURCE_FILE=run.raw\nSEQ=PEPTIDE\nEND IONS\n"
            "BEGIN IONS\nTITLE=0007\nSOURCE_FILE=run.raw\nSEQ=M[+3.1415926535][+2]PEP\nEND IONS\n"
            "BEGIN IONS\nTITLE=missing\nSOURCE_FILE=run.raw\nSEQ=" + "A" * 150 + "\nEND IONS\n"
        )
        with omegaconf.open_dict(controller.config.inference):
            controller.config.inference.references = [{"path": str(reference), "dataset": "test", "species": "human"}]
        predictions = pd.DataFrame(
            {
                "source_file": ["run.raw"],
                "source_spectrum_id": ["0007"],
                "beam_rank": [0],
                "pred_masses": [controller.alphabet.get_residue_masses(controller.alphabet.encode("PEPTIDE", "", ""))],
            }
        )
        metrics = controller._compute_dataset_metrics(predictions)
        assert metrics["test/mass_precision_recall"]["pep_recall"] == pytest.approx(1 / 3)
        assert metrics["test/mass_precision_recall"]["pep_precision"] == 0.5
        assert "truth" not in predictions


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


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Multi-GPU required for this test"
)
class TestGetNDevices:
    """Test device count calculation."""

    def test_get_n_devices_auto(self, controller):
        """Test device count with auto setting."""
        controller.config.compute.devices = "auto"
        n_devices = controller._get_n_devices()
        assert n_devices >= 1

    def test_get_n_devices_explicit(self, controller):
        """Test device count with explicit number."""
        controller.config.compute.devices = 2
        n_devices = controller._get_n_devices()
        assert n_devices == 2

    def test_get_n_devices_cpu(self, controller):
        """Test device count for CPU."""
        controller.config.compute.devices = "cpus"
        n_devices = controller._get_n_devices()
        assert n_devices == 1

    def test_get_n_devices_mps(self, controller):
        """Test device count for MPS."""
        controller.config.compute.devices = "mps"
        n_devices = controller._get_n_devices()
        assert n_devices == 1


class TestGetFullConfig:
    """Test full configuration retrieval."""

    def test_get_full_config(self, controller):
        """Test getting full configuration dictionary."""
        full_config = omegaconf.OmegaConf.to_container(controller.config, resolve=True)

        assert isinstance(full_config, dict)
        assert "model" in full_config
        assert "training" in full_config
        assert "data" in full_config


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestTrainWorkflow:
    """Test training workflow (high-level integration)."""

    def test_train_basic(self, controller):
        """Test basic training workflow."""
        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        controller.train(test_files, test_files)
        assert controller.model is not None
        assert controller.trainer is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestEvaluateWorkflow:
    """Test evaluation workflow (high-level integration)."""

    def test_evaluate_basic(self, controller):
        """Test basic evaluation workflow."""
        controller.config.inference.compute_metrics = False
        checkpoint_path = Path(controller.config.inference.model.checkpoint)

        # Check if checkpoint exists before attempting evaluation
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint file not found: {checkpoint_path}. This test requires a trained model checkpoint."
            )

        test_files = [str(here() / "tests/test_data/Homo_sapiens.hdf")]
        results = controller.evaluate(test_files, name="test")
        assert results is not None
        assert hasattr(results, "metrics")
        assert hasattr(results, "predictions")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestPredictWorkflow:
    """Decode a checkpoint and compute metrics from the prediction blocks."""

    @pytest.mark.parametrize("export_block_spectra", [0, -2500, 2.5])
    def test_prepare_inference_rejects_invalid_export_block(self, controller, export_block_spectra):
        controller.config.inference.export_block_spectra = export_block_spectra
        with (
            patch.object(controller, "initialize_model") as initialize_model,
            pytest.raises(ValueError, match=r"inference\.export_block_spectra"),
        ):
            controller.prepare_inference()
        initialize_model.assert_not_called()

    def test_metrics_from_prediction_blocks(self, controller):
        controller.config.inference.export_block_spectra = 2
        controller.prepare_inference()
        predictions, _ = controller.predict_prepared([str(here() / "tests/test_data/Homo_sapiens.hdf")])
        blocks = list(controller.prediction_blocks(predictions))
        best = pd.concat(blocks, ignore_index=True).query("beam_rank == 0")
        n_spectra = len(controller.datamodule.test_dataset)

        metrics = format_metrics(controller.compute_dataset_metrics(best))

        assert len(blocks) == -(-n_spectra // 2)
        assert len(best) == best["spec_idx"].nunique() == n_spectra
        assert "test/pep_acc" in metrics.index
        assert metrics["value"].dtype == float


class TestLoadModel:
    """Test model loading from checkpoint."""

    def test_load_model_basic(self, controller, tmp_path, checkpoint_metadata):
        """Test loading model from checkpoint."""
        # Initialize model first
        controller.initialize_trainer()
        controller.initialize_model(load_weights=False)

        # Save a checkpoint
        checkpoint_path = tmp_path / "model.ckpt"
        torch.save(
            {
                "state_dict": controller.model.state_dict(),
                "epoch": 0,
                **checkpoint_metadata,
            },
            checkpoint_path,
        )

        controller.config.inference.model.checkpoint = str(checkpoint_path)

        # Load the checkpoint
        controller._load_model()
        # Should not raise any errors

    def test_load_model_compiled_checkpoint(self, controller, tmp_path, checkpoint_metadata):
        """Test loading a compiled checkpoint strips _orig_mod. prefix."""
        controller.initialize_trainer()
        controller.initialize_model(load_weights=False)

        # Create a compiled checkpoint with _orig_mod. prefix matching real keys
        original_state_dict = controller.model.state_dict()
        compiled_state_dict = {}
        for key, value in original_state_dict.items():
            if key.startswith("encoder."):
                compiled_state_dict["encoder._orig_mod." + key[len("encoder.") :]] = value
            elif key.startswith("decoders."):
                module, direction, parameter = key.split(".", 2)
                compiled_state_dict[f"{module}.{direction}._orig_mod.{parameter}"] = value
            else:
                compiled_state_dict[key] = value

        checkpoint_path = tmp_path / "compiled_model.ckpt"
        torch.save(
            {
                "state_dict": compiled_state_dict,
                "epoch": 0,
                **checkpoint_metadata,
            },
            checkpoint_path,
        )

        controller.config.inference.model.checkpoint = str(checkpoint_path)
        controller._load_model()

    def test_load_model_ignores_training_only_auxiliary_weights(self, controller, tmp_path, checkpoint_metadata):
        """Inference loads core weights without rebuilding unused training heads."""
        controller.initialize_model(load_weights=False)
        state_dict = dict(controller.model.state_dict())
        state_dict["fragment_annotation_head.trunk.0.weight"] = torch.randn(2, 2)
        checkpoint_path = tmp_path / "auxiliary_model.ckpt"
        torch.save(
            {
                "state_dict": state_dict,
                **checkpoint_metadata,
            },
            checkpoint_path,
        )
        controller.config.inference.model.checkpoint = str(checkpoint_path)

        controller._load_model()

    @pytest.mark.parametrize("failure", ["missing", "unexpected"])
    def test_load_model_rejects_non_auxiliary_state_mismatches(
        self, controller, tmp_path, failure, checkpoint_metadata
    ):
        """Inference still fails loudly for missing or unknown core checkpoint tensors."""
        controller.initialize_model(load_weights=False)
        state_dict = dict(controller.model.state_dict())
        if failure == "missing":
            state_dict.pop(next(iter(state_dict)))
            expected = "missing required model weights"
        else:
            state_dict["encoder.mass_basis.log_div_term"] = state_dict["mass_basis.log_div_term"]
            expected = r"unexpected model weights: .*encoder\.mass_basis\.log_div_term"

        checkpoint_path = tmp_path / f"{failure}_weights.ckpt"
        torch.save(
            {
                "state_dict": state_dict,
                **checkpoint_metadata,
            },
            checkpoint_path,
        )
        controller.config.inference.model.checkpoint = str(checkpoint_path)

        with pytest.raises(RuntimeError, match=expected):
            controller._load_model()

    def test_load_model_rejects_incomplete_joint_checkpoint_with_actionable_error(
        self, controller, tmp_path, checkpoint_metadata
    ):
        controller.initialize_model(load_weights=False)
        original_alphabet = controller.alphabet
        original_model = controller.model
        checkpoint_path = tmp_path / "single_decoder.ckpt"
        torch.save(
            {
                "state_dict": controller.model.state_dict(),
                **checkpoint_metadata,
                "alphanovo_decoder_directions": ("n_to_c",),
            },
            checkpoint_path,
        )
        controller.config.inference.model.checkpoint = str(checkpoint_path)

        with (
            patch.object(
                controller, "_initialize_alphanovo_model", wraps=controller._initialize_alphanovo_model
            ) as initialize_model,
            pytest.raises(ValueError) as error,
        ):
            controller._load_model()

        assert controller.alphabet is original_alphabet
        assert controller.model is original_model
        initialize_model.assert_not_called()
        message = str(error.value)
        assert str(checkpoint_path) in message
        assert "alphanovo_decoder_directions=('n_to_c',)" in message
        assert "expected ('n_to_c', 'c_to_n')" in message

    def test_load_model_uses_checkpoint_vocabulary(self, controller, tmp_path):
        controller.alphabet = Alphabet(modifications={"[Oxidation@M]": 15.99491461957}, smiles_equivalences={})
        controller.initialize_model(load_weights=False)
        checkpoint = {"state_dict": controller.model.state_dict()}
        controller.model.on_save_checkpoint(checkpoint)
        checkpoint_path = tmp_path / "small_vocabulary.ckpt"
        torch.save(checkpoint, checkpoint_path)
        controller.config.inference.model.checkpoint = str(checkpoint_path)
        controller.alphabet = Alphabet()

        controller.initialize_model(load_weights=True)

        assert controller.alphabet.checkpoint_state() == checkpoint["alphanovo_alphabet"]
        assert controller.model.alphabet is controller.alphabet
        assert controller.model.decoder.token_masses.shape[0] == len(checkpoint["alphanovo_alphabet"]["tokens"])


def test_committed_checkpoint_loads_into_current_model(controller) -> None:
    """Committed ``tiny_alphanovo.ckpt`` must load into the config-built model on CPU.

    Catches vocabulary or architecture drift that the GPU-gated workflow tests (skipped on CI)
    would miss. If it fails, regenerate via ``tests/test_data/create_tiny_alphanovo.py``.
    """
    controller.initialize_model(load_weights=True)

    assert controller.model.decoder.token_masses.shape[0] == controller.alphabet.vocab_size


@pytest.mark.parametrize("n_beams", [1, 2])
@pytest.mark.parametrize("duplicate", [False, True])
def test_source_pairs_survive_shuffled_batches_and_beams(controller, n_beams, duplicate):
    controller.initialize_model()
    tokens = torch.tensor([controller.alphabet.encode("PEPTIDE", "", "")])
    outputs = [
        InferenceOutput(
            prediction=tokens[:, None].repeat(1, n_beams, 1),
            conf=torch.full((1, n_beams), score),
            spec_idx=torch.tensor([7]),
            precursors=torch.tensor([[997.0, 2.0, 500.0]]),
            source_file=[source],
            source_spectrum_id=[identifier],
        )
        for source, identifier, score in [
            ("b.raw", "0007", 0.8),
            ("a.raw", "0007", 0.9),
            ("a.raw", "opaque,title", 0.7),
        ]
    ]
    if duplicate:
        outputs.append(outputs[0])
        with pytest.raises(ValueError, match="duplicate original spectrum identities"):
            controller._process_predictions(outputs)
        return
    frame = controller._process_predictions(outputs)
    keys = ["source_file", "source_spectrum_id", "beam_rank"]
    assert not frame.duplicated(keys).any()
    assert set(map(tuple, frame[keys].to_numpy())) == {
        (source, identifier, beam)
        for source, identifier in [("b.raw", "0007"), ("a.raw", "0007"), ("a.raw", "opaque,title")]
        for beam in range(n_beams)
    }
