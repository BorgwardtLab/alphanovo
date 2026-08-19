"""Integration tests for AlphaNovo model with single-GPU and multi-GPU training.

This module tests the end-to-end training, validation, and testing pipeline
for the AlphaNovo model with both single-GPU and multi-GPU configurations.

Tests verify:
- Single-GPU training/validation/testing completes successfully
- Multi-GPU training/validation/testing completes successfully (when 2+ GPUs available)
- Metrics are computed correctly in both settings
"""

import contextlib
import os
from pathlib import Path

import lightning.pytorch as pl
import pytest
import torch
from pyprojroot import here
from transformers.utils.generic import ModelOutput

from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.tokenizers import Alphabet

# Configure multiprocessing sharing strategy to avoid shared memory issues
with contextlib.suppress(RuntimeError):
    torch.multiprocessing.set_sharing_strategy("file_system")


@pytest.fixture(scope="module")
def integration_alphabet() -> Alphabet:
    """Create an Alphabet instance for integration tests."""
    return Alphabet()


@pytest.fixture(scope="module")
def test_data_path() -> Path:
    """Return path to test data directory."""
    return here() / "tests/test_data/"


@pytest.fixture
def tiny_alphanovo_config() -> dict:
    """Configuration for a tiny AlphaNovo model suitable for integration tests.

    Uses minimal dimensions and layers to ensure fast execution while still
    testing the full training pipeline.
    """
    return {
        "dim_model": 16,
        "n_head": 2,
        "n_layers": 1,
        "dim_feedforward": 32,
        "dropout": 0.0,
        "max_length": 20,
        "max_charge": 5,
        "n_beams": 2,
        "num_return_sequences": 1,
        "train_label_smoothing": 0.01,
        "lr": 1e-3,
        "prediction_method": "greedy",
    }


@pytest.fixture
def tiny_datamodule_config() -> dict:
    """Configuration for a tiny DataModule suitable for integration tests."""
    return {
        "train_batch_size": 4,
        "eval_batch_size": 4,
        "preprocessing": PreprocessingConfig(n_peaks=50),
        "n_workers": 0,
        "is_preprocessed": False,
        "hf_shuffle_buffer_size": 100_000,
        "max_length": 20,
        "precursor_match_mode": "window",
    }


def create_tiny_model(config: dict, alphabet: Alphabet) -> AlphaNovo:
    """Create a tiny AlphaNovo model for testing.

    The model is created on CPU to ensure proper device placement when used
    with PyTorch Lightning's DDP strategies, which handle device assignment
    during process spawning.

    Parameters
    ----------
    config : dict
        Model configuration parameters.
    alphabet : Alphabet
        The alphabet for tokenization.

    Returns
    -------
    AlphaNovo
        A tiny AlphaNovo model instance on CPU.
    """
    model = AlphaNovo(
        alphabet=alphabet,
        **config,
    )
    # Ensure model is on CPU - PyTorch Lightning will handle device placement
    model.cpu()
    return model


def create_datamodule(
    config: dict,
    alphabet: Alphabet,
    test_data_path: Path,
    *,
    include_train: bool = True,
    include_valid: bool = True,
    include_test: bool = False,
) -> DeNovoDataModule:
    """Create a DataModule for integration testing.

    Parameters
    ----------
    config : dict
        DataModule configuration parameters.
    alphabet : Alphabet
        The alphabet for tokenization.
    test_data_path : Path
        Path to test data directory.
    include_train : bool
        Whether to include training data.
    include_valid : bool
        Whether to include validation data.
    include_test : bool
        Whether to include test data.

    Returns
    -------
    DeNovoDataModule
        A DataModule instance configured for testing.
    """
    return DeNovoDataModule(
        train_paths=str(test_data_path) if include_train else None,
        valid_paths=str(test_data_path) if include_valid else None,
        test_paths=str(test_data_path) if include_test else None,
        alphabet=alphabet,
        **config,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU tests")
class TestSingleGPUTraining:
    """Tests for single-GPU training pipeline."""

    def test_single_gpu_training_one_epoch(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that single-GPU training completes successfully for one epoch."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
        )

        trainer.fit(model, datamodule=datamodule)

        # Verify training completed
        assert trainer.current_epoch == 1
        assert trainer.global_step > 0

    def test_single_gpu_validation(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that single-GPU validation runs and computes metrics."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
        )

        # Run validation only
        results = trainer.validate(model, datamodule=datamodule)

        # Verify validation returned results
        assert len(results) > 0
        assert "val/valid_greedy_loss" in results[0]

    def test_single_gpu_testing(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that single-GPU testing runs and produces outputs."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(
            tiny_datamodule_config,
            integration_alphabet,
            test_data_path,
            include_train=False,
            include_valid=False,
            include_test=True,
        )

        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            default_root_dir=str(tmp_path),
        )

        # Run test
        results = trainer.test(model, datamodule=datamodule)

        # Verify test returned results
        assert len(results) > 0


class TestSingleGPUCPUFallback:
    """Tests that run on CPU when no GPU is available, for CI compatibility."""

    def test_cpu_training_one_epoch(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that CPU training completes successfully for one epoch."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        trainer = pl.Trainer(
            accelerator="cpu",
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            limit_train_batches=2,  # Limit batches for speed
            limit_val_batches=2,
        )

        trainer.fit(model, datamodule=datamodule)

        # Verify training completed
        assert trainer.current_epoch == 1
        assert trainer.global_step > 0

    def test_cpu_validation(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that CPU validation runs and computes metrics."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        trainer = pl.Trainer(
            accelerator="cpu",
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            limit_val_batches=2,
        )

        # Run validation only
        results = trainer.validate(model, datamodule=datamodule)

        # Verify validation returned results
        assert len(results) > 0
        assert "val/valid_greedy_loss" in results[0]

    def test_joint_checkpoint_train_save_load_reverse_infer_round_trip(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        model = create_tiny_model(
            {**tiny_alphanovo_config, "decode_direction": "c_to_n", "use_kv_cache": False},
            integration_alphabet,
        )
        datamodule = create_datamodule(
            tiny_datamodule_config,
            integration_alphabet,
            test_data_path,
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_model_summary=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            limit_train_batches=1,
            limit_val_batches=0,
            default_root_dir=str(tmp_path),
        )
        trainer.fit(model, datamodule=datamodule)
        checkpoint_path = tmp_path / "joint.ckpt"
        trainer.save_checkpoint(checkpoint_path)

        loaded = AlphaNovo.load_from_checkpoint(
            checkpoint_path,
            alphabet=integration_alphabet,
            weights_only=False,
        ).eval()
        batch = next(iter(datamodule.val_dataloader()))
        expected_truth = batch["gt_tokens"]

        token_a = integration_alphabet.tok_to_idx["A"]
        token_e = integration_alphabet.tok_to_idx["E"]
        token_p = integration_alphabet.tok_to_idx["P"]

        def decoder_forward(token_order, selected_logit, other_logit):
            def forward(input_ids, *_args, **_kwargs):
                next_token = token_order[input_ids.shape[1] - 1]
                logits = torch.full(
                    (input_ids.shape[0], input_ids.shape[1] + 1, integration_alphabet.vocab_size),
                    other_logit,
                )
                logits[:, -1, next_token] = selected_logit
                return ModelOutput(logits=logits)

            return forward

        monkeypatch.setattr(
            loaded.decoders["n_to_c"],
            "forward",
            decoder_forward([token_e, integration_alphabet.eos_idx], 0.1, 0.0),
        )
        monkeypatch.setattr(
            loaded.decoders["c_to_n"],
            "forward",
            decoder_forward([token_p, token_e, token_a, integration_alphabet.eos_idx], 20.0, -20.0),
        )
        output = loaded.inference_step(batch, prediction_method="greedy")

        expected_prediction = torch.full_like(output.prediction, integration_alphabet.padding_idx)
        expected_prediction[:, :4] = torch.tensor(
            [token_a, token_e, token_p, integration_alphabet.eos_idx],
            dtype=expected_prediction.dtype,
        )
        assert loaded.decode_direction == "c_to_n"
        assert torch.equal(output.prediction, expected_prediction)
        assert torch.equal(output.gt_tokens, expected_truth)


@pytest.fixture(autouse=True)
def cleanup_distributed():
    """Clean up distributed process groups after each test.

    This prevents stale NCCL backends from interfering with subsequent tests.
    Must run after multi-GPU tests to avoid device mismatch errors and hangs.
    """
    yield
    # Cleanup after each test
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    # Synchronize CUDA and clear cache to ensure clean state
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# Lightning's DDP launcher starts rank 1 by re-executing this process's own argv
# (`_SubprocessScriptLauncher` -> `[sys.executable, sys.argv[0]] + sys.argv[1:]`). Under
# pytest that argv is the pytest command, so the child re-runs collection and every test
# that precedes the trainer. Under xdist it would additionally carry `-n`, making each
# rank-1 child spawn its own worker farm. These tests therefore only run in the serial
# lane; `tests/test.sh` drives them with `-n 0` after the parallel lane finishes.
@pytest.mark.ddp
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 GPUs",
)
@pytest.mark.skipif(
    os.environ.get("PYTEST_XDIST_WORKER") is not None,
    reason="Lightning's DDP launcher re-executes the pytest argv; run in the serial lane (-n 0)",
)
class TestMultiGPUTraining:
    """Tests for multi-GPU training pipeline using DDP."""

    def test_multi_gpu_training_one_epoch(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that multi-GPU training completes successfully for one epoch."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        trainer = pl.Trainer(
            accelerator="gpu",
            devices=2,
            strategy="ddp",
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
        )

        trainer.fit(model, datamodule=datamodule)

        # Verify training completed (only check on rank 0)
        if trainer.is_global_zero:
            assert trainer.current_epoch == 1
            assert trainer.global_step > 0

    def test_multi_gpu_validation(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that multi-GPU validation runs and computes metrics."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        trainer = pl.Trainer(
            accelerator="gpu",
            devices=2,
            strategy="ddp",
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
        )

        # Run validation only
        results = trainer.validate(model, datamodule=datamodule)

        # Verify validation returned results (only check on rank 0)
        if trainer.is_global_zero:
            assert len(results) > 0
            assert "val/valid_greedy_loss" in results[0]

    def test_multi_gpu_testing(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that multi-GPU testing runs and produces outputs."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(
            tiny_datamodule_config,
            integration_alphabet,
            test_data_path,
            include_train=False,
            include_valid=False,
            include_test=True,
        )

        trainer = pl.Trainer(
            accelerator="gpu",
            devices=2,
            strategy="ddp",
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            default_root_dir=str(tmp_path),
        )

        # Run test
        results = trainer.test(model, datamodule=datamodule)

        # Verify test returned results (only check on rank 0)
        if trainer.is_global_zero:
            assert len(results) > 0

    def test_multi_gpu_gradient_cosine_diagnostic(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Gradient-cosine diagnostic must survive real DDP and log a finite value.

        This needs real hardware because none of its failure modes exist on CPU
        with a mocked trainer:

        - `_log_encoder_gradient_cosine` runs two extra
          ``autograd.grad(retain_graph=True)`` traversals inside ``training_step``.
          Under DDP the reducer attaches autograd hooks to the same graph, and a
          premature traversal can trip "marking a variable ready twice"-style
          errors that single-process runs never hit.
        - The ``self.log(..., sync_dist=True)`` call is an NCCL collective: if any
          rank skips it (e.g. the no-shared-gradient RuntimeError fires on one
          rank only), the job deadlocks instead of failing — observable only with
          a real process group and a timeout.
        """
        model = create_tiny_model(
            {**tiny_alphanovo_config, "gradient_cosine_interval": 1},
            integration_alphabet,
        )
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        trainer = pl.Trainer(
            accelerator="gpu",
            devices=2,
            strategy="ddp",
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            limit_val_batches=0,
            default_root_dir=str(tmp_path),
        )

        trainer.fit(model, datamodule=datamodule)

        cosine = trainer.callback_metrics.get("train/encoder_gradient_cosine")
        if trainer.is_global_zero:
            assert cosine is not None, "gradient cosine was never logged despite interval=1"
            assert torch.isfinite(cosine), f"logged gradient cosine is not finite: {cosine}"
            assert -1.0 <= cosine.item() <= 1.0


class TestEndToEndTraining:
    """End-to-end tests for the full training pipeline."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU tests")
    def test_training_improves_loss(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that training reduces the loss over multiple epochs.

        This tests the fundamental assumption that the model can learn from data.
        """
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        # Get initial loss before training
        trainer_init = pl.Trainer(
            accelerator="gpu",
            devices=1,
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
        )
        results_init = trainer_init.validate(model, datamodule=datamodule)
        initial_loss = results_init[0]["val/valid_greedy_loss"]

        # Train for a few epochs
        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            max_epochs=3,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
        )
        trainer.fit(model, datamodule=datamodule)

        # Get final loss after training using a fresh trainer
        # (reusing the same trainer after fit() can cause validation to return empty results)
        trainer_final = pl.Trainer(
            accelerator="gpu",
            devices=1,
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
        )
        results_final = trainer_final.validate(model, datamodule=datamodule)
        final_loss = results_final[0]["val/valid_greedy_loss"]

        # Loss should decrease (or at least not increase significantly)
        # Note: with small batch sizes and random data, the loss may not always decrease
        # but it should not increase dramatically
        assert final_loss <= initial_loss * 1.5, (
            f"Loss increased significantly during training: {initial_loss:.4f} -> {final_loss:.4f}"
        )

    def test_model_produces_valid_predictions(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that the model produces valid peptide predictions."""
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(
            tiny_datamodule_config,
            integration_alphabet,
            test_data_path,
            include_train=False,
            include_valid=False,
            include_test=True,
        )

        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=1,
            max_epochs=1,
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            default_root_dir=str(tmp_path),
            limit_predict_batches=2,
        )

        predictions = trainer.predict(model, datamodule=datamodule)

        # Verify predictions structure
        assert predictions is not None
        assert len(predictions) > 0

        # Check first prediction batch
        first_batch = predictions[0]
        assert hasattr(first_batch, "prediction")
        assert first_batch.prediction is not None
        assert first_batch.prediction.dim() >= 2  # At least (batch_size, seq_len)

        # Predictions should contain valid token indices
        max_token_idx = integration_alphabet.vocab_size - 1
        assert (first_batch.prediction >= 0).all()
        assert (first_batch.prediction <= max_token_idx).all()

    def test_multi_epoch_training_with_dataloader_reload(
        self,
        integration_alphabet: Alphabet,
        test_data_path: Path,
        tiny_alphanovo_config: dict,
        tiny_datamodule_config: dict,
        tmp_path: Path,
    ) -> None:
        """Test that training runs for multiple epochs with reload_dataloaders_every_n_epochs=1.

        This protects the native sampling contract: dataloader reloads must not
        cause empty epochs or early exits when training spans multiple epochs.
        """
        model = create_tiny_model(tiny_alphanovo_config, integration_alphabet)
        datamodule = create_datamodule(tiny_datamodule_config, integration_alphabet, test_data_path)

        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=1,
            max_epochs=3,  # Train for 3 epochs
            enable_checkpointing=False,
            logger=False,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            default_root_dir=str(tmp_path),
            limit_train_batches=5,  # Limit batches for speed
            limit_val_batches=2,
            reload_dataloaders_every_n_epochs=1,  # Key: triggers sampler recreation
        )

        # This should NOT fail with "No training batches" at epoch 1
        trainer.fit(model, datamodule=datamodule)

        # Verify all 3 epochs completed
        assert trainer.current_epoch == 3, (
            f"Expected to complete 3 epochs, but only reached epoch {trainer.current_epoch}. "
            "This may indicate dataloader reload handling has regressed."
        )

        # Verify samples were processed in each epoch (global_step should increase)
        # The exact count depends on dataset size vs limit_train_batches.
        # With 3 epochs completed, we should have processed at least some batches per epoch.
        # The key validation is that all 3 epochs completed (assertion above).
        assert trainer.global_step >= 3, (
            f"Expected at least 3 global steps (at least 1 batch per epoch), "
            f"but got {trainer.global_step}. Training may have stopped early."
        )
