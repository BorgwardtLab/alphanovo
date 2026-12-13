"""Tests for custom PyTorch Lightning callbacks."""

import itertools
from unittest.mock import MagicMock, patch

import pytest
import torch
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.callbacks import Callback, LambdaCallback, ModelCheckpoint
from lightning.pytorch.demos.boring_classes import BoringModel

from alphanovo.utils.callbacks import FinalLastModelCheckpoint, GradCheck, LogDecodedPeptides, SetEpoch


@pytest.fixture
def mock_trainer():
    """Create a mock trainer for testing callbacks."""
    trainer = MagicMock(spec=Trainer)
    trainer.lightning_module = MagicMock(spec=LightningModule)
    trainer.precision_plugin = MagicMock()
    trainer.precision_plugin.scaler = None
    trainer.log_every_n_steps = 2
    trainer.global_step = 2
    return trainer


@pytest.fixture
def mock_pl_module():
    """Create a mock Lightning module with parameters."""
    module = MagicMock(spec=LightningModule)

    # Create some dummy parameters with gradients
    param1 = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    param1.grad = torch.tensor([0.1, 0.2, 0.3])

    param2 = torch.nn.Parameter(torch.tensor([4.0, 5.0]))
    param2.grad = torch.tensor([0.4, 0.5])

    # Mock named_parameters and parameters to return our test parameters
    module.named_parameters.return_value = [("param1", param1), ("param2", param2)]
    module.parameters.return_value = [param1, param2]

    return module


class TestGradCheck:
    """Test suite for GradCheck callback."""

    def test_init(self):
        """Test GradCheck initialization."""
        callback = GradCheck()
        assert isinstance(callback, Callback)

    def test_on_after_backward_signature(self, mock_trainer, mock_pl_module):
        """Test that on_after_backward accepts both trainer and pl_module parameters.

        This test verifies the fix for the TypeError where on_after_backward
        was missing the pl_module parameter.
        """
        callback = GradCheck()
        mock_trainer.lightning_module = mock_pl_module

        # This should not raise a TypeError
        callback.on_after_backward(mock_trainer, mock_pl_module)

        # Verify that log_dict was called
        assert mock_pl_module.log_dict.called
        call_args = mock_pl_module.log_dict.call_args
        assert "train/grad_norm_before_clip" in call_args[0][0]

    def test_on_after_backward_computes_grad_norm(self, mock_trainer, mock_pl_module):
        """Test that on_after_backward correctly computes and logs gradient norm."""
        callback = GradCheck()
        mock_trainer.lightning_module = mock_pl_module

        callback.on_after_backward(mock_trainer, mock_pl_module)

        # Verify log_dict was called with the correct metric name
        mock_pl_module.log_dict.assert_called_once()
        logged_dict = mock_pl_module.log_dict.call_args[0][0]
        assert "train/grad_norm_before_clip" in logged_dict
        assert isinstance(logged_dict["train/grad_norm_before_clip"], float)
        assert logged_dict["train/grad_norm_before_clip"] > 0

    def test_on_after_backward_with_unscaling(self, mock_trainer, mock_pl_module):
        """Test that on_after_backward correctly unscales gradients for mixed precision."""
        callback = GradCheck()
        mock_trainer.lightning_module = mock_pl_module

        # Mock a scaler with a scale factor
        mock_scaler = MagicMock()
        mock_scaler.get_scale.return_value = 2.0
        mock_trainer.precision_plugin.scaler = mock_scaler

        callback.on_after_backward(mock_trainer, mock_pl_module)

        # Verify that get_scale was called (indicating unscaling was attempted)
        mock_scaler.get_scale.assert_called()

        # Verify log_dict was called
        mock_pl_module.log_dict.assert_called_once()
        logged_dict = mock_pl_module.log_dict.call_args[0][0]
        assert "train/grad_norm_before_clip" in logged_dict

    def test_on_before_zero_grad(self, mock_trainer, mock_pl_module):
        """Test that on_before_zero_grad correctly logs gradient norm after clipping."""
        callback = GradCheck()
        mock_trainer.lightning_module = mock_pl_module
        mock_optimizer = MagicMock()

        callback.on_before_zero_grad(mock_trainer, mock_pl_module, mock_optimizer)

        # Verify log_dict was called with the correct metric name
        mock_pl_module.log_dict.assert_called_once()
        logged_dict = mock_pl_module.log_dict.call_args[0][0]
        assert "train/grad_norm_after_clip" in logged_dict
        assert isinstance(logged_dict["train/grad_norm_after_clip"], float)
        assert logged_dict["train/grad_norm_after_clip"] > 0

    def test_compute_grad_norm_with_no_gradients(self, mock_trainer, mock_pl_module):
        """Test _compute_grad_norm when parameters have no gradients."""
        callback = GradCheck()
        mock_trainer.lightning_module = mock_pl_module

        # Remove gradients from parameters
        for param in mock_pl_module.parameters.return_value:
            param.grad = None

        grad_norm = callback._compute_grad_norm(mock_trainer, unscale=False)

        # Should return 0.0 when no gradients are present
        assert grad_norm == 0.0

    def test_get_grad_scale_without_scaler(self, mock_trainer):
        """Test _get_grad_scale returns 1.0 when no scaler is available."""
        callback = GradCheck()
        mock_trainer.precision_plugin.scaler = None

        scale = callback._get_grad_scale(mock_trainer)
        assert scale == 1.0

    def test_get_grad_scale_with_scaler(self, mock_trainer):
        """Test that _get_grad_scale returns the correct scale from scaler."""
        callback = GradCheck()
        mock_scaler = MagicMock()
        mock_scaler.get_scale.return_value = 4.0
        mock_trainer.precision_plugin.scaler = mock_scaler

        scale = callback._get_grad_scale(mock_trainer)
        assert scale == 4.0
        mock_scaler.get_scale.assert_called_once()

    def test_get_grad_scale_without_scaler_attribute(self, mock_trainer):
        """Test _get_grad_scale returns 1.0 when precision_plugin has no scaler attribute."""
        callback = GradCheck()
        delattr(mock_trainer.precision_plugin, "scaler")

        scale = callback._get_grad_scale(mock_trainer)
        assert scale == 1.0


class TestLogDecodedPeptides:
    """Tests for canonical validation peptide logging."""

    def test_uses_canonical_ground_truth_from_validation_output(self, mock_trainer, alphabet):
        callback = LogDecodedPeptides(limit_rows=2)
        module = MagicMock(spec=LightningModule)
        module.alphabet = alphabet
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        canonical = torch.tensor([[alphabet.cls_idx, token_a, token_c, alphabet.eos_idx]])
        model_order = torch.tensor([[alphabet.cls_idx, token_c, token_a, alphabet.eos_idx]])
        wandb_logger = MagicMock()

        with patch("alphanovo.utils.callbacks.get_wandb_logger", return_value=wandb_logger):
            callback.on_validation_batch_end(
                mock_trainer,
                module,
                {"pred": canonical, "gt_tokens": canonical},
                {"gt_tokens": model_order},
                0,
            )

        dataframe = wandb_logger.log_text.call_args.kwargs["dataframe"]
        expected = "".join(alphabet.idx_to_tok[idx] for idx in canonical[0].tolist())
        reversed_truth = "".join(alphabet.idx_to_tok[idx] for idx in model_order[0].tolist())
        assert dataframe.to_dict("records") == [{"truth": expected, "prediction": expected}]
        assert dataframe.loc[0, "truth"] != reversed_truth


class _EpochRecordingDataset(torch.utils.data.IterableDataset):
    """Endless stream whose samples carry the epoch the dataset was seeded with."""

    def __init__(self) -> None:
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        return itertools.repeat(torch.full((32,), float(self.epoch)))


def test_set_epoch_seeds_dataset_when_resuming_mid_epoch(tmp_path) -> None:
    """A checkpoint taken inside epoch 1 resumes with batches drawn under the epoch-1 seed."""

    def fit(max_steps: int, ckpt_path: str | None) -> list[int]:
        dataset = _EpochRecordingDataset()
        datamodule = LightningDataModule.from_datasets(train_dataset=dataset)
        datamodule.train_dataset = dataset  # SetEpoch reads the dataset from the datamodule on resume.
        batch_epochs = []
        record = LambdaCallback(on_train_batch_start=lambda _t, _m, batch, _i: batch_epochs.append(int(batch[0, 0])))
        trainer = Trainer(
            max_steps=max_steps,
            limit_train_batches=4,
            callbacks=[SetEpoch(), record, ModelCheckpoint(dirpath=tmp_path, filename="step6", every_n_train_steps=6)],
            reload_dataloaders_every_n_epochs=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            accelerator="cpu",
            default_root_dir=tmp_path,
        )
        trainer.fit(BoringModel(), datamodule=datamodule, ckpt_path=ckpt_path)
        return batch_epochs

    assert fit(max_steps=6, ckpt_path=None) == [0, 0, 0, 0, 1, 1]
    assert fit(max_steps=10, ckpt_path=str(tmp_path / "step6.ckpt")) == [1, 1, 2, 2]


def test_final_last_model_checkpoint_saves_weights_between_periodic_saves(tmp_path) -> None:
    callback = FinalLastModelCheckpoint(dirpath=tmp_path, save_top_k=-1, save_last=True, every_n_train_steps=2)
    trainer = Trainer(
        max_steps=3,
        callbacks=[callback],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    trainer.fit(BoringModel())

    assert torch.load(tmp_path / "last.ckpt", weights_only=False)["global_step"] == 3
