"""Tests for custom PyTorch Lightning callbacks."""

from unittest.mock import MagicMock

import pytest
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback

from alphanovo.utils.callbacks import GradCheck, ResetEpochProgressOnLoad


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
        """Test _get_grad_scale returns the correct scale from scaler."""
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
        # Remove scaler attribute entirely
        delattr(mock_trainer.precision_plugin, "scaler")

        scale = callback._get_grad_scale(mock_trainer)
        assert scale == 1.0


# ── Checkpoint mimicking the real structure from a 4-GPU run ──


@pytest.fixture
def checkpoint_with_loop_state():
    """Checkpoint dict that mirrors a real mid-epoch checkpoint (4 GPUs, epoch 16)."""
    return {
        "epoch": 16,
        "global_step": 82300,
        "loops": {
            "fit_loop": {
                "state_dict": {"_batches_that_stepped": 82299},
                "epoch_loop.batch_progress": {
                    "total": {"ready": 658288, "completed": 658287, "started": 658288, "processed": 658288},
                    "current": {"ready": 35808, "completed": 35807, "started": 35808, "processed": 35808},
                    "is_last_batch": False,
                },
                "epoch_loop.scheduler_progress": {
                    "total": {"ready": 82300, "completed": 82300},
                    "current": {"ready": 4476, "completed": 4476},
                },
                "epoch_loop.automatic_optimization.optim_progress": {
                    "optimizer": {
                        "step": {
                            "total": {"ready": 82300, "completed": 82300},
                            "current": {"ready": 4476, "completed": 4476},
                        },
                        "zero_grad": {
                            "total": {"ready": 82300, "completed": 82300, "started": 82300},
                            "current": {"ready": 4476, "completed": 4476, "started": 4476},
                        },
                    }
                },
                "epoch_loop.val_loop.batch_progress": {
                    "total": {"ready": 0, "completed": 0, "started": 0, "processed": 0},
                    "current": {"ready": 103, "completed": 103, "started": 103, "processed": 103},
                    "is_last_batch": True,
                },
                "epoch_progress": {
                    "total": {"ready": 17, "completed": 16, "started": 17, "processed": 16},
                    "current": {"ready": 17, "completed": 16, "started": 17, "processed": 16},
                },
            }
        },
    }


class TestResetEpochProgressOnLoad:
    """Test suite for ResetEpochProgressOnLoad callback."""

    def test_resets_batch_progress_current(self, checkpoint_with_loop_state):
        """Current-epoch batch counters should all be zeroed."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        bp = checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]
        assert bp["current"] == {"ready": 0, "completed": 0, "started": 0, "processed": 0}
        assert bp["is_last_batch"] is False

    def test_batch_progress_total_avoids_restart_stages(self, checkpoint_with_loop_state):
        """batch_progress.total must have started != ready to avoid restart stage detection.

        Lightning's _TrainingEpochLoop.update_restart_stage() checks:
        - RESTARTED_ON_TRAIN_BATCH_END: started==ready AND ...
        - RESTARTED_ON_LAST: started==ready AND ...
        Both require started==ready, so started < ready prevents both.
        """
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        bp_total = checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]["total"]
        assert bp_total["started"] != bp_total["ready"], (
            "started must differ from ready to avoid triggering any restart stage"
        )

    def test_epoch_progress_total_all_equal(self, checkpoint_with_loop_state):
        """epoch_progress.total must have all four counters equal.

        This ensures FitLoop.update_restart_stage() returns RestartStage.NONE,
        preventing unwanted restart handling that skips epoch initialization.
        """
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        ep = checkpoint["loops"]["fit_loop"]["epoch_progress"]
        total = ep["total"]
        values = [total["ready"], total["completed"], total["started"], total["processed"]]
        assert len(set(values)) == 1, f"All epoch_progress.total values must be equal, got {total}"

    def test_epoch_progress_preserves_completed_count(self, checkpoint_with_loop_state):
        """epoch_progress should be based on the original completed count."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        ep = checkpoint["loops"]["fit_loop"]["epoch_progress"]
        assert ep["total"]["completed"] == 16
        assert ep["current"]["completed"] == 16

    def test_resets_scheduler_progress_current(self, checkpoint_with_loop_state):
        """Current-epoch scheduler counters should be zeroed."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        sp = checkpoint["loops"]["fit_loop"]["epoch_loop.scheduler_progress"]
        assert sp["current"] == {"ready": 0, "completed": 0}

    def test_preserves_scheduler_progress_total(self, checkpoint_with_loop_state):
        """Scheduler totals must be preserved (used for LR schedule position)."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        sp = checkpoint["loops"]["fit_loop"]["epoch_loop.scheduler_progress"]
        assert sp["total"]["completed"] == 82300

    def test_resets_optim_progress_current(self, checkpoint_with_loop_state):
        """Current-epoch optimizer step and zero_grad counters should be zeroed."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        optim = checkpoint["loops"]["fit_loop"]["epoch_loop.automatic_optimization.optim_progress"]
        assert optim["optimizer"]["step"]["current"] == {"ready": 0, "completed": 0}
        assert optim["optimizer"]["zero_grad"]["current"] == {"ready": 0, "completed": 0, "started": 0}

    def test_preserves_global_step_via_optim_progress(self, checkpoint_with_loop_state):
        """optim_progress.optimizer.step.total.completed must be preserved (determines global_step)."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        optim = checkpoint["loops"]["fit_loop"]["epoch_loop.automatic_optimization.optim_progress"]
        assert optim["optimizer"]["step"]["total"]["completed"] == 82300

    def test_resets_val_loop_batch_progress(self, checkpoint_with_loop_state):
        """Validation batch progress should be fully zeroed."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        val_bp = checkpoint["loops"]["fit_loop"]["epoch_loop.val_loop.batch_progress"]
        assert val_bp["current"] == {"ready": 0, "completed": 0, "started": 0, "processed": 0}
        assert val_bp["total"] == {"ready": 0, "completed": 0, "started": 0, "processed": 0}
        assert val_bp["is_last_batch"] is False

    def test_preserves_top_level_checkpoint_fields(self, checkpoint_with_loop_state):
        """Top-level global_step and epoch must remain unchanged."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        assert checkpoint["global_step"] == 82300
        assert checkpoint["epoch"] == 16

    def test_preserves_batches_that_stepped(self, checkpoint_with_loop_state):
        """The _batches_that_stepped counter must remain unchanged."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = checkpoint_with_loop_state

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        assert checkpoint["loops"]["fit_loop"]["state_dict"]["_batches_that_stepped"] == 82299

    def test_handles_missing_loops_gracefully(self):
        """Should not raise when checkpoint has no loops key."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = {"global_step": 0, "epoch": 0}

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)
        # loops key should not be created
        assert "loops" not in checkpoint

    def test_handles_empty_fit_loop(self):
        """Should not raise when fit_loop has no progress keys."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = {"loops": {"fit_loop": {}}}

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

    def test_handles_missing_loops_key(self):
        """Should not raise when loops key is None."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = {"loops": None}

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

    def test_fresh_checkpoint_at_step_zero(self):
        """Should handle a checkpoint from step 0 (no training yet)."""
        callback = ResetEpochProgressOnLoad()
        checkpoint = {
            "loops": {
                "fit_loop": {
                    "state_dict": {"_batches_that_stepped": 0},
                    "epoch_loop.batch_progress": {
                        "total": {"ready": 0, "completed": 0, "started": 0, "processed": 0},
                        "current": {"ready": 0, "completed": 0, "started": 0, "processed": 0},
                        "is_last_batch": False,
                    },
                    "epoch_loop.scheduler_progress": {
                        "total": {"ready": 0, "completed": 0},
                        "current": {"ready": 0, "completed": 0},
                    },
                    "epoch_loop.automatic_optimization.optim_progress": {
                        "optimizer": {
                            "step": {
                                "total": {"ready": 0, "completed": 0},
                                "current": {"ready": 0, "completed": 0},
                            },
                            "zero_grad": {
                                "total": {"ready": 0, "completed": 0, "started": 0},
                                "current": {"ready": 0, "completed": 0, "started": 0},
                            },
                        }
                    },
                    "epoch_loop.val_loop.batch_progress": {
                        "total": {"ready": 0, "completed": 0, "started": 0, "processed": 0},
                        "current": {"ready": 0, "completed": 0, "started": 0, "processed": 0},
                        "is_last_batch": False,
                    },
                    "epoch_progress": {
                        "total": {"ready": 0, "completed": 0, "started": 0, "processed": 0},
                        "current": {"ready": 0, "completed": 0, "started": 0, "processed": 0},
                    },
                }
            },
        }

        callback.on_load_checkpoint(MagicMock(), MagicMock(), checkpoint)

        optim = checkpoint["loops"]["fit_loop"]["epoch_loop.automatic_optimization.optim_progress"]
        assert optim["optimizer"]["step"]["total"]["completed"] == 0
        assert checkpoint["loops"]["fit_loop"]["state_dict"]["_batches_that_stepped"] == 0
