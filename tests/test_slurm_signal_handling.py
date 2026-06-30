"""Tests for SLURM signal handling and auto-requeue behavior.

These tests verify that, after removing the SaveOnPreemption callback,
Lightning's built-in signal handling still works correctly: signal handlers
are not overwritten on import, SLURMEnvironment can be configured for
auto-requeue, and the checkpoint-discovery logic resolves the correct
checkpoint to resume from.
"""

import importlib
import os
import signal

import torch
from lightning.pytorch.plugins.environments import SLURMEnvironment

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils import callbacks


class TestSignalHandlerPreservation:
    """Verify our callbacks don't overwrite Lightning's signal handlers."""

    def test_save_on_preemption_removed(self):
        """After removing SaveOnPreemption, it should not exist in callbacks module."""
        from alphanovo.utils import callbacks  # noqa: PLC0415

        assert not hasattr(callbacks, "SaveOnPreemption"), "SaveOnPreemption should be deleted"

    def test_signal_handlers_not_modified_by_callbacks(self, monkeypatch):
        """Importing our callbacks should not modify signal handlers."""
        # Record handlers before import
        original_sigusr1 = signal.getsignal(signal.SIGUSR1)
        original_sigterm = signal.getsignal(signal.SIGTERM)

        importlib.reload(callbacks)

        # Handlers should remain unchanged
        current_sigusr1 = signal.getsignal(signal.SIGUSR1)
        current_sigterm = signal.getsignal(signal.SIGTERM)

        assert current_sigusr1 == original_sigusr1, "SIGUSR1 handler was modified during import"
        assert current_sigterm == original_sigterm, "SIGTERM handler was modified during import"


class TestHPCCheckpointDiscovery:
    """Test that resume logic correctly finds Lightning's HPC checkpoints."""

    def test_python_finds_hpc_checkpoint(self, tmp_path):
        """Python function should find hpc_ckpt_*.ckpt files."""

        # Create test checkpoint
        hpc_ckpt = tmp_path / "hpc_ckpt_1_0.ckpt"
        hpc_ckpt.touch()

        result = find_latest_checkpoint(tmp_path)

        assert result is not None
        assert "hpc_ckpt" in result

    def test_python_prefers_last_ckpt_over_hpc(self, tmp_path):
        """Python function should prefer last.ckpt over hpc_ckpt."""

        # Create both checkpoint types
        (tmp_path / "hpc_ckpt_1_0.ckpt").touch()
        (tmp_path / "last.ckpt").touch()

        result = find_latest_checkpoint(tmp_path)

        assert result is not None
        assert "last.ckpt" in result

    def test_python_handles_no_checkpoints(self, tmp_path):
        """Python function should return None when no checkpoints exist."""

        result = find_latest_checkpoint(tmp_path)

        assert result is None

    def test_python_finds_model_checkpoint(self, tmp_path):
        """Python function should find model-*.ckpt as fallback."""

        # Create model checkpoint
        (tmp_path / "model-epoch01-step1000.ckpt").touch()

        result = find_latest_checkpoint(tmp_path)

        assert result is not None
        assert "model-" in result

    def test_python_handles_nonexistent_directory(self):
        """Python function should return None for nonexistent directory."""

        result = find_latest_checkpoint("/nonexistent/path")

        assert result is None


class TestSignalHandlingIntegration:
    """Verify Lightning's SLURMEnvironment signal-handling configuration.

    These tests verify that SLURMEnvironment registers signal handlers and
    responds correctly. We test the signal handler registration rather than
    full subprocess signal flow.
    """

    def test_slurm_environment_configures_auto_requeue(self):
        """SLURMEnvironment should be configurable for auto_requeue with SIGUSR2."""

        # Create environment with auto-requeue enabled
        env = SLURMEnvironment(auto_requeue=True, requeue_signal=signal.SIGUSR2)

        # Verify the environment is properly configured for auto-requeue
        assert env.auto_requeue is True
        # Check the requeue_signal property (not private attribute)
        assert env.requeue_signal == signal.SIGUSR2

    def test_slurm_environment_job_id_requirement(self):
        """SLURMEnvironment detection requires SLURM_JOB_ID environment variable."""

        # Note: SLURMEnvironment.detect() has complex logic that also checks for srun.
        # We test that SLURM_JOB_ID is at least required (without it, always False).
        original_job_id = os.environ.get("SLURM_JOB_ID")

        try:
            # Without SLURM_JOB_ID, detection should return False
            if "SLURM_JOB_ID" in os.environ:
                del os.environ["SLURM_JOB_ID"]
            assert SLURMEnvironment.detect() is False
        finally:
            # Restore original state
            if original_job_id is not None:
                os.environ["SLURM_JOB_ID"] = original_job_id


class TestResumeFromHPCCheckpoint:
    """Test that training can resume from Lightning's HPC checkpoints."""

    def test_hpc_checkpoint_is_loadable(self, tmp_path):
        """HPC checkpoint format should be loadable by PyTorch."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()

        # Create a fake HPC checkpoint with typical Lightning structure
        fake_state = {
            "epoch": 5,
            "global_step": 100,
            "pytorch-lightning_version": "2.0.0",
            "state_dict": {},
            "loops": {},
            "callbacks": {},
            "optimizer_states": [],
            "lr_schedulers": [],
        }
        hpc_ckpt = checkpoint_dir / "hpc_ckpt_1_0.ckpt"
        torch.save(fake_state, hpc_ckpt)

        # Verify checkpoint is loadable
        loaded = torch.load(hpc_ckpt, weights_only=False)
        assert loaded["epoch"] == 5
        assert loaded["global_step"] == 100

    def test_python_finds_hpc_for_resume(self, tmp_path):
        """Python checkpoint finder should return HPC checkpoint for resume."""

        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()

        # Create HPC checkpoint
        hpc_ckpt = checkpoint_dir / "hpc_ckpt_1_0.ckpt"
        torch.save({"epoch": 5}, hpc_ckpt)

        found_path = find_latest_checkpoint(checkpoint_dir)

        assert found_path == str(hpc_ckpt)
