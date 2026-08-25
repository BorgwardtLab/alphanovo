"""Tests for SLURM signal handling and checkpoint discovery.

These tests verify that our callbacks do not overwrite Lightning's signal
handlers on import, and that the checkpoint-discovery logic resolves the
correct checkpoint to resume from.
"""

import importlib
import signal

import torch

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils import callbacks


class TestSignalHandlerPreservation:
    """Verify our callbacks don't overwrite Lightning's signal handlers."""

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


class TestResumeFromHPCCheckpoint:
    """Test that training can resume from Lightning's HPC checkpoints."""

    def test_python_finds_hpc_for_resume(self, tmp_path):
        """Python checkpoint finder should return HPC checkpoint for resume."""

        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()

        # Create HPC checkpoint
        hpc_ckpt = checkpoint_dir / "hpc_ckpt_1_0.ckpt"
        torch.save({"epoch": 5}, hpc_ckpt)

        found_path = find_latest_checkpoint(checkpoint_dir)

        assert found_path == str(hpc_ckpt)
