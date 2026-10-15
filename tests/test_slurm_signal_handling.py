"""Tests for SLURM signal handling and checkpoint discovery.

These tests verify that our callbacks do not overwrite Lightning's signal
handlers on import, and that the checkpoint-discovery logic resolves the
correct checkpoint to resume from.
"""

import importlib
import signal

import pytest
import torch

from alphanovo.runtime.controller import find_latest_checkpoint
from alphanovo.utils import callbacks


@pytest.fixture
def save_checkpoint(tmp_path):
    def save(name, step):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 5, "global_step": step, "state_dict": {"weight": torch.ones(2)}}, path)
        return path

    return save


class TestSignalHandlerPreservation:
    """Verify our callbacks don't overwrite Lightning's signal handlers."""

    def test_signal_handlers_not_modified_by_callbacks(self, monkeypatch):
        """Importing our callbacks should not modify signal handlers."""
        original_sigusr1 = signal.getsignal(signal.SIGUSR1)
        original_sigterm = signal.getsignal(signal.SIGTERM)

        importlib.reload(callbacks)

        current_sigusr1 = signal.getsignal(signal.SIGUSR1)
        current_sigterm = signal.getsignal(signal.SIGTERM)

        assert current_sigusr1 == original_sigusr1, "SIGUSR1 handler was modified during import"
        assert current_sigterm == original_sigterm, "SIGTERM handler was modified during import"


class TestHPCCheckpointDiscovery:
    """Test that resume logic correctly finds Lightning's HPC checkpoints."""

    def test_python_finds_hpc_checkpoint(self, tmp_path, save_checkpoint):
        """Python function should find hpc_ckpt_*.ckpt files."""
        hpc_ckpt = save_checkpoint("hpc_ckpt_1_0.ckpt", 1000)

        result = find_latest_checkpoint(tmp_path)

        assert result == str(hpc_ckpt)

    @pytest.mark.parametrize(
        ("last_step", "hpc_step", "expected"),
        [(1000, 1100, "hpc_ckpt_1_0.ckpt"), (1200, 1100, "last.ckpt")],
    )
    def test_python_selects_highest_saved_step(self, tmp_path, save_checkpoint, last_step, hpc_step, expected):
        """A stale last checkpoint must not override a later preemption save."""
        save_checkpoint("hpc_ckpt_1_0.ckpt", hpc_step)
        save_checkpoint("last.ckpt", last_step)

        result = find_latest_checkpoint(tmp_path)

        assert result == str(tmp_path / expected)

    def test_python_prefers_last_ckpt_when_steps_tie(self, tmp_path, save_checkpoint):
        """Equal optimizer steps prefer the canonical last checkpoint."""
        save_checkpoint("hpc_ckpt_1_0.ckpt", 1100)
        last_ckpt = save_checkpoint("last.ckpt", 1100)

        assert find_latest_checkpoint(tmp_path) == str(last_ckpt)

    def test_python_handles_no_checkpoints(self, tmp_path):
        """Python function should return None when no checkpoints exist."""

        result = find_latest_checkpoint(tmp_path)

        assert result is None

    def test_python_finds_model_checkpoint(self, tmp_path, save_checkpoint):
        """Python function should find a completed model checkpoint."""
        model_ckpt = save_checkpoint("model-epoch01-step1000.ckpt", 1000)

        result = find_latest_checkpoint(tmp_path)

        assert result == str(model_ckpt)

    def test_partial_accumulation_checkpoint_is_not_a_resume_candidate(self, tmp_path, save_checkpoint):
        safe = save_checkpoint("periodic-step1700.ckpt", 1700)
        partial = save_checkpoint("model-epoch00-step1789.ckpt", 1789)
        checkpoint = torch.load(partial, weights_only=False)
        checkpoint["alphanovo_training_session"] = {"optimizer_boundary": False}
        torch.save(checkpoint, partial)
        assert find_latest_checkpoint(tmp_path) == str(safe)

    def test_python_handles_nonexistent_directory(self, tmp_path):
        """Python function should return None for nonexistent directory."""

        result = find_latest_checkpoint(tmp_path / "missing")

        assert result is None


class TestResumeFromHPCCheckpoint:
    """Test that training can resume from Lightning's HPC checkpoints."""

    def test_python_finds_hpc_for_resume(self, tmp_path, save_checkpoint):
        """Python checkpoint finder should return HPC checkpoint for resume."""

        hpc_ckpt = save_checkpoint("checkpoints/hpc_ckpt_1_0.ckpt", 5000)

        found_path = find_latest_checkpoint(hpc_ckpt.parent)

        assert found_path == str(hpc_ckpt)
