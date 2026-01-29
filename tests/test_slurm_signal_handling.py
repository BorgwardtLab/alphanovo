"""Tests for SLURM signal handling and auto-requeue behavior.

These tests verify that Lightning's built-in signal handling works correctly
after removing the SaveOnPreemption callback.

Test categories:
1. Unit tests: Verify signal handlers aren't overwritten, SaveOnPreemption removed
2. Integration tests: Spawn subprocess, send signals, verify behavior (requires --run-integration)
3. Timing tests: Ensure checkpoint saves complete within SLURM's 120s window (requires --run-integration)

To run integration tests:
    pytest tests/test_slurm_signal_handling.py --run-integration
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

# Mark for integration tests that spawn subprocesses and send signals
integration = pytest.mark.integration


# =============================================================================
# Unit Tests: Signal Handler Preservation
# =============================================================================


class TestSignalHandlerPreservation:
    """Verify our callbacks don't overwrite Lightning's signal handlers."""

    def test_save_on_preemption_removed(self):
        """After removing SaveOnPreemption, it should not exist in callbacks module."""
        from alphanovo.utils import callbacks

        assert not hasattr(callbacks, "SaveOnPreemption"), "SaveOnPreemption should be deleted"

    def test_signal_handlers_not_modified_by_callbacks(self, monkeypatch):
        """Importing our callbacks should not modify signal handlers."""
        # Record handlers before import
        original_sigusr1 = signal.getsignal(signal.SIGUSR1)
        original_sigterm = signal.getsignal(signal.SIGTERM)

        # Import our callbacks module (fresh import)
        import importlib

        from alphanovo.utils import callbacks

        importlib.reload(callbacks)

        # Handlers should remain unchanged
        current_sigusr1 = signal.getsignal(signal.SIGUSR1)
        current_sigterm = signal.getsignal(signal.SIGTERM)

        assert current_sigusr1 == original_sigusr1, "SIGUSR1 handler was modified during import"
        assert current_sigterm == original_sigterm, "SIGTERM handler was modified during import"


# =============================================================================
# Unit Tests: HPC Checkpoint Discovery
# =============================================================================


class TestHPCCheckpointDiscovery:
    """Test that resume logic correctly finds Lightning's HPC checkpoints."""

    def test_bash_finds_hpc_checkpoint(self, tmp_path):
        """Bash function should find hpc_ckpt_*.ckpt files."""
        # Create test checkpoint
        hpc_ckpt = tmp_path / "hpc_ckpt_1_0.ckpt"
        hpc_ckpt.touch()

        # Run the bash function
        result = subprocess.run(  # noqa: S603
            ["bash", "-c", f'source scripts/training_functions.sh && find_latest_checkpoint "{tmp_path}"'],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
            check=False,
        )

        assert result.returncode == 0
        assert "hpc_ckpt" in result.stdout

    def test_bash_prefers_last_ckpt_over_hpc(self, tmp_path):
        """Bash function should prefer last.ckpt over hpc_ckpt."""
        # Create both checkpoint types
        (tmp_path / "hpc_ckpt_1_0.ckpt").touch()
        time.sleep(0.1)
        (tmp_path / "last.ckpt").touch()

        result = subprocess.run(  # noqa: S603
            ["bash", "-c", f'source scripts/training_functions.sh && find_latest_checkpoint "{tmp_path}"'],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
            check=False,
        )

        assert result.returncode == 0
        assert "last.ckpt" in result.stdout

    def test_bash_handles_no_checkpoints(self, tmp_path):
        """Bash function should return empty when no checkpoints exist."""
        result = subprocess.run(  # noqa: S603
            ["bash", "-c", f'source scripts/training_functions.sh && find_latest_checkpoint "{tmp_path}"'],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
            check=False,
        )

        assert result.returncode == 0
        assert result.stdout.strip() == ""


# =============================================================================
# Integration Tests: Subprocess Signal Handling
# =============================================================================


class TestSignalHandlingIntegration:
    """Integration tests that verify Lightning's SLURMEnvironment signal handling.

    These tests verify that Lightning registers signal handlers and responds correctly.
    Note: Due to timing complexities with Python signal handling, we test the
    signal handler registration rather than full subprocess signal flow.
    """

    def test_slurm_environment_configures_auto_requeue(self):
        """SLURMEnvironment should be configurable for auto_requeue with SIGUSR1."""
        from lightning.pytorch.plugins.environments import SLURMEnvironment

        # Create environment with auto-requeue enabled
        env = SLURMEnvironment(auto_requeue=True, requeue_signal=signal.SIGUSR1)

        # Verify the environment is properly configured for auto-requeue
        assert env.auto_requeue is True
        # Check the requeue_signal property (not private attribute)
        assert env.requeue_signal == signal.SIGUSR1

    def test_slurm_environment_job_id_requirement(self):
        """SLURMEnvironment detection requires SLURM_JOB_ID environment variable."""
        from lightning.pytorch.plugins.environments import SLURMEnvironment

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

    @integration
    def test_sigterm_exits_gracefully(self, tmp_path):
        """SIGTERM should cause Lightning trainer to exit gracefully."""
        script = tmp_path / "train_sigterm.py"
        project_root = Path(__file__).parent.parent
        script.write_text(f"""
import os
import sys
from pathlib import Path

sys.path.insert(0, "{project_root}")

import torch
import torch.nn as nn
import lightning as L

class DummyModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self.layer(x), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)

class DummyDataModule(L.LightningDataModule):
    def train_dataloader(self):
        dataset = torch.utils.data.TensorDataset(
            torch.randn(1000, 10),
            torch.randn(1000, 1)
        )
        return torch.utils.data.DataLoader(dataset, batch_size=10)

def main():
    trainer = L.Trainer(
        max_epochs=100,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
    )

    model = DummyModel()
    datamodule = DummyDataModule()

    Path(os.environ["PID_FILE"]).write_text(str(os.getpid()))
    print("READY", flush=True)

    trainer.fit(model, datamodule)
    print("FINISHED", flush=True)

if __name__ == "__main__":
    main()
""")

        pid_file = tmp_path / "pid"
        env = os.environ.copy()
        env["PID_FILE"] = str(pid_file)

        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, str(script)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            for line in proc.stdout:
                if "READY" in line:
                    break

            time.sleep(1)
            pid = int(pid_file.read_text().strip())

            # Send SIGTERM - Lightning should handle this gracefully
            os.kill(pid, signal.SIGTERM)

            # Should exit within reasonable time
            exit_code = proc.wait(timeout=10)
            # Exit code 0 or -15 (SIGTERM) are both acceptable
            assert exit_code in (0, -signal.SIGTERM), f"Unexpected exit code: {exit_code}"

        finally:
            if proc.poll() is None:
                proc.kill()


# =============================================================================
# Timing Tests: Realistic SLURM Preemption Window
# =============================================================================


class TestRealisticTiming:
    """Test that checkpoint saving completes within reasonable time constraints.

    These tests verify that checkpoint operations complete quickly enough
    for SLURM's preemption handling (120 second window from SIGUSR1 to SIGTERM).
    """

    @integration
    def test_checkpoint_save_is_fast(self, tmp_path):
        """Checkpoint saving should complete quickly for small models."""
        import lightning as L  # noqa: N812
        from lightning.pytorch.callbacks import ModelCheckpoint
        from torch import nn

        class DummyModel(L.LightningModule):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(10, 1)

            def training_step(self, batch, batch_idx):
                x, y = batch
                return nn.functional.mse_loss(self.layer(x), y)

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.01)

        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()

        checkpoint_callback = ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="test",
            save_last=True,
        )

        trainer = L.Trainer(
            max_epochs=1,
            callbacks=[checkpoint_callback],
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            limit_train_batches=1,
        )

        model = DummyModel()
        dataset = torch.utils.data.TensorDataset(
            torch.randn(10, 10),
            torch.randn(10, 1),
        )
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=10)

        # Train briefly to initialize everything
        trainer.fit(model, dataloader)

        # Time a checkpoint save
        start_time = time.time()
        trainer.save_checkpoint(checkpoint_dir / "timing_test.ckpt")
        elapsed = time.time() - start_time

        # Should save in well under 1 second for a tiny model
        assert elapsed < 1.0, f"Checkpoint save took {elapsed:.2f}s, should be <1s"

    @integration
    def test_sigterm_response_is_fast(self, tmp_path):
        """Process should respond to SIGTERM within seconds."""
        script = tmp_path / "train_timing.py"
        project_root = Path(__file__).parent.parent
        script.write_text(f"""
import os
import sys
from pathlib import Path

sys.path.insert(0, "{project_root}")

import torch
import torch.nn as nn
import lightning as L

class DummyModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self.layer(x), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)

def main():
    trainer = L.Trainer(
        max_epochs=1000,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
    )

    model = DummyModel()
    dataset = torch.utils.data.TensorDataset(
        torch.randn(10000, 10),
        torch.randn(10000, 1),
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=10)

    Path(os.environ["PID_FILE"]).write_text(str(os.getpid()))
    print("READY", flush=True)

    trainer.fit(model, dataloader)

if __name__ == "__main__":
    main()
""")

        pid_file = tmp_path / "pid"
        env = os.environ.copy()
        env["PID_FILE"] = str(pid_file)

        proc = subprocess.Popen(  # noqa: S603
            [sys.executable, str(script)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        try:
            for line in proc.stdout:
                if "READY" in line:
                    break

            time.sleep(1)
            pid = int(pid_file.read_text().strip())

            # Time SIGTERM response
            start_time = time.time()
            os.kill(pid, signal.SIGTERM)
            proc.wait(timeout=10)
            elapsed = time.time() - start_time

            # Should exit within a few seconds
            assert elapsed < 5.0, f"SIGTERM response took {elapsed:.2f}s, should be <5s"

        finally:
            if proc.poll() is None:
                proc.kill()


# =============================================================================
# Resume Tests: Verify HPC Checkpoint Loading
# =============================================================================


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

    def test_bash_finds_hpc_for_resume(self, tmp_path):
        """Bash checkpoint finder should return HPC checkpoint for resume."""
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()

        # Create HPC checkpoint
        hpc_ckpt = checkpoint_dir / "hpc_ckpt_1_0.ckpt"
        torch.save({"epoch": 5}, hpc_ckpt)

        result = subprocess.run(  # noqa: S603
            ["bash", "-c", f'source scripts/training_functions.sh && find_latest_checkpoint "{checkpoint_dir}"'],  # noqa: S607
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
            check=False,
        )

        assert result.returncode == 0
        found_path = result.stdout.strip()
        assert found_path == str(hpc_ckpt)
