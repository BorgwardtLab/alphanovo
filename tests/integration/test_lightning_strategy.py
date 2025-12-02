"""Integration tests for Lightning strategy with gradient reduction."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import lightning as pl
import pytest
import torch
import torch.distributed
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Dataset

from alphanovo.model.strategy import get_strategy


def _get_shared_tmp_dir(test_name: str) -> Path:
    """Get a shared temporary directory that all ranks can access.

    When running with SLURM's srun, each pytest process gets its own tmp_path,
    but we need all ranks to share the same output directory for gradient files.
    This function creates a consistent path based on SLURM job ID or falls back
    to a standard temp directory.

    Parameters
    ----------
    test_name : str
        Name of the test to create a unique subdirectory.

    Returns
    -------
    Path
        Path to the shared temporary directory.
    """
    # Use SLURM job ID if available for uniqueness across jobs
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")
    base_dir = Path(tempfile.gettempdir()) / f"pytest_lightning_strategy_{slurm_job_id}"
    shared_dir = base_dir / test_name
    shared_dir.mkdir(parents=True, exist_ok=True)
    return shared_dir


def _cleanup_shared_tmp_dir(test_name: str) -> None:
    """Clean up the shared temporary directory after a test.

    Only rank 0 should clean up to avoid race conditions.

    Parameters
    ----------
    test_name : str
        Name of the test whose directory should be cleaned.
    """
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")
    base_dir = Path(tempfile.gettempdir()) / f"pytest_lightning_strategy_{slurm_job_id}"
    shared_dir = base_dir / test_name
    if shared_dir.exists():
        shutil.rmtree(shared_dir, ignore_errors=True)


@pytest.fixture(autouse=True)
def cleanup_distributed_env():
    """Clean up distributed training environment variables after each test.

    PyTorch Lightning's DDP strategy sets environment variables like MASTER_ADDR,
    MASTER_PORT, WORLD_SIZE, RANK, and LOCAL_RANK. These persist after the test
    completes and can affect subsequent tests that check for distributed context.
    """
    yield
    dist_env_vars = [
        "MASTER_ADDR",
        "MASTER_PORT",
        "WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
    ]
    for var in dist_env_vars:
        os.environ.pop(var, None)
    # Also ensure any lingering process groups are destroyed
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


class SimpleDataset(Dataset):
    """A simple dataset for testing gradient reduction."""

    def __init__(self, size: int = 100, input_dim: int = 3):
        self.size = size
        self.input_dim = input_dim
        # Use deterministic data so gradients are predictable
        torch.manual_seed(42)
        self.data = torch.randn(size, input_dim)
        self.targets = torch.randn(size, 1)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]


class SimpleModel(pl.LightningModule):
    """A simple Lightning model for testing gradient reduction.

    This model has a single linear layer with known initialization
    to make gradient verification easier.
    """

    def __init__(self, input_dim: int = 3, learning_rate: float = 0.01):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1, bias=False)
        self.learning_rate = learning_rate
        # Initialize with known values
        with torch.no_grad():
            self.linear.weight.data.fill_(1.0)

    def forward(self, x):
        return self.linear(x)

    def training_step(self, batch, batch_idx):
        x, target = batch
        output = self(x)
        return nn.MSELoss()(output, target)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=self.learning_rate)


class GradientCaptureCallback(Callback):
    """Callback to capture gradients after backward pass.

    This callback saves gradients to a file for later verification
    in distributed training scenarios.
    """

    def __init__(self, output_path: str):
        super().__init__()
        self.output_path = output_path
        self.gradients = []

    def on_after_backward(self, trainer, pl_module):
        """Capture gradients after backward pass but before optimizer step."""
        grad_data = {}
        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                grad_data[name] = param.grad.clone().cpu().tolist()
        self.gradients.append(grad_data)

    def on_train_end(self, trainer, pl_module):
        """Save captured gradients to file."""
        rank = trainer.global_rank
        output_file = Path(self.output_path) / f"gradients_rank_{rank}.json"
        with open(output_file, "w") as f:
            json.dump(
                {
                    "gradients": self.gradients,
                    "rank": rank,
                    "world_size": trainer.world_size,
                },
                f,
            )


def _create_test_config(gradient_reduction: str, devices: int):
    """Create a minimal config for testing the strategy."""
    return OmegaConf.create(
        {
            "compute": {
                "accelerator": "gpu",
                "devices": devices,
            },
            "training": {
                "gradient_reduction": gradient_reduction,
            },
        }
    )


def _run_lightning_training(gradient_reduction: str, world_size: int, output_dir: str, max_epochs: int = 1):
    """Run Lightning training with the specified gradient reduction strategy.

    Parameters
    ----------
    gradient_reduction : str
        Either "sum" or "average".
    world_size : int
        Number of GPUs to use.
    output_dir : str
        Directory to save gradient captures.
    max_epochs : int
        Number of training epochs.

    Returns
    -------
    dict
        Results containing gradients from all ranks.
    """
    # Create config and get strategy
    config = _create_test_config(gradient_reduction, world_size)
    strategy = get_strategy(config)

    # Create dataset and dataloader
    dataset = SimpleDataset(size=32, input_dim=3)
    # Use batch_size=4 so each GPU gets 2 batches
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)

    # Create model
    model = SimpleModel(input_dim=3, learning_rate=0.01)

    # Create callback to capture gradients
    callback = GradientCaptureCallback(output_dir)

    # Create trainer
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=world_size,
        strategy=strategy,
        max_epochs=max_epochs,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        callbacks=[callback],
        # Disable checkpointing for tests
        enable_checkpointing=False,
        # Use deterministic operations for reproducibility
        deterministic=True,
    )

    # Run training
    trainer.fit(model, dataloader)

    # Synchronize all ranks before reading files to avoid race conditions
    # Each rank writes its file in on_train_end, but we need all ranks to
    # finish writing before any rank reads all files
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Collect results from all ranks
    results = {}
    for rank in range(world_size):
        grad_file = Path(output_dir) / f"gradients_rank_{rank}.json"
        if grad_file.exists():
            with open(grad_file) as f:
                results[rank] = json.load(f)

    return results


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires at least 2 GPUs")
class TestLightningStrategyIntegration:
    """Integration tests for gradient reduction using full Lightning workflow.

    These tests create a simple Lightning model and verify that the
    get_strategy function produces strategies that correctly handle
    gradient reduction in distributed training.
    """

    def test_lightning_average_strategy(self):
        """Test that Lightning training with average strategy averages gradients.

        This test runs a complete Lightning training loop with 2 GPUs using
        the average gradient reduction strategy and verifies that all ranks
        receive the same averaged gradients.
        """
        test_name = "test_lightning_average_strategy"
        shared_dir = _get_shared_tmp_dir(test_name)
        output_dir = str(shared_dir / "average")
        os.makedirs(output_dir, exist_ok=True)

        try:
            results = _run_lightning_training(
                gradient_reduction="average",
                world_size=2,
                output_dir=output_dir,
                max_epochs=1,
            )

            # Verify we got results from both ranks
            assert len(results) == 2, f"Expected results from 2 ranks, got {len(results)}"

            # Verify all ranks have the same gradients (DDP synchronizes them)
            rank0_grads = results[0]["gradients"]
            rank1_grads = results[1]["gradients"]

            # Check that both ranks have the same number of gradient captures
            assert len(rank0_grads) == len(rank1_grads), "Both ranks should have same number of gradient captures"

            # Verify gradients are synchronized across ranks for each batch
            for batch_idx in range(len(rank0_grads)):
                for param_name in rank0_grads[batch_idx]:
                    grad0 = torch.tensor(rank0_grads[batch_idx][param_name])
                    grad1 = torch.tensor(rank1_grads[batch_idx][param_name])
                    assert torch.allclose(grad0, grad1, atol=1e-5), (
                        f"Batch {batch_idx}, param {param_name}: rank 0 grad {grad0} != rank 1 grad {grad1}"
                    )
        finally:
            # Only rank 0 cleans up to avoid race conditions
            if os.environ.get("SLURM_LOCALID", "0") == "0":
                _cleanup_shared_tmp_dir(test_name)

    def test_lightning_sum_strategy(self):
        """Test that Lightning training with sum strategy sums gradients.

        This test runs a complete Lightning training loop with 2 GPUs using
        the sum gradient reduction strategy and verifies that all ranks
        receive the same summed gradients.
        """
        test_name = "test_lightning_sum_strategy"
        shared_dir = _get_shared_tmp_dir(test_name)
        output_dir = str(shared_dir / "sum")
        os.makedirs(output_dir, exist_ok=True)

        try:
            results = _run_lightning_training(
                gradient_reduction="sum",
                world_size=2,
                output_dir=output_dir,
                max_epochs=1,
            )

            # Verify we got results from both ranks
            assert len(results) == 2, f"Expected results from 2 ranks, got {len(results)}"

            # Verify all ranks have the same gradients (DDP synchronizes them)
            rank0_grads = results[0]["gradients"]
            rank1_grads = results[1]["gradients"]

            # Check that both ranks have the same number of gradient captures
            assert len(rank0_grads) == len(rank1_grads), "Both ranks should have same number of gradient captures"

            # Verify gradients are synchronized across ranks for each batch
            for batch_idx in range(len(rank0_grads)):
                for param_name in rank0_grads[batch_idx]:
                    grad0 = torch.tensor(rank0_grads[batch_idx][param_name])
                    grad1 = torch.tensor(rank1_grads[batch_idx][param_name])
                    assert torch.allclose(grad0, grad1, atol=1e-5), (
                        f"Batch {batch_idx}, param {param_name}: rank 0 grad {grad0} != rank 1 grad {grad1}"
                    )
        finally:
            # Only rank 0 cleans up to avoid race conditions
            if os.environ.get("SLURM_LOCALID", "0") == "0":
                _cleanup_shared_tmp_dir(test_name)

    def test_lightning_sum_vs_average_comparison(self):
        """Test that sum strategy produces world_size * average gradients.

        This test runs training with both strategies and verifies that
        the sum gradients equal world_size * average gradients, confirming
        that the custom hook is working correctly within Lightning.
        """
        test_name = "test_lightning_sum_vs_average_comparison"
        shared_dir = _get_shared_tmp_dir(test_name)
        world_size = 2

        try:
            # Run with average strategy
            avg_dir = str(shared_dir / "average")
            os.makedirs(avg_dir, exist_ok=True)
            avg_results = _run_lightning_training(
                gradient_reduction="average",
                world_size=world_size,
                output_dir=avg_dir,
                max_epochs=1,
            )

            # Run with sum strategy
            sum_dir = str(shared_dir / "sum")
            os.makedirs(sum_dir, exist_ok=True)
            sum_results = _run_lightning_training(
                gradient_reduction="sum",
                world_size=world_size,
                output_dir=sum_dir,
                max_epochs=1,
            )

            # Get gradients from rank 0 (all ranks should have same after reduction)
            avg_grads = avg_results[0]["gradients"]
            sum_grads = sum_results[0]["gradients"]

            # Verify: sum_gradient = world_size * average_gradient
            # We compare the first batch gradients
            for param_name in avg_grads[0]:
                avg_grad = torch.tensor(avg_grads[0][param_name])
                sum_grad = torch.tensor(sum_grads[0][param_name])
                expected_sum = avg_grad * world_size

                assert torch.allclose(sum_grad, expected_sum, atol=1e-4), (
                    f"For param {param_name}: "
                    f"sum gradient {sum_grad} should equal "
                    f"world_size * average gradient {expected_sum}"
                )
        finally:
            # Only rank 0 cleans up to avoid race conditions
            if os.environ.get("SLURM_LOCALID", "0") == "0":
                _cleanup_shared_tmp_dir(test_name)
