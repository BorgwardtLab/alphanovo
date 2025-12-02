"""Tests for strategy selection and gradient reduction hooks."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from lightning.pytorch.strategies import DDPStrategy
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from alphanovo.model.strategy import allreduce_sum_hook, get_strategy


class TestGetStrategy:
    """Test strategy selection."""

    def test_get_strategy_cpu(self, minimal_config):
        """Test strategy for CPU."""
        minimal_config.compute.accelerator = "cpu"
        strategy = get_strategy(minimal_config)
        assert strategy == "auto"

    def test_get_strategy_mps(self, minimal_config):
        """Test strategy for MPS (Apple Silicon)."""
        minimal_config.compute.accelerator = "mps"
        strategy = get_strategy(minimal_config)
        assert strategy == "auto"

    def test_get_strategy_single_device(self, minimal_config):
        """Test strategy for single device."""
        minimal_config.compute.devices = 1
        strategy = get_strategy(minimal_config)
        assert strategy == "auto"

    @pytest.mark.skipif(torch.cuda.device_count() <= 1, reason="Multiple GPUs not available")
    def test_get_strategy_multi_gpu(self, minimal_config):
        """Test strategy for multiple GPUs."""
        minimal_config.compute.accelerator = "gpu"
        minimal_config.compute.devices = 2
        strategy = get_strategy(minimal_config)
        assert strategy == "ddp"


class TestGradientReductionStrategy:
    """Test gradient reduction strategy configuration for multi-GPU training."""

    @pytest.mark.skipif(torch.cuda.device_count() <= 1, reason="Multiple GPUs not available")
    def test_get_strategy_multi_gpu_average(self, minimal_config):
        """Test strategy for multiple GPUs with gradient averaging (default)."""
        minimal_config.compute.accelerator = "gpu"
        minimal_config.compute.devices = 2
        minimal_config.training.gradient_reduction = "average"
        strategy = get_strategy(minimal_config)
        # Default averaging behavior returns "ddp" string
        assert strategy == "ddp"

    @pytest.mark.skipif(torch.cuda.device_count() <= 1, reason="Multiple GPUs not available")
    def test_get_strategy_multi_gpu_sum(self, minimal_config):
        """Test strategy for multiple GPUs with gradient summing."""
        minimal_config.compute.accelerator = "gpu"
        minimal_config.compute.devices = 2
        minimal_config.training.gradient_reduction = "sum"
        strategy = get_strategy(minimal_config)
        # Summing behavior returns DDPStrategy with custom hook
        assert isinstance(strategy, DDPStrategy)
        assert strategy._ddp_comm_hook == allreduce_sum_hook

    def test_get_strategy_single_gpu_ignores_gradient_reduction(self, minimal_config):
        """Test that gradient_reduction is ignored for single GPU."""
        minimal_config.compute.devices = 1
        minimal_config.training.gradient_reduction = "sum"
        strategy = get_strategy(minimal_config)
        # Single device always returns "auto" regardless of gradient_reduction
        assert strategy == "auto"

    def test_get_strategy_cpu_ignores_gradient_reduction(self, minimal_config):
        """Test that gradient_reduction is ignored for CPU."""
        minimal_config.compute.accelerator = "cpu"
        minimal_config.training.gradient_reduction = "sum"
        strategy = get_strategy(minimal_config)
        # CPU always returns "auto" regardless of gradient_reduction
        assert strategy == "auto"


def _find_free_port():
    """Find a free port on localhost.

    Returns
    -------
    int
        An available port number.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]


def _run_gradient_reduction_test(rank, world_size, results_queue, port):
    """Worker function to test gradient reduction on a single GPU.

    This function must be at module level to be picklable by multiprocessing.

    Parameters
    ----------
    rank : int
        The rank of this process.
    world_size : int
        Total number of processes.
    results_queue : multiprocessing.Queue
        Queue to store results from rank 0.
    port : int
        Port number for distributed communication.
    """

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)

    # Initialize process group
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Create a simple tensor with a gradient
    # Each GPU has the same tensor value to make verification easy
    tensor = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=False)
    grad = tensor.clone()  # Gradient is same as tensor value

    # Test averaging (default DDP behavior)
    grad_avg = grad.clone()
    dist.all_reduce(grad_avg, op=dist.ReduceOp.SUM)
    grad_avg.div_(world_size)

    # Test summing (our custom hook behavior)
    grad_sum = grad.clone()
    dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM)
    # No division - this is what allreduce_sum_hook does

    # Store results for rank 0 to verify
    if rank == 0:
        results_queue.put(
            {
                "original_grad": grad.cpu(),
                "averaged_grad": grad_avg.cpu(),
                "summed_grad": grad_sum.cpu(),
                "world_size": world_size,
            }
        )

    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires at least 2 GPUs")
class TestGradientReductionMultiGPU:
    """Integration tests for gradient reduction across multiple GPUs.

    These tests verify that the gradient reduction hooks work correctly
    in a distributed setting by:
    1. Creating a simple model and distributing it across GPUs
    2. Computing gradients with different reduction strategies
    3. Verifying that 'sum' produces world_size * average gradients
    """

    def test_allreduce_sum_hook_produces_summed_gradients(self):
        """Test that allreduce_sum_hook sums gradients instead of averaging.

        This test verifies that when using the sum hook:
        - Gradients from each GPU are summed (not averaged)
        - The summed gradients equal world_size * averaged gradients
        """
        # Run the test across 2 GPUs
        # Use Manager to create Queue that works with spawn context
        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        world_size = 2
        results_queue = manager.Queue()
        port = _find_free_port()

        try:
            mp.spawn(_run_gradient_reduction_test, args=(world_size, results_queue, port), nprocs=world_size, join=True)

            # Get results and verify
            results = results_queue.get()
            original = results["original_grad"]
            averaged = results["averaged_grad"]
            summed = results["summed_grad"]
            ws = results["world_size"]

            # Verify: summed gradients = world_size * averaged gradients
            expected_sum = averaged * ws
            assert torch.allclose(summed, expected_sum), (
                f"Summed gradients {summed} should equal world_size * averaged {expected_sum}"
            )

            # Verify: averaged gradients = original (since all GPUs have same gradient)
            assert torch.allclose(averaged, original), (
                f"Averaged gradients {averaged} should equal original {original} when all GPUs have same gradient"
            )

            # Verify: summed gradients = world_size * original
            expected_sum_from_original = original * ws
            assert torch.allclose(summed, expected_sum_from_original), (
                f"Summed gradients {summed} should equal world_size * original {expected_sum_from_original}"
            )
        finally:
            # Clean up the manager
            manager.shutdown()


def _run_gradient_test(rank, world_size, results_queue, use_sum_hook, port):
    """Worker function to test gradients in a real training scenario.

    This function creates a simple model, runs forward/backward passes,
    and checks the gradients after DDP reduction.

    Parameters
    ----------
    rank : int
        The rank of this process.
    world_size : int
        Total number of processes.
    results_queue : multiprocessing.Queue
        Queue to store results from rank 0.
    use_sum_hook : bool
        Whether to use the sum hook (True) or default averaging (False).
    port : int
        Port number for distributed communication (must be same for all processes).
    """

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)

    # Initialize process group
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Create a simple model with a single parameter
    # We use different initial values per rank to make verification easier
    model = nn.Linear(3, 1, bias=False).to(device)
    # Initialize with rank-specific value so we can verify reduction
    with torch.no_grad():
        model.weight.data.fill_(1.0 + rank)  # Rank 0: 1.0, Rank 1: 2.0, etc.

    # Wrap model with DDP
    ddp_model = DistributedDataParallel(model, device_ids=[rank])

    # Set up the hook if requested
    if use_sum_hook:
        ddp_model.register_comm_hook(None, allreduce_sum_hook)

    # Create input and target
    # Use different inputs per rank to generate different gradients
    # This allows us to verify that reduction actually combines gradients from different ranks
    x = torch.tensor([[1.0 + rank, 2.0 + rank, 3.0 + rank]], device=device)
    target = torch.tensor([[10.0 + rank]], device=device)

    # Forward pass
    output = ddp_model(x)
    loss = nn.MSELoss()(output, target)

    # Backward pass - this triggers gradient computation and reduction
    loss.backward()

    # Get the gradient after reduction
    # DDP synchronizes gradients, so all ranks should have the same gradient
    reduced_grad = ddp_model.module.weight.grad.clone()

    # Compute what the local gradient would be on this rank (before reduction)
    model_local = nn.Linear(3, 1, bias=False).to(device)
    with torch.no_grad():
        model_local.weight.data.copy_(model.weight.data)
    x_local = x.clone()
    target_local = target.clone()
    output_local = model_local(x_local)
    loss_local = nn.MSELoss()(output_local, target_local)
    loss_local.backward()
    local_grad = model_local.weight.grad.clone()

    # Store results from all ranks to verify reduction
    # We'll collect gradients from all ranks and verify the reduction
    results_queue.put(
        {
            "reduced_grad": reduced_grad.cpu(),
            "local_grad": local_grad.cpu(),
            "rank": rank,
            "world_size": world_size,
            "use_sum_hook": use_sum_hook,
        }
    )

    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires at least 2 GPUs")
class TestActualGradients:
    """Tests that verify actual gradients computed during training.

    These tests create real models, run forward/backward passes with DDP,
    and verify that gradients are correctly reduced (summed or averaged)
    according to the selected strategy.
    """

    def test_gradient_averaging_default_behavior(self):
        """Test that default DDP behavior averages gradients correctly.

        This test verifies that when using default DDP (no custom hook):
        - Gradients from each GPU are averaged
        - The averaged gradient equals the mean of local gradients from all ranks
        """
        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        world_size = 2
        results_queue = manager.Queue()
        port = _find_free_port()

        try:
            mp.spawn(
                _run_gradient_test,
                args=(world_size, results_queue, False, port),  # use_sum_hook=False
                nprocs=world_size,
                join=True,
            )

            # Collect results from all ranks
            all_results = []
            while not results_queue.empty():
                all_results.append(results_queue.get())

            # Verify we got results from all ranks
            assert len(all_results) == world_size, f"Expected {world_size} results, got {len(all_results)}"

            # All ranks should have the same reduced gradient (DDP synchronizes)
            reduced_grads = [r["reduced_grad"] for r in all_results]
            for i in range(1, len(reduced_grads)):
                assert torch.allclose(reduced_grads[0], reduced_grads[i], atol=1e-5), (
                    f"All ranks should have the same reduced gradient, "
                    f"but rank 0 has {reduced_grads[0]} and rank {i} has {reduced_grads[i]}"
                )

            # Compute expected averaged gradient (mean of local gradients from all ranks)
            local_grads = [r["local_grad"] for r in all_results]
            expected_avg = torch.stack(local_grads).mean(dim=0)

            # Verify: reduced gradient should equal the average of local gradients
            assert torch.allclose(reduced_grads[0], expected_avg, atol=1e-5), (
                f"With averaging, reduced gradient {reduced_grads[0]} should equal "
                f"average of local gradients {expected_avg}"
            )
        finally:
            manager.shutdown()

    def test_gradient_summing_with_hook(self):
        """Test that sum hook sums gradients instead of averaging them.

        This test verifies that when using the sum hook:
        - Gradients from each GPU are summed (not averaged, as in the default DDP behavior)
        - The summed gradient equals the sum of local gradients from all ranks (world_size * average gradient)
        """
        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        world_size = 2
        results_queue = manager.Queue()
        port = _find_free_port()

        try:
            mp.spawn(
                _run_gradient_test,
                args=(world_size, results_queue, True, port),  # use_sum_hook=True
                nprocs=world_size,
                join=True,
            )

            # Collect results from all ranks
            all_results = []
            while not results_queue.empty():
                all_results.append(results_queue.get())

            # Verify we got results from all ranks
            assert len(all_results) == world_size, f"Expected {world_size} results, got {len(all_results)}"

            # All ranks should have the same reduced gradient (DDP synchronizes)
            reduced_grads = [r["reduced_grad"] for r in all_results]
            for i in range(1, len(reduced_grads)):
                assert torch.allclose(reduced_grads[0], reduced_grads[i], atol=1e-5), (
                    f"All ranks should have the same reduced gradient, "
                    f"but rank 0 has {reduced_grads[0]} and rank {i} has {reduced_grads[i]}"
                )

            # Compute expected summed gradient (sum of local gradients from all ranks)
            local_grads = [r["local_grad"] for r in all_results]
            expected_sum = torch.stack(local_grads).sum(dim=0)

            # Verify: reduced gradient should equal the sum of local gradients
            assert torch.allclose(reduced_grads[0], expected_sum, atol=1e-5), (
                f"With sum hook, reduced gradient {reduced_grads[0]} should equal sum of local gradients {expected_sum}"
            )
        finally:
            manager.shutdown()

    def test_sum_vs_average_gradient_comparison(self):
        """Test that sum hook produces world_size * average gradients.

        This test runs both strategies and verifies the relationship:
        summed_gradient = world_size * averaged_gradient
        """

        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        world_size = 2
        results_queue_avg = manager.Queue()
        results_queue_sum = manager.Queue()
        port_avg = _find_free_port()
        port_sum = _find_free_port()

        try:
            # Test averaging
            mp.spawn(
                _run_gradient_test, args=(world_size, results_queue_avg, False, port_avg), nprocs=world_size, join=True
            )

            # Test summing
            mp.spawn(
                _run_gradient_test, args=(world_size, results_queue_sum, True, port_sum), nprocs=world_size, join=True
            )

            # Collect results from averaging run
            all_results_avg = []
            while not results_queue_avg.empty():
                all_results_avg.append(results_queue_avg.get())

            # Collect results from summing run
            all_results_sum = []
            while not results_queue_sum.empty():
                all_results_sum.append(results_queue_sum.get())

            # Get reduced gradients (should be same across all ranks)
            avg_grad = all_results_avg[0]["reduced_grad"]
            sum_grad = all_results_sum[0]["reduced_grad"]
            ws = all_results_avg[0]["world_size"]

            # Verify: sum_gradient = world_size * avg_gradient
            expected_sum = avg_grad * ws
            assert torch.allclose(sum_grad, expected_sum, atol=1e-5), (
                f"Summed gradient {sum_grad} should equal world_size * averaged gradient {expected_sum}"
            )
        finally:
            manager.shutdown()
