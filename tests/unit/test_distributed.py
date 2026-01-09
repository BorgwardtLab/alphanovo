import socket
import time
from multiprocessing import get_context
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from alphanovo.model.distributed import all_gather_variable_tensor, get_world_size_and_rank


def _find_free_port() -> int:
    """Find an available TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _dist_worker(rank: int, world_size: int, init_method: str, queue) -> None:
    """Worker for distributed tests.

    Notes
    -----
    This function runs in a separate process. Any exception will cause the child
    process to exit non-zero, which the parent test treats as a failure.
    """
    backend = "nccl"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(backend=backend, init_method=init_method, rank=rank, world_size=world_size)
    try:
        world_size_out, rank_out = get_world_size_and_rank()
        assert world_size_out == world_size
        assert rank_out == rank

        # Make tensor sizes vary across ranks (this is where collectives can hang
        # if sizes are inconsistent or padding is mishandled).
        if rank == 0:
            local = torch.tensor([1.0, 2.0, 3.0], device=device)
        else:
            local = torch.tensor([4.0, 5.0], device=device)

        gathered, sizes = all_gather_variable_tensor(local, world_size=world_size, device=device)
        assert sizes == [3, 2]
        assert gathered.device == device
        assert torch.equal(gathered, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=device))

        queue.put(("ok", rank))
    finally:
        dist.destroy_process_group()


class TestDistributedUtils:
    def test_get_world_size_and_rank_slurm(self, monkeypatch):
        """Test getting world size and rank from SLURM env vars."""
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")
        monkeypatch.setenv("SLURM_NTASKS", "4")
        monkeypatch.setenv("SLURM_PROCID", "1")

        world_size, rank = get_world_size_and_rank()
        assert world_size == 4
        assert rank == 1

    def test_get_world_size_and_rank_slurm_with_trainer_no_device_multiply(self, monkeypatch):
        """SLURM already describes process-level parallelism; do not multiply by trainer.num_devices."""
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")
        monkeypatch.setenv("SLURM_NTASKS", "4")
        monkeypatch.setenv("SLURM_PROCID", "1")

        trainer = SimpleNamespace(num_devices=4, num_nodes=1, global_rank=0)
        world_size, rank = get_world_size_and_rank(trainer)
        assert world_size == 4
        assert rank == 1

    def test_get_world_size_and_rank_slurm_single_task_uses_local_rank(self, monkeypatch):
        """If SLURM launches a single task, Lightning may spawn one process per device."""
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")
        monkeypatch.setenv("SLURM_NTASKS", "1")
        monkeypatch.setenv("SLURM_PROCID", "0")
        monkeypatch.setenv("LOCAL_RANK", "2")

        trainer = SimpleNamespace(num_devices=4, num_nodes=1, global_rank=0)
        world_size, rank = get_world_size_and_rank(trainer)
        assert world_size == 4
        assert rank == 2

    def test_get_world_size_and_rank_fallback(self, monkeypatch):
        """Test fallback to single process when no distributed info available."""
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")
        monkeypatch.delenv("SLURM_NTASKS", raising=False)

        world_size, rank = get_world_size_and_rank()
        assert world_size == 1
        assert rank == 0


class TestAllGatherVariableTensor:
    """Test all_gather_variable_tensor logic."""

    def test_single_gpu(self):
        """Test single-process behavior (passthrough)."""
        tensor = torch.randn(5)
        gathered, sizes = all_gather_variable_tensor(tensor, world_size=1, device=tensor.device)
        assert torch.equal(gathered, tensor.flatten())
        assert sizes == [5]

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Requires 2 CUDA devices (skips on machines without 2 GPUs).",
    )
    def test_multi_gpu_variable_sizes_does_not_hang(self):
        """End-to-end NCCL all_gather on real GPUs (hang regression test).

        Notes
        -----
        This uses a short, explicit timeout so the test suite won't block forever
        if a collective deadlocks.
        """
        if not dist.is_available() or not dist.is_nccl_available():
            pytest.skip("torch.distributed NCCL backend not available")
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")

        world_size = 2
        init_method = f"tcp://127.0.0.1:{_find_free_port()}"

        ctx = get_context("spawn")
        queue = ctx.Queue()
        procs = [
            ctx.Process(target=_dist_worker, args=(rank, world_size, init_method, queue)) for rank in range(world_size)
        ]
        for p in procs:
            p.start()

        timeout_s = 30.0
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and any(p.is_alive() for p in procs):
            time.sleep(0.1)

        still_alive = [p for p in procs if p.is_alive()]
        if still_alive:
            for p in still_alive:
                p.terminate()
            for p in procs:
                p.join(timeout=5)
            pytest.fail(f"Distributed all_gather appears to have hung (timeout={timeout_s}s).")

        exit_codes = [p.exitcode for p in procs]
        if any(code != 0 for code in exit_codes):
            pytest.fail(f"One or more distributed workers failed: exit_codes={exit_codes}")

        results = [queue.get_nowait() for _ in range(world_size)]
        assert sorted(results) == [("ok", 0), ("ok", 1)]
