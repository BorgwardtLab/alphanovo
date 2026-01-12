import os
import socket
import time
from datetime import timedelta
from multiprocessing import get_context
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torchmetrics

from alphanovo.model.distributed import all_gather_variable_tensor, get_world_size_and_rank
from alphanovo.model.mixins import DistributedEvalMixin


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

    timeout_s = int(os.environ.get("ALPHANOVO_DDP_TIMEOUT_SECONDS", "300"))
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )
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


def _dist_worker_with_empty(rank: int, world_size: int, init_method: str, queue) -> None:
    """Worker for testing that a rank can contribute an empty tensor safely."""
    backend = "nccl"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    timeout_s = int(os.environ.get("ALPHANOVO_DDP_TIMEOUT_SECONDS", "300"))
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )
    try:
        # Rank 0 contributes an empty tensor; rank 1 contributes data.
        if rank == 0:
            local = torch.empty(0, device=device, dtype=torch.float32)
        else:
            local = torch.tensor([4.0, 5.0], device=device)

        gathered, sizes = all_gather_variable_tensor(local, world_size=world_size, device=device)
        assert sizes == [0, 2]
        assert gathered.device == device
        assert torch.equal(gathered, torch.tensor([4.0, 5.0], device=device))

        queue.put(("ok_empty", rank))
    finally:
        dist.destroy_process_group()


def _dist_worker_collective_ordering(rank: int, world_size: int, init_method: str, queue) -> None:
    """Worker to test that all ranks execute the same collective sequence.

    This simulates the _process_epoch_end scenario where some ranks may have
    empty outputs. The fix ensures all ranks participate in the ALLGATHER
    (from _compute_ownership_mask) before the ALLREDUCE (from logging).

    Without the fix, ranks with empty outputs would skip ALLGATHER and go
    directly to ALLREDUCE, causing a collective order mismatch and NCCL timeout.
    """
    backend = "nccl"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    timeout_s = int(os.environ.get("ALPHANOVO_DDP_TIMEOUT_SECONDS", "300"))
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )
    try:
        # Simulate _process_epoch_end: rank 0 has empty outputs, rank 1 has data.
        has_local_outputs = rank == 1
        if has_local_outputs:
            local_spec_idx = torch.tensor([100, 101, 102], device=device, dtype=torch.long)
        else:
            # Ranks with empty outputs must still participate in ALLGATHER
            local_spec_idx = torch.empty(0, device=device, dtype=torch.long)

        # CRITICAL: ALL ranks must call all_gather_variable_tensor (ALLGATHER)
        # This is what _compute_ownership_mask does internally
        gathered, sizes = all_gather_variable_tensor(local_spec_idx, world_size=world_size, device=device)

        # Verify the gather worked correctly
        assert sizes == [0, 3], f"Expected sizes [0, 3], got {sizes}"
        expected = torch.tensor([100, 101, 102], device=device, dtype=torch.long)
        assert torch.equal(gathered, expected), f"Gathered mismatch: {gathered} vs {expected}"

        # Now ALL ranks do ALLREDUCE (simulating sync_dist=True logging)
        metric_value = torch.tensor([1.0], device=device)
        dist.all_reduce(metric_value)
        assert metric_value.item() == float(world_size)

        # Second metric log (multiple metrics in _process_epoch_end)
        metric_value2 = torch.tensor([2.0], device=device)
        dist.all_reduce(metric_value2)
        assert metric_value2.item() == float(world_size * 2)

        queue.put(("ok_ordering", rank))
    finally:
        dist.destroy_process_group()


class _DummyDistributedEval(DistributedEvalMixin):
    """Minimal concrete class to access DistributedEvalMixin helpers in tests."""


class _ToySumMetric(torchmetrics.Metric):
    """Tiny metric whose state can be safely ALLREDUCE'd.

    This is used to test our manual metric state aggregation logic where some
    ranks may skip update().
    """

    def __init__(self) -> None:
        super().__init__(sync_on_compute=False)
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, x: torch.Tensor) -> None:  # type: ignore[override]
        self.total += x.float().sum()
        self.count += x.numel()

    def compute(self) -> torch.Tensor:  # type: ignore[override]
        if self.count == 0:
            return torch.tensor(0.0, device=self.total.device)
        return self.total / self.count.float()


def _dist_worker_manual_metric_state_allreduce(rank: int, world_size: int, init_method: str, queue) -> None:
    """Worker to test manual ALLREDUCE aggregation of TorchMetrics state.

    This matches the current production strategy:
    - some ranks can skip update() because they own 0 deduplicated samples
    - we still manually all-reduce metric state so all ranks compute the same value
    """
    backend = "nccl"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    timeout_s = int(os.environ.get("ALPHANOVO_DDP_TIMEOUT_SECONDS", "300"))
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )
    try:
        dummy = _DummyDistributedEval()
        dummy.trainer = SimpleNamespace(world_size=world_size, global_rank=rank)
        dummy.device = device

        # Case 1: Only rank 0 updates; rank 1 skips update()
        metric = _ToySumMetric().to(device)
        if rank == 0:
            metric.update(torch.tensor([1.0, 2.0], device=device))

        dummy._sync_metric_states(metric)
        out = metric.compute()
        assert torch.allclose(out, torch.tensor(1.5, device=device)), f"Unexpected aggregated value: {out}"

        # Case 2: Globally empty (no rank updates) => should be 0.0, not NaN
        metric_empty = _ToySumMetric().to(device)
        dummy._sync_metric_states(metric_empty)
        out_empty = metric_empty.compute()
        assert torch.allclose(out_empty, torch.tensor(0.0, device=device)), f"Unexpected empty value: {out_empty}"

        queue.put(("ok_manual_metric_allreduce", rank))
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

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Requires 2 CUDA devices (skips on machines without 2 GPUs).",
    )
    def test_multi_gpu_rank_can_have_empty_tensor(self):
        """Regression test: variable-sized all_gather should not deadlock if a rank is empty."""
        if not dist.is_available() or not dist.is_nccl_available():
            pytest.skip("torch.distributed NCCL backend not available")
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")

        world_size = 2
        init_method = f"tcp://127.0.0.1:{_find_free_port()}"

        ctx = get_context("spawn")
        queue = ctx.Queue()
        procs = [
            ctx.Process(target=_dist_worker_with_empty, args=(rank, world_size, init_method, queue))
            for rank in range(world_size)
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
        assert sorted(results) == [("ok_empty", 0), ("ok_empty", 1)]

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Requires 2 CUDA devices (skips on machines without 2 GPUs).",
    )
    def test_multi_gpu_collective_ordering_with_empty_outputs(self):
        """Regression test for NCCL collective ordering bug in _process_epoch_end.

        This test simulates the scenario that caused NCCL timeouts on hpcl94 hardware:
        - Some ranks have empty validation outputs (outputs_list = [])
        - Other ranks have non-empty outputs

        The bug was that ranks with empty outputs would skip the ALLGATHER operations
        (from _compute_ownership_mask) and go directly to ALLREDUCE (from logging),
        while ranks with outputs would do ALLGATHER first. This collective order
        mismatch caused NCCL to hang.

        The fix ensures ALL ranks participate in ALLGATHER even when they have no
        local outputs, by passing an empty tensor to _compute_ownership_mask.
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
            ctx.Process(target=_dist_worker_collective_ordering, args=(rank, world_size, init_method, queue))
            for rank in range(world_size)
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
            pytest.fail(
                f"Collective ordering test hung (timeout={timeout_s}s). "
                "This indicates a collective order mismatch between ranks."
            )

        exit_codes = [p.exitcode for p in procs]
        if any(code != 0 for code in exit_codes):
            pytest.fail(f"One or more distributed workers failed: exit_codes={exit_codes}")

        results = [queue.get_nowait() for _ in range(world_size)]
        assert sorted(results) == [("ok_ordering", 0), ("ok_ordering", 1)]

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Requires 2 CUDA devices (skips on machines without 2 GPUs).",
    )
    def test_multi_gpu_manual_metric_state_allreduce(self):
        """Regression test: manual metric state aggregation does not hang and is correct.

        This specifically covers the new `_sync_metric_states()` path in
        `DistributedEvalMixin`, including the "some ranks skip update()" case.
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
            ctx.Process(target=_dist_worker_manual_metric_state_allreduce, args=(rank, world_size, init_method, queue))
            for rank in range(world_size)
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
            pytest.fail(f"Manual metric state ALLREDUCE appears to have hung (timeout={timeout_s}s).")

        exit_codes = [p.exitcode for p in procs]
        if any(code != 0 for code in exit_codes):
            pytest.fail(f"One or more distributed workers failed: exit_codes={exit_codes}")

        results = [queue.get_nowait() for _ in range(world_size)]
        assert sorted(results) == [("ok_manual_metric_allreduce", 0), ("ok_manual_metric_allreduce", 1)]
