import os
from collections.abc import Callable
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torchmetrics

from alphanovo.model.distributed import all_gather_variable_tensor, get_rank
from alphanovo.model.mixins import DistributedEvalMixin
from tests.unit.distributed_utils import run_spawn_workers


def _body_variable_sizes(rank: int, world_size: int, device: torch.device) -> tuple[str, int]:
    """Gather tensors whose length differs per rank.

    This is where collectives can hang if sizes are inconsistent or padding is
    mishandled.

    Parameters
    ----------
    rank : int
        The rank of the current process.
    world_size : int
        The total number of processes.
    device : torch.device
        The CUDA device owned by this rank.

    Returns
    -------
    tuple[str, int]
        Success token and the reporting rank.
    """
    assert int(dist.get_world_size()) == world_size
    assert int(dist.get_rank()) == rank

    if rank == 0:
        local = torch.tensor([1.0, 2.0, 3.0], device=device)
    else:
        local = torch.tensor([4.0, 5.0], device=device)

    gathered, sizes = all_gather_variable_tensor(local, world_size=world_size, device=device)
    assert sizes == [3, 2]
    assert gathered.device == device
    assert torch.equal(gathered, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=device))

    return ("ok", rank)


def _body_rank_with_empty_tensor(rank: int, world_size: int, device: torch.device) -> tuple[str, int]:
    """Gather when one rank contributes an empty tensor.

    Verifies that ``all_gather_variable_tensor`` handles ranks contributing size-0
    tensors without hanging or crashing.

    Parameters
    ----------
    rank : int
        The rank of the current process.
    world_size : int
        The total number of processes.
    device : torch.device
        The CUDA device owned by this rank.

    Returns
    -------
    tuple[str, int]
        Success token and the reporting rank.
    """
    if rank == 0:
        local = torch.empty(0, device=device, dtype=torch.float32)
    else:
        local = torch.tensor([4.0, 5.0], device=device)

    gathered, sizes = all_gather_variable_tensor(local, world_size=world_size, device=device)
    assert sizes == [0, 2]
    assert gathered.device == device
    assert torch.equal(gathered, torch.tensor([4.0, 5.0], device=device))

    return ("ok_empty", rank)


def _body_collective_ordering(rank: int, world_size: int, device: torch.device) -> tuple[str, int]:
    """Check that all ranks execute the same collective sequence.

    This simulates the ``_process_epoch_end`` scenario where some ranks may have
    empty outputs. It ensures that all ranks participate in the ALLGATHER
    (via ``_compute_ownership_mask`` logic) before the ALLREDUCE (via logging),
    preventing NCCL timeouts due to mismatched collective calls.

    Parameters
    ----------
    rank : int
        The rank of the current process.
    world_size : int
        The total number of processes.
    device : torch.device
        The CUDA device owned by this rank.

    Returns
    -------
    tuple[str, int]
        Success token and the reporting rank.
    """
    has_local_outputs = rank == 1
    if has_local_outputs:
        local_spec_idx = torch.tensor([100, 101, 102], device=device, dtype=torch.long)
    else:
        local_spec_idx = torch.empty(0, device=device, dtype=torch.long)

    gathered, sizes = all_gather_variable_tensor(local_spec_idx, world_size=world_size, device=device)

    assert sizes == [0, 3], f"Expected sizes [0, 3], got {sizes}"
    expected = torch.tensor([100, 101, 102], device=device, dtype=torch.long)
    assert torch.equal(gathered, expected), f"Gathered mismatch: {gathered} vs {expected}"

    metric_value = torch.tensor([1.0], device=device)
    dist.all_reduce(metric_value)
    assert metric_value.item() == float(world_size)

    metric_value2 = torch.tensor([2.0], device=device)
    dist.all_reduce(metric_value2)
    assert metric_value2.item() == float(world_size * 2)

    return ("ok_ordering", rank)


class _DummyDistributedEval(DistributedEvalMixin):
    """Minimal concrete class to access DistributedEvalMixin helpers in tests.

    This class is used to expose protected methods of `DistributedEvalMixin`
    for unit testing without instantiating a full LightningModule.
    """


class _ToySumMetric(torchmetrics.Metric):
    """Tiny metric whose state can be safely ALLREDUCE'd.

    This metric is used to test manual metric state aggregation logic where some
    ranks may skip `update()`. It maintains a running sum and count.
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


def _body_manual_metric_state_allreduce(rank: int, world_size: int, device: torch.device) -> tuple[str, int]:
    """Aggregate TorchMetrics state manually through ``_sync_metric_states``.

    Simulates a scenario where some ranks (e.g. rank 1) have no data to update the
    metric with, but must still participate in state synchronization for the global
    result to be correct.

    Parameters
    ----------
    rank : int
        The rank of the current process.
    world_size : int
        The total number of processes.
    device : torch.device
        The CUDA device owned by this rank.

    Returns
    -------
    tuple[str, int]
        Success token and the reporting rank.
    """
    dummy = _DummyDistributedEval()
    dummy.trainer = SimpleNamespace(world_size=world_size, global_rank=rank)
    dummy.device = device

    metric = _ToySumMetric().to(device)
    if rank == 0:
        metric.update(torch.tensor([1.0, 2.0], device=device))

    dummy._sync_metric_states(metric)
    out = metric.compute()
    assert torch.allclose(out, torch.tensor(1.5, device=device)), f"Unexpected aggregated value: {out}"

    metric_empty = _ToySumMetric().to(device)
    dummy._sync_metric_states(metric_empty)
    out_empty = metric_empty.compute()
    assert torch.allclose(out_empty, torch.tensor(0.0, device=device)), f"Unexpected empty value: {out_empty}"

    return ("ok_manual_metric_allreduce", rank)


_MULTI_GPU_BODIES: dict[str, Callable[[int, int, torch.device], tuple[str, int]]] = {
    "variable_sizes": _body_variable_sizes,
    "rank_with_empty_tensor": _body_rank_with_empty_tensor,
    "collective_ordering": _body_collective_ordering,
    "manual_metric_state_allreduce": _body_manual_metric_state_allreduce,
}


def _multi_gpu_worker(rank: int, world_size: int, init_method: str, queue) -> None:
    """Run every multi-GPU scenario inside one NCCL process group.

    Parameters
    ----------
    rank : int
        The rank of the current process.
    world_size : int
        The total number of processes.
    init_method : str
        URL specifying how to initialize the process group.
    queue : multiprocessing.Queue
        Queue used to send ``(rank, payloads)`` back to the parent process.
    """
    payloads: dict[str, tuple[str, int] | str] = {}
    try:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        timeout_s = int(os.environ.get("DDP_TIMEOUT_SECONDS", "300"))
        dist.init_process_group(
            backend="nccl",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=timeout_s),
        )
        try:
            for name, body in _MULTI_GPU_BODIES.items():
                payloads[name] = body(rank, world_size, device)
        finally:
            dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001 - surfaced to the parent for a readable failure
        payloads["__error__"] = f"{type(exc).__name__}: {exc}"
    queue.put((rank, payloads))


@pytest.fixture(scope="module")
def multi_gpu_results() -> dict[str, list[tuple[str, int]]]:
    """Spawn one 2-rank NCCL group that runs every multi-GPU scenario and collect its payloads.

    Returns
    -------
    dict[str, list[tuple[str, int]]]
        Per-scenario sorted payloads, one entry per rank.
    """
    if not dist.is_available() or not dist.is_nccl_available():
        pytest.skip("torch.distributed NCCL backend not available")
    if dist.is_initialized():
        pytest.skip("torch.distributed already initialized in this process")

    ranks = dict(
        run_spawn_workers(
            _multi_gpu_worker,
            world_size=2,
            timeout=60.0,
            hang_message=(
                "Multi-GPU distributed workers hung (timeout=60.0s). This indicates a collective "
                "deadlock or a collective order mismatch between ranks."
            ),
        )
    )
    for rank, payloads in ranks.items():
        assert "__error__" not in payloads, f"rank {rank} failed: {payloads['__error__']}"
    return {name: sorted(payloads[name] for payloads in ranks.values()) for name in _MULTI_GPU_BODIES}


class TestDistributedUtils:
    """Tests for distributed utility functions."""

    def test_get_rank_defaults_to_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Rank resolution should default to 0 when no runtime info is available."""
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")
        monkeypatch.delenv("SLURM_PROCID", raising=False)
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("SLURM_LOCALID", raising=False)

        assert get_rank() == 0

    def test_get_rank_uses_scheduler_env_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Rank resolution should work before distributed init via env vars."""
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")
        monkeypatch.setenv("SLURM_PROCID", "3")
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        monkeypatch.delenv("SLURM_LOCALID", raising=False)

        assert get_rank() == 3


class TestAllGatherVariableTensorSingleProcess:
    """Tests for `all_gather_variable_tensor` in single-process mode."""

    def test_single_gpu(self):
        """Test single-process behavior (passthrough).

        On a single device, `all_gather_variable_tensor` should simply return
        the input tensor and its size.
        """
        tensor = torch.randn(5)
        gathered, sizes = all_gather_variable_tensor(tensor, world_size=1, device=tensor.device)
        assert torch.equal(gathered, tensor.flatten())
        assert sizes == [5]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires 2 CUDA devices (skips on machines without 2 GPUs).",
)
class TestAllGatherVariableTensorMultiGPU:
    """Tests for `all_gather_variable_tensor` and related distributed flows on multi-GPU.

    These tests cover:
    1. Correctness with variable-sized tensors across ranks.
    2. Handling of empty tensors.
    3. Regression tests for specific deadlocks (collective ordering).
    4. Manual metric state synchronization.
    """

    def test_multi_gpu_variable_sizes_does_not_hang(self, multi_gpu_results):
        """End-to-end NCCL `all_gather` on real GPUs (hang regression test).

        Verifies that `all_gather_variable_tensor` works correctly when different
        ranks provide tensors of different sizes. This ensures that the padding
        and gathering logic correctly handles non-uniform data.

        Notes
        -----
        The shared fixture uses a short, explicit timeout so the test suite won't
        block forever if a collective deadlocks.
        """
        assert multi_gpu_results["variable_sizes"] == [("ok", 0), ("ok", 1)]

    def test_multi_gpu_rank_can_have_empty_tensor(self, multi_gpu_results):
        """Regression test: variable-sized `all_gather` should not deadlock if a rank is empty.

        This test ensures that if one rank has no data (empty tensor), it can
        still participate in the collective operation without causing a deadlock
        or error on other ranks.
        """
        assert multi_gpu_results["rank_with_empty_tensor"] == [("ok_empty", 0), ("ok_empty", 1)]

    def test_multi_gpu_collective_ordering_with_empty_outputs(self, multi_gpu_results):
        """Regression test for NCCL collective ordering bug in `_process_epoch_end`.

        This test simulates the scenario that caused NCCL timeouts on multi-GPU hardware:
        1. Some ranks have empty validation outputs (outputs_list = []).
        2. Other ranks have non-empty outputs.

        The bug was that ranks with empty outputs would skip the ALLGATHER operations
        (from `_compute_ownership_mask`) and go directly to ALLREDUCE (from logging),
        while ranks with outputs would do ALLGATHER first. This collective order
        mismatch caused NCCL to hang.

        The fix ensures ALL ranks participate in ALLGATHER even when they have no
        local outputs, by passing an empty tensor to `_compute_ownership_mask`.
        """
        assert multi_gpu_results["collective_ordering"] == [("ok_ordering", 0), ("ok_ordering", 1)]

    def test_multi_gpu_manual_metric_state_allreduce(self, multi_gpu_results):
        """Regression test: manual metric state aggregation does not hang and is correct.

        This specifically covers the new `_sync_metric_states()` path in
        `DistributedEvalMixin`, including the "some ranks skip update()" case.
        It verifies that even if a rank performs no updates, it still participates
        in the state synchronization so that the global metric value is correct.
        """
        assert multi_gpu_results["manual_metric_state_allreduce"] == [
            ("ok_manual_metric_allreduce", 0),
            ("ok_manual_metric_allreduce", 1),
        ]
