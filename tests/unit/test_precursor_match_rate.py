"""Tests for the PrecursorMatchRate metric."""

import os
import socket
import time
from datetime import timedelta
from multiprocessing import get_context

import pytest
import torch
import torch.distributed as dist

from alphanovo.errors import NoIsolationWindowError
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import PrecursorMatchRate

alphabet = Alphabet()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _match_rate_ddp_worker(rank: int, world_size: int, init_method: str, payload: dict, queue) -> None:
    """Update PrecursorMatchRate on one rank's shard and return the synced result.

    Each rank updates the metric with a disjoint slice of the batch and calls
    ``compute()``, which all-reduces the summed ``matches_preds``/``count`` state.
    A correct distributed reduction yields the same value on every rank as a
    single process over the full batch.
    """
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
        metric = PrecursorMatchRate(
            Alphabet(),
            match_mode="window",
            precursor_mass_tol=50.0,
            isotope_error_range=(0, 1),
        ).to(device)
        tokens = torch.tensor(payload["tokens"][rank], dtype=torch.long, device=device)
        metric.update(
            tokens,
            tokens,
            prec_mz=torch.tensor(payload["mz"][rank], dtype=torch.float32, device=device),
            prec_charge=torch.tensor(payload["charge"][rank], dtype=torch.float32, device=device),
            isolation_windows=torch.tensor(payload["windows"][rank], dtype=torch.float32, device=device),
        )
        queue.put((rank, float(metric.compute().item())))
    finally:
        dist.destroy_process_group()


def _match_rate_metric(match_mode: str) -> PrecursorMatchRate:
    return PrecursorMatchRate(
        alphabet,
        match_mode=match_mode,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
    )


def _peptide_tokens_and_mz(encode_peptides, peptide: str, charge: int) -> tuple[torch.Tensor, float]:
    tokens = encode_peptides([peptide])
    mz = float(alphabet.calc_mass_batch_from_tokens(tokens, torch.tensor([float(charge)])).item())
    return tokens, mz


def test_isolation_windows_required_flag() -> None:
    assert _match_rate_metric("ppm").isolation_windows_required is False
    assert _match_rate_metric("window").isolation_windows_required is True


def test_unsupported_match_mode_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="supports 'ppm' or 'window'"):
        _match_rate_metric("bogus")


def test_count_zero_returns_nan() -> None:
    assert torch.isnan(_match_rate_metric("ppm").compute())


@pytest.mark.parametrize("prec_charge", [torch.tensor([0.0]), torch.tensor([-2.0]), torch.tensor([float("nan")])])
def test_update_rejects_bad_charge(encode_peptides, prec_charge) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    with pytest.raises(ValueError, match="Precursor charge must be finite and positive"):
        metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=prec_charge)


@pytest.mark.parametrize("prec_mz", [torch.tensor([0.0]), torch.tensor([float("nan")]), torch.tensor([float("inf")])])
def test_update_rejects_bad_mz(encode_peptides, prec_mz) -> None:
    tokens, _ = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    with pytest.raises(ValueError, match="Precursor mz must be finite and positive"):
        metric.update(tokens, tokens, prec_mz=prec_mz, prec_charge=torch.tensor([2.0]))


def test_update_rejects_infinite_isolation_window(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    windows = torch.tensor([[mz, float("inf"), 0.6]])
    with pytest.raises(ValueError, match="isolation_windows must not contain infinite values"):
        metric.update(
            tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2.0]), isolation_windows=windows
        )


def test_update_rejects_negative_isolation_window_offset(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    windows = torch.tensor([[mz, -0.4, 0.6]])
    with pytest.raises(ValueError, match="isolation window offsets must be non-negative"):
        metric.update(
            tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2.0]), isolation_windows=windows
        )


def test_ppm_match_within_tolerance(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2]))
    assert metric.compute().item() == 1.0


def test_ppm_no_match_outside_tolerance(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("ppm")
    metric.update(tokens, tokens, prec_mz=torch.tensor([mz + 5.0]), prec_charge=torch.tensor([2]))
    assert metric.compute().item() == 0.0


def test_window_match_with_per_spectrum_window(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    metric.update(
        tokens,
        tokens,
        prec_mz=torch.tensor([mz]),
        prec_charge=torch.tensor([2]),
        isolation_windows=torch.tensor([[mz, 0.5, 0.5]]),
    )
    assert metric.compute().item() == 1.0


def test_window_no_match_outside_per_spectrum_window(encode_peptides) -> None:
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    metric.update(
        tokens,
        tokens,
        prec_mz=torch.tensor([mz]),
        prec_charge=torch.tensor([2]),
        isolation_windows=torch.tensor([[mz + 10.0, 0.1, 0.1]]),
    )
    assert metric.compute().item() == 0.0


def test_window_mode_without_windows_raises(encode_peptides) -> None:
    """Window mode with no per-spectrum windows fails loudly (no fabrication)."""
    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    metric = _match_rate_metric("window")
    with pytest.raises(NoIsolationWindowError):
        metric.update(tokens, tokens, prec_mz=torch.tensor([mz]), prec_charge=torch.tensor([2]))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires 2 CUDA devices (skips on machines without 2 GPUs).",
)
def test_multi_gpu_state_reduction_matches_single_process(encode_peptides) -> None:
    """Distributed sum-reduction yields the same rate as a single-process update.

    Splits a 4-item batch (3 matching windows, 1 non-matching) across 2 ranks and
    verifies every rank's synced ``compute()`` equals the single-process value, so
    ``matches_preds``/``count`` aggregate correctly under DDP.
    """
    if not dist.is_available() or not dist.is_nccl_available():
        pytest.skip("torch.distributed NCCL backend not available")
    if dist.is_initialized():
        pytest.skip("torch.distributed already initialized in this process")

    tokens, mz = _peptide_tokens_and_mz(encode_peptides, "PEPTIDE", 2)
    all_tokens = tokens.repeat(4, 1)
    windows = [[mz, 0.5, 0.5], [mz, 0.5, 0.5], [mz, 0.5, 0.5], [mz + 10.0, 0.1, 0.1]]

    reference = _match_rate_metric("window")
    reference.update(
        all_tokens,
        all_tokens,
        prec_mz=torch.tensor([mz] * 4),
        prec_charge=torch.tensor([2] * 4),
        isolation_windows=torch.tensor(windows),
    )
    expected = reference.compute().item()
    assert expected == pytest.approx(0.75)

    token_rows = all_tokens.tolist()
    payload = {
        "tokens": [token_rows[:2], token_rows[2:]],
        "mz": [[mz, mz], [mz, mz]],
        "charge": [[2, 2], [2, 2]],
        "windows": [windows[:2], windows[2:]],
    }

    world_size = 2
    init_method = f"tcp://127.0.0.1:{_find_free_port()}"
    ctx = get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_match_rate_ddp_worker, args=(rank, world_size, init_method, payload, queue))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline and any(p.is_alive() for p in procs):
        time.sleep(0.1)
    if any(p.is_alive() for p in procs):
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=5)
        pytest.fail("PrecursorMatchRate DDP workers appear to have hung.")

    if any(p.exitcode != 0 for p in procs):
        pytest.fail(f"DDP workers failed: exit_codes={[p.exitcode for p in procs]}")

    results = dict(queue.get_nowait() for _ in range(world_size))
    assert results[0] == pytest.approx(expected)
    assert results[1] == pytest.approx(expected)
