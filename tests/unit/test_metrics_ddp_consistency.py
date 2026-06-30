"""Multi-GPU consistency tests shared by every stateful peptide metric.

Each stateful metric reduces its ``torchmetrics`` state with ``dist_reduce_fx="sum"``,
so sharding a batch across ranks and calling ``compute()`` (which syncs the state)
must yield exactly the single-process value. This module runs that check once,
parametrized over the metric registry below, instead of hand-writing the NCCL spawn
boilerplate per metric.

Only the *batchable* metrics participate. ``MassAUC``, ``MassRecallAtFDR`` and
``MassPrecisionRecall`` are ``is_batchable=False``: they hold no synced state and take
the whole dataset as arguments to ``compute()`` (global sort/threshold), so the
shard-then-sync contract does not apply to them. Their distributed correctness lives in
the gather path covered by ``test_distributed.py``.

These tests require two real CUDA devices and skip otherwise; run them via
``tests/test.sh`` on the cluster.
"""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torchmetrics.classification import MulticlassF1Score

from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.utils.metrics import (
    AbstractPeptideMetric,
    AminoAcidMetric,
    MassER,
    MassMatchesPrecursor,
    MassPrecisionRecallBatched,
    PeptideJaccard,
    PeptideJaccardCount,
    PeptideLevenshtein,
    PeptideRecovery,
    PrecursorMatchRate,
)
from tests.unit.distributed_utils import run_spawn_workers

alphabet = Alphabet()

# Targets vs preds chosen so no metric is degenerate (all-0 / all-1): some exact matches,
# a deletion, a substitution, and an I/L swap (mass-equal but string-different).
_TARGETS = ["PEPTIDE", "ACDEFGHIK", "SAMPLER", "PEPTIDEK", "LELLEK", "ACDK"]
_PREDS = ["PEPTIDE", "ACDEFGHK", "SAMPLEK", "PEPTIDEK", "IEIIEK", "ACDM"]


def _encode(peptides: list[str]) -> torch.Tensor:
    """Tokenize peptide strings exactly as the production ``BatchConverter`` does."""
    _, tokens = BatchConverter(alphabet)(
        {"sequence": peptides, "mods": [""] * len(peptides), "mod_sites": [""] * len(peptides)}
    )
    return tokens


def _seq_inputs() -> dict[str, torch.Tensor | None]:
    """Inputs for metrics that only consume ``(preds, targets)``."""
    return {"preds": _encode(_PREDS), "targets": _encode(_TARGETS)}


def _mass_inputs() -> dict[str, torch.Tensor | None]:
    """Inputs for precursor-mass metrics: m/z derived from the target sequences at charge 2."""
    targets, preds = _encode(_TARGETS), _encode(_PREDS)
    charge = torch.full((len(_TARGETS),), 2.0)
    prec_mz = alphabet.calc_mass_batch_from_tokens(targets, charge)
    return {"preds": preds, "targets": targets, "prec_mz": prec_mz, "prec_charge": charge}


def _mass_window_inputs() -> dict[str, torch.Tensor | None]:
    """Inputs for window-mode PrecursorMatchRate: each spectrum's isolation window is centered on its m/z."""
    inputs = _mass_inputs()
    prec_mz = inputs["prec_mz"]
    assert prec_mz is not None
    offsets = torch.full((prec_mz.shape[0], 1), 0.5)
    inputs["isolation_windows"] = torch.cat([prec_mz.unsqueeze(1), offsets, offsets], dim=1)
    return inputs


def _pr_batched_inputs() -> dict[str, torch.Tensor | None]:
    """``MassPrecisionRecallBatched.update`` takes prec/conf positionally but ignores them here."""
    return {**_seq_inputs(), "prec_mz": None, "prec_charge": None, "conf": None}


@dataclass(frozen=True)
class _MetricSpec:
    build: Callable[[], AbstractPeptideMetric]
    inputs: Callable[[], dict[str, torch.Tensor | None]]


_METRIC_SPECS: dict[str, _MetricSpec] = {
    "peptide_recovery": _MetricSpec(lambda: PeptideRecovery(alphabet), _seq_inputs),
    "peptide_levenshtein": _MetricSpec(lambda: PeptideLevenshtein(alphabet=alphabet), _seq_inputs),
    "peptide_jaccard": _MetricSpec(lambda: PeptideJaccard(alphabet), _seq_inputs),
    "peptide_jaccard_count": _MetricSpec(lambda: PeptideJaccardCount(alphabet), _seq_inputs),
    "mass_er": _MetricSpec(lambda: MassER(alphabet), _seq_inputs),
    "amino_acid_f1": _MetricSpec(
        lambda: AminoAcidMetric(
            MulticlassF1Score,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        _seq_inputs,
    ),
    "mass_precision_recall_batched": _MetricSpec(lambda: MassPrecisionRecallBatched(alphabet), _pr_batched_inputs),
    "mass_matches_precursor": _MetricSpec(lambda: MassMatchesPrecursor(alphabet), _mass_inputs),
    "precursor_match_rate_ppm": _MetricSpec(
        lambda: PrecursorMatchRate(alphabet, match_mode="ppm", precursor_mass_tol=50.0, isotope_error_range=(0, 1)),
        _mass_inputs,
    ),
    "precursor_match_rate_window": _MetricSpec(
        lambda: PrecursorMatchRate(alphabet, match_mode="window", precursor_mass_tol=50.0, isotope_error_range=(0, 1)),
        _mass_window_inputs,
    ),
}


def _to_device(inputs: dict[str, torch.Tensor | None], device: torch.device) -> dict[str, torch.Tensor | None]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


def _shard(inputs: dict[str, torch.Tensor | None], idx: torch.Tensor) -> dict[str, torch.Tensor | None]:
    return {k: (v.index_select(0, idx) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


def _normalize(out: dict[str, torch.Tensor | float] | torch.Tensor | float) -> dict[str, float]:
    """Collapse a metric result (scalar tensor or dict) to ``{name: float}`` for comparison."""
    if isinstance(out, dict):
        return {str(k): float(v.item() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return {"value": float(out.item() if isinstance(out, torch.Tensor) else out)}


def _consistency_worker(rank: int, world_size: int, init_method: str, spec_name: str, queue) -> None:
    """Update one rank's shard, sync via NCCL, and return the per-rank ``compute()`` result.

    The metric and full input batch are rebuilt deterministically from ``spec_name`` (the
    module is re-imported under spawn), so only picklable primitives cross the process
    boundary. Each rank takes the strided slice ``rank::world_size`` of the batch.
    """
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
            spec = _METRIC_SPECS[spec_name]
            metric = spec.build().to(device)
            inputs = _to_device(spec.inputs(), device)
            n = inputs["preds"].shape[0]
            idx = torch.arange(rank, n, world_size, device=device)
            metric.update(**_shard(inputs, idx))
            queue.put((rank, _normalize(metric.compute())))
        finally:
            dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001 - surfaced to the parent for a readable failure
        queue.put((rank, {"__error__": f"{type(exc).__name__}: {exc}"}))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires 2 CUDA devices (skips on machines without 2 GPUs).",
)
class TestMetricDDPConsistency:
    """Every batchable metric must reduce identically under DDP and single-process."""

    @pytest.mark.parametrize("spec_name", list(_METRIC_SPECS))
    def test_sharded_compute_matches_single_process(self, spec_name: str) -> None:
        if not dist.is_available() or not dist.is_nccl_available():
            pytest.skip("torch.distributed NCCL backend not available")
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")

        device0 = torch.device("cuda:0")
        spec = _METRIC_SPECS[spec_name]
        reference_metric = spec.build().to(device0)
        reference_metric.update(**_to_device(spec.inputs(), device0))
        reference = _normalize(reference_metric.compute())

        results = dict(
            run_spawn_workers(
                _consistency_worker,
                extra_args=(spec_name,),
                world_size=2,
                timeout=60.0,
                hang_message=f"DDP consistency workers hung for case {spec_name!r}.",
            )
        )

        for rank, result in results.items():
            assert "__error__" not in result, f"rank {rank} failed: {result.get('__error__')}"
            assert set(result) == set(reference), f"rank {rank} key mismatch: {set(result)} vs {set(reference)}"
            for key, expected in reference.items():
                got = result[key]
                if math.isnan(expected):
                    assert math.isnan(got), f"rank {rank} {key}: expected NaN, got {got}"
                else:
                    assert got == pytest.approx(expected, rel=1e-4, abs=1e-4), (
                        f"rank {rank} {key}: {got} != single-process {expected}"
                    )
