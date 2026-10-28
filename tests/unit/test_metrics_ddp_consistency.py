"""Two-GPU consistency checks for stateful batchable peptide metrics.

Each registered metric must reduce a sharded batch to the same result as a
single-process update. Unbatchable metrics use the separately tested gather path.
"""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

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
    _, tokens = BatchConverter(alphabet)(
        {"sequence": peptides, "mods": [""] * len(peptides), "mod_sites": [""] * len(peptides)}
    )
    return tokens


def _seq_inputs() -> dict[str, torch.Tensor | None]:
    return {"preds": _encode(_PREDS), "targets": _encode(_TARGETS)}


def _mass_inputs() -> dict[str, torch.Tensor | None]:
    targets, preds = _encode(_TARGETS), _encode(_PREDS)
    charge = torch.full((len(_TARGETS),), 2.0)
    prec_mz = alphabet.calc_mass_batch_from_tokens(targets, charge)
    return {"preds": preds, "targets": targets, "prec_mz": prec_mz, "prec_charge": charge}


def _mass_window_inputs() -> dict[str, torch.Tensor | None]:
    inputs = _mass_inputs()
    prec_mz = inputs["prec_mz"]
    assert prec_mz is not None
    offsets = torch.full((prec_mz.shape[0], 1), 0.5)
    inputs["isolation_windows"] = torch.cat([prec_mz.unsqueeze(1), offsets, offsets], dim=1)
    return inputs


def _pr_batched_inputs() -> dict[str, torch.Tensor | None]:
    _, targets = BatchConverter(alphabet)(
        {
            "sequence": [*_TARGETS, "SHQTGIQASEDVK"],
            "mods": [*[""] * len(_TARGETS), "Acetyl@Any_N-term"],
            "mod_sites": [*[""] * len(_TARGETS), "0"],
        }
    )
    return {
        "preds": _encode([*_PREDS, "EHQTGLQASEDVK"]),
        "targets": targets,
        "prec_mz": None,
        "prec_charge": None,
        "conf": None,
    }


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
        lambda: AminoAcidMetric(alphabet),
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
    if isinstance(out, dict):
        return {str(k): float(v.item() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return {"value": float(out.item() if isinstance(out, torch.Tensor) else out)}


def _compute_mass_precision_recall(device: torch.device, *, rank: int = 0, world_size: int = 1) -> dict[str, float]:
    targets = [[345.678, 123.456], [100.0, 110.0], [100.0, 110.0], [100.0]]
    predictions = [[345.678, 123.456], [100.0], [100.0, float("nan")], []]
    metric = MassPrecisionRecallBatched(alphabet).to(device)
    metric.update_masses(predictions[rank::world_size], targets[rank::world_size])
    result = metric.compute()
    assert all(count.device == device for count in metric.metric_state.values())
    assert all(value.device == device for value in result.values())
    metric.reset()
    metric.update_masses([[]], [[100.0]])
    assert all(value.device == device for value in metric.compute().values())
    assert float(metric.compute()["pep_precision"]) == 1.0
    return _normalize(result)


def _consistency_worker(rank: int, world_size: int, init_method: str, queue) -> None:
    """Run every metric in one NCCL process group and return this rank's results."""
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
            results = {}
            for spec_name, spec in _METRIC_SPECS.items():
                metric = spec.build().to(device)
                inputs = _to_device(spec.inputs(), device)
                n = inputs["preds"].shape[0]
                idx = torch.arange(rank, n, world_size, device=device)
                metric.update(**_shard(inputs, idx))
                results[spec_name] = _normalize(metric.compute())
            results["mass_precision_recall_explicit"] = _compute_mass_precision_recall(
                device, rank=rank, world_size=world_size
            )
            queue.put((rank, results))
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

    def test_sharded_compute_matches_single_process(self) -> None:
        if not dist.is_available() or not dist.is_nccl_available():
            pytest.skip("torch.distributed NCCL backend not available")
        if dist.is_initialized():
            pytest.skip("torch.distributed already initialized in this process")

        device0 = torch.device("cuda:0")
        references = {}
        for spec_name, spec in _METRIC_SPECS.items():
            metric = spec.build().to(device0)
            metric.update(**_to_device(spec.inputs(), device0))
            references[spec_name] = _normalize(metric.compute())
        references["mass_precision_recall_explicit"] = _compute_mass_precision_recall(device0)

        results = dict(
            run_spawn_workers(
                _consistency_worker,
                world_size=2,
                timeout=60.0,
                hang_message="DDP consistency workers hung.",
            )
        )

        for rank, rank_results in results.items():
            assert "__error__" not in rank_results, f"rank {rank} failed: {rank_results.get('__error__')}"
            assert set(rank_results) == set(references)
            for spec_name, reference in references.items():
                result = rank_results[spec_name]
                assert set(result) == set(reference), (
                    f"rank {rank} {spec_name} key mismatch: {set(result)} vs {set(reference)}"
                )
                for key, expected in reference.items():
                    got = result[key]
                    if math.isnan(expected):
                        assert math.isnan(got), f"rank {rank} {spec_name}/{key}: expected NaN, got {got}"
                    else:
                        assert got == pytest.approx(expected, rel=1e-4, abs=1e-4), (
                            f"rank {rank} {spec_name}/{key}: {got} != single-process {expected}"
                        )
