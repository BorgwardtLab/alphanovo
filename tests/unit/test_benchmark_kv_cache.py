import math

import pytest
import torch

from scripts.benchmark_kv_cache import (
    BenchmarkCase,
    build_report,
    fit_scaling_exponent,
    summarize_comparison,
    validate_logits_equivalence,
)


def test_summarize_comparison_reports_latency_throughput_speedup_and_memory() -> None:
    uncached = BenchmarkCase(
        mode="uncached",
        batch_size=2,
        sequence_length=10,
        timings_ms=(12.0, 10.0, 11.0),
        peak_memory_mib=200.0,
    )
    cached = BenchmarkCase(
        mode="cached",
        batch_size=2,
        sequence_length=10,
        timings_ms=(5.0, 4.0, 6.0),
        peak_memory_mib=150.0,
    )

    result = summarize_comparison(uncached, cached)

    assert result["uncached_median_ms"] == 11.0
    assert result["uncached_min_ms"] == 10.0
    assert result["uncached_max_ms"] == 12.0
    assert result["cached_median_ms"] == 5.0
    assert result["cached_tokens_per_second"] == pytest.approx(4000.0)
    assert result["speedup"] == pytest.approx(2.2)
    assert result["uncached_peak_memory_mib"] == 200.0
    assert result["cached_peak_memory_mib"] == 150.0


def test_fit_scaling_exponent_recovers_quadratic_series() -> None:
    cases = [
        BenchmarkCase(
            mode="cached",
            batch_size=1,
            sequence_length=length,
            timings_ms=(float(length**2),),
            peak_memory_mib=1.0,
        )
        for length in (8, 16, 32, 64)
    ]

    assert fit_scaling_exponent(cases, mode="cached", batch_size=1) == pytest.approx(2.0)


@pytest.mark.parametrize("timings", [(), (math.nan,), (math.inf,), (-1.0,)])
def test_benchmark_case_rejects_invalid_timings(timings: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="timings"):
        BenchmarkCase(
            mode="cached",
            batch_size=1,
            sequence_length=8,
            timings_ms=timings,
            peak_memory_mib=1.0,
        )


def test_summarize_comparison_requires_matching_workloads() -> None:
    uncached = BenchmarkCase("uncached", 1, 8, (10.0,), 10.0)
    cached = BenchmarkCase("cached", 2, 8, (5.0,), 10.0)

    with pytest.raises(ValueError, match="same workload"):
        summarize_comparison(uncached, cached)


def test_build_report_includes_metadata_parameters_comparisons_and_scaling() -> None:
    cases = []
    for length in (8, 16):
        cases.extend(
            [
                BenchmarkCase("uncached", 1, length, (float(length**2),), 20.0),
                BenchmarkCase("cached", 1, length, (float(length),), 10.0),
            ]
        )

    report = build_report(
        cases,
        metadata={"git_sha": "abc123", "gpu_name": "NVIDIA H100"},
        parameters={"warmups": 3, "repetitions": 10},
    )

    assert report["metadata"]["git_sha"] == "abc123"
    assert report["parameters"]["warmups"] == 3
    assert len(report["cases"]) == 4
    assert len(report["comparisons"]) == 2
    assert report["comparisons"][1]["speedup"] == pytest.approx(16.0)
    assert report["scaling"]["batch_1"]["uncached_exponent"] == pytest.approx(2.0)
    assert report["scaling"]["batch_1"]["cached_exponent"] == pytest.approx(1.0)


def test_validate_logits_equivalence_accepts_bf16_tie_argmax_flip() -> None:
    uncached = torch.tensor([[1.0, 1.0078125]], dtype=torch.bfloat16)
    cached = torch.tensor([[1.015625, 1.0]], dtype=torch.bfloat16)

    validate_logits_equivalence(uncached, cached)


def test_validate_logits_equivalence_rejects_material_difference() -> None:
    uncached = torch.tensor([[1.0, 2.0]])
    cached = torch.tensor([[1.0, 3.0]])

    with pytest.raises(RuntimeError, match="materially"):
        validate_logits_equivalence(uncached, cached)
