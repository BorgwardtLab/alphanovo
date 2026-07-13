"""Benchmark decoder KV-cache latency and memory scaling."""

import csv
import json
import math
import platform
import shutil
import statistics
import subprocess
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import typer
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.rope import compute_cumulative_mass
from alphanovo.tokenizers import Alphabet

BenchmarkMode = Literal["uncached", "cached"]

app = typer.Typer(add_completion=False, no_args_is_help=False)


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Measurements for one decoder benchmark workload.

    Parameters
    ----------
    mode : {"uncached", "cached"}
        Decoder execution mode.
    batch_size : int
        Number of spectra decoded together.
    sequence_length : int
        Number of autoregressive decoder steps.
    timings_ms : tuple[float, ...]
        Complete decode-loop durations in milliseconds.
    peak_memory_mib : float
        Maximum allocated CUDA memory in mebibytes.
    """

    mode: BenchmarkMode
    batch_size: int
    sequence_length: int
    timings_ms: tuple[float, ...]
    peak_memory_mib: float

    def __post_init__(self) -> None:
        """Validate benchmark measurements."""
        if self.mode not in ("uncached", "cached"):
            raise ValueError(f"Unsupported benchmark mode: {self.mode!r}")
        if self.batch_size <= 0 or self.sequence_length <= 0:
            raise ValueError("batch_size and sequence_length must be positive.")
        if not self.timings_ms or any(not math.isfinite(value) or value <= 0 for value in self.timings_ms):
            raise ValueError("timings_ms must contain positive finite values.")
        if not math.isfinite(self.peak_memory_mib) or self.peak_memory_mib < 0:
            raise ValueError("peak_memory_mib must be finite and non-negative.")


def _timing_summary(case: BenchmarkCase) -> dict[str, float]:
    median_ms = statistics.median(case.timings_ms)
    decoded_tokens = case.batch_size * case.sequence_length
    return {
        "median_ms": median_ms,
        "min_ms": min(case.timings_ms),
        "max_ms": max(case.timings_ms),
        "tokens_per_second": decoded_tokens / (median_ms / 1000.0),
        "peak_memory_mib": case.peak_memory_mib,
    }


def summarize_comparison(uncached: BenchmarkCase, cached: BenchmarkCase) -> dict[str, float | int]:
    """Summarize matching uncached and cached benchmark cases.

    Parameters
    ----------
    uncached : BenchmarkCase
        Full-prefix recomputation measurements.
    cached : BenchmarkCase
        Incremental KV-cache measurements.

    Returns
    -------
    dict[str, float | int]
        Flattened latency, throughput, memory, and speedup metrics.

    Raises
    ------
    ValueError
        If modes or workload dimensions do not match the expected comparison.
    """
    if uncached.mode != "uncached" or cached.mode != "cached":
        raise ValueError("Comparison requires uncached and cached modes in that order.")
    if (uncached.batch_size, uncached.sequence_length) != (cached.batch_size, cached.sequence_length):
        raise ValueError("Benchmark cases must describe the same workload.")

    uncached_summary = _timing_summary(uncached)
    cached_summary = _timing_summary(cached)
    result: dict[str, float | int] = {
        "batch_size": uncached.batch_size,
        "sequence_length": uncached.sequence_length,
    }
    for mode, summary in (("uncached", uncached_summary), ("cached", cached_summary)):
        result.update({f"{mode}_{key}": value for key, value in summary.items()})
    result["speedup"] = uncached_summary["median_ms"] / cached_summary["median_ms"]
    return result


def fit_scaling_exponent(cases: list[BenchmarkCase], *, mode: BenchmarkMode, batch_size: int) -> float:
    """Fit latency proportionality to sequence length on log-log axes.

    Parameters
    ----------
    cases : list[BenchmarkCase]
        Benchmark cases containing at least two sequence lengths.
    mode : {"uncached", "cached"}
        Execution mode to select.
    batch_size : int
        Batch size to select.

    Returns
    -------
    float
        Slope of log latency against log sequence length.
    """
    selected = sorted(
        (case for case in cases if case.mode == mode and case.batch_size == batch_size),
        key=lambda case: case.sequence_length,
    )
    if len(selected) < 2:
        raise ValueError("At least two matching cases are required to fit a scaling exponent.")
    lengths = np.log([case.sequence_length for case in selected])
    medians = np.log([statistics.median(case.timings_ms) for case in selected])
    return float(np.polyfit(lengths, medians, deg=1)[0])


def build_report(
    cases: list[BenchmarkCase],
    *,
    metadata: dict[str, Any],
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Build a serializable benchmark report.

    Parameters
    ----------
    cases : list[BenchmarkCase]
        Raw measurements for every execution mode and workload.
    metadata : dict[str, Any]
        Git, hardware, and software environment metadata.
    parameters : dict[str, Any]
        Benchmark configuration values.

    Returns
    -------
    dict[str, Any]
        Raw cases, paired comparisons, and fitted scaling exponents.
    """
    indexed = {(case.mode, case.batch_size, case.sequence_length): case for case in cases}
    workloads = sorted({(case.batch_size, case.sequence_length) for case in cases})
    comparisons = [
        summarize_comparison(indexed[("uncached", batch_size, length)], indexed[("cached", batch_size, length)])
        for batch_size, length in workloads
    ]
    scaling = {
        f"batch_{batch_size}": {
            "uncached_exponent": fit_scaling_exponent(cases, mode="uncached", batch_size=batch_size),
            "cached_exponent": fit_scaling_exponent(cases, mode="cached", batch_size=batch_size),
        }
        for batch_size in sorted({case.batch_size for case in cases})
    }
    return {
        "metadata": metadata,
        "parameters": parameters,
        "cases": [asdict(case) for case in cases],
        "comparisons": comparisons,
        "scaling": scaling,
    }


def _build_decoder(device: torch.device) -> PeptideDecoder:
    alphabet = Alphabet()
    return (
        PeptideDecoder(
            dim_model=512,
            n_head=8,
            n_layers=9,
            dim_feedforward=2048,
            activation="swiglu",
            dropout=0.0,
            alphabet=alphabet,
            max_charge=10,
            max_length=100,
            partial_rotary_factor=0.5,
            cross_attn_geometry_mode="multislope",
        )
        .eval()
        .to(device)
    )


def _build_inputs(
    decoder: PeptideDecoder,
    *,
    batch_size: int,
    sequence_length: int,
    n_peaks: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(20260713 + batch_size + sequence_length)
    tokens = torch.randint(
        6,
        decoder.alphabet.vocab_size,
        (batch_size, sequence_length),
        generator=generator,
        device=device,
    )
    tokens[:, 0] = decoder.alphabet.cls_idx
    precursors = torch.empty((batch_size, 3), device=device)
    precursors[:, 0] = 1000.0
    precursors[:, 1] = 2.0
    precursors[:, 2] = 500.0
    memory = torch.randn((batch_size, n_peaks, 512), generator=generator, device=device)
    encoder_mz = torch.linspace(50.0, 2000.0, n_peaks, device=device).expand(batch_size, -1).clone()
    mask = torch.zeros((batch_size, n_peaks), dtype=torch.bool, device=device)
    return {
        "tokens": tokens,
        "precursors": precursors,
        "memory": memory,
        "encoder_mz": encoder_mz,
        "mask": mask,
    }


def run_decode(
    decoder: PeptideDecoder,
    inputs: dict[str, torch.Tensor],
    *,
    mode: BenchmarkMode,
    use_bf16: bool,
) -> torch.Tensor:
    """Run one complete autoregressive decoder loop.

    Parameters
    ----------
    decoder : PeptideDecoder
        Decoder under test.
    inputs : dict[str, torch.Tensor]
        Synthetic tokens, precursor values, and encoder outputs.
    mode : {"uncached", "cached"}
        Prefix-recomputation or incremental-cache execution.
    use_bf16 : bool
        Whether to execute CUDA kernels under BF16 autocast.

    Returns
    -------
    torch.Tensor
        Final-step logits of shape ``(B, V)``.
    """
    tokens = inputs["tokens"]
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache()) if mode == "cached" else None
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    final_logits = None
    with torch.inference_mode(), autocast:
        for step in range(tokens.shape[1]):
            if mode == "cached":
                step_tokens = tokens[:, :1] if step == 0 else tokens[:, step : step + 1]
                step_mass_last = None
                if step > 0:
                    cumulative_mass = compute_cumulative_mass(tokens[:, : step + 1], decoder.token_masses)
                    step_mass_last = cumulative_mass[:, -1:]
                output = decoder(
                    step_tokens,
                    inputs["precursors"],
                    inputs["memory"],
                    inputs["mask"],
                    inputs["encoder_mz"],
                    past_key_values=cache,
                    step_mass_last=step_mass_last,
                )
            else:
                output = decoder(
                    tokens[:, : step + 1],
                    inputs["precursors"],
                    inputs["memory"],
                    inputs["mask"],
                    inputs["encoder_mz"],
                )
            final_logits = output.logits[:, -1]
    if final_logits is None:
        raise ValueError("At least one decoder token is required.")
    return final_logits


def validate_logits_equivalence(
    uncached: torch.Tensor,
    cached: torch.Tensor,
    *,
    atol: float = 5e-2,
    rtol: float = 5e-2,
) -> None:
    """Validate cached logits within BF16 numerical tolerance.

    Parameters
    ----------
    uncached : torch.Tensor
        Full-prefix reference logits.
    cached : torch.Tensor
        Incremental-cache logits.
    atol : float
        Absolute tolerance.
    rtol : float
        Relative tolerance.

    Raises
    ------
    RuntimeError
        If either tensor is non-finite or the logits differ materially.

    Notes
    -----
    Exact argmax equality is intentionally not required for random BF16 model
    weights because top logits can tie within one quantization step.
    """
    if not torch.isfinite(uncached).all() or not torch.isfinite(cached).all():
        raise RuntimeError("Cached or uncached logits contain non-finite values.")
    try:
        torch.testing.assert_close(cached.float(), uncached.float(), atol=atol, rtol=rtol)
    except AssertionError as error:
        raise RuntimeError("Cached and uncached logits differ materially.") from error


def _validate_equivalence(decoder: PeptideDecoder, inputs: dict[str, torch.Tensor]) -> None:
    uncached = run_decode(decoder, inputs, mode="uncached", use_bf16=True)
    cached = run_decode(decoder, inputs, mode="cached", use_bf16=True)
    torch.cuda.synchronize()
    validate_logits_equivalence(uncached, cached)


def benchmark_case(  # noqa: PLR0913
    decoder: PeptideDecoder,
    inputs: dict[str, torch.Tensor],
    *,
    mode: BenchmarkMode,
    warmups: int,
    repetitions: int,
    use_bf16: bool,
) -> BenchmarkCase:
    """Measure one decoder workload with CUDA events.

    Parameters
    ----------
    decoder : PeptideDecoder
        Decoder under test.
    inputs : dict[str, torch.Tensor]
        Synthetic benchmark inputs.
    mode : {"uncached", "cached"}
        Decoder execution mode.
    warmups : int
        Number of unmeasured warmup loops.
    repetitions : int
        Number of measured loops.
    use_bf16 : bool
        Whether to use BF16 autocast.

    Returns
    -------
    BenchmarkCase
        Timing and peak-memory measurements.
    """
    for _ in range(warmups):
        run_decode(decoder, inputs, mode=mode, use_bf16=use_bf16)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    timings_ms = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        logits = run_decode(decoder, inputs, mode=mode, use_bf16=use_bf16)
        end.record()
        end.synchronize()
        timings_ms.append(start.elapsed_time(end))
        if not torch.isfinite(logits).all():
            raise RuntimeError("Decoder produced non-finite logits.")

    return BenchmarkCase(
        mode=mode,
        batch_size=inputs["tokens"].shape[0],
        sequence_length=inputs["tokens"].shape[1],
        timings_ms=tuple(timings_ms),
        peak_memory_mib=torch.cuda.max_memory_allocated() / (1024**2),
    )


def _git_sha() -> str:
    repo_root = Path(__file__).resolve().parents[1]
    git_executable = shutil.which("git")
    if git_executable is None:
        raise RuntimeError("git is required to record the benchmark revision.")
    result = subprocess.run(  # noqa: S603
        [git_executable, "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = f"kv_cache_{report['metadata']['git_sha'][:8]}_{timestamp}"
    json_path = output_dir / f"{stem}.json"
    csv_path = output_dir / f"{stem}.csv"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    comparisons = report["comparisons"]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    return json_path, csv_path


@app.command()
def main(  # noqa: PLR0913
    batch_size: list[int] = typer.Option([1, 16, 128], "--batch-size"),
    sequence_length: list[int] = typer.Option([8, 16, 32, 64, 100], "--sequence-length"),
    n_peaks: int = typer.Option(512, min=1),
    warmups: int = typer.Option(3, min=0),
    repetitions: int = typer.Option(10, min=1),
    output_dir: Path = typer.Option(Path("results/kv_cache_benchmark")),
) -> None:
    """Run the production-shape KV-cache benchmark on one full H100.

    Parameters
    ----------
    batch_size : list[int]
        Batch sizes to benchmark.
    sequence_length : list[int]
        Autoregressive sequence lengths to benchmark.
    n_peaks : int
        Number of encoder peak positions per synthetic spectrum.
    warmups : int
        Number of unmeasured warmup iterations per workload.
    repetitions : int
        Number of measured iterations per workload.
    output_dir : Path
        Directory for JSON and CSV reports.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the KV-cache benchmark.")
    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    total_memory_gib = properties.total_memory / (1024**3)
    if "H100" not in properties.name or total_memory_gib < 70:
        raise RuntimeError(f"A full H100 is required, got {properties.name} with {total_memory_gib:.1f} GiB.")

    torch.manual_seed(20260713)
    torch.cuda.manual_seed_all(20260713)
    decoder = _build_decoder(device)
    cases = []
    for current_batch_size in batch_size:
        for current_sequence_length in sequence_length:
            typer.echo(f"batch={current_batch_size} length={current_sequence_length}: validating")
            inputs = _build_inputs(
                decoder,
                batch_size=current_batch_size,
                sequence_length=current_sequence_length,
                n_peaks=n_peaks,
                device=device,
            )
            _validate_equivalence(decoder, inputs)
            for mode in ("uncached", "cached"):
                typer.echo(f"batch={current_batch_size} length={current_sequence_length} mode={mode}: timing")
                case = benchmark_case(
                    decoder,
                    inputs,
                    mode=mode,
                    warmups=warmups,
                    repetitions=repetitions,
                    use_bf16=True,
                )
                cases.append(case)
                typer.echo(f"  median={statistics.median(case.timings_ms):.2f} ms peak={case.peak_memory_mib:.1f} MiB")
            del inputs
            torch.cuda.empty_cache()

    parameters = {
        "batch_sizes": batch_size,
        "sequence_lengths": sequence_length,
        "n_peaks": n_peaks,
        "warmups": warmups,
        "repetitions": repetitions,
        "dtype": "bfloat16",
        "decoder": {
            "dim_model": 512,
            "n_head": 8,
            "n_layers": 9,
            "dim_feedforward": 2048,
            "partial_rotary_factor": 0.5,
            "cross_attn_geometry_mode": "multislope",
        },
    }
    metadata = {
        "git_sha": _git_sha(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hostname": platform.node(),
        "gpu_name": properties.name,
        "gpu_memory_gib": total_memory_gib,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    report = build_report(cases, metadata=metadata, parameters=parameters)
    json_path, csv_path = _write_report(report, output_dir)

    typer.echo("\nScaling exponents:")
    for batch_key, values in report["scaling"].items():
        typer.echo(f"  {batch_key}: uncached={values['uncached_exponent']:.3f} cached={values['cached_exponent']:.3f}")
    typer.echo(f"JSON: {json_path}")
    typer.echo(f"CSV: {csv_path}")


if __name__ == "__main__":
    app()
