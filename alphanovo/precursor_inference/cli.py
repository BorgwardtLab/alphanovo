"""CLI for MS2-only precursor inference benchmarking."""

import argparse
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.constants.atom import MASS_PROTON
from loguru import logger

from alphanovo.precursor_inference.charge_expansion import (
    expand_fragments_to_charge_hypotheses,
)
from alphanovo.precursor_inference.clustering import pair_sum_clusters
from alphanovo.precursor_inference.io import PrecursorSpectrum, iter_precursor_spectra
from alphanovo.precursor_inference.metrics import (
    compute_expected_sum,
    ppm_error,
    rank_of_expected,
    topk_hits,
    window_consistency,
)
from alphanovo.precursor_inference.venable import (
    VenableConfig,
    analyze_spectrum,
)

DEFAULT_INPUT_FILE = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/bera_2024_6days_txt_evidence_txt_11_batch_0.hdf"
)
DEFAULT_OUTPUT_DIR = Path("results/precursor_inference")
DEFAULT_LOG_DIR = Path("logs")


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for the benchmark runner."""

    input_file: Path
    output_dir: Path
    log_dir: Path
    bin_width: float
    ppm_tolerance: float
    isolation_half_width: float
    top_k: int
    centroid_window: int
    charge_expansion: bool
    fragment_charges: tuple[int, ...]
    precursor_charge_hypotheses: tuple[int, ...]
    top_peaks: int | None
    max_spectra: int | None
    methods: tuple[str, ...]


def configure_logging(log_dir: Path) -> Path:
    """Configure loguru for stdout and file logging."""
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"precursor_inference_{timestamp}.log"

    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add(log_path, level="DEBUG")
    return log_path


def _parse_methods(value: str) -> tuple[str, ...]:
    methods = tuple(part.strip() for part in value.split(",") if part.strip())
    valid = {"clustering", "venable_cc"}
    for method in methods:
        if method not in valid:
            raise argparse.ArgumentTypeError(f"Unknown method '{method}'. Choose from: {sorted(valid)}")
    return methods


def _summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, mode), group in results.groupby(["method", "mode"], sort=True):
        total = len(group)
        if total == 0:
            continue
        row = {
            "method": method,
            "mode": mode,
            "n_precursors": total,
            "top1": group["top1"].mean(),
            "top3": group["top3"].mean(),
            "top5": group["top5"].mean(),
            "top10": group["top10"].mean(),
            "mean_ppm_error": group["top1_ppm_error"].dropna().mean(),
            "median_ppm_error": group["top1_ppm_error"].dropna().median(),
            "mean_runtime_ms": group["runtime_ms"].mean(),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _write_report(
    config: BenchmarkConfig,
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    lines = [
        "# Precursor Inference Benchmark Report",
        "",
        "## Configuration",
        f"- Input file: {config.input_file}",
        f"- Bin width: {config.bin_width}",
        f"- PPM tolerance: {config.ppm_tolerance}",
        f"- Isolation half width: {config.isolation_half_width}",
        f"- Top-K: {config.top_k}",
        f"- Centroid window: {config.centroid_window}",
        f"- Charge expansion: {config.charge_expansion}",
        f"- Fragment charges: {config.fragment_charges}",
        f"- Precursor charge hypotheses: {config.precursor_charge_hypotheses}",
        f"- Top peaks: {config.top_peaks}",
        f"- Methods: {', '.join(config.methods)}",
        "",
        "## Summary",
        "",
    ]

    if summary.empty:
        lines.append("No results to summarize.")
    else:
        headers = list(summary.columns)
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in summary.iterrows():
            values = []
            for header in headers:
                value = row[header]
                if isinstance(value, float) and np.isnan(value):
                    values.append("nan")
                elif isinstance(value, float):
                    values.append(f"{value:.6f}")
                else:
                    values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")

    output_path.write_text("\n".join(lines), encoding="utf-8")


@dataclass
class _SpectrumContext:
    """Common context for benchmarking a single spectrum."""

    spectrum: PrecursorSpectrum
    n_peaks_raw: int
    expected_sum: float
    mode: str


@dataclass
class _CandidateEval:
    """Intermediate evaluation of a candidate list for one method."""

    candidate_sums: list[float]
    candidate_scores: list[float]
    neutral_mass: float
    n_peaks_used: int
    runtime_ms: float


def _evaluate_candidates(
    ev: _CandidateEval,
    expected_sum: float,
    config: BenchmarkConfig,
) -> dict:
    """Compute rank, top-k hits, and top-1 statistics."""
    sums = ev.candidate_sums
    rank = rank_of_expected(sums, expected_sum, ppm_tolerance=config.ppm_tolerance)
    top_hits = topk_hits(sums, expected_sum, ppm_tolerance=config.ppm_tolerance)
    return {
        "top1_sum": sums[0] if sums else np.nan,
        "top1_score": ev.candidate_scores[0] if sums else np.nan,
        "top1_ppm_error": ppm_error(sums[0], expected_sum) if sums else np.nan,
        "rank": rank,
        "top1": top_hits.get(1, False),
        "top3": top_hits.get(3, False),
        "top5": top_hits.get(5, False),
        "top10": top_hits.get(10, False),
    }


def _build_result_row(
    method: str,
    ctx: _SpectrumContext,
    ev: _CandidateEval,
    config: BenchmarkConfig,
) -> dict:
    """Build a single result row for the benchmark DataFrame."""
    eval_stats = _evaluate_candidates(ev, ctx.expected_sum, config)
    window_ok = (
        window_consistency(
            ev.neutral_mass,
            ctx.spectrum.precursor_mz,
            config.precursor_charge_hypotheses,
            config.isolation_half_width,
        )
        if ev.candidate_sums
        else False
    )
    return {
        "precursor_idx": ctx.spectrum.precursor_idx,
        "method": method,
        "mode": ctx.mode,
        "precursor_mz": ctx.spectrum.precursor_mz,
        "precursor_charge": ctx.spectrum.charge,
        "n_peaks_raw": ctx.n_peaks_raw,
        "n_peaks_used": ev.n_peaks_used,
        "expected_sum": ctx.expected_sum,
        **eval_stats,
        "window_consistent": window_ok,
        "runtime_ms": ev.runtime_ms,
    }


def _benchmark_clustering(
    config: BenchmarkConfig,
    ctx: _SpectrumContext,
    mz: np.ndarray,
    intensity: np.ndarray,
) -> dict:
    start = time.perf_counter()
    clusters = pair_sum_clusters(
        mz,
        intensity,
        top_k=config.top_k,
        bin_width=config.bin_width,
        ppm_tolerance=config.ppm_tolerance,
    )
    runtime_ms = (time.perf_counter() - start) * 1000
    candidate_sums = [cluster[0] for cluster in clusters]
    candidate_weights = [cluster[1] for cluster in clusters]
    ev = _CandidateEval(
        candidate_sums=candidate_sums,
        candidate_scores=candidate_weights,
        neutral_mass=candidate_sums[0] - 2 * MASS_PROTON if candidate_sums else np.nan,
        n_peaks_used=mz.size,
        runtime_ms=runtime_ms,
    )
    return _build_result_row("clustering", ctx, ev, config)


def _benchmark_venable(
    config: BenchmarkConfig,
    ctx: _SpectrumContext,
) -> dict:
    venable_cfg = VenableConfig(
        bin_width=config.bin_width,
        centroid_window=config.centroid_window,
        isolation_window=config.isolation_half_width,
        ppm_tolerance=config.ppm_tolerance,
    )
    start = time.perf_counter()
    vresult = analyze_spectrum(
        ctx.spectrum.fragment_mz,
        ctx.spectrum.fragment_intensity,
        ctx.spectrum.precursor_mz,
        ctx.spectrum.charge,
        venable_cfg,
    )
    runtime_ms = (time.perf_counter() - start) * 1000
    ev = _CandidateEval(
        candidate_sums=[c.neutral_mass + 2 * MASS_PROTON for c in vresult.candidates],
        candidate_scores=[c.score for c in vresult.candidates],
        neutral_mass=vresult.candidates[0].neutral_mass if vresult.candidates else np.nan,
        n_peaks_used=vresult.n_peaks_after_deconv,
        runtime_ms=runtime_ms,
    )
    return _build_result_row("venable_cc", ctx, ev, config)


def run_benchmark(config: BenchmarkConfig) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    """Run the precursor inference benchmark and return results."""
    log_path = configure_logging(config.log_dir)
    logger.info("Starting precursor inference benchmark")
    logger.info(f"Logging to {log_path}")

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    mode = "expanded" if config.charge_expansion else "raw"

    for spectrum in iter_precursor_spectra(config.input_file, isolation_half_width=config.isolation_half_width):
        if config.max_spectra is not None and spectrum.precursor_idx >= config.max_spectra:
            break

        mz = spectrum.fragment_mz
        intensity = spectrum.fragment_intensity
        n_peaks_raw = mz.size

        if config.top_peaks is not None and mz.size > config.top_peaks:
            top_idx = np.argpartition(intensity, -config.top_peaks)[-config.top_peaks :]
            mz = mz[top_idx]
            intensity = intensity[top_idx]

        if config.charge_expansion:
            mz, intensity = expand_fragments_to_charge_hypotheses(mz, intensity, config.fragment_charges)

        expected_sum = compute_expected_sum(spectrum.precursor_mz, spectrum.charge)
        ctx = _SpectrumContext(spectrum=spectrum, n_peaks_raw=n_peaks_raw, expected_sum=expected_sum, mode=mode)

        if "clustering" in config.methods:
            results.append(_benchmark_clustering(config, ctx, mz, intensity))

        if "venable_cc" in config.methods:
            results.append(_benchmark_venable(config, ctx))

    results_df = pd.DataFrame(results)
    summary_df = _summarize_results(results_df)

    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    results_path = output_dir / f"precursor_inference_{timestamp}_per_precursor.csv"
    summary_path = output_dir / f"precursor_inference_{timestamp}_summary.csv"
    report_path = output_dir / f"precursor_inference_{timestamp}_report.md"

    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    _write_report(config, summary_df, report_path)

    logger.info(f"Saved per-precursor results to {results_path}")
    logger.info(f"Saved summary results to {summary_path}")
    logger.info(f"Saved report to {report_path}")

    return results_df, summary_df, results_path, report_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-file",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="HDF input file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for CSV and report",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory for log files",
    )
    parser.add_argument(
        "--bin-width",
        type=float,
        default=0.02,
        help="Bin width in Da",
    )
    parser.add_argument(
        "--ppm-tolerance",
        type=float,
        default=20.0,
        help="PPM tolerance for evaluation",
    )
    parser.add_argument(
        "--isolation-half-width",
        type=float,
        default=2.0,
        help="Isolation window half width in Th",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of candidates to keep",
    )
    parser.add_argument(
        "--centroid-window",
        type=int,
        default=2,
        help="Centroid refinement window in bins",
    )
    parser.add_argument(
        "--charge-expansion",
        action="store_true",
        help="Expand fragment peaks using charge hypotheses",
    )
    parser.add_argument(
        "--fragment-charges",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Fragment charge hypotheses for expansion",
    )
    parser.add_argument(
        "--precursor-charge-hypotheses",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6],
        help="Charge hypotheses for isolation window diagnostics",
    )
    parser.add_argument(
        "--top-peaks",
        type=int,
        default=None,
        help="Keep only the top N fragment peaks by intensity before inference",
    )
    parser.add_argument(
        "--max-spectra",
        type=int,
        default=None,
        help="Optional limit on number of spectra",
    )
    parser.add_argument(
        "--methods",
        type=_parse_methods,
        default=_parse_methods("clustering,venable_cc"),
        help="Comma-separated methods to run (clustering,venable_cc)",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = BenchmarkConfig(
        input_file=args.input_file,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        bin_width=args.bin_width,
        ppm_tolerance=args.ppm_tolerance,
        isolation_half_width=args.isolation_half_width,
        top_k=args.top_k,
        centroid_window=args.centroid_window,
        charge_expansion=args.charge_expansion,
        fragment_charges=tuple(args.fragment_charges),
        precursor_charge_hypotheses=tuple(args.precursor_charge_hypotheses),
        top_peaks=args.top_peaks,
        max_spectra=args.max_spectra,
        methods=tuple(args.methods),
    )

    run_benchmark(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
