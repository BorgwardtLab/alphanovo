"""Scaling benchmark -> measured (not guessed) runtime estimates for the BCR nulls.

Measures the real per-operation cost on reduced inputs, fits a simple scaling law for
each, and extrapolates to the full-depth run. Three components:

1. **Permutation draw** (shuffle + Aho-Corasick scan): cost vs scanned bytes, on a
   single pool subsampled to several fractions -> per-byte cost -> full 18-pool draw ->
   N-draw cost (single-thread and with an effective-parallelism factor).
2. **Analytical appearance matrix**: build cost vs number of peptides.
3. **Analytical Bernoulli simulation**: throughput in cells/s (cells = n_active * 18 *
   n_draws) -> cost for any (n_active, n_draws).

Run on a compute node; everything is logged via loguru and the measurements + fitted
estimates are written to ``20_null_analytic/scaling_benchmark.tsv``.
"""

from __future__ import annotations

import time
from pathlib import Path

import null_analytic as na
import numpy as np
import pandas as pd
import pipeline_core as pc
import typer
from bcr import il
from loguru import logger
from plasma_bcr_data import DEFAULT_SCORE_CUTOFF, N_INDIVIDUALS, RESULTS_DIR, load_classified

app = typer.Typer(add_completion=False)
SEP = ord("*")


def linfit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least-squares ``y = a + b*x``; returns ``(a, b)``."""
    a, b = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[::-1]
    return float(a), float(b)


@app.command()
def main(
    results_dir: Path = typer.Option(
        RESULTS_DIR, "--results-dir", help="Results dir (for candidate peptides + output)"
    ),
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff"),
    min_len: int = typer.Option(9, "--min-len"),
    eff_parallel: float = typer.Option(8.0, "--eff-parallel", help="Effective parallel draws/node (bandwidth-limited)"),
) -> None:
    """Measure component scaling on reduced inputs and extrapolate to the full run."""
    out = results_dir / "20_null_analytic"
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    cand = load_classified()
    cand = cand[
        (cand["score"] >= score_cutoff) & (cand["category"] == "non_canonical") & (cand["pep_len"] >= min_len)
    ].copy()
    cand["pil"] = cand["peptide"].map(il)
    peps = sorted(set(cand["pil"]))
    n_full = len(peps)
    logger.info(f"candidate peptides (full): {n_full:,}")

    # --- pool sizes (real, for extrapolation) ---
    pool_bytes = []
    for i in range(1, N_INDIVIDUALS + 1):
        pool_bytes.append(int(np.load(pc.POOL_DIR / f"pool_S{i:02d}.seq.npy", mmap_mode="r").shape[0]))
    total_bytes = sum(pool_bytes)
    logger.info(f"total pool bytes (18 pools) = {total_bytes / 1e9:.2f} GB")

    # === 1. permutation draw: cost vs scanned bytes (one pool, subsampled) ===
    logger.info("[1] permutation draw scaling (shuffle + AC scan) ...")
    automaton = pc.build_automaton(peps)
    seq = np.load(pc.POOL_DIR / "pool_S01.seq.npy")
    idx_all = np.flatnonzero(seq != SEP)
    rng = np.random.default_rng(0)
    xs, ys = [], []
    for frac in (0.1, 0.25, 0.5):
        n = int(seq.size * frac)
        sub = seq[:n].copy()
        sidx = idx_all[idx_all < n]
        t = time.perf_counter()
        vals = sub[sidx]
        rng.shuffle(vals)
        sub[sidx] = vals
        s = sub.tobytes().decode("ascii")
        _ = sum(1 for _ in automaton.iter(s))
        dt = time.perf_counter() - t
        xs.append(n)
        ys.append(dt)
        logger.info(f"   frac={frac} bytes={n / 1e6:.0f}M -> {dt:.2f}s")
        rows.append({"component": "perm_draw_subsample", "x_bytes": n, "seconds": round(dt, 3)})
    _, per_byte = linfit(xs, ys)
    full_draw_s = per_byte * total_bytes
    logger.info(f"   per-byte = {per_byte * 1e9:.2f} s/GB | full 18-pool single draw = {full_draw_s:.1f}s")
    for nd in (200, 1000):
        single = full_draw_s * nd
        par = single / eff_parallel
        logger.info(
            f"   PERM NULL {nd} draws: single-thread {single / 60:.0f} min | ~{eff_parallel:.0f}x parallel {par / 60:.0f} min"
        )
        rows.append({"component": f"perm_null_{nd}draws_est", "x_bytes": total_bytes, "seconds": round(par, 1)})

    # === 2. analytical appearance matrix: cost vs #peptides ===
    logger.info("[2] analytical appearance-matrix scaling ...")
    xs2, ys2 = [], []
    for n in (1000, 4000, 16000):
        sample = peps[:n]
        t = time.perf_counter()
        _ = na.appearance_matrix(sample, pc.POOL_DIR, N_INDIVIDUALS)
        dt = time.perf_counter() - t
        xs2.append(n)
        ys2.append(dt)
        logger.info(f"   n_pep={n} -> {dt:.1f}s")
        rows.append({"component": "appearance_matrix", "x_bytes": n, "seconds": round(dt, 2)})
    a2, b2 = linfit(xs2, ys2)
    est_full = a2 + b2 * n_full
    logger.info(f"   fit: {a2:.1f}s + {b2 * 1000:.2f}s/1k-pep -> full ({n_full:,}) = {est_full:.0f}s")
    rows.append({"component": "appearance_matrix_full_est", "x_bytes": n_full, "seconds": round(est_full, 1)})

    # === 3. analytical simulation throughput (cells/s) ===
    logger.info("[3] analytical simulation throughput ...")
    P = na.appearance_matrix(peps[:5000], pc.POOL_DIR, N_INDIVIDUALS)  # noqa: N806 (probability matrix)
    mask = np.zeros_like(P, dtype=bool)
    mask[0, : min(300, P.shape[1])] = True  # ~300 owned peptides, like an E2 stratum
    active = int(((P.max(0) > 1e-9) & mask.any(0)).sum())
    for nd in (50_000, 200_000):
        t = time.perf_counter()
        _ = na.simulate_specific(P, mask, nd, 1)
        dt = time.perf_counter() - t
        cells = active * N_INDIVIDUALS * nd
        logger.info(f"   n_active={active} n_draws={nd} -> {dt:.2f}s ({cells / dt / 1e6:.0f}M cells/s)")
        rows.append({"component": f"simulate_active{active}_draws{nd}", "x_bytes": cells, "seconds": round(dt, 2)})
    # estimate E1 sim (n_active ~ 44k, 50k draws) and E2 (n_active ~ few hundred, 1e6 draws)
    thr = (active * N_INDIVIDUALS * 200_000) / dt
    e1_cells = 44000 * N_INDIVIDUALS * 50_000
    e2_cells = 300 * N_INDIVIDUALS * 1_000_000
    logger.info(
        f"   throughput ~ {thr / 1e6:.0f}M cells/s | E1 sim est {e1_cells / thr:.0f}s | E2 per-stratum est {e2_cells / thr:.1f}s"
    )
    rows.append({"component": "E1_sim_est", "x_bytes": e1_cells, "seconds": round(e1_cells / thr, 1)})
    rows.append({"component": "E2_stratum_sim_est", "x_bytes": e2_cells, "seconds": round(e2_cells / thr, 1)})

    pd.DataFrame(rows).to_csv(out / "scaling_benchmark.tsv", sep="\t", index=False)
    logger.info("=== GROUNDED ESTIMATES ===")
    logger.info(
        f"PERMUTATION null (abandoned), 1000 draws, ~{eff_parallel:.0f}x parallel: {full_draw_s * 1000 / eff_parallel / 60:.0f} min/variant"
    )
    logger.info(
        f"ANALYTICAL null/variant: appearance {est_full:.0f}s + E1 sim {e1_cells / thr:.0f}s + 7x E2 strata {7 * e2_cells / thr:.0f}s "
        f"= {(est_full + e1_cells / thr + 7 * e2_cells / thr):.0f}s (~{(est_full + e1_cells / thr + 7 * e2_cells / thr) / 60:.1f} min)"
    )
    logger.info(f"wrote {out / 'scaling_benchmark.tsv'}")


if __name__ == "__main__":
    app()
