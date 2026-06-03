"""Empirical null for the BCR matching / individual-specificity step (caveat 3).

The matching step calls a candidate peptide *individual-specific* when it is an
exact I/L-collapsed substring of the owner's repertoire pool and absent from the
other 17 pools. This bounds the chance rate of that outcome with two nulls, each
re-running the exact same matching:

- ``decoy``      shuffle each candidate peptide's residues (preserve length + AA
                 composition) and match the decoys against the real repertoires.
- ``repertoire`` keep the real peptides but shuffle each pool's residues (preserve
                 per-pool composition and record boundaries) and re-match.

For each null we draw ``n_shuffles`` permutations and report the observed
individual-specific count against the null: empirical FDR (mean(null)/observed), a
permutation p-value, and the spread. Pools come from :mod:`pipeline_core`.

Run against a deep IgBLAST output by pointing the loaders at it::

    PLASMA_BCR_IGBLAST_DIR=/.../igblast_fulldepth PLASMA_BCR_POOL_DIR=/.../pools_fulldepth \\
        uv run python experiments/plasma_bcr/13_matching_null.py --n-shuffles 200 --workers 32

Outputs
-------
results/13_matching_null/null_summary.tsv   observed + null stats per null type
results/13_matching_null/null_draws.tsv      every per-shuffle count
results/figures/matching_null.png            null distributions vs observed
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pipeline_core as pc
import typer
from bcr import il
from loguru import logger
from plasma_bcr_data import (
    DEFAULT_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    FIGURES_DIR,
    N_INDIVIDUALS,
    RESULTS_DIR,
    load_classified,
)

app = typer.Typer(add_completion=False)
SEP = ord("*")

# Module-global state shared with forked workers (avoids pickling large pools).
_G: dict = {}


def _decoy_draw(seed: int) -> int:
    """One decoy-null draw: shuffle peptide residues, match against real pools."""
    rng = np.random.default_rng(seed)
    owners: dict[str, set[int]] = {}
    for ind, pep in _G["cand_pairs"]:
        chars = list(pep)
        rng.shuffle(chars)
        owners.setdefault(il("".join(chars)), set()).add(ind)
    hits = pc.membership(pc.build_automaton(owners.keys()), _G["real_seqs"])
    return pc.specific_total(owners, hits)


def _repertoire_draw(seed: int) -> int:
    """One repertoire-null draw: shuffle each pool's residues, match real peptides.

    Shuffles and scans one pool at a time and frees it before the next, so a worker
    only ever holds a single pool copy (not all 18) -- otherwise 32 fork workers each
    copying every pool exhausts node memory at full depth.
    """
    rng = np.random.default_rng(seed)
    automaton = _G["automaton_real"]
    hits: dict[str, set[int]] = {}
    for ind, (arr, nonsep_idx) in enumerate(_G["pool_arrays"], start=1):
        a = arr.copy()
        vals = a[nonsep_idx]
        rng.shuffle(vals)
        a[nonsep_idx] = vals
        seq = a.tobytes().decode("ascii")
        for _end, (pep, _plen) in automaton.iter(seq):
            hits.setdefault(pep, set()).add(ind)
        del a, seq
    return pc.specific_total(_G["owners_real"], hits)


def _draw(args: tuple[str, int]) -> int:
    kind, seed = args
    return _decoy_draw(seed) if kind == "decoy" else _repertoire_draw(seed)


def summarize(kind: str, observed: int, draws: list[int]) -> dict:
    """Empirical FDR, permutation p-value and spread for one null."""
    arr = np.asarray(draws, dtype=float)
    return {
        "null_type": kind,
        "n_shuffles": len(draws),
        "observed": observed,
        "null_mean": round(float(arr.mean()), 2),
        "null_sd": round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
        "null_min": int(arr.min()),
        "null_max": int(arr.max()),
        "empirical_fdr": round(float(arr.mean()) / observed, 4) if observed else float("nan"),
        "p_value": round((int((arr >= observed).sum()) + 1) / (len(arr) + 1), 4),
    }


@app.command()
def main(
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Candidate score cutoff"),
    min_len: int = typer.Option(DEFAULT_MIN_LEN, "--min-len", help="Minimum candidate peptide length"),
    n_shuffles: int = typer.Option(200, "--n-shuffles", help="Permutations per null"),
    seed_base: int = typer.Option(12345, "--seed-base", help="Base RNG seed"),
    workers: int = typer.Option(1, "--workers", help="Parallel worker processes"),
    nulls: str = typer.Option("decoy,repertoire", "--nulls", help="Comma list: decoy, repertoire"),
    out_dir: Path = typer.Option(RESULTS_DIR / "13_matching_null", "--out-dir", help="Output directory"),
) -> None:
    """Compute empirical nulls for the individual-specific matching step."""
    out_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    kinds = [k.strip() for k in nulls.split(",") if k.strip()]

    cand = load_classified()
    cand = cand[
        (cand["score"] >= score_cutoff) & (cand["category"] == "non_canonical") & (cand["pep_len"] >= min_len)
    ].copy()
    cand["peptide_il"] = cand["peptide"].map(il)
    cand_pairs = [(int(ind), pep) for ind, pep in zip(cand["individual"], cand["peptide"])]
    owners_real: dict[str, set[int]] = {}
    for ind, p_il in zip(cand["individual"], cand["peptide_il"]):
        owners_real.setdefault(p_il, set()).add(int(ind))
    logger.info(f"Candidates: {len(cand_pairs):,} (ind, peptide) | {len(owners_real):,} distinct I/L peptides")

    logger.info("Loading repertoire pools ...")
    real_seqs = [pc.get_pool(ind).il_seq for ind in range(1, N_INDIVIDUALS + 1)]
    automaton_real = pc.build_automaton(owners_real.keys())
    observed = pc.specific_total(owners_real, pc.membership(automaton_real, real_seqs))
    logger.info(f"Observed individual-specific (ind, peptide) pairs: {observed}")

    _G["cand_pairs"] = cand_pairs
    _G["real_seqs"] = real_seqs
    _G["owners_real"] = owners_real
    _G["automaton_real"] = automaton_real
    if "repertoire" in kinds:
        _G["pool_arrays"] = [
            (arr := np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy(), np.flatnonzero(arr != SEP))
            for seq in real_seqs
        ]

    jobs = [(kind, seed_base + i) for kind in kinds for i in range(n_shuffles)]
    if workers > 1:
        ctx = mp.get_context("fork")  # share large pools via copy-on-write, no pickling
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            results = list(ex.map(_draw, jobs))
    else:
        results = [_draw(j) for j in jobs]

    draws_by_kind: dict[str, list[int]] = {k: [] for k in kinds}
    for (kind, _seed), val in zip(jobs, results):
        draws_by_kind[kind].append(val)

    summary = pd.DataFrame([summarize(k, observed, draws_by_kind[k]) for k in kinds])
    summary.to_csv(out_dir / "null_summary.tsv", sep="\t", index=False)
    pd.DataFrame(
        [{"null_type": k, "draw": i, "count": v} for k in kinds for i, v in enumerate(draws_by_kind[k])]
    ).to_csv(out_dir / "null_draws.tsv", sep="\t", index=False)
    logger.info(f"Summary:\n{summary.to_string(index=False)}")

    fig, axes = plt.subplots(1, len(kinds), figsize=(6 * len(kinds), 4.5), squeeze=False)
    for ax, k in zip(axes[0], kinds):
        ax.hist(draws_by_kind[k], bins=30, color="#bbbbbb", edgecolor="white")
        ax.axvline(observed, color="#d62728", lw=2, label=f"observed = {observed}")
        ax.set_title(f"{k} null (n={n_shuffles})")
        ax.set_xlabel("individual-specific (ind, peptide) pairs")
        ax.set_ylabel("permutations")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "matching_null.png", dpi=150)
    logger.info(f"Wrote {out_dir / 'null_summary.tsv'} and {FIGURES_DIR / 'matching_null.png'}")


if __name__ == "__main__":
    app()
