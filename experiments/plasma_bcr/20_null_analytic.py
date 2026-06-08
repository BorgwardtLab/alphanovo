"""Analytical repertoire null for E1 (full candidate set) and E2 (per-stratum retained).

Replaces the shuffle-and-scan permutation null (``13_matching_null.py``) with the
validated analytical composition null (:mod:`null_analytic`): a composition-preserving
pool shuffle is statistically a draw from the pool's amino-acid composition, so each
peptide's appearance probability is ``1 - exp(-N_L * prod_i f[residue])``. The null
mean is closed-form and the distribution is a vectorised Bernoulli sample, so it
reproduces the permutation mean (validated: 99.4 vs 96.29 on the full candidate set)
and gives p-values < 1e-5 in seconds instead of hours of shuffling.

No repertoire scan is needed for *observed* specificity: every retained peptide is
individual-specific by construction (so each stratum's observed count is its pair
count), and the full-candidate observed count is the value already recorded by the
permutation null. Only the per-pool *composition* (from the pool ``.npy`` files) drives
the analytic null, so this is light and fast.

Inputs
------
``peptides_classified.parquet``                  candidate peptides (E1)
``16_imgt_partition/peptide_strata.tsv``         germline/SHM + region strata (E2)
``13_matching_null_len9/null_summary.tsv``       recorded observed count (E1; optional)
``<pools>/pool_S*.seq.npy`` + ``.off.npy``       per-pool composition

Outputs
-------
``20_null_analytic/e1_repertoire_null.tsv``      E1 full-candidate repertoire null
``16_imgt_partition/stratum_null_summary.tsv``   E2 per-stratum null (analytic)
"""

from __future__ import annotations

import time
from pathlib import Path

import null_analytic as na
import pandas as pd
import pipeline_core as pc
import typer
from bcr import il
from loguru import logger
from plasma_bcr_data import DEFAULT_SCORE_CUTOFF, N_INDIVIDUALS, RESULTS_DIR, load_classified

app = typer.Typer(add_completion=False)


def owners_dict(idx: dict[str, int], frame: pd.DataFrame) -> dict[str, set[int]]:
    """``{peptide_il: {individuals}}`` for the (individual, pil) rows of ``frame``.

    Only peptides present in ``idx`` (the candidate set) are kept.
    """
    owners: dict[str, set[int]] = {}
    for ind, p in zip(frame["individual"], frame["pil"]):
        if p in idx:
            owners.setdefault(p, set()).add(int(ind))
    return owners


def recorded_observed(results_dir: Path, n_specific_pairs: int) -> int:
    """Full-candidate observed specific count: the permutation null's recorded value.

    Falls back to the candidate set's own individual-specific pair count when the
    permutation summary is absent (they are the same quantity).
    """
    fp = results_dir / "13_matching_null_len9" / "null_summary.tsv"
    if fp.exists():
        df = pd.read_csv(fp, sep="\t")
        rep = df[df["null_type"] == "repertoire"]
        if not rep.empty:
            return int(rep.iloc[0]["observed"])
    return n_specific_pairs


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Candidate score cutoff"),
    min_len: int = typer.Option(9, "--min-len", help="Minimum candidate peptide length"),
    n_draws_e1: int = typer.Option(50_000, "--n-draws-e1", help="Bernoulli draws for the E1 (full set) null"),
    n_draws_strata: int = typer.Option(1_000_000, "--n-draws-strata", help="Bernoulli draws per E2 stratum"),
    seed: int = typer.Option(12345, "--seed", help="RNG seed"),
) -> None:
    """Compute the analytical repertoire null for E1 (candidates) and E2 (retained strata)."""
    out1 = results_dir / "20_null_analytic"
    out2 = results_dir / "16_imgt_partition"
    out1.mkdir(parents=True, exist_ok=True)
    out2.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cand = load_classified()
    cand = cand[
        (cand["score"] >= score_cutoff) & (cand["category"] == "non_canonical") & (cand["pep_len"] >= min_len)
    ].copy()
    cand["pil"] = cand["peptide"].map(il)
    cand_peps = sorted(set(cand["pil"]))
    cand_idx = {p: k for k, p in enumerate(cand_peps)}
    logger.info(f"candidate set: {len(cand):,} (ind, peptide) pairs | {len(cand_peps):,} distinct peptides")

    logger.info("building analytical appearance matrix from pool compositions ...")
    P = na.appearance_matrix(cand_peps, pc.POOL_DIR, N_INDIVIDUALS)  # noqa: N806 (probability matrix)
    logger.info(
        f"appearance matrix {P.shape} | active peptides = {int((P.max(0) > 1e-9).sum()):,} | {time.perf_counter() - t0:.0f}s"
    )

    owners_full = owners_dict(cand_idx, cand)
    observed_e1 = recorded_observed(results_dir, len(owners_full))
    mask_full = na.owner_mask([list(owners_full.get(p, ())) for p in cand_peps], N_INDIVIDUALS, len(cand_peps))
    mean = na.analytical_mean(P, mask_full)
    logger.info(f"E1 observed={observed_e1} analytical null mean={mean:.2f}; simulating {n_draws_e1:,} draws ...")
    draws = na.simulate_specific(P, mask_full, n_draws_e1, seed)
    e1 = na.summarize("repertoire", observed_e1, mean, draws, len(cand))
    pd.DataFrame([e1]).to_csv(out1 / "e1_repertoire_null.tsv", sep="\t", index=False)
    logger.info(
        f"E1 repertoire null: observed={observed_e1} null_mean={e1['null_mean']} "
        f"enrich={e1['enrichment']}x FDR={e1['empirical_fdr']} null_max={e1['null_max']} "
        f"p_emp={e1['p_empirical']:.2e} p_poisson={e1['p_poisson']:.2e} | {time.perf_counter() - t0:.0f}s"
    )

    strata = pd.read_csv(out2 / "peptide_strata.tsv", sep="\t")
    strata["pil"] = strata["peptide_il"]
    affinity = strata["germline_status"].isin(["shm", "junctional"])
    groups = {
        "all": strata,
        "germline": strata[strata["germline_status"] == "germline"],
        "shm": strata[strata["germline_status"] == "shm"],
        "junctional": strata[strata["germline_status"] == "junctional"],
        "affinity_matured": strata[affinity],
        "framework": strata[strata["region_class"] == "framework"],
        "cdr": strata[strata["region_class"] == "cdr"],
    }
    rows = []
    for name, sub in groups.items():
        if sub.empty:
            continue
        owners = owners_dict(cand_idx, sub)
        mask = na.owner_mask([list(owners.get(p, ())) for p in cand_peps], N_INDIVIDUALS, len(cand_peps))
        # Every retained peptide is individual-specific by construction, so observed
        # specificity is just the stratum's (ind, peptide) pair count.
        observed = int(sum(len(v) for v in owners.values()))
        mu = na.analytical_mean(P, mask)
        d = na.simulate_specific(P, mask, n_draws_strata, seed)
        s = na.summarize(name, observed, mu, d, observed)
        rows.append(s)
        logger.info(
            f"E2 {name:16s} observed={observed:3d} null_mean={s['null_mean']:7.3f} "
            f"enrich={s['enrichment']:8.1f}x FDR={s['empirical_fdr']:.4f} null_max={s['null_max']:3d} "
            f"p_emp={s['p_empirical']:.2e} p_poisson={s['p_poisson']:.2e}"
        )
    pd.DataFrame(rows).to_csv(out2 / "stratum_null_summary.tsv", sep="\t", index=False)
    logger.info(
        f"wrote {out2 / 'stratum_null_summary.tsv'} and {out1 / 'e1_repertoire_null.tsv'} | {time.perf_counter() - t0:.0f}s total"
    )


if __name__ == "__main__":
    app()
