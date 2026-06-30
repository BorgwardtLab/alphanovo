"""timsTOF A375 HLA class-II (no ground truth): binder-validate AlphaNovo's confident predictions.

The timsTOF runs are the A375 bulk-IP HLA-II titration (MSV000091456); there is no search-engine GT,
so we validate by binding. We pool all runs, take AlphaNovo's confident predictions (top 25% by score,
9-25mers), score the best %rank across A375's HLA-II alleles with MixMHC2pred-2.0 and NetMHCIIpan-4.3,
and compare the binder fraction to a residue-shuffled decoy. Strong enrichment over decoy => the timsTOF
predictions are real A375 HLA-II ligands (i.e. AlphaNovo transfers to the timsTOF/PASEF instrument).

A375 HLA-II genotype from Cellosaurus CVCL_0132 (class-I on the same record matches the panel we already
used): DRB1*04:05, DRB1*07:01; DQA1*03:02/02:01, DQB1*03:03~03:02. We score the two canonical cis-
haplotypes DR4-DQ8 (DRB1*04:05 / DQA1*03:02-DQB1*03:02) and DR7-DQ2.2 (DRB1*07:01 / DQA1*02:01-DQB1*02:02);
best-rank over the set, so DR (the dominant presenter) drives the call and DQ pairing ambiguity is moot.
"""

from __future__ import annotations

import glob
import os
import sys
from collections.abc import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import binder_validation as bv

bv.NMII_HOME = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3"

EXT = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/timstof_bench"
MIX_ALLELES = ["DRB1_04_05", "DRB1_07_01", "DQA1_03_02__DQB1_03_02", "DQA1_02_01__DQB1_02_02"]
NMII_ALLELES = ["DRB1_0405", "DRB1_0701", "HLA-DQA10302-DQB10302", "HLA-DQA10201-DQB10202"]
CONF_Q = 0.75
CAP = 5000


def best_rank(peps: list[str], alleles: list[str], runner: Callable[[list[str], str], list[float]]) -> np.ndarray:
    """Min %rank across alleles, per peptide. Pre-filter to 9-25mers so the runner returns aligned arrays."""
    peps = [p for p in peps if 9 <= len(p) <= 25 and p.isalpha()]
    if not peps:
        return np.array([])
    cols = []
    for a in alleles:
        r = runner(peps, a)
        if len(r) == len(peps):
            cols.append(r)
        else:
            sys.stderr.write(f"[{a}] length mismatch ({len(r)} vs {len(peps)}), skipped\n")
    if not cols:
        return np.array([])
    return np.nanmin(np.vstack(cols), axis=0)


def main() -> None:
    frames = []
    for f in glob.glob(f"{EXT}/predictions/*_predictions.csv"):
        d = pd.read_csv(f, usecols=lambda c: c in ("score", "beam_rank", "peptide_prediction_detokenized_unmodified"))
        d["titration"] = os.path.basename(f).split("_titration")[0].split("_")[-1]  # 1e6/1e7/2e7/4e7
        frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    if "beam_rank" in p:
        p = p[p["beam_rank"] == 0]
    p["pep"] = p["peptide_prediction_detokenized_unmodified"].astype(str).str.upper().str.replace("I", "L")
    p["score"] = pd.to_numeric(p["score"], errors="coerce")
    p = p.dropna(subset=["score"])

    thr = p["score"].quantile(CONF_Q)
    conf = p[(p["score"] >= thr) & p["pep"].str.len().between(9, 25) & p["pep"].str.isalpha()]
    uniq = conf.sort_values("score", ascending=False)["pep"].drop_duplicates().tolist()[:CAP]
    decoy = bv.shuffle_decoy(uniq, seed=12345)
    print(f"pooled predictions={len(p)}  confident(9-25mer)={len(conf)}  unique scored={len(uniq)}", flush=True)

    rows = []
    for tool, alleles, runner in [("mixmhc2pred", MIX_ALLELES, bv.run_mix), ("netmhciipan", NMII_ALLELES, bv.run_nmii)]:
        cb = bv.binder_fracs(best_rank(uniq, alleles, runner))
        db = bv.binder_fracs(best_rank(decoy, alleles, runner))
        rows.append(
            {
                "tool": tool,
                "n_scored": cb["n"],
                "confident_binder_le2": cb["le2"],
                "confident_binder_le5": cb["le5"],
                "confident_binder_le10": cb["le10"],
                "decoy_binder_le2": db["le2"],
                "decoy_binder_le5": db["le5"],
                "decoy_binder_le10": db["le10"],
            }
        )
        print(
            f"  {tool:12s} confident: le2={cb['le2']} le5={cb['le5']} le10={cb['le10']} "
            f"| decoy: le5={db['le5']} (n={cb['n']})",
            flush=True,
        )

    out = pd.DataFrame(rows)
    out.to_csv(f"{EXT}/timstof_binder_summary.csv", index=False)
    print(f"\nsummary -> {EXT}/timstof_binder_summary.csv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
