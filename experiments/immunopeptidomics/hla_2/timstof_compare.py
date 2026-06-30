"""timsTOF A375 HLA-II multi-model comparison (no ground truth).

Same idea as the A375 HLA-I comparison, but HLA class II: no search GT, so models are ranked by
(1) how many confident predictions they make, (2) what fraction are A375 HLA-II binders (best %rank
over A375's DR/DQ haplotypes via MixMHC2pred + NetMHCIIpan) vs a shuffled decoy, (3) confident-set
diversity, (4) agreement with AlphaNovo. A375 HLA-II genotype from Cellosaurus CVCL_0132.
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
MODELS = ["alphanovo", "casanovo", "instanovo", "instanovoplus", "modanovo", "primenovo"]
MIX_ALLELES = ["DRB1_04_05", "DRB1_07_01", "DQA1_03_02__DQB1_03_02", "DQA1_02_01__DQB1_02_02"]
NMII_ALLELES = ["DRB1_0405", "DRB1_0701", "HLA-DQA10302-DQB10302", "HLA-DQA10201-DQB10202"]
CONF_Q = 0.75
CAP = 4000


def best_rank(peps: list[str], alleles: list[str], runner: Callable[[list[str], str], list[float]]) -> np.ndarray:
    peps = [p for p in peps if 9 <= len(p) <= 25 and p.isalpha()]
    if not peps:
        return np.array([])
    cols = [r for a in alleles if len(r := runner(peps, a)) == len(peps)]
    return np.nanmin(np.vstack(cols), axis=0) if cols else np.array([])


def load(model: str) -> pd.DataFrame | None:
    d = f"{EXT}/predictions/{model}"
    fs = glob.glob(f"{d}/*_predictions.csv")
    if not fs:
        return None
    frames = []
    for f in fs:
        x = pd.read_csv(
            f, usecols=lambda c: c in ("spec_idx", "score", "beam_rank", "peptide_prediction_detokenized_unmodified")
        )
        x["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(x)
    p = pd.concat(frames, ignore_index=True)
    if "beam_rank" in p:
        p = p[p["beam_rank"] == 0]
    p["pep"] = p["peptide_prediction_detokenized_unmodified"].astype(str).str.upper().str.replace("I", "L")
    p["score"] = pd.to_numeric(p["score"], errors="coerce")
    return p.dropna(subset=["spec_idx", "score"]).drop_duplicates(["rawbase", "spec_idx"])


def main() -> None:
    preds = {m: load(m) for m in MODELS}
    preds = {m: p for m, p in preds.items() if p is not None and len(p)}
    rows = []
    for m, p in preds.items():
        hlaii = p[p["pep"].str.len().between(9, 25) & p["pep"].str.isalpha()]
        thr = p["score"].quantile(CONF_Q)
        conf = p[(p["score"] >= thr) & p["pep"].str.len().between(9, 25) & p["pep"].str.isalpha()]
        uniq = conf.sort_values("score", ascending=False)["pep"].drop_duplicates().tolist()[:CAP]
        decoy = bv.shuffle_decoy(uniq, seed=abs(hash(m)) % (2**31))
        mb = bv.binder_fracs(best_rank(uniq, MIX_ALLELES, bv.run_mix))
        nb = bv.binder_fracs(best_rank(uniq, NMII_ALLELES, bv.run_nmii))
        md = bv.binder_fracs(best_rank(decoy, MIX_ALLELES, bv.run_mix))
        nd = bv.binder_fracs(best_rank(decoy, NMII_ALLELES, bv.run_nmii))
        rows.append(
            {
                "model": m,
                "n_pred": len(p),
                "n_9_25mer": len(hlaii),
                "frac_9_25": round(len(hlaii) / max(1, len(p)), 3),
                "n_uniq_conf": conf["pep"].nunique(),
                "n_scored": mb["n"],
                "mix_binder_le5": mb["le5"],
                "mix_decoy_le5": md["le5"],
                "nmii_binder_le5": nb["le5"],
                "nmii_decoy_le5": nd["le5"],
            }
        )
        print(
            f"  {m:14s} n_pred={len(p):8d} 9-25mer={len(hlaii):8d} uniq_conf={conf['pep'].nunique():7d} | "
            f"mix binder5={mb['le5']} (decoy {md['le5']}) | nmii binder5={nb['le5']} (decoy {nd['le5']})",
            flush=True,
        )

    summ = pd.DataFrame(rows)
    summ.to_csv(f"{EXT}/timstof_model_comparison.csv", index=False)

    wide = None
    for m, p in preds.items():
        s = p[["rawbase", "spec_idx", "pep"]].rename(columns={"pep": m})
        wide = s if wide is None else wide.merge(s, on=["rawbase", "spec_idx"], how="outer")
    if wide is not None and "alphanovo" in wide:
        ag = []
        for m in preds:
            if m == "alphanovo":
                continue
            both = wide.dropna(subset=["alphanovo", m])
            agree = (both["alphanovo"] == both[m]).mean() if len(both) else float("nan")
            ag.append({"model": m, "n_shared": len(both), "agreement_with_alphanovo": round(agree, 3)})
        pd.DataFrame(ag).to_csv(f"{EXT}/timstof_agreement.csv", index=False)

    print(f"\nsummary -> {EXT}/timstof_model_comparison.csv")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
