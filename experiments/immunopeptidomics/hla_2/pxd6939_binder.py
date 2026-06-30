"""Multi-allelic (DR best-rank) binder validation for PXD006939-II.

Each sample has 1-2 DRB1 alleles. A peptide is scored against ALL of the sample's DR alleles with both
MixMHC2pred-2.0 and NetMHCIIpan-4.3; the binder %rank is the BEST (min) across alleles. Compares GT (search),
de-novo-novel-confident, and a shuffled decoy per sample.
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import binder_validation as bv


def norm_allele(a: str) -> str:
    return a.replace("*", "_").replace(":", "")  # DRB1*04:04 -> DRB1_0404


def best_rank(peps: list[str], allele_tags: list[str], predictor: str) -> np.ndarray:
    """Min %rank across the sample's alleles. predictor in {'mix','nmii'}."""
    peps = [p for p in peps if 9 <= len(p) <= 25 and p.isalpha()]
    if not peps:
        return np.array([])
    mins = np.full(len(peps), np.inf)
    ran = False
    for tag in allele_tags:
        al = bv.to_mix_allele(tag) if predictor == "mix" else bv.to_nmii_allele(tag)
        if not al:
            continue
        r = bv.run_mix(peps, al) if predictor == "mix" else bv.run_nmii(peps, al)
        if len(r) == len(peps):
            mins = np.minimum(mins, np.nan_to_num(r, nan=np.inf))
            ran = True
    return mins if ran else np.array([])


def main() -> None:
    gt_path, pred_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    gt = pd.read_parquet(gt_path)
    gt["pep_il"] = gt["peptide_unmod"].str.upper().str.replace("I", "L")
    raw2samp = gt.drop_duplicates("rawbase").set_index("rawbase")["sample"].to_dict()
    samp_dr = {
        s: [norm_allele(a) for a in d.split(";") if a]
        for s, d in gt.drop_duplicates("sample")[["sample", "dr"]].to_numpy()
    }

    frames = []
    for f in glob.glob(f"{pred_dir}/*_predictions.csv"):
        d = pd.read_csv(
            f, usecols=lambda c: c in ("spec_idx", "score", "beam_rank", "peptide_prediction_detokenized_unmodified")
        )
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(d)
    preds = pd.concat(frames, ignore_index=True)
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds["sample"] = preds["rawbase"].map(raw2samp)
    preds["pep_il"] = preds["peptide_prediction_detokenized_unmodified"].astype(str).str.upper().str.replace("I", "L")
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")

    rows = []
    for s in sorted(gt["sample"].dropna().unique()):
        alleles = samp_dr.get(s, [])
        if not alleles:
            continue
        gt_peps = gt.loc[gt["sample"] == s, "pep_il"].unique().tolist()
        gtset = set(gt_peps)
        p = preds[preds["sample"] == s]
        novel = []
        if len(p):
            thr = p["score"].quantile(0.75)
            novel = p[(~p["pep_il"].isin(gtset)) & (p["score"] >= thr)]["pep_il"].unique().tolist()
        decoy = bv.shuffle_decoy(gt_peps[:3000], seed=abs(hash(s)) % (2**31))
        row = {"sample": s, "dr": ";".join(alleles), "n_gt": len(gt_peps), "n_novel": len(novel)}
        for pred in ("mix", "nmii"):
            for name, peps in (("GT", gt_peps[:5000]), ("DNnovel", novel[:5000]), ("decoy", decoy)):
                fr = bv.binder_fracs(best_rank(peps, alleles, pred))
                row[f"{pred}_{name}_le5"] = fr["le5"]
        rows.append(row)
        print(
            f"{s:10s} mixGT={row['mix_GT_le5']} mixNovel={row['mix_DNnovel_le5']} mixDecoy={row['mix_decoy_le5']} | "
            f"nmiiNovel={row['nmii_DNnovel_le5']} nmiiDecoy={row['nmii_decoy_le5']}",
            flush=True,
        )
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    if len(res):
        print("\n=== WEIGHTED MEANS (le5) ===")
        for c in ["mix_GT_le5", "mix_DNnovel_le5", "mix_decoy_le5", "nmii_DNnovel_le5", "nmii_decoy_le5"]:
            print(f"  {c}: {res[c].mean():.3f}")


if __name__ == "__main__":
    main()
