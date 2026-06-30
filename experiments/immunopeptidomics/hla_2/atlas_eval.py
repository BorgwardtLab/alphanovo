"""HLA Ligand Atlas evaluation: de-novo-vs-atlas peptide recovery + per-donor DR-best-rank binder.

The Atlas gives peptide-level identifications (no per-spectrum scans), so there is no exact-match recall.
Instead: (1) recovery = fraction of a donor's atlas HLA-II peptides recovered by de novo; (2) binder
validation of confident de-novo-novel peptides (not in the atlas) against the donor's DR alleles, vs the
atlas reference and a decoy, with both MixMHC2pred and NetMHCIIpan. Multi-allelic ⇒ best (min) %rank.
"""

from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import binder_validation as bv


def il(s: str) -> str:
    return str(s).upper().replace("I", "L")


def norm(a: str) -> str:
    return a.replace("*", "_").replace(":", "")


def best_rank(peps: list[str], tags: list[str], pred: str) -> np.ndarray:
    peps = [p for p in peps if 9 <= len(p) <= 25 and p.isalpha()]
    if not peps:
        return np.array([])
    mins = np.full(len(peps), np.inf)
    ran = False
    for t in tags:
        al = bv.to_mix_allele(t) if pred == "mix" else bv.to_nmii_allele(t)
        if not al:
            continue
        r = bv.run_mix(peps, al) if pred == "mix" else bv.run_nmii(peps, al)
        if len(r) == len(peps):
            mins = np.minimum(mins, np.nan_to_num(r, nan=np.inf))
            ran = True
    return mins if ran else np.array([])


def main() -> None:
    pred_dir, atlas_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    pep = pd.read_csv(f"{atlas_dir}/peptides.tsv.gz", sep="\t")
    sh = pd.read_csv(f"{atlas_dir}/sample_hits.tsv.gz", sep="\t")
    don = pd.read_csv(f"{atlas_dir}/donors.tsv.gz", sep="\t")
    sh2 = sh[sh["hla_class"] == "HLA-II"].merge(pep, on="peptide_sequence_id")
    sh2["pep_il"] = sh2["peptide_sequence"].map(il)
    donor_dr = {d: [norm(a) for a in g if "DRB1" in a] for d, g in don.groupby("donor")["hla_allele"]}
    donor_peps = {d: set(g["pep_il"]) for d, g in sh2.groupby("donor")}

    frames = []
    for f in glob.glob(f"{pred_dir}/*_predictions.csv"):
        d = pd.read_csv(f, usecols=lambda c: c in ("score", "beam_rank", "peptide_prediction_detokenized_unmodified"))
        m = re.search(r"AUT01-DN\d+", os.path.basename(f))
        d["donor"] = m.group(0) if m else None
        frames.append(d)
    preds = pd.concat(frames, ignore_index=True)
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds["pep_il"] = preds["peptide_prediction_detokenized_unmodified"].map(il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")

    rows = []
    for donor in sorted(donor_peps):
        dr = donor_dr.get(donor, [])
        p = preds[preds["donor"] == donor]
        if not dr or not len(p):
            continue
        atlas = donor_peps[donor]
        thr = p["score"].quantile(0.75)
        recovery = len(set(p["pep_il"]) & atlas) / max(1, len(atlas))
        novel = p[(~p["pep_il"].isin(atlas)) & (p["score"] >= thr)]["pep_il"].unique().tolist()
        decoy = bv.shuffle_decoy(list(atlas)[:3000], seed=abs(hash(donor)) % (2**31))
        row = {
            "donor": donor,
            "dr": ";".join(dr),
            "atlas_peps": len(atlas),
            "recovery": round(recovery, 3),
            "n_novel": len(novel),
        }
        for pred in ("mix", "nmii"):
            for name, peps in (("atlas", list(atlas)[:5000]), ("novel", novel[:5000]), ("decoy", decoy)):
                row[f"{pred}_{name}_le5"] = bv.binder_fracs(best_rank(peps, dr, pred))["le5"]
        rows.append(row)
        print(
            f"{donor:14s} recovery={row['recovery']} novelBind mix={row['mix_novel_le5']} "
            f"nmii={row['nmii_novel_le5']} decoy={row['mix_decoy_le5']} (n_novel={row['n_novel']})",
            flush=True,
        )
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    if len(res):
        print(
            f"\nWEIGHTED: recovery={res['recovery'].mean():.3f} "
            f"mixNovel={res['mix_novel_le5'].mean():.3f} "
            f"nmiiNovel={res['nmii_novel_le5'].mean():.3f} "
            f"decoy={res['mix_decoy_le5'].mean():.3f}"
        )


if __name__ == "__main__":
    main()
