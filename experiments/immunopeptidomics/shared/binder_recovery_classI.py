"""Per-model class-I binder recovery for PXD006939 HLA-I (the class-I analog of hla_2/binder_recovery.py).

For one model, the fraction of its unique predictions ON GT-LABELED SPECTRA that NetMHCpan-4.2 calls
binders (best %Rank_EL <= 2 over the sample's HLA-A/B/C alleles). Restricting to GT-labeled spectra keeps
models comparable (same spectra as recall). Usage: binder_recovery_classI.py <model> <out.csv>
"""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binder_classI import best_rank

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT = f"{BENCH}/pxd6939_hla1_gt.parquet"
PRED_COL = "peptide_prediction_detokenized_unmodified"


def pred_dir(model: str) -> str:
    return f"{BENCH}/predictions" if model == "alphanovo" else f"{BENCH}/predictions_{model}"


def sample_of(rawbase: str) -> str | None:
    m = re.search(r"HLApI_([A-Za-z0-9-]+?)(?:spike)?_\d", rawbase)
    return m.group(1) if m else None


def to_nm(allele: str) -> str:
    """A*02:01 -> HLA-A02:01 (NetMHCpan-4.2 allele string)."""
    return "HLA-" + allele.replace("*", "")


def main() -> None:
    model, out = sys.argv[1], sys.argv[2]
    gt = pd.read_parquet(GT)[["rawbase", "scan", "sample", "hla"]].drop_duplicates(["rawbase", "scan"])
    samp_hla = {s: [to_nm(a) for a in str(g["hla"].iloc[0]).split(";") if a] for s, g in gt.groupby("sample")}

    frames = []
    for f in glob.glob(f"{pred_dir(model)}/*_predictions.csv"):
        d = pd.read_csv(f, usecols=lambda c: c in (PRED_COL, "spec_idx"))
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(d.rename(columns={PRED_COL: "pep", "spec_idx": "scan"}))
    pred = pd.concat(frames, ignore_index=True)
    labeled = gt.merge(pred, on=["rawbase", "scan"], how="inner")  # predictions on GT-labeled spectra

    rows = []
    for s, g in labeled.groupby("sample"):
        peps = sorted({p for p in g["pep"].dropna().astype(str) if 8 <= len(p) <= 14 and p.isalpha()})
        if not peps or s not in samp_hla:
            continue
        ranks = best_rank(peps, samp_hla[s])
        r = ranks[~np.isnan(ranks)]
        n_bind = int((r <= 2.0).sum())
        rows.append(
            {
                "model": model,
                "sample": s,
                "hla": ";".join(samp_hla[s]),
                "n_unique": len(peps),
                "n_scored": len(r),
                "n_bind": n_bind,
                "frac_bind": n_bind / len(r) if len(r) else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    w = df["n_scored"].to_numpy(dtype=float)
    overall = float(np.average(df["frac_bind"], weights=w)) if w.sum() else float("nan")
    print(f"{model}: overall %bind={overall * 100:.1f}% over {int(w.sum())} scored peptides -> {out}", flush=True)


if __name__ == "__main__":
    main()
