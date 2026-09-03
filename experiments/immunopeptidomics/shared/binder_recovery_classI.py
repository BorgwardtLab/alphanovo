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

from experiments.immunopeptidomics.shared.atomic_io import write_csv_atomic
from experiments.immunopeptidomics.shared.campaign import models_with_predictions, pred_dir

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binder_classI import best_rank

DATASET = "hla1_pxd6939"
IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT = f"{BENCH}/pxd6939_hla1_gt.parquet"
PRED_COL = "peptide_prediction_detokenized_unmodified"


def available_models() -> list[str]:
    """Models with PXD006939 HLA-I predictions on disk, canonically ordered.

    Deriving from disk is what stops a literal five-model list -- the one in
    ``hla_1/finalize_pxd6939_hla1.sbatch`` -- from silently excluding InstaNovo, AdaNovo, ContraNovo,
    RefineNovo, pi-HelixNovo and pi-HelixNovo 2 from the figure's %bind column. Going through the
    benchmark registry is also what keeps the ``predictions_*_unid`` / ``_unsearched`` variant dirs out.
    """
    return models_with_predictions(DATASET)


def sample_of(rawbase: str) -> str | None:
    m = re.search(r"HLApI_([A-Za-z0-9-]+?)(?:spike)?_\d", rawbase)
    return m.group(1) if m else None


def to_nm(allele: str) -> str:
    """A*02:01 -> HLA-A02:01 (NetMHCpan-4.2 allele string)."""
    return "HLA-" + allele.replace("*", "")


def main() -> None:
    if sys.argv[1:2] == ["--models"]:  # lets the sbatch size its array from the data, not a literal
        print("\n".join(available_models()))
        return
    model, out = sys.argv[1], sys.argv[2]
    gt = pd.read_parquet(GT)[["rawbase", "scan", "sample", "hla"]].drop_duplicates(["rawbase", "scan"])
    samp_hla = {s: [to_nm(a) for a in str(g["hla"].iloc[0]).split(";") if a] for s, g in gt.groupby("sample")}

    frames = []
    for f in glob.glob(f"{pred_dir(DATASET, model)}/*_predictions.csv"):
        d = pd.read_csv(f, usecols=lambda c: c in (PRED_COL, "spec_idx"))
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(d.rename(columns={PRED_COL: "pep", "spec_idx": "scan"}))
    if not frames:
        raise RuntimeError(f"no prediction CSVs found for {model}")
    pred = pd.concat(frames, ignore_index=True)
    labeled = gt.merge(pred, on=["rawbase", "scan"], how="inner")  # predictions on GT-labeled spectra

    rows = []
    for s, g in labeled.groupby("sample"):
        peps = sorted({p for p in g["pep"].dropna().astype(str) if 8 <= len(p) <= 14 and p.isalpha()})
        if not peps or s not in samp_hla:
            continue
        ranks = best_rank(peps, samp_hla[s])
        if len(ranks) != len(peps):
            raise RuntimeError(f"NetMHCpan returned {len(ranks)} ranks for {len(peps)} {s} peptides")
        r = ranks[np.isfinite(ranks)]
        if not len(r):
            raise RuntimeError(f"NetMHCpan returned no finite ranks for sample {s}")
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
    if df.empty:
        raise RuntimeError(f"{model} has no scoreable predictions on GT-labeled spectra")
    w = df["n_scored"].to_numpy(dtype=float)
    if not w.sum():
        raise RuntimeError(f"NetMHCpan returned no scored peptides for {model}")
    overall = float(np.average(df["frac_bind"], weights=w))
    write_csv_atomic(df, out)
    print(f"{model}: overall %bind={overall * 100:.1f}% over {int(w.sum())} scored peptides -> {out}", flush=True)


if __name__ == "__main__":
    main()
