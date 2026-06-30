"""Fair de-novo eval for any model (AlphaNovo / Casanovo / InstaNovo / InstaNovo+) on labeled HLA-II spectra.

LEFT-joins every labeled GT spectrum to the model's predictions: a spectrum the model skipped (e.g.
Casanovo's min-peaks filter) counts as a miss, not an exclusion, and sorts to the bottom of the coverage
curve. Run identically for every model so peptide/AA recall denominators are the same labeled set.
Outputs ``{prefix}_overall.csv`` / ``_per_allele.csv`` / ``_per_length.csv`` (same schema as eval.py).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import eval as ev


def _auc(d: pd.DataFrame) -> float:
    if d.empty:
        return float("nan")
    d = d.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    cum = d["exact"].to_numpy().cumsum()
    n = np.arange(1, len(d) + 1)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # noqa: NPY201
    return float(trapz(cum / n, n / len(d)))


def summarize(df: pd.DataFrame) -> dict:
    return {
        "n_labeled": len(df),
        "n_predicted": int((df["pep_pred"] != "").sum()),
        "coverage": round((df["pep_pred"] != "").mean(), 4) if len(df) else float("nan"),
        "peptide_exact_recall": round(df["exact"].mean(), 4) if len(df) else float("nan"),
        "aa_recall": round(df["aa_recall"].mean(), 4) if len(df) else float("nan"),
        "prec_coverage_auc": round(_auc(df), 4),
    }


def evaluate_model(pred_dir: str, gt_parquet: str, out_prefix: str) -> pd.DataFrame:
    gt = pd.read_parquet(gt_parquet)
    gt["pep_gt"] = gt["peptide_unmod"].map(ev.il)
    gt_pepset = set(gt["pep_gt"])
    # multi-allelic GT (PXD006939) has no per-run `allele`; group by `sample` instead.
    if "allele" not in gt.columns:
        gt["allele"] = gt["sample"].astype(str) if "sample" in gt.columns else "all"
    if "nAA" not in gt.columns:
        gt["nAA"] = gt["pep_gt"].str.len()
    lab = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "pep_gt", "allele", "nAA"]]

    preds = ev.load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    preds["pep_pred"] = preds[pep_col].map(ev.il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds = preds.drop_duplicates(["rawbase", "scan"])

    # Restrict the denominator to runs that were actually processed (have predictions). GT runs without
    # a converted HDF/MGF aren't in any model's input, so counting their scans as misses for everyone
    # deflates the absolute recall (e.g. CAPTAn: 35/234 runs unconverted). All models share the same
    # input MGFs, so this gives an identical denominator across models.
    pred_rawbases = set(preds["rawbase"])
    lab = lab[lab["rawbase"].isin(pred_rawbases)]

    pred_pepset = set(preds.loc[preds["pep_pred"].str.len() > 0, "pep_pred"])
    recovery = len(pred_pepset & gt_pepset) / max(1, len(gt_pepset))

    m = lab.merge(preds[["rawbase", "scan", "pep_pred", "score"]], on=["rawbase", "scan"], how="left")
    m["pep_pred"] = m["pep_pred"].fillna("")
    m["exact"] = m["pep_pred"] == m["pep_gt"]
    m["aa_recall"] = [ev.aa_recall(p, g) for p, g in zip(m["pep_pred"], m["pep_gt"], strict=False)]

    overall = summarize(m)
    overall.update(
        {
            "denovo_search_recovery": round(recovery, 4),
            "novel_peptides": len(pred_pepset - gt_pepset),
            "gt_peptides": len(gt_pepset),
        }
    )
    per_allele = m.groupby("allele").apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    m["len_bin"] = pd.cut(
        m["nAA"], [0, 12, 15, 18, 21, 25, 100], labels=["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]
    )
    per_len = (
        m.groupby("len_bin", observed=True).apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    )

    pd.DataFrame([overall]).to_csv(f"{out_prefix}_overall.csv", index=False)
    per_allele.to_csv(f"{out_prefix}_per_allele.csv", index=False)
    per_len.to_csv(f"{out_prefix}_per_length.csv", index=False)
    _dump_curve(m, f"{out_prefix}_curve.csv")
    print("OVERALL:", overall)
    print("\nPER LENGTH:\n", per_len.to_string(index=False))
    return m


def _dump_curve(m: pd.DataFrame, path: str, n_points: int = 500) -> None:
    """Downsampled cumulative peptide/AA recall vs coverage (sorted by score, misses at bottom)."""
    d = m.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    n = len(d)
    if not n:
        return
    cov = np.arange(1, n + 1) / n
    pep = d["exact"].to_numpy().cumsum() / n
    aa = d["aa_recall"].to_numpy().cumsum() / n
    idx = np.linspace(0, n - 1, min(n, n_points)).astype(int)
    pd.DataFrame({"coverage": cov[idx], "pep_recall": pep[idx], "aa_recall": aa[idx]}).to_csv(path, index=False)


if __name__ == "__main__":
    evaluate_model(sys.argv[1], sys.argv[2], sys.argv[3])
