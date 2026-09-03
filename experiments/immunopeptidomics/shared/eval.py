"""Join AlphaNovo de novo predictions to Spectrum Mill ground truth and compute HLA-II metrics.

De novo predictions are matched to the search-engine peptide IDs by (rawbase, scan). Metrics:
peptide-level exact match (I/L-merged), AA-level recall (edit-distance), precision-coverage AUC,
de-novo-vs-search peptide recovery, broken down per sample and per length bin.
"""

import glob
import os

import numpy as np
import pandas as pd


def il(s: str) -> str:
    return str(s).upper().replace("I", "L")


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return max(m, n)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[n]


def aa_recall(pred: str, gt: str) -> float:
    """Fraction of ground-truth residues recovered = 1 - editdist/len(gt) (floored at 0)."""
    if not gt:
        return 0.0
    return max(0.0, 1.0 - edit_distance(il(pred), il(gt)) / len(gt))


def load_predictions(pred_dir: str) -> pd.DataFrame:
    frames = []
    for f in glob.glob(os.path.join(pred_dir, "*_predictions.csv")):
        d = pd.read_csv(f)
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no *_predictions.csv under {pred_dir}")
    return pd.concat(frames, ignore_index=True)


def precision_coverage_auc(matched: pd.DataFrame) -> float:
    """Sort by score desc; sweep threshold; AUC of exact-match-precision vs coverage."""
    if matched.empty:
        return float("nan")
    d = matched.sort_values("score", ascending=False).reset_index(drop=True)
    cum_correct = d["exact"].cumsum().to_numpy()
    n = np.arange(1, len(d) + 1)
    precision = cum_correct / n
    coverage = n / len(d)
    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapz(precision, coverage))


def evaluate(pred_dir: str, gt_parquet: str, out_prefix: str) -> pd.DataFrame:
    gt = pd.read_parquet(gt_parquet)
    gt["pep_il"] = gt["peptide_unmod"].map(il)
    gt_pepset = set(gt["pep_il"])

    preds = load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    preds["pep_il"] = preds[pep_col].map(il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]

    # de-novo-vs-search peptide recovery (set overlap, all predictions)
    pred_pepset = set(preds.loc[preds[pep_col].astype(str).str.len() > 0, "pep_il"])
    recovery = len(pred_pepset & gt_pepset) / max(1, len(gt_pepset))
    novel = len(pred_pepset - gt_pepset)

    # Labeled join by (rawbase, scan). Stratification is per sample, not per allele: a sample's
    # genotype is `;`-joined across loci (`hla` for class I, `dr` for class II), so a PSM has no one
    # allele, and exploding the genotype would score the same PSM once per allele it might have come
    # from. The class I and class II ground truths carry different genotype columns and neither
    # carries `allele`, so `sample` is also the only stratum both classes share.
    m = preds.merge(
        gt[["rawbase", "scan", "pep_il", "sample", "nAA"]],
        on=["rawbase", "scan"],
        how="inner",
        suffixes=("_pred", "_gt"),
    )
    m["exact"] = m["pep_il_pred"] == m["pep_il_gt"]
    m["aa_recall"] = [aa_recall(p, g) for p, g in zip(m["pep_il_pred"], m["pep_il_gt"], strict=False)]

    def summarize(df: pd.DataFrame) -> dict:
        return {
            "n_labeled": len(df),
            "peptide_exact_recall": round(df["exact"].mean(), 4) if len(df) else float("nan"),
            "aa_recall": round(df["aa_recall"].mean(), 4) if len(df) else float("nan"),
            "prec_coverage_auc": round(precision_coverage_auc(df), 4),
        }

    overall = summarize(m)
    overall.update(
        {
            "denovo_search_recovery": round(recovery, 4),
            "novel_peptides": novel,
            "n_predictions": len(preds),
            "gt_peptides": len(gt_pepset),
        }
    )

    per_sample = m.groupby("sample").apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    m["len_bin"] = pd.cut(
        m["nAA"], [0, 12, 15, 18, 21, 25, 100], labels=["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]
    )
    per_len = (
        m.groupby("len_bin", observed=True).apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    )

    pd.DataFrame([overall]).to_csv(f"{out_prefix}_overall.csv", index=False)
    per_sample.to_csv(f"{out_prefix}_per_sample.csv", index=False)
    per_len.to_csv(f"{out_prefix}_per_length.csv", index=False)
    print("OVERALL:", overall)
    print("\nPER LENGTH:\n", per_len.to_string(index=False))
    print("\nPER SAMPLE (head):\n", per_sample.head(10).to_string(index=False))
    return m


def _demo() -> None:
    assert edit_distance("PEPTIDE", "PEPTIDE") == 0
    assert edit_distance("PEPTIDE", "PEPTIDA") == 1
    assert abs(aa_recall("PEPTLDE", "PEPTIDE") - 1.0) < 1e-9  # I/L merged
    assert abs(aa_recall("ABCDE", "ABXDE") - 0.8) < 1e-9
    print("eval demo OK")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        _demo()
    else:
        evaluate(sys.argv[1], sys.argv[2], sys.argv[3])
