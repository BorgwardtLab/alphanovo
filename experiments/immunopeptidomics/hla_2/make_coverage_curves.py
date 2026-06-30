"""Recall-vs-coverage curves (AA-level and peptide-level) for the scan-truth HLA-II datasets.

Sort predictions by confidence, sweep the threshold; coverage = fraction of labeled spectra retained
(top-k by score), recall = cumulative fraction of all labeled spectra correctly recovered. Rises to the
overall recall at coverage=1; steep early rise ⇒ confidence is informative. Two standalone panels.
"""

from __future__ import annotations

import glob
import os
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
import eval as ev

try:
    from rapidfuzz.distance import Levenshtein

    def editd(a: str, b: str) -> int:
        return Levenshtein.distance(a, b)
except ImportError:
    editd = ev.edit_distance

BASE = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/benchmark"
DATASETS = [
    ("CAPTAn", "monoallelic_bench/predictions/captan", "monoallelic_bench/captan_gt.parquet"),
    ("PXD006939", "pxd6939_bench/predictions", "pxd6939_bench/pxd6939_gt.parquet"),
    ("Abelin", "abelin_bench/predictions", "abelin_bench/abelin_gt.parquet"),
    ("Phulphagar timsTOF", "timstof_bench/predictions", "timstof_bench/timstof_gt.parquet"),
]


def curve(pred_dir: str, gt_parquet: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    gtp = f"{BASE}/{gt_parquet}"
    if not os.path.exists(gtp) or not glob.glob(f"{BASE}/{pred_dir}/*_predictions.csv"):
        return None
    gt = pd.read_parquet(gtp)
    gt["gt"] = gt["peptide_unmod"].map(ev.il)
    gt = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "gt"]]
    preds = ev.load_predictions(f"{BASE}/{pred_dir}")
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds["pred"] = preds[pep_col].map(ev.il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    m = preds.merge(gt, on=["rawbase", "scan"]).dropna(subset=["score"])
    if not len(m):
        return None
    m["exact"] = (m["pred"] == m["gt"]).astype(float)
    m["aa"] = [max(0.0, 1.0 - editd(p, g) / max(1, len(g))) for p, g in zip(m["pred"], m["gt"], strict=False)]
    m = m.sort_values("score", ascending=False).reset_index(drop=True)
    n = len(m)
    cov = np.arange(1, n + 1) / n
    pep = np.cumsum(m["exact"].to_numpy()) / n
    aa = np.cumsum(m["aa"].to_numpy()) / n
    idx = np.linspace(0, n - 1, min(n, 500)).astype(int)  # subsample for plotting
    return cov[idx], pep[idx], aa[idx], n


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    curves = {}
    for label, pd_dir, gtp in DATASETS:
        c = curve(pd_dir, gtp)
        if c:
            curves[label] = c
            print(f"{label}: n={c[3]} | overall pep={c[1][-1]:.3f} aa={c[2][-1]:.3f}")
    for ylab, j, fname, title in [
        ("peptide recall", 1, "panel_peptide_recall_vs_coverage", "Peptide recall vs coverage"),
        ("AA recall", 2, "panel_aa_recall_vs_coverage", "AA recall vs coverage"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        for label, c in curves.items():
            ax.plot(c[0], c[j], label=label, lw=2)
        ax.set_xlabel("coverage (fraction of labeled spectra, by confidence)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{OUTDIR}/{fname}.png", dpi=200, bbox_inches="tight")
        fig.savefig(f"{OUTDIR}/{fname}.pdf", bbox_inches="tight")
        plt.close(fig)
        print("  saved", fname)


if __name__ == "__main__":
    main()
