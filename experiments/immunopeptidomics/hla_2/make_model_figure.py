"""Multi-model HLA-II benchmark panels: AlphaNovo vs InstaNovo vs InstaNovo+ vs Casanovo.

Reads the per-(dataset, model) eval outputs written by finalize.sbatch (eval_model.py) under
external_bench/<dataset>/: {model}_overall.csv, _per_length.csv, _curve.csv. Produces distinct
standalone panels (matplotlib default theme — data figure, not restyled). Regeneratable: plots
whatever datasets/models exist so far.
"""

from __future__ import annotations

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

EXT = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench"
OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/benchmark"

DATASETS = [("captan", "CAPTAn"), ("pxd6939", "PXD006939"), ("abelin", "Abelin")]
MODELS = [
    ("alphanovo", "AlphaNovo", "#1f77b4"),
    ("instanovoplus", "InstaNovo+", "#2ca02c"),
    ("instanovo", "InstaNovo", "#ff7f0e"),
    ("casanovo", "Casanovo", "#d62728"),
    ("modanovo", "Modanovo", "#9467bd"),
    ("primenovo", "π-PrimeNovo", "#17becf"),
    ("rnova", "RNovA", "#8c564b"),  # PXD006939 only (FDR-filtered, heavy pipeline)
]


def overall(dkey: str, mkey: str) -> pd.Series | None:
    p = f"{EXT}/{dkey}/eval_{mkey}_overall.csv"
    return pd.read_csv(p).iloc[0] if os.path.exists(p) else None


def curve(dkey: str, mkey: str) -> pd.DataFrame | None:
    p = f"{EXT}/{dkey}/eval_{mkey}_curve.csv"
    return pd.read_csv(p) if os.path.exists(p) else None


def binder(dkey: str, mkey: str) -> dict[str, float] | None:
    p = f"{EXT}/{dkey}/binder_{mkey}.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)

    def col(*names: str) -> float:
        for n in names:
            if n in d:
                v = pd.to_numeric(d[n], errors="coerce").dropna()
                if len(v):
                    return float(v.mean())
        return np.nan

    return {
        "novel": col("DNnovel_le5", "mix_DNnovel_le5"),
        "decoy": col("decoy_le5", "mix_decoy_le5"),
        "gt": col("GT_le5", "mix_GT_le5"),
    }


def save(fig: Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


def bar_panel(metric: str, ylabel: str, title: str, fname: str) -> None:
    x = np.arange(len(DATASETS))
    w = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    drew = False
    for j, (mkey, mlabel, color) in enumerate(MODELS):
        vals = []
        for dkey, _ in DATASETS:
            o = overall(dkey, mkey)
            vals.append(o[metric] if o is not None and metric in o else np.nan)
        if np.all(np.isnan(vals)):
            continue
        drew = True
        ax.bar(x + j * w, vals, w, label=mlabel, color=color)
    if not drew:
        plt.close(fig)
        return
    ax.set_xticks(x + w * (len(MODELS) - 1) / 2)
    ax.set_xticklabels([d[1] for d in DATASETS])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    save(fig, fname)


def coverage_panel(ycol: str, ylabel: str, title: str, fname: str) -> None:
    avail = [(dk, dl) for dk, dl in DATASETS if any(curve(dk, m[0]) is not None for m in MODELS)]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(4.6 * len(avail), 4.2), squeeze=False)
    for ax, (dkey, dlabel) in zip(axes[0], avail, strict=False):
        for mkey, mlabel, color in MODELS:
            c = curve(dkey, mkey)
            if c is not None:
                ax.plot(c["coverage"], c[ycol], label=mlabel, color=color, lw=1.8)
        ax.set_title(dlabel, fontsize=10)
        ax.set_xlabel("coverage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    axes[0][0].legend(fontsize=8, loc="upper left")
    fig.suptitle(title, fontweight="bold")
    save(fig, fname)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    bar_panel(
        "peptide_exact_recall", "peptide exact recall", "Peptide exact recall by model", "panel_model_peptide_recall"
    )
    bar_panel("aa_recall", "AA recall", "AA recall by model", "panel_model_aa_recall")
    bar_panel("coverage", "coverage (fraction predicted)", "Prediction coverage by model", "panel_model_coverage")
    coverage_panel("pep_recall", "peptide recall", "Peptide recall vs coverage", "panel_model_coverage_peptide")
    coverage_panel("aa_recall", "AA recall", "AA recall vs coverage", "panel_model_coverage_aa")

    # Binder validation: fraction of each model's confident-NOVEL predictions that are HLA binders
    # (MixMHC2pred %rank<=5), vs a shuffled-decoy reference. NOTE: a low-accuracy model's "novel" set
    # is dominated by wrong-but-motif-following sequences, which inflates this metric -- read it
    # alongside accuracy, not on its own.
    x = np.arange(len(DATASETS))
    w = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    drew = False
    for j, (mkey, mlabel, color) in enumerate(MODELS):
        vals = [(_b["novel"] if (_b := binder(dk, mkey)) else np.nan) for dk, _ in DATASETS]
        if np.all(np.isnan(vals)):
            continue
        drew = True
        ax.bar(x + j * w, vals, w, label=mlabel, color=color)
    if drew:
        decoys = [b["decoy"] for dk, _ in DATASETS if (b := binder(dk, "alphanovo"))]
        dref = float(np.nanmean(decoys)) if decoys else 0.05
        ax.axhline(dref, ls="--", color="gray", lw=1, label=f"decoy (~{dref:.2f})")
        ax.set_xticks(x + w * (len(MODELS) - 1) / 2)
        ax.set_xticklabels([d[1] for d in DATASETS])
        ax.set_ylabel("novel-prediction binder fraction (%rank ≤ 5)")
        ax.set_title("Binder validation of confident novel predictions", fontweight="bold")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(axis="y", alpha=0.3)
        save(fig, "panel_model_binder")
    else:
        plt.close(fig)

    rows = []
    for dkey, dlabel in DATASETS:
        for mkey, mlabel, _ in MODELS:
            o = overall(dkey, mkey)
            if o is not None:
                rows.append({"dataset": dlabel, "model": mlabel, **o.to_dict()})
    if rows:
        summ = pd.DataFrame(rows)
        summ.to_csv(f"{OUTDIR}/model_benchmark_summary.csv", index=False)
        print(
            summ[["dataset", "model", "coverage", "peptide_exact_recall", "aa_recall", "prec_coverage_auc"]].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
