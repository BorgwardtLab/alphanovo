"""Candidate benchmark figure: de-novo accuracy + dual-predictor binder validation across HLA-II datasets.

Regeneratable — reads whatever per-dataset eval/binder CSVs exist and plots those. Rerun as Abelin / Atlas /
timsTOF finish. Matplotlib default theme (data figure — not restyled).
"""

from __future__ import annotations

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"

# (label, dir, eval_prefix|None, binder_csv, binder colmap, grouping col)
DATASETS = [
    (
        "CAPTAn\nOrbitrap · DQ/DP",
        "monoallelic_bench",
        "captan_eval",
        "binder_both.csv",
        {
            "novel": "DNnovel_le5",
            "decoy": "decoy_le5",
            "gt": "GT_le5",
            "nnovel": "nmii_DNnovel_le5",
            "ndecoy": "nmii_decoy_le5",
        },
        "allele",
    ),
    (
        "PXD006939\nOrbitrap · in-regime",
        "pxd6939_bench",
        "pxd6939_eval",
        "pxd6939_binder.csv",
        {
            "novel": "mix_DNnovel_le5",
            "decoy": "mix_decoy_le5",
            "gt": "mix_GT_le5",
            "nnovel": "nmii_DNnovel_le5",
            "ndecoy": "nmii_decoy_le5",
        },
        "allele",
    ),
    (
        "Abelin\nOrbitrap · DR",
        "abelin_bench",
        "abelin_eval",
        "abelin_binder.csv",
        {
            "novel": "DNnovel_le5",
            "decoy": "decoy_le5",
            "gt": "GT_le5",
            "nnovel": "nmii_DNnovel_le5",
            "ndecoy": "nmii_decoy_le5",
        },
        "allele",
    ),
    (
        "HLA Atlas\nOrbitrap · tissue DR",
        "atlas_bench",
        None,
        "atlas_eval.csv",
        {
            "novel": "mix_novel_le5",
            "decoy": "mix_decoy_le5",
            "gt": "mix_atlas_le5",
            "nnovel": "nmii_novel_le5",
            "ndecoy": "nmii_decoy_le5",
        },
        "donor",
    ),
    (
        "Phulphagar\ntimsTOF · DR",
        "timstof_bench",
        "timstof_eval",
        "timstof_binder.csv",
        {
            "novel": "DNnovel_le5",
            "decoy": "decoy_le5",
            "gt": "GT_le5",
            "nnovel": "nmii_DNnovel_le5",
            "ndecoy": "nmii_decoy_le5",
        },
        "allele",
    ),
]


def load(  # noqa: PLR0913
    label: str,
    d: str,
    prefix: str | None,
    binder_csv: str,
    cm: dict[str, str],
    grp: str,
) -> dict:
    rec = {"label": label}
    ov = f"{BASE}/{d}/{prefix}_overall.csv" if prefix else None
    if ov and os.path.exists(ov):
        o = pd.read_csv(ov).iloc[0]
        rec.update(
            exact=o.get("peptide_exact_recall"),
            aa=o.get("aa_recall"),
            auc=o.get("prec_coverage_auc"),
            recovery=o.get("denovo_search_recovery"),
        )
    pl = f"{BASE}/{d}/{prefix}_per_length.csv" if prefix else None
    rec["perlen"] = pd.read_csv(pl) if pl and os.path.exists(pl) else None
    bf = f"{BASE}/{d}/{binder_csv}"
    if os.path.exists(bf):
        b = pd.read_csv(bf)
        if cm.get("novel", "") in b:
            for k in ("novel", "decoy", "gt", "nnovel", "ndecoy"):
                c = cm.get(k)
                rec[f"b_{k}"] = b[c].mean() if c in b else np.nan
            if "recovery" in b:
                rec.setdefault("recovery", b["recovery"].mean())
        # per-locus (mono-allelic only: allele starts with DPB/DQB/DRB)
        if grp in b and b[grp].astype(str).str.match(r"D[RQP]B").any():
            b["locus"] = b[grp].astype(str).str[:2].str.replace("DR", "DR").radd("HLA-")
            b["locus"] = b[grp].astype(str).str[:3]
            rec["perlocus_src"] = (d, prefix)
    return rec


def main() -> None:  # noqa: PLR0915
    data = [load(*ds) for ds in DATASETS]
    data = [r for r in data if any(k in r for k in ("exact", "b_novel"))]
    labels = [r["label"] for r in data]
    x = np.arange(len(labels))
    outdir = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/benchmark"
    os.makedirs(outdir, exist_ok=True)

    def save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(f"{outdir}/{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(f"{outdir}/{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        print("  saved", name)

    # Panel: de novo accuracy (standalone)
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    w = 0.38
    ex = [r.get("exact", np.nan) for r in data]
    aa = [r.get("aa", np.nan) for r in data]
    ax.bar(x - w / 2, ex, w, label="peptide exact recall", color="#1f77b4")
    ax.bar(x + w / 2, aa, w, label="AA recall", color="#aec7e8")
    for i, e in enumerate(ex):
        if not np.isnan(e):
            ax.text(i - w / 2, e + 0.01, f"{e:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("recall")
    ax.set_title("De novo accuracy by dataset", fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.text(
        0.99, 0.02, "Atlas = recovery (no scan truth)", transform=ax.transAxes, ha="right", fontsize=7, color="gray"
    )
    save(fig, "panel_denovo_accuracy")

    # Panel: exact recall vs peptide length (standalone)
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for r in data:
        pl = r.get("perlen")
        if pl is not None and "peptide_exact_recall" in pl:
            ax.plot(pl["len_bin"].astype(str), pl["peptide_exact_recall"], marker="o", label=r["label"].split("\n")[0])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("peptide length")
    ax.set_ylabel("exact recall")
    ax.set_title("Accuracy vs peptide length", fontweight="bold")
    ax.legend(fontsize=8)
    save(fig, "panel_length_recall")

    # Panel: binder validation (standalone)
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    w = 0.27
    nv = [r.get("b_novel", np.nan) for r in data]
    nn = [r.get("b_nnovel", np.nan) for r in data]
    dc = [r.get("b_decoy", np.nan) for r in data]
    ax.bar(x - w, nv, w, label="novel — MixMHC2pred", color="#2ca02c")
    ax.bar(x, nn, w, label="novel — NetMHCIIpan", color="#98df8a")
    ax.bar(x + w, dc, w, label="decoy", color="#d62728")
    ax.set_ylim(0, max(0.7, np.nanmax(nv + nn + [0.1]) + 0.1))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("binder fraction (%rank ≤ 5)")
    ax.set_title("Binder validation of confident novel predictions", fontweight="bold")
    ax.legend(fontsize=8)
    save(fig, "panel_binder_validation")

    # Panel: per-locus exact recall (mono-allelic datasets, standalone)
    loci = ["DRB", "DQB", "DPB"]
    locus_label = {"DRB": "DR", "DQB": "DQ", "DPB": "DP"}
    mono = [r for r in data if r.get("perlocus_src")]
    if mono:
        fig, ax = plt.subplots(figsize=(6.0, 4.3))
        bw = 0.8 / len(mono)
        for j, r in enumerate(mono):
            d, prefix = r["perlocus_src"]
            pa = pd.read_csv(f"{BASE}/{d}/{prefix}_per_allele.csv")
            pa["locus"] = pa["allele"].astype(str).str[:3]
            vals = [pa.loc[pa["locus"] == loc, "peptide_exact_recall"].mean() for loc in loci]
            ax.bar(np.arange(len(loci)) + j * bw, vals, bw, label=r["label"].split("\n")[0])
        ax.set_xticks(np.arange(len(loci)) + bw * (len(mono) - 1) / 2)
        ax.set_xticklabels([locus_label[loc] for loc in loci])
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("exact recall")
        ax.set_title("Per-locus accuracy (mono-allelic)", fontweight="bold")
        ax.legend(fontsize=8)
        save(fig, "panel_perlocus_accuracy")

    summ = pd.DataFrame(
        [
            {k: r.get(k) for k in ("label", "exact", "aa", "auc", "recovery", "b_gt", "b_novel", "b_nnovel", "b_decoy")}
            for r in data
        ]
    )
    summ.to_csv(f"{outdir}/benchmark_summary.csv", index=False)
    print(f"panels -> {outdir}")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
