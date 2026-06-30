"""A375 HLA-I in-house (no-GT) comparison panel.

No search-engine ground truth exists for the in-house A375 DDA, so models are compared on three
no-GT signals from ``a375_summary.csv``: (1) class-I-length yield -- the fraction of predictions that
are 8-11mers, the canonical class-I ligand length; (2) binder validation -- the fraction of each
model's confident predictions that NetMHCpan-4.2 calls binders (best %Rank_EL <= 2 over the six A375
alleles) versus a shuffled decoy; (3) confident-set diversity -- distinct confident peptides, since a
model that repeats a few easy binders can inflate (2) while covering little of the immunopeptidome.
"""

from __future__ import annotations

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXT = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/external_bench/a375_hlai"
OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/benchmark"
MODELS = [
    ("alphanovo", "AlphaNovo", "#1f77b4"),
    ("instanovoplus", "InstaNovo+", "#2ca02c"),
    ("instanovo", "InstaNovo", "#ff7f0e"),
    ("casanovo", "Casanovo", "#d62728"),
    ("modanovo", "Modanovo", "#9467bd"),
    ("primenovo", "π-PrimeNovo", "#17becf"),
]


def main() -> None:
    s = pd.read_csv(f"{EXT}/a375_summary.csv").set_index("model")
    rows = [
        (
            lab,
            col,
            *(
                s.loc[mk, c]
                for c in [
                    "frac_8_11",
                    "n_pred_8_11",
                    "confident_binder_le2",
                    "decoy_binder_le2",
                    "n_uniq_conf_peptides",
                ]
            ),
        )
        for mk, lab, col in MODELS
        if mk in s.index
    ]
    labels = [r[0] for r in rows]
    colors = [r[1] for r in rows]
    x = range(len(rows))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    ax.bar(x, [r[2] for r in rows], color=colors)
    for i, r in enumerate(rows):
        ax.text(i, r[2] + 0.005, f"{int(r[3] / 1000)}k", ha="center", va="bottom", fontsize=8)
    ax.set_title("Class-I-length yield\n(fraction of predictions 8–11mers)")  # noqa: RUF001
    ax.set_ylabel("fraction 8–11mers")  # noqa: RUF001

    ax = axes[1]
    w = 0.38
    ax.bar([i - w / 2 for i in x], [r[4] for r in rows], w, color=colors, label="confident")
    ax.bar([i + w / 2 for i in x], [r[5] for r in rows], w, color="#bbbbbb", label="shuffled decoy")
    ax.set_title("Binder validation (NetMHCpan-4.2)\nconfident predictions vs decoy, %Rank_EL ≤ 2")
    ax.set_ylabel("binder fraction")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    ax.bar(x, [r[6] for r in rows], color=colors)
    ax.set_title("Confident-set diversity\n(distinct confident peptides)")
    ax.set_ylabel("# unique peptides")

    for ax in axes:
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("A375 HLA-I (in-house DDA, no ground truth) — de novo model comparison", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(f"{OUTDIR}/panel_a375_hlai.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/panel_a375_hlai.pdf", bbox_inches="tight")
    print(f"saved {OUTDIR}/panel_a375_hlai.png")
    print(s[["n_pred", "frac_8_11", "n_uniq_conf_peptides", "confident_binder_le2", "decoy_binder_le2"]].to_string())


if __name__ == "__main__":
    main()
