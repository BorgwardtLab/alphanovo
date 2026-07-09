"""PXD006939 HLA-I benchmark figure (no logos): recall-vs-coverage curves + per-model %bind/rec/aa.

The class-I analog of hla_2/make_pxd6939_binder_curves.py. Left: cumulative peptide exact recall vs
confidence coverage (eval_<model>_curve.csv). Right: per-model table -- %bind (fraction of each model's
unique GT-labeled-spectrum predictions that NetMHCpan-4.2 calls binders, best %Rank_EL<=2 over the
sample's HLA-A/B/C; weighted across samples by scored count, from binder_<model>.csv), rec (GT peptide
exact recall), aa (GT AA recall). Plain matplotlib data figure. Login-node.
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alphanovo.utils.figures.config import MODEL_MARKER_COLOR, MODEL_MARKERS, apply_style

BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench"
OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_1/pxd6939_hla1"

MODELS = [
    ("alphanovo", "AlphaNovo", "#4477AA"),
    ("instanovoplus", "InstaNovo+", "#EE6677"),
    ("casanovo", "CasaNovo", "#66CCEE"),
    ("modanovo", "Modanovo", "#228833"),
    ("primenovo", "π-PrimeNovo", "#AA3377"),
    ("rnova", "RNovA", "#CCBB44"),
]
MARKER = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "casanovo": "CasaNovo",
    "modanovo": "Modanovo",
    "primenovo": "PiPrimeNovo",
    "rnova": "RNovA",
}


def pct_bind(key: str) -> float:
    b = pd.read_csv(f"{BENCH}/binder_{key}.csv")
    w = b["n_scored"].to_numpy(dtype=float)
    return float(np.average(b["frac_bind"], weights=w)) if w.sum() else np.nan


def overall(key: str) -> tuple[float, float]:
    o = pd.read_csv(f"{BENCH}/eval_{key}_overall.csv").iloc[0]
    return float(o["peptide_exact_recall"]), float(o["aa_recall"])


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    apply_style()
    plt.rcParams.update(
        {
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
        }
    )
    fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(8.2, 3.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    for key, label, colour in MODELS:
        cp = f"{BENCH}/eval_{key}_curve.csv"
        if os.path.exists(cp):
            c = pd.read_csv(cp)
            ax_c.plot(c["coverage"], c["pep_recall"], color=colour, lw=1.6, label=label)
    ax_c.set_xlabel("Confidence coverage (fraction of spectra retained)")
    ax_c.set_ylabel("Cumulative peptide exact recall")
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.grid(visible=True, alpha=0.3)
    ax_c.set_title("PXD006939 HLA-I — recall vs coverage", fontsize=9, fontweight="bold")
    ax_c.legend(fontsize=7, frameon=False, loc="lower right")

    ax_t.set_xlim(0, 1)
    ax_t.set_ylim(0, 1)
    ax_t.axis("off")
    xc = {"bind": 0.45, "rec": 0.68, "aa": 0.88}
    ax_t.text(0.5, 0.98, "Per-model binder production & recovery", ha="center", fontsize=8.5, fontweight="bold")
    for name, x in (("%bind", xc["bind"]), ("rec", xc["rec"]), ("aa", xc["aa"])):
        ax_t.text(x, 0.86, name, ha="center", fontsize=7.5, fontweight="bold")

    rows = []
    for key, label, _ in MODELS:
        if os.path.exists(f"{BENCH}/eval_{key}_overall.csv"):
            rec, aa = overall(key)
            rows.append((key, label, pct_bind(key), rec, aa))
    binds = np.array([r[2] for r in rows])
    recs = np.array([r[3] for r in rows])
    best_b, best_r = int(np.argmax(binds)), int(np.argmax(recs))
    ys = np.linspace(0.74, 0.14, len(rows))
    for i, (key, label, bind, rec, aa) in enumerate(rows):
        y = ys[i]
        ax_t.plot(
            0.06,
            y,
            marker=MODEL_MARKERS[MARKER[key]],
            color=MODEL_MARKER_COLOR,
            linestyle="none",
            markersize=5.5,
            markeredgewidth=0,
        )
        ax_t.text(0.13, y, label, ha="left", va="center", fontsize=7.5)
        ax_t.text(
            xc["bind"], y, f"{bind:.0%}", ha="center", fontsize=7.5, fontweight="bold" if i == best_b else "normal"
        )
        ax_t.text(xc["rec"], y, f"{rec:.0%}", ha="center", fontsize=7.5, fontweight="bold" if i == best_r else "normal")
        ax_t.text(xc["aa"], y, f"{aa:.0%}", ha="center", fontsize=7.5)
    ax_t.text(
        0.5,
        0.03,
        "%bind = unique GT-labeled preds, NetMHCpan-4.2 %Rank_EL≤2 (best over A/B/C)",
        ha="center",
        fontsize=6.2,
        style="italic",
        color="#555555",
    )

    fig.tight_layout(pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUTDIR}/pxd6939_hla1_binder_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved pxd6939_hla1_binder_curves.{{pdf,png}} to {OUTDIR}")


if __name__ == "__main__":
    main()
