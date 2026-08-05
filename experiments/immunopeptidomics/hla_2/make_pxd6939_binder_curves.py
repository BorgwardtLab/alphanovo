"""PXD006939 HLA-II binder + recovery figure (no logos): the multi-allelic analog of the CAPTAn panel.

pxd6939 is multi-allelic, so per-allele motif logos are not meaningful here (that view is reserved for the
HLA-I panels); this figure instead shows, across the de novo models:
  - left: peptide exact-recall vs confidence coverage (predictions sorted by native score, threshold swept),
    from eval_<model>_curve.csv -- a steep early rise means the model's score is informative;
  - right: a CAPTAn-style per-model table -- %bind (fraction of the model's novel de-novo predictions that
    NetMHCIIpan-4.3 calls binders, %Rank_EL<=5, weighted across samples by novel count), rec (GT peptide exact
    recall), aa (GT AA recall), with the decoy %bind as a null floor.

Plain matplotlib data figure (default theme). Runs on the login node.

``--deleaked`` redraws it on the train/test-deleaked ground truth: the peptides absent from every
training-sequence list, i.e. the only subset on which "de novo" means inferred rather than recalled. Only
the recall-side numbers move; %bind is a property of the predictions, not of the ground-truth denominator.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_binder_curves
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_binder_curves --deleaked
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from alphanovo.utils.figures.config import MODEL_MARKER_COLOR, MODEL_MARKERS, apply_style
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, variant

OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/pxd6939"

# (key, label, colour) -- colour encodes model here since there are no amino-acid logos to clash with.
MODELS = [
    ("alphanovo", "AlphaNovo", "#4477AA"),
    ("instanovoplus", "InstaNovo+", "#EE6677"),
    ("casanovo", "CasaNovo", "#66CCEE"),
    ("modanovo", "Modanovo", "#228833"),
    ("primenovo", "π-PrimeNovo", "#AA3377"),
]
MARKER = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "casanovo": "CasaNovo",
    "modanovo": "Modanovo",
    "primenovo": "PiPrimeNovo",
}

app = typer.Typer(add_completion=False, help=__doc__)


def weighted_binder(key: str, binder_dir: str) -> tuple[float, float]:
    """Novel-prediction %bind (NetMHCIIpan) and decoy floor, weighted across samples by novel count."""
    b = pd.read_csv(f"{binder_dir}/binder_{key}.csv")
    w = b["n_novel"].to_numpy(dtype=float)
    wsum = w.sum()
    bind = float(np.average(b["nmii_DNnovel_le5"], weights=w)) if wsum else np.nan
    decoy = float(np.average(b["nmii_decoy_le5"], weights=w)) if wsum else np.nan
    return bind, decoy


def overall(key: str, eval_dir: str) -> tuple[float, float]:
    """Peptide-exact and amino-acid recall for one model, read from its overall eval table."""
    o = pd.read_csv(f"{eval_dir}/eval_{key}_overall.csv").iloc[0]
    return float(o["peptide_exact_recall"]), float(o["aa_recall"])


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the recall-vs-coverage curves beside the per-model production and recovery table."""
    _, eval_dir, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    # %bind counts how many of a model's novel predictions NetMHCIIpan calls binders: a property of the
    # predictions, not of the ground-truth denominator, so the binder tables stay on the full benchmark.
    binder_dir = BENCHMARKS["hla2_pxd6939"].eval_dir
    out_name = f"pxd6939_binder_curves{suffix}"
    os.makedirs(OUTDIR, exist_ok=True)
    apply_style()
    # The shared stylesheet targets large figures (22pt labels); shrink for this compact panel.
    plt.rcParams.update(
        {
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
        }
    )
    fig, (ax_curve, ax_tab) = plt.subplots(1, 2, figsize=(8.2, 3.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    decoys = []
    for key, label, colour in MODELS:
        cpath = f"{eval_dir}/eval_{key}_curve.csv"
        if not os.path.exists(cpath):
            continue
        c = pd.read_csv(cpath)
        ax_curve.plot(c["coverage"], c["pep_recall"], color=colour, lw=1.6, label=label)
    ax_curve.set_xlabel("Confidence coverage (fraction of spectra retained)")
    ax_curve.set_ylabel("Cumulative peptide exact recall")
    ax_curve.set_xlim(0, 1)
    ax_curve.set_ylim(0, 1)
    ax_curve.grid(visible=True, alpha=0.3)
    ax_curve.set_title("PXD006939 HLA-II — recall vs coverage", fontsize=9, fontweight="bold")
    ax_curve.legend(fontsize=7, frameon=False, loc="lower left")

    ax_tab.set_xlim(0, 1)
    ax_tab.set_ylim(0, 1)
    ax_tab.axis("off")
    xc = {"bind": 0.45, "rec": 0.68, "aa": 0.88}
    ax_tab.text(0.5, 0.98, "Per-model production & recovery", ha="center", fontsize=8.5, fontweight="bold")
    for name, x in (("%bind", xc["bind"]), ("rec", xc["rec"]), ("aa", xc["aa"])):
        ax_tab.text(x, 0.86, name, ha="center", fontsize=7.5, fontweight="bold")

    rows = []
    for key, label, _ in MODELS:
        if not os.path.exists(f"{eval_dir}/eval_{key}_overall.csv"):
            continue
        bind, decoy = weighted_binder(key, binder_dir)
        rec, aa = overall(key, eval_dir)
        rows.append((key, label, bind, rec, aa))
        decoys.append(decoy)
    binds = np.array([r[2] for r in rows])
    recs = np.array([r[3] for r in rows])
    best_bind, best_rec = int(np.argmax(binds)), int(np.argmax(recs))

    ys = np.linspace(0.74, 0.14, len(rows))
    for i, (key, label, bind, rec, aa) in enumerate(rows):
        y = ys[i]
        ax_tab.plot(
            0.06,
            y,
            marker=MODEL_MARKERS[MARKER[key]],
            color=MODEL_MARKER_COLOR,
            linestyle="none",
            markersize=5.5,
            markeredgewidth=0,
        )
        ax_tab.text(0.13, y, label, ha="left", va="center", fontsize=7.5)
        ax_tab.text(
            xc["bind"], y, f"{bind:.0%}", ha="center", fontsize=7.5, fontweight="bold" if i == best_bind else "normal"
        )
        ax_tab.text(
            xc["rec"], y, f"{rec:.0%}", ha="center", fontsize=7.5, fontweight="bold" if i == best_rec else "normal"
        )
        ax_tab.text(xc["aa"], y, f"{aa:.0%}", ha="center", fontsize=7.5)

    floor = float(np.nanmean(decoys)) if decoys else np.nan
    ax_tab.text(
        0.5,
        0.03,
        f"%bind = novel de-novo preds, NetMHCIIpan %Rank_EL≤5 (decoy floor ≈ {floor:.0%})",
        ha="center",
        fontsize=6.2,
        style="italic",
        color="#555555",
    )

    fig.tight_layout(pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUTDIR}/{out_name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_name}.{{pdf,png}} to {OUTDIR}")


if __name__ == "__main__":
    app()
