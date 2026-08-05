"""PXD006939 HLA-I benchmark figure (no logos): recall-vs-coverage curves + per-model %bind/rec/aa.

The class-I analog of hla_2/make_pxd6939_binder_curves.py. Left: cumulative peptide exact recall vs
confidence coverage (eval_<model>_curve.csv). Right: per-model table -- %bind (fraction of each model's
unique GT-labeled-spectrum predictions that NetMHCpan-4.2 calls binders, best %Rank_EL<=2 over the
sample's HLA-A/B/C; weighted across samples by scored count, from binder_<model>.csv), rec (GT peptide
exact recall), aa (GT AA recall). Plain matplotlib data figure. Login-node.

``--deleaked`` renders on the train/test-deleaked ground truth, whose eval tables cover only GT peptides
absent from every training-sequence list: the only subset on which "de novo" means inferred rather than
recalled. Both eval tables and the output basename follow the selected variant; ``binder_<model>.csv`` never
does, because a de novo binder fraction is a property of the model's own predictions and has no ground-truth
denominator.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_figure
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_figure --deleaked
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

app = typer.Typer(add_completion=False, help=__doc__)


def pct_bind(key: str) -> float:
    """Sample-weighted fraction of one model's unique GT-labelled predictions NetMHCpan-4.2 calls binders.

    Parameters
    ----------
    key : str
        Model key.
    """
    # A de novo binder fraction is computed on the model's own predictions and carries no ground-truth
    # denominator, so deleaking the GT cannot move it: always the full bench directory, never the variant.
    b = pd.read_csv(f"{BENCHMARKS['hla1_pxd6939'].eval_dir}/binder_{key}.csv")
    w = b["n_scored"].to_numpy(dtype=float)
    return float(np.average(b["frac_bind"], weights=w)) if w.sum() else np.nan


def overall(key: str, eval_dir: str) -> tuple[float, float]:
    """``(peptide exact recall, AA recall)`` of one model, from its overall eval table.

    Parameters
    ----------
    key : str
        Model key.
    eval_dir : str
        Directory holding ``eval_{key}_overall.csv`` for the selected ground-truth variant.
    """
    o = pd.read_csv(f"{eval_dir}/eval_{key}_overall.csv").iloc[0]
    return float(o["peptide_exact_recall"]), float(o["aa_recall"])


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the recall-vs-coverage curves and the per-model binder production and recovery table."""
    _, eval_dir, suffix = variant("hla1_pxd6939", deleaked=deleaked)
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
        cp = f"{eval_dir}/eval_{key}_curve.csv"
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
        if os.path.exists(f"{eval_dir}/eval_{key}_overall.csv"):
            rec, aa = overall(key, eval_dir)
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
    basename = f"pxd6939_hla1_binder_curves{suffix}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUTDIR}/{basename}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {basename}.{{pdf,png}} to {OUTDIR}")


if __name__ == "__main__":
    app()
