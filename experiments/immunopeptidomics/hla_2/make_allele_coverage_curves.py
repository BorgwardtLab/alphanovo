"""CAPTAn HLA-II per-allele coverage curves in a facet grid (one facet per allele, models overlaid).

Peptide recall vs coverage (predictions sorted by confidence, threshold swept), for every GT-scored
allele, all de novo models on one axis per allele. Reads the per-allele curves cached by
eval_model.py (``eval_<model>_per_allele_curve.csv``); run ``reeval_captan_curves.sbatch`` first to
produce them. Pure plotting; runs on the login node. No logos here, so colour encodes model identity.

``--deleaked`` renders the same facets on the train/test-deleaked ground truth: recall over the peptides
absent from every training-sequence list, i.e. the only subset on which "de novo" means inferred rather
than recalled.

    uv run python -m experiments.immunopeptidomics.hla_2.make_allele_coverage_curves
    uv run python -m experiments.immunopeptidomics.hla_2.make_allele_coverage_curves --deleaked
"""

import os
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from matplotlib.lines import Line2D

from alphanovo.utils.figures.config import EDGE_COLORS, apply_style
from experiments.immunopeptidomics.shared.deleak import variant
from experiments.immunopeptidomics.shared.panel_style import best_grid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
sys.path.insert(0, HERE)
from make_allele_metric_heatmap import display_allele, load_metrics, order_alleles  # noqa: E402

OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/captan"

# Curves have no amino-acid logos to clash with, so model identity is colour here (canonical model hues).
MODEL_LINES = [
    ("alphanovo", "AlphaNovo", EDGE_COLORS["AlphaNovo"]),
    ("instanovoplus", "InstaNovo+", "#228833"),
    ("casanovo", "Casanovo", EDGE_COLORS["CasaNovo"]),
    ("modanovo", "Modanovo", "#CCBB44"),
    ("primenovo", "π-PrimeNovo", EDGE_COLORS["PiPrimeNovo"]),
]


app = typer.Typer(add_completion=False, help=__doc__)


def load_curves(eval_dir: str) -> dict[str, pd.DataFrame]:
    """Per-model per-allele curve tables from one variant's eval dir; missing models are skipped with a note."""
    out = {}
    for mkey, _, _ in MODEL_LINES:
        path = f"{eval_dir}/eval_{mkey}_per_allele_curve.csv"
        if os.path.exists(path):
            out[mkey] = pd.read_csv(path)
        else:
            print(f"WARNING: missing {path} (run reeval_captan_curves.sbatch first)")
    return out


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the CAPTAn per-allele coverage-curve grid for one ground-truth variant."""
    os.makedirs(OUTDIR, exist_ok=True)
    apply_style()
    _, eval_dir, suffix = variant("hla2_captan", deleaked=deleaked)
    order = order_alleles(load_metrics(eval_dir))
    curves = load_curves(eval_dir)
    if not curves:
        raise SystemExit("no per-allele curve CSVs found; run reeval_captan_curves.sbatch first")

    nrow, ncol = best_grid(len(order))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 1.8 * nrow), sharex=True, sharey=True)
    axes = axes.flatten()
    n = len(order)
    for i, tag in enumerate(order):
        ax = axes[i]
        for mkey, _, color in MODEL_LINES:
            df = curves.get(mkey)
            if df is None:
                continue
            sub = df[df["allele"] == tag]
            if sub.empty:
                continue
            ax.plot(sub["coverage"], sub["pep_recall"], color=color, lw=1.2, zorder=3 if mkey == "alphanovo" else 2)
        ax.set_title(display_allele(tag), fontsize=6, pad=2)
        ax.set_xlim(0, 1)  # coverage 0 = most confident (few, top-score) => most confident on the left
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        # sharex/sharey auto-hides inner tick labels by grid position, which drops them on the bottom-most
        # cell of columns that are empty in the ragged last row; force x labels on each column's last
        # filled cell (no cell directly below) and y labels on the first column.
        ax.tick_params(labelsize=5, labelbottom=(i + ncol >= n), labelleft=(i % ncol == 0))
        ax.grid(alpha=0.25, lw=0.4)
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.supxlabel("coverage (confidence-sorted) — most confident at left, all predictions at right", fontsize=9)
    fig.supylabel("peptide recall", fontsize=9)
    fig.legend(
        handles=[Line2D([0], [0], color=c, lw=2, label=lbl) for _, lbl, c in MODEL_LINES],
        loc="lower center",
        ncol=len(MODEL_LINES),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle("CAPTAn HLA-II: peptide recall vs coverage, per allele", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.98))
    for fmt in ("png", "pdf"):
        fig.savefig(
            f"{OUTDIR}/panel_captan_allele_coverage_curves{suffix}.{fmt}",
            dpi=200 if fmt == "png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)
    print(f"saved panel_captan_allele_coverage_curves{suffix}.{{png,pdf}} ({len(order)} alleles) to {OUTDIR}")


if __name__ == "__main__":
    app()
