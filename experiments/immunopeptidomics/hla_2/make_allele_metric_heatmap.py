"""CAPTAn HLA-II per-allele metric heatmap: every GT-scored allele x model x metric.

Scalable overview of the whole CAPTAn benchmark (all alleles with GT-labeled spectra), the
complement to the curated 6-allele logo panel: no logos, so it grows with the allele count.
Three heatmap panels -- %bind (NetMHCIIpan %Rank_EL<=5 binder fraction), rec (GT peptide-exact
recall), aa (GT AA recall). Rows are alleles grouped by locus (DR/DP/DQ) and sorted by
labeled-spectrum count; columns are the six de novo models; cell colour is the metric value and
the best model per allele is boxed.

Reads the same per-allele CSVs as make_logo_binder_recovery. Pure plotting; runs on the login node.

``--deleaked`` renders the same heatmaps on the train/test-deleaked ground truth: recall over the
peptides absent from every training-sequence list, i.e. the only subset on which "de novo" means inferred
rather than recalled. Only the rec and aa panels move; %bind scores the models' own predictions with
NetMHCIIpan, does not depend on the ground-truth denominator and is reused from the full-GT tables.

    uv run python -m experiments.immunopeptidomics.hla_2.make_allele_metric_heatmap
    uv run python -m experiments.immunopeptidomics.hla_2.make_allele_metric_heatmap --deleaked
"""

import os
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import typer
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from alphanovo.utils.figures.config import apply_style
from experiments.immunopeptidomics.shared.deleak import variant

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
sys.path.insert(0, HERE)
from binder_validation import to_mix_allele  # noqa: E402
from make_logo_binder_recovery import MODELS, load_metrics, pretty  # noqa: E402

OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/captan"

METRICS = [("frac_le5", "%bind"), ("peptide_exact_recall", "rec"), ("aa_recall", "aa")]
CMAP = plt.get_cmap("viridis")
LOCI = ["DR", "DP", "DQ"]


def display_allele(tag: str) -> str:
    """Human allele name, falling back to the raw tag when it cannot be parsed to a mix name."""
    mix = to_mix_allele(tag)
    return pretty(mix) if mix else tag


def text_color(value: float) -> str:
    """Black or white annotation, whichever contrasts with the cmap colour at ``value``."""
    r, g, b = to_rgb(CMAP(value))
    return "black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "white"


def order_alleles(metrics: dict) -> list[str]:
    """GT-scored alleles grouped by locus (DR/DP/DQ), sorted by labeled-spectrum count within locus."""
    a = metrics["alphanovo"].reset_index()
    a = a[a["n_labeled"].notna()].copy()
    a["locus"] = a["allele"].str[:2]
    a["locus_rank"] = a["locus"].map({loc: i for i, loc in enumerate(LOCI)})
    a = a.sort_values(["locus_rank", "n_labeled"], ascending=[True, False])
    return a["allele"].tolist()


def value_cube(metrics: dict, order: list[str], model_keys: list[str], col: str) -> np.ndarray:
    """(allele, model) matrix of one metric column, NaN where a model lacks the allele."""
    m = np.full((len(order), len(model_keys)), np.nan)
    for j, mk in enumerate(model_keys):
        df = metrics[mk]
        for i, allele in enumerate(order):
            if allele in df.index and col in df.columns:
                m[i, j] = df.loc[allele, col]
    return m


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the CAPTAn per-allele metric heatmaps for one ground-truth variant."""
    os.makedirs(OUTDIR, exist_ok=True)
    apply_style()
    _, eval_dir, suffix = variant("hla2_captan", deleaked=deleaked)
    metrics = load_metrics(eval_dir)
    order = order_alleles(metrics)
    model_keys = [mk for mk, _, _ in MODELS]
    model_labels = [lbl for _, lbl, _ in MODELS]
    n_all, n_mod = len(order), len(model_keys)

    n_labeled = metrics["alphanovo"].loc[order, "n_labeled"]
    loci = [a[:2] for a in order]
    boundaries = [i for i in range(1, n_all) if loci[i] != loci[i - 1]]  # locus block edges

    fig, axes = plt.subplots(1, len(METRICS), figsize=(10.0, 9.6), sharey=True)
    im = None
    for ax, (col, title) in zip(axes, METRICS, strict=True):
        cube = value_cube(metrics, order, model_keys, col)
        im = ax.imshow(cube, aspect="auto", cmap=CMAP, vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        ax.set_xticks(range(n_mod))
        ax.set_xticklabels(model_labels, rotation=40, ha="right", fontsize=7)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(n_all):
            row = cube[i]
            best = int(np.nanargmax(row)) if not np.all(np.isnan(row)) else -1
            for j in range(n_mod):
                v = cube[i, j]
                if np.isnan(v):
                    continue
                ax.text(
                    j,
                    i,
                    f"{v * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color=text_color(v),
                    fontweight="bold" if j == best else "normal",
                )
            if best >= 0:
                ax.add_patch(Rectangle((best - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#e41a1c", lw=0.9))
        for b in boundaries:
            ax.axhline(b - 0.5, color="white", lw=2.0)

    axes[0].set_yticks(range(n_all))
    axes[0].set_yticklabels(
        [f"{display_allele(a)}  ({n_labeled[a] / 1000:.0f}k)" for a in order], fontsize=5.5, family="monospace"
    )

    cbar = fig.colorbar(im, ax=list(axes), fraction=0.02, pad=0.02)
    cbar.set_label("metric value", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

    fig.suptitle(
        f"CAPTAn HLA-II: per-allele metrics across models (all {n_all} GT-scored alleles; red box = best model)",
        fontsize=12,
        fontweight="bold",
    )
    for fmt in ("png", "pdf"):
        out = f"{OUTDIR}/panel_captan_allele_metrics{suffix}.{fmt}"
        fig.savefig(out, dpi=200 if fmt == "png" else None, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"saved panel_captan_allele_metrics{suffix}.{{png,pdf}} ({n_all} alleles x {n_mod} models) to {OUTDIR}")


if __name__ == "__main__":
    app()
