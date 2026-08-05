"""HLA-II logo + binder-recovery table figure (CAPTAn), the HLA-II analog of logo_binder_counts.

2x3 grid of representative alleles (top-2 by labeled-spectrum count per locus DR/DP/DQ). Each cell:
  - top: the allele's canonical 9-mer binding motif (sequence logo built from the MixMHC2pred PWM,
    the same reference-motif role the DTU PSSM plays in the HLA-I panel);
  - bottom: a per-model table with the metric suite --
      %bind = fraction of the model's unique predictions on GT-labeled spectra that NetMHCIIpan-4.3 calls
              binders (%Rank_EL<=5); scored on the same labeled spectra as recovery so models are comparable,
      rec   = ground-truth peptide exact recall for the allele (fraction of eluted ligands recovered),
      aa    = ground-truth AA recall.
%bind comes from binder_recovery_<model>.csv (NetMHCIIpan); rec/aa from eval_<model>_per_allele.csv.

``--deleaked`` renders the same grid on the train/test-deleaked ground truth: recall over the peptides
absent from every training-sequence list, i.e. the only subset on which "de novo" means inferred rather
than recalled. Only the rec/aa columns move. %bind scores the models' own predictions with NetMHCIIpan,
does not depend on the ground-truth denominator and is not recomputed per variant, so the deleaked panel
carries the full-ground-truth %bind column and it must not be read as a deleaked binder fraction.

Plain matplotlib data figure (default theme, not restyled). Run on SLURM.

    uv run python -m experiments.immunopeptidomics.hla_2.make_logo_binder_recovery
    uv run python -m experiments.immunopeptidomics.hla_2.make_logo_binder_recovery --deleaked
"""

import os
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.patches import Patch, Rectangle

from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, IMMUNO, variant

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "shared"))
sys.path.insert(0, HERE)
from binder_validation import to_mix_allele  # noqa: E402
from logo import plot_logo  # noqa: E402
from motifs import AMINO_ACIDS  # noqa: E402

PWMDEF = f"{IMMUNO}/mixmhc2pred_2.0/release/PWMdef"
OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/captan"

MODELS = [
    ("alphanovo", "AlphaNovo", "#1f77b4"),
    ("instanovoplus", "InstaNovo+", "#2ca02c"),
    ("instanovo", "InstaNovo", "#ff7f0e"),
    ("casanovo", "Casanovo", "#d62728"),
    ("modanovo", "Modanovo", "#9467bd"),
    ("primenovo", "π-PrimeNovo", "#17becf"),
]


def pwm_info_matrix(mix_allele: str) -> pd.DataFrame:
    """9-mer core information matrix (bits) from a MixMHC2pred PWM_norm block, for plot_logo."""
    path = f"{PWMDEF}/{mix_allele}.txt"
    norm = {}
    with open(path) as f:
        lines = f.read().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("PWM_norm.1"))
    for ln in lines[start + 1 : start + 1 + len(AMINO_ACIDS)]:
        parts = ln.split("\t")
        norm[parts[0]] = [float(v) for v in parts[1:10]]
    m = np.array([norm[aa] for aa in AMINO_ACIDS])  # (20 AA, 9 pos)
    freq = m / m.sum(axis=0, keepdims=True)
    safe = np.where(freq > 0, freq, 1.0)  # log2(1)=0 so zero-frequency slots contribute nothing
    ic = np.log2(20) + np.sum(freq * np.log2(safe), axis=0)
    heights = (freq * ic).T  # (9 pos, 20 AA)
    return pd.DataFrame(heights, columns=list(AMINO_ACIDS))


def pretty(mix_allele: str) -> str:
    def fmt(chain: str) -> str:
        g, a, b = chain.split("_")  # e.g. DRB1, 11, 01
        return f"{g}*{a}:{b}"

    if mix_allele.startswith("DRB"):
        return fmt(mix_allele)
    a, b = mix_allele.split("__")
    return f"{fmt(a)} / {fmt(b)}"


def load_metrics(eval_dir: str) -> dict[str, pd.DataFrame]:
    """Per-allele binder and recall metrics per model, joined on the allele tag.

    Parameters
    ----------
    eval_dir : str
        Eval-table directory of the selected ground-truth variant, holding ``eval_{model}_per_allele.csv``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Model key -> allele-indexed frame with the NetMHCIIpan binder columns and ``n_labeled``,
        ``peptide_exact_recall``, ``aa_recall``.
    """
    # binder_recovery_*.csv scores each model's own predictions with NetMHCIIpan, so it does not depend on
    # the ground-truth denominator and exists only next to the full-ground-truth tables; the deleaked
    # variant reuses it verbatim and moves the rec/aa columns alone.
    binder_dir = BENCHMARKS["hla2_captan"].eval_dir
    out = {}
    for mkey, _, _ in MODELS:
        binder = pd.read_csv(f"{binder_dir}/binder_recovery_{mkey}.csv").set_index("allele")
        evl = pd.read_csv(f"{eval_dir}/eval_{mkey}_per_allele.csv").set_index("allele")
        out[mkey] = binder.join(evl[["n_labeled", "peptide_exact_recall", "aa_recall"]], how="outer")
    return out


def choose_subset(metrics: dict[str, pd.DataFrame]) -> list[str]:
    ref = metrics["alphanovo"].reset_index()
    ref = ref[ref["allele"].map(lambda t: to_mix_allele(t) is not None)]
    ref["locus"] = ref["allele"].str[:2]
    picks = []
    for loc in ["DR", "DP", "DQ"]:
        top = ref[ref["locus"] == loc].sort_values("n_labeled", ascending=False)["allele"].head(2).tolist()
        picks += top
    return picks


def plot_table(ax: plt.Axes, tag: str, metrics: dict[str, pd.DataFrame]) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    rows = [(lbl, color, metrics[mkey].loc[tag] if tag in metrics[mkey].index else None) for mkey, lbl, color in MODELS]
    bind = np.array([r[2]["frac_le5"] if r[2] is not None else np.nan for r in rows], dtype=float)
    rec = np.array([r[2]["peptide_exact_recall"] if r[2] is not None else np.nan for r in rows], dtype=float)
    best_bind = np.nanargmax(bind) if not np.all(np.isnan(bind)) else -1
    best_rec = np.nanargmax(rec) if not np.all(np.isnan(rec)) else -1

    xc = {"bind": 0.44, "rec": 0.68, "aa": 0.90}
    ax.text(xc["bind"], 0.94, "%bind", ha="center", fontsize=6.5, fontweight="bold")
    ax.text(xc["rec"], 0.94, "rec", ha="center", fontsize=6.5, fontweight="bold")
    ax.text(xc["aa"], 0.94, "aa", ha="center", fontsize=6.5, fontweight="bold")
    ys = np.linspace(0.78, 0.08, len(rows))
    for i, (_, color, m) in enumerate(rows):
        ax.add_patch(Rectangle((0.02, ys[i] - 0.035), 0.09, 0.07, facecolor=color, edgecolor="none"))
        if m is None:
            ax.text(xc["bind"], ys[i], "-", ha="center", fontsize=6.5)
            continue
        ax.text(
            xc["bind"],
            ys[i],
            f"{m['frac_le5']:.0%}",
            ha="center",
            fontsize=6.5,
            fontweight="bold" if i == best_bind else "normal",
        )
        ax.text(
            xc["rec"],
            ys[i],
            f"{m['peptide_exact_recall']:.0%}",
            ha="center",
            fontsize=6.5,
            fontweight="bold" if i == best_rec else "normal",
        )
        ax.text(xc["aa"], ys[i], f"{m['aa_recall']:.0%}", ha="center", fontsize=6.5)


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the CAPTAn logo + binder-recovery grid for one ground-truth variant."""
    os.makedirs(OUTDIR, exist_ok=True)
    _, eval_dir, suffix = variant("hla2_captan", deleaked=deleaked)
    metrics = load_metrics(eval_dir)
    subset = choose_subset(metrics)
    print("subset alleles:", subset)

    fig = plt.figure(figsize=(13.5, 8.6))
    sf_grid, sf_legend = fig.subfigures(2, 1, height_ratios=[0.95, 0.05])
    cells = sf_grid.subfigures(2, 3, wspace=0.02, hspace=0.06)
    for idx, tag in enumerate(subset):
        block, col = divmod(idx, 3)
        cell = cells[block, col]
        mix = to_mix_allele(tag)
        cell.suptitle(
            f"{pretty(mix)}   (n={int(metrics['alphanovo'].loc[tag, 'n_labeled']):,})", fontsize=9, fontweight="bold"
        )
        logo_ax = cell.add_axes((0.15, 0.60, 0.82, 0.32))
        table_ax = cell.add_axes((0.05, 0.04, 0.92, 0.50))
        plot_logo(logo_ax, pwm_info_matrix(mix), show_ylabel=(col == 0), label_fs=7, tick_fs=6)
        plot_table(table_ax, tag, metrics)

    sf_legend.legend(
        handles=[Patch(facecolor=c, edgecolor="none", label=lbl) for _, lbl, c in MODELS],
        loc="center",
        ncol=len(MODELS),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "CAPTAn HLA-II: binding motif + per-model binder production (NetMHCIIpan %Rank_EL≤5) and GT recovery",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(f"{OUTDIR}/panel_captan_logo_binder_recovery{suffix}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/panel_captan_logo_binder_recovery{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)

    full = pd.concat([m.assign(model=k) for k, m in metrics.items()]).reset_index().rename(columns={"index": "allele"})
    full.to_csv(f"{OUTDIR}/captan_binder_recovery_full{suffix}.csv", index=False)
    print(
        f"saved panel_captan_logo_binder_recovery{suffix}.{{png,pdf}} + "
        f"captan_binder_recovery_full{suffix}.csv to {OUTDIR}"
    )


if __name__ == "__main__":
    app()
