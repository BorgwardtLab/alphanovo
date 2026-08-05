"""Multi-model HLA-II benchmark panels: AlphaNovo vs InstaNovo vs InstaNovo+ vs Casanovo.

Reads the per-(dataset, model) eval outputs written by finalize.sbatch (eval_model.py) under the
benchmark's eval directory: eval_{model}_overall.csv, _per_length.csv, _curve.csv. Produces distinct
standalone panels (matplotlib default theme — data figure, not restyled). Regeneratable: plots
whatever datasets/models exist so far.

``--deleaked`` renders the same panels on the train/test-deleaked ground truth: recall over the peptides
absent from every training-sequence list, i.e. the only subset on which "de novo" means inferred rather
than recalled. The binder panel is de novo-side (what fraction of a model's confident *novel* predictions
MixMHC2pred calls binders); it does not depend on the ground-truth denominator and is not recomputed per
variant, so only the full-ground-truth run renders it.

    uv run python -m experiments.immunopeptidomics.hla_2.make_model_figure
    uv run python -m experiments.immunopeptidomics.hla_2.make_model_figure --deleaked
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from matplotlib.figure import Figure

from experiments.immunopeptidomics.shared.deleak import variant

OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/cross_dataset"

DATASETS = [("hla2_captan", "CAPTAn"), ("hla2_pxd6939", "PXD006939"), ("hla2_abelin", "Abelin")]
MODELS = [
    ("alphanovo", "AlphaNovo", "#1f77b4"),
    ("instanovoplus", "InstaNovo+", "#2ca02c"),
    ("instanovo", "InstaNovo", "#ff7f0e"),
    ("casanovo", "Casanovo", "#d62728"),
    ("modanovo", "Modanovo", "#9467bd"),
    ("primenovo", "π-PrimeNovo", "#17becf"),
    ("rnova", "RNovA", "#8c564b"),  # PXD006939 only (FDR-filtered, heavy pipeline)
]

app = typer.Typer(add_completion=False, help=__doc__)


def overall(eval_dir: str, mkey: str) -> pd.Series | None:
    """Overall eval row for one model in one variant's eval directory, or None when absent."""
    p = f"{eval_dir}/eval_{mkey}_overall.csv"
    return pd.read_csv(p).iloc[0] if os.path.exists(p) else None


def curve(eval_dir: str, mkey: str) -> pd.DataFrame | None:
    """Recall-vs-coverage curve for one model in one variant's eval directory, or None when absent."""
    p = f"{eval_dir}/eval_{mkey}_curve.csv"
    return pd.read_csv(p) if os.path.exists(p) else None


def binder(eval_dir: str, mkey: str) -> dict[str, float] | None:
    """Novel/decoy/GT binder fractions for one model, or None when the binder table is absent."""
    p = f"{eval_dir}/binder_{mkey}.csv"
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
    """Write one figure as PNG and PDF under OUTDIR."""
    fig.tight_layout()
    fig.savefig(f"{OUTDIR}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


def bar_panel(eval_dirs: dict[str, str], metric: str, ylabel: str, title: str, fname: str) -> None:
    """Grouped bars of one overall metric, datasets on x and one bar per model."""
    x = np.arange(len(DATASETS))
    w = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    drew = False
    for j, (mkey, mlabel, color) in enumerate(MODELS):
        vals = []
        for dkey, _ in DATASETS:
            o = overall(eval_dirs[dkey], mkey)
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


def coverage_panel(eval_dirs: dict[str, str], ycol: str, ylabel: str, title: str, fname: str) -> None:
    """One recall-vs-coverage facet per dataset with every available model overlaid."""
    avail = [(dk, dl) for dk, dl in DATASETS if any(curve(eval_dirs[dk], m[0]) is not None for m in MODELS)]
    if not avail:
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(4.6 * len(avail), 4.2), squeeze=False)
    for ax, (dkey, dlabel) in zip(axes[0], avail, strict=False):
        for mkey, mlabel, color in MODELS:
            c = curve(eval_dirs[dkey], mkey)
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


def binder_panel(eval_dirs: dict[str, str]) -> None:
    """Fraction of each model's confident-NOVEL predictions that MixMHC2pred calls binders.

    A low-accuracy model's "novel" set is dominated by wrong-but-motif-following sequences, which inflates
    this metric -- read it alongside accuracy, not on its own.
    """
    x = np.arange(len(DATASETS))
    w = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    drew = False
    for j, (mkey, mlabel, color) in enumerate(MODELS):
        vals = [(_b["novel"] if (_b := binder(eval_dirs[dk], mkey)) else np.nan) for dk, _ in DATASETS]
        if np.all(np.isnan(vals)):
            continue
        drew = True
        ax.bar(x + j * w, vals, w, label=mlabel, color=color)
    if not drew:
        plt.close(fig)
        return
    decoys = [b["decoy"] for dk, _ in DATASETS if (b := binder(eval_dirs[dk], "alphanovo"))]
    dref = float(np.nanmean(decoys)) if decoys else 0.05
    ax.axhline(dref, ls="--", color="gray", lw=1, label=f"decoy (~{dref:.2f})")
    ax.set_xticks(x + w * (len(MODELS) - 1) / 2)
    ax.set_xticklabels([d[1] for d in DATASETS])
    ax.set_ylabel("novel-prediction binder fraction (%rank ≤ 5)")
    ax.set_title("Binder validation of confident novel predictions", fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "panel_model_binder")


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the cross-dataset multi-model HLA-II panels for one ground-truth variant."""
    os.makedirs(OUTDIR, exist_ok=True)
    resolved = {dkey: variant(dkey, deleaked=deleaked) for dkey, _ in DATASETS}
    eval_dirs = {dkey: eval_dir for dkey, (_, eval_dir, _) in resolved.items()}
    # Every dataset resolves the same suffix; taking it from a variant() result keeps the figure name tied
    # to the tables that were actually read rather than to the flag.
    suffix = next(iter(resolved.values()))[2]

    bar_panel(
        eval_dirs,
        "peptide_exact_recall",
        "peptide exact recall",
        "Peptide exact recall by model",
        f"panel_model_peptide_recall{suffix}",
    )
    bar_panel(eval_dirs, "aa_recall", "AA recall", "AA recall by model", f"panel_model_aa_recall{suffix}")
    bar_panel(
        eval_dirs,
        "coverage",
        "coverage (fraction predicted)",
        "Prediction coverage by model",
        f"panel_model_coverage{suffix}",
    )
    coverage_panel(
        eval_dirs,
        "pep_recall",
        "peptide recall",
        "Peptide recall vs coverage",
        f"panel_model_coverage_peptide{suffix}",
    )
    coverage_panel(eval_dirs, "aa_recall", "AA recall", "AA recall vs coverage", f"panel_model_coverage_aa{suffix}")

    # Binder fractions are scored on the models' own novel predictions, so they are identical under both
    # ground-truth variants and only exist next to the full-GT tables; rendering them twice would just
    # duplicate the panel under a name implying the numbers moved.
    if not deleaked:
        binder_panel(eval_dirs)

    rows = []
    for dkey, dlabel in DATASETS:
        for mkey, mlabel, _ in MODELS:
            o = overall(eval_dirs[dkey], mkey)
            if o is not None:
                rows.append({"dataset": dlabel, "model": mlabel, **o.to_dict()})
    if rows:
        summ = pd.DataFrame(rows)
        summ.to_csv(f"{OUTDIR}/model_benchmark_summary{suffix}.csv", index=False)
        print(
            summ[["dataset", "model", "coverage", "peptide_exact_recall", "aa_recall", "prec_coverage_auc"]].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    app()
