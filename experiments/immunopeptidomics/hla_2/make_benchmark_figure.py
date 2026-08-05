"""Candidate benchmark figure: de-novo accuracy + dual-predictor binder validation across HLA-II datasets.

Regeneratable — reads whatever per-dataset eval/binder CSVs exist and plots those. Rerun as Abelin / Atlas /
timsTOF finish. Matplotlib default theme (data figure — not restyled).

Accuracy comes from the model-agnostic AlphaNovo eval tables written by ``eval_model.py``
(``eval_alphanovo_{overall,per_length,per_allele}.csv`` in each benchmark's eval directory), the same
family the multi-model panels read, so both variants of this figure and the multi-model figure quote one
number per dataset.

``--deleaked`` renders the same panels on the train/test-deleaked ground truth: recall over the peptides
absent from every training-sequence list, i.e. the only subset on which "de novo" means inferred rather
than recalled. The binder columns are scored on the models' own novel predictions, do not depend on the
ground-truth denominator and are not recomputed per variant: they stay at their full-ground-truth values
in the summary CSV, and the binder panel is rendered by the full-ground-truth run only.

    uv run python -m experiments.immunopeptidomics.hla_2.make_benchmark_figure
    uv run python -m experiments.immunopeptidomics.hla_2.make_benchmark_figure --deleaked
"""

import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from experiments.immunopeptidomics.shared.deleak import IMMUNO, variant

# (label, dir, benchmark key|None, binder_csv, binder colmap, grouping col). The key is None for datasets
# with no scan-level ground truth (HLA Atlas) and for Phulphagar timsTOF, whose ground truth was never
# built; those rows contribute binder columns only.
DATASETS = [
    (
        "CAPTAn\nOrbitrap · DQ/DP",
        "monoallelic_bench",
        "hla2_captan",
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
        "hla2_pxd6939",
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
        "hla2_abelin",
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
        None,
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

OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/cross_dataset"

app = typer.Typer(add_completion=False, help=__doc__)


def load(  # noqa: PLR0913
    label: str,
    d: str,
    eval_dir: str | None,
    binder_csv: str,
    cm: dict[str, str],
    grp: str,
) -> dict:
    """Accuracy and binder numbers for one dataset, empty-ish when its tables do not exist yet.

    Parameters
    ----------
    label : str
        Axis label for the dataset.
    d : str
        Benchmark directory under the immunopeptidomics root, holding the binder CSV.
    eval_dir : str | None
        Eval-table directory of the selected variant, or None for datasets with no scan-level ground truth.
    binder_csv : str
        Binder CSV filename inside ``d``.
    cm : dict[str, str]
        Column map from the generic binder names to this dataset's column names.
    grp : str
        Grouping column of the binder CSV (``allele`` or ``donor``).

    Returns
    -------
    dict
        Record with the accuracy fields, binder fields and the per-allele eval directory when applicable.
    """
    rec = {"label": label}
    # AlphaNovo-only tables used to live at <benchmark dir>/<prefix>_overall.csv. They are the same
    # evaluation as eval_alphanovo_*: identical for CAPTAn and PXD006939, and within 0.0006 recall for
    # Abelin, where eval_model.py restricts the labelled set to raw files that actually have predictions
    # (685,622 vs 689,396 spectra). Only this family has a deleaked counterpart, so it is the only one read.
    if eval_dir:
        ov = f"{eval_dir}/eval_alphanovo_overall.csv"
        if os.path.exists(ov):
            o = pd.read_csv(ov).iloc[0]
            rec.update(
                exact=o.get("peptide_exact_recall"),
                aa=o.get("aa_recall"),
                auc=o.get("prec_coverage_auc"),
                recovery=o.get("denovo_search_recovery"),
            )
        pl = f"{eval_dir}/eval_alphanovo_per_length.csv"
        rec["perlen"] = pd.read_csv(pl) if os.path.exists(pl) else None
    else:
        rec["perlen"] = None
    bf = f"{IMMUNO}/{d}/{binder_csv}"
    if os.path.exists(bf):
        b = pd.read_csv(bf)
        if cm.get("novel", "") in b:
            for k in ("novel", "decoy", "gt", "nnovel", "ndecoy"):
                c = cm.get(k)
                rec[f"b_{k}"] = b[c].mean() if c in b else np.nan
            if "recovery" in b:
                rec.setdefault("recovery", b["recovery"].mean())
        # per-locus (mono-allelic only: allele starts with DPB/DQB/DRB)
        if eval_dir and grp in b and b[grp].astype(str).str.match(r"D[RQP]B").any():
            rec["perlocus_src"] = eval_dir
    return rec


@app.command()
def main(  # noqa: PLR0915
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render every panel of the cross-dataset benchmark figure for one ground-truth variant."""
    resolved = {key: variant(key, deleaked=deleaked) for _, _, key, _, _, _ in DATASETS if key}
    # Every registry dataset resolves the same suffix; taking it from a variant() result keeps the figure
    # names tied to the tables that were actually read rather than to the flag.
    suffix = next(iter(resolved.values()))[2]
    data = [
        load(label, d, resolved[key][1] if key else None, binder_csv, cm, grp)
        for label, d, key, binder_csv, cm, grp in DATASETS
    ]
    data = [r for r in data if any(k in r for k in ("exact", "b_novel"))]
    labels = [r["label"] for r in data]
    x = np.arange(len(labels))
    os.makedirs(OUTDIR, exist_ok=True)

    def save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(f"{OUTDIR}/{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(f"{OUTDIR}/{name}.pdf", bbox_inches="tight")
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
    save(fig, f"panel_denovo_accuracy{suffix}")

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
    save(fig, f"panel_length_recall{suffix}")

    # Panel: binder validation (standalone). Scored on the models' novel predictions, so it is the same
    # figure under both variants and only the full-GT run renders it.
    if not deleaked:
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
            pa = pd.read_csv(f"{r['perlocus_src']}/eval_alphanovo_per_allele.csv")
            pa["locus"] = pa["allele"].astype(str).str[:3]
            vals = [pa.loc[pa["locus"] == loc, "peptide_exact_recall"].mean() for loc in loci]
            ax.bar(np.arange(len(loci)) + j * bw, vals, bw, label=r["label"].split("\n")[0])
        ax.set_xticks(np.arange(len(loci)) + bw * (len(mono) - 1) / 2)
        ax.set_xticklabels([locus_label[loc] for loc in loci])
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("exact recall")
        ax.set_title("Per-locus accuracy (mono-allelic)", fontweight="bold")
        ax.legend(fontsize=8)
        save(fig, f"panel_perlocus_accuracy{suffix}")

    summ = pd.DataFrame(
        [
            {k: r.get(k) for k in ("label", "exact", "aa", "auc", "recovery", "b_gt", "b_novel", "b_nnovel", "b_decoy")}
            for r in data
        ]
    )
    summ.to_csv(f"{OUTDIR}/benchmark_summary{suffix}.csv", index=False)
    print(f"panels -> {OUTDIR}")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    app()
