"""Visualise peptide-set overlap across the 18 individuals, per sequence category.

Pipeline
--------
::

    results/peptides_classified.parquet  +  results/validated_candidates.tsv
           |
           v
    results/figures/fig_share_distribution.png
    results/figures/fig_pairwise_jaccard.png
    results/figures/fig_upset_{validated,noncanonical}.png
    results/overlap_summary.tsv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import typer
import upsetplot
from loguru import logger
from plasma_bcr_data import (
    DEFAULT_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    FIGURES_DIR,
    N_INDIVIDUALS,
    RESULTS_DIR,
    load_classified,
)

app = typer.Typer(add_completion=False)

CATEGORIES = (
    ("canonical_other", "Canonical (non-Ig)"),
    ("canonical_ig_constant", "Ig constant germline"),
    ("canonical_ig_variable", "Ig variable germline"),
    ("non_canonical", "Non-canonical (de novo only)"),
    ("validated_bcr_v", "Validated BCR-V-region"),
)
CAT_COLOR = {
    "canonical_other": "#90a4ae",
    "canonical_ig_constant": "#5e35b1",
    "canonical_ig_variable": "#1976d2",
    "non_canonical": "#f57c00",
    "validated_bcr_v": "#c62828",
}


def build_category_dict(results_dir: Path, score_cutoff: float, min_len: int) -> dict[str, dict[int, set[str]]]:
    """Return ``category -> {individual -> set of peptides}`` for each category."""
    df = load_classified()
    df = df[(df["score"] >= score_cutoff) & (df["pep_len"] >= min_len)]
    out: dict[str, dict[int, set[str]]] = {}
    for cat, _ in CATEGORIES:
        if cat == "validated_bcr_v":
            continue
        sub = df[df["category"] == cat]
        out[cat] = {int(ind): set(g["peptide"]) for ind, g in sub.groupby("individual")}

    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    out["validated_bcr_v"] = {int(ind): set(g["peptide"]) for ind, g in val.groupby("individual")}

    for d in out.values():
        for i in range(1, N_INDIVIDUALS + 1):
            d.setdefault(i, set())
    return out


def share_distribution_plot(cat_sets: dict, outpath: Path) -> pd.DataFrame:
    """Histogram of how many individuals share each peptide, per category."""
    rows = []
    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(18, 3.7), sharey=False)
    for ax, (cat, label) in zip(axes, CATEGORIES):
        ctr: dict[str, int] = {}
        for peps in cat_sets[cat].values():
            for p in peps:
                ctr[p] = ctr.get(p, 0) + 1
        if not ctr:
            ax.set_title(f"{label}\n(empty)")
            ax.axis("off")
            continue
        full = pd.Series(0, index=range(1, N_INDIVIDUALS + 1), dtype=int)
        full.update(pd.Series(ctr).value_counts().sort_index())
        for k, count in full.items():
            rows.append({"category": cat, "n_individuals_sharing": int(k), "n_peptides": int(count)})
        ax.bar(full.index, full.values, color=CAT_COLOR[cat], edgecolor="white")
        ax.set_xticks(range(1, N_INDIVIDUALS + 1, 2))
        ax.set_xlabel("# individuals sharing")
        ax.set_title(f"{label}\nn={sum(full.values):,} peptides", fontsize=9)
        if cat == CATEGORIES[0][0]:
            ax.set_ylabel("# peptides")
        cum = np.cumsum(full.values)
        med = np.arange(1, N_INDIVIDUALS + 1)[np.searchsorted(cum, cum[-1] / 2)]
        ax.axvline(med, color="black", ls="--", lw=0.8, alpha=0.6)
        ax.text(med, ax.get_ylim()[1] * 0.85, f"median={med}", rotation=90, fontsize=7, va="top", ha="right")
    fig.suptitle("How many of the 18 individuals share each peptide, by category", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"saved {outpath}")
    return pd.DataFrame(rows)


def pairwise_jaccard_plot(cat_sets: dict, outpath: Path) -> None:
    """Pairwise Jaccard heatmaps for the non-canonical and validated sets."""
    pairs = [("non_canonical", "Non-canonical (de novo only)"), ("validated_bcr_v", "Validated BCR-V-region")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (cat, title) in zip(axes, pairs):
        d = cat_sets[cat]
        inds = sorted(d.keys())
        jac = np.zeros((len(inds), len(inds)))
        for i, a in enumerate(inds):
            for j, b in enumerate(inds):
                union = len(d[a] | d[b])
                jac[i, j] = len(d[a] & d[b]) / union if union else 0.0
        sns.heatmap(
            jac, ax=ax, cmap="rocket_r", vmin=0, xticklabels=inds, yticklabels=inds, cbar_kws={"label": "Jaccard"}
        )
        ax.set_title(f"{title}\nn(pep) per indiv: {min(len(s) for s in d.values())}-{max(len(s) for s in d.values())}")
        ax.set_xlabel("Individual")
        ax.set_ylabel("Individual")
    fig.tight_layout()
    fig.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"saved {outpath}")


def upset_plot(cat_sets: dict, cat: str, label: str, outpath: Path, top_n: int = 20, min_size: int = 1) -> None:
    """UpSet plot of the most-shared peptide patterns for a category."""
    pep_to_inds: dict[str, set[int]] = {}
    for ind, peps in cat_sets[cat].items():
        for p in peps:
            pep_to_inds.setdefault(p, set()).add(ind)
    if not pep_to_inds:
        logger.warning(f"empty for {cat}; skipping upset")
        return
    memberships = [[f"Ind{ind:02d}" for ind in sorted(inds)] for inds in pep_to_inds.values()]
    data = upsetplot.from_memberships(memberships, data=[1] * len(memberships))
    fig = plt.figure(figsize=(15, 7))
    upsetplot.UpSet(
        data,
        sort_by="cardinality",
        show_counts=True,
        min_subset_size=min_size,
        subset_size="sum",
        max_subset_rank=top_n,
    ).plot(fig=fig)
    fig.suptitle(f"UpSet: shared peptide patterns - {label}", y=1.01, fontsize=11)
    fig.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"saved {outpath}")


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory"),
    figures_dir: Path = typer.Option(FIGURES_DIR, "--figures-dir", help="Output figures directory"),
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Score cutoff"),
    min_len: int = typer.Option(DEFAULT_MIN_LEN, "--min-len", help="Minimum peptide length"),
) -> None:
    """Render the cross-individual overlap figures and overlap_summary.tsv."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    cat_sets = build_category_dict(results_dir, score_cutoff, min_len)
    for cat, _ in CATEGORIES:
        sizes = [len(cat_sets[cat][i]) for i in range(1, N_INDIVIDUALS + 1)]
        total_unique = len({p for s in cat_sets[cat].values() for p in s})
        logger.info(f"  {cat:<22} per-individual min={min(sizes)} max={max(sizes)} total_unique={total_unique}")

    share_df = share_distribution_plot(cat_sets, figures_dir / "fig_share_distribution.png")
    share_df.to_csv(results_dir / "overlap_summary.tsv", sep="\t", index=False)
    pairwise_jaccard_plot(cat_sets, figures_dir / "fig_pairwise_jaccard.png")
    upset_plot(
        cat_sets,
        "validated_bcr_v",
        "Validated BCR-V-region peptides",
        figures_dir / "fig_upset_validated.png",
        top_n=20,
    )
    upset_plot(
        cat_sets,
        "non_canonical",
        "All non-canonical (de novo only) peptides",
        figures_dir / "fig_upset_noncanonical.png",
        top_n=25,
        min_size=15,
    )


if __name__ == "__main__":
    app()
