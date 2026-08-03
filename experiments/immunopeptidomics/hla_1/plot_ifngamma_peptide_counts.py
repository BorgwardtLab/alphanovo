"""Box plots of detected immunopeptides per sample, IFN-gamma-treated vs baseline.

Counts detected peptides per sample (non-NaN entries in the paired immunopeptidome AnnData) and
compares the two conditions (baseline = no IFN-gamma, treated = +IFN-gamma). Produces two panels:
all peptides, and AlphaNovo-only peptides (h5ad peptides intersected with the alphanovo_only set of
peptide_report). Reads the same h5ad + peptide_report as the other IFN-gamma panels via
ifngamma_config.yaml. Pure plotting; runs on the login node.
"""

import ast
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy.stats import mannwhitneyu

from alphanovo.utils.figures.config import apply_style

HERE = Path(__file__).parent
CFG = yaml.safe_load((HERE / "ifngamma_config.yaml").read_text())
H5AD = Path(CFG["plate1_dir"]) / CFG["h5ad"]
PEPTIDE_REPORT = Path(CFG["plate1_dir"]) / CFG["peptide_report"]
OUTDIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_1/a375")

CONDITIONS = [("baseline", "no IFN-γ"), ("treated", "IFN-γ")]  # noqa: RUF001  (gamma is intentional figure text)
COLORS = {"baseline": "#9e9e9e", "treated": "#2a9d8f"}


def alphanovo_only_set(peptide_report: Path) -> set[str]:
    """Peptide sequences whose Proteins are entirely AlphaNovo entries (matches load_ifngamma_allowed_peptides)."""

    def parse(value: object) -> list[str]:
        if pd.isna(value):
            return []
        try:
            parsed = ast.literal_eval(str(value))
        except (SyntaxError, ValueError):
            return [str(value)]
        return [str(item) for item in parsed] if isinstance(parsed, list) else [str(parsed)]

    df = pd.read_csv(peptide_report, sep="\t", usecols=["sequence", "Proteins"])
    protein_lists = df["Proteins"].map(parse)
    mask = protein_lists.map(lambda ps: bool(ps) and all("alphanovo" in p.lower() for p in ps))
    return set(df.loc[mask, "sequence"].astype(str))


def render(groups: dict[str, np.ndarray], ylabel: str, title: str, out_stem: str) -> None:
    """Box + jittered points for baseline vs treated with a Mann-Whitney annotation; saves png + pdf."""
    _, p = mannwhitneyu(groups["baseline"], groups["treated"], alternative="two-sided")
    fig, ax = plt.subplots(figsize=(3.2, 3.8))
    positions = [1, 2]
    bp = ax.boxplot(
        [groups[c] for c, _ in CONDITIONS],
        positions=positions,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#2e3440", "linewidth": 1.3},
        whiskerprops={"color": "#666666"},
        capprops={"color": "#666666"},
    )
    for patch, (cond, _) in zip(bp["boxes"], CONDITIONS, strict=True):
        patch.set_facecolor(COLORS[cond])
        patch.set_alpha(0.35)
        patch.set_edgecolor(COLORS[cond])

    rng = np.random.default_rng(0)
    for pos, (cond, _) in zip(positions, CONDITIONS, strict=True):
        y = groups[cond]
        ax.scatter(
            pos + (rng.random(len(y)) - 0.5) * 0.3,
            y,
            s=16,
            color=COLORS[cond],
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        ax.text(pos, y.max(), f"med {int(np.median(y)):,}\nn={len(y)}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(positions)
    ax.set_xticklabels([lbl for _, lbl in CONDITIONS], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.text(0.5, 1.10, f"Mann-Whitney p = {p:.2g}", transform=ax.transAxes, ha="center", va="top", fontsize=8)
    ax.set_ylim(0, max(groups["treated"].max(), groups["baseline"].max()) * 1.18)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        out = OUTDIR / f"{out_stem}.{fmt}"
        fig.savefig(out, dpi=300 if fmt == "png" else None, bbox_inches="tight")
        logger.info(f"saved {out}")
    plt.close(fig)
    logger.info(
        f"{out_stem}: baseline median {int(np.median(groups['baseline'])):,} (n={len(groups['baseline'])}); "
        f"treated median {int(np.median(groups['treated'])):,} (n={len(groups['treated'])}); p={p:.3g}"
    )


def main() -> None:
    apply_style()
    adata = ad.read_h5ad(H5AD)
    dense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    detected = ~np.isnan(dense)  # samples x peptides

    an_only = alphanovo_only_set(PEPTIDE_REPORT)
    an_mask = np.asarray(adata.var_names.isin(an_only))
    logger.info(f"AlphaNovo-only peptides in h5ad: {int(an_mask.sum()):,} of {adata.n_vars:,}")

    for counts, ylabel, title, stem in [
        (
            detected.sum(axis=1),
            "detected peptides per sample",
            "Immunopeptidome depth per sample",
            "ifngamma_peptide_counts",
        ),
        (
            detected[:, an_mask].sum(axis=1),
            "detected AlphaNovo-only peptides per sample",
            "AlphaNovo-only immunopeptides per sample",
            "ifngamma_peptide_counts_alphanovo_only",
        ),
    ]:
        adata.obs["n_pep"] = counts
        groups = {c: adata.obs.loc[adata.obs["condition"] == c, "n_pep"].to_numpy() for c, _ in CONDITIONS}
        render(groups, ylabel, title, stem)


if __name__ == "__main__":
    main()
