"""Two-way IFN-gamma comparison: per-sample peptide count and mean intensity across peptide origin, +/- IFN-gamma.

Peptides are classified from peptide_report's Proteins column into three origins:
  - Reference-specific : no mapped protein is an AlphaNovo entry (canonical);
  - Shared (recovered) : maps to both AlphaNovo and reference entries (AlphaNovo prediction that also exists
                         in the reference);
  - AlphaNovo-specific : every mapped protein is an AlphaNovo entry (predicted, absent from reference -> novel).
Two grouped panels -- detected-peptide count (log y) and mean detected log-intensity -- crossed by condition
(baseline = no IFN-gamma, treated = +IFN-gamma) and origin, with the within-origin IFN-gamma effect
(Mann-Whitney) annotated. Reads the h5ad + peptide_report via ifngamma_config.yaml. Pure plotting.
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
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

from alphanovo.utils.figures.config import apply_style

HERE = Path(__file__).parent
CFG = yaml.safe_load((HERE / "ifngamma_config.yaml").read_text())
H5AD = Path(CFG["plate1_dir"]) / CFG["h5ad"]
PEPTIDE_REPORT = Path(CFG["plate1_dir"]) / CFG["peptide_report"]
OUTDIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_1/a375")

CONDITIONS = [("baseline", "no IFN-γ"), ("treated", "IFN-γ")]  # noqa: RUF001  (gamma is intentional figure text)
SUBSETS = [
    ("reference", "Reference-specific", "#9e9e9e"),
    ("alphanovo", "AlphaNovo-specific", "#2a9d8f"),
]


def origin_sets(peptide_report: Path) -> dict[str, set[str]]:
    """Peptide sequences by origin: reference-specific, shared (both), alphanovo-specific."""

    def parse(value: object) -> list[str]:
        if pd.isna(value):
            return []
        try:
            parsed = ast.literal_eval(str(value))
        except (SyntaxError, ValueError):
            return [str(value)]
        return [str(item) for item in parsed] if isinstance(parsed, list) else [str(parsed)]

    df = pd.read_csv(peptide_report, sep="\t", usecols=["sequence", "Proteins"])
    lists = df["Proteins"].map(parse)
    has_an = lists.map(lambda ps: any("alphanovo" in p.lower() for p in ps))
    has_ref = lists.map(lambda ps: any("alphanovo" not in p.lower() for p in ps))
    return {
        "reference": set(df.loc[has_ref & ~has_an, "sequence"].astype(str)),
        "shared": set(df.loc[has_an & has_ref, "sequence"].astype(str)),
        "alphanovo": set(df.loc[has_an & ~has_ref, "sequence"].astype(str)),
    }


def render_twoway(
    values: dict[tuple[str, str], np.ndarray], ylabel: str, title: str, out_stem: str, *, logy: bool
) -> None:
    """Grouped box (condition x origin) with within-origin IFN-gamma Mann-Whitney annotation."""
    apply_style()
    fig, ax = plt.subplots(figsize=(4.9, 4.2))
    width, gap = 0.36, 0.46
    offsets = [(si - (len(SUBSETS) - 1) / 2) * gap for si in range(len(SUBSETS))]
    rng = np.random.default_rng(0)
    centers = []
    for gi, (cond, clabel) in enumerate(CONDITIONS):
        center = 1.0 + gi * 2.0
        centers.append((center, clabel))
        for (sub, _, color), off in zip(SUBSETS, offsets, strict=True):
            pos = center + off
            y = values[(sub, cond)]
            y = y[~np.isnan(y)]
            bp = ax.boxplot(
                [y],
                positions=[pos],
                widths=width,
                showfliers=False,
                patch_artist=True,
                medianprops={"color": "#2e3440", "linewidth": 1.1},
                whiskerprops={"color": "#666666"},
                capprops={"color": "#666666"},
            )
            bp["boxes"][0].set_facecolor(color)
            bp["boxes"][0].set_alpha(0.35)
            bp["boxes"][0].set_edgecolor(color)
            ax.scatter(
                pos + (rng.random(len(y)) - 0.5) * width * 0.7,
                y,
                s=8,
                color=color,
                edgecolor="white",
                linewidth=0.25,
                zorder=3,
            )

    stats = []
    for sub, slabel, _ in SUBSETS:
        b = values[(sub, "baseline")]
        t = values[(sub, "treated")]
        _, p = mannwhitneyu(b[~np.isnan(b)], t[~np.isnan(t)], alternative="two-sided")
        stats.append(f"{slabel.split()[0].split('-')[0]} p={p:.2g}")
        logger.info(
            f"{out_stem} | {slabel}: baseline median {np.nanmedian(b):.3g}, treated {np.nanmedian(t):.3g}, MWU p={p:.3g}"
        )

    if logy:
        ax.set_yscale("log")
    ax.set_xticks([c for c, _ in centers])
    ax.set_xticklabels([lbl for _, lbl in centers], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(title, fontweight="bold", fontsize=9.5)
    ax.text(0.5, 1.11, "IFNγ effect:  " + "   ".join(stats), transform=ax.transAxes, ha="center", va="top", fontsize=7)  # noqa: RUF001
    ax.legend(
        handles=[Patch(facecolor=c, alpha=0.55, edgecolor=c, label=lbl) for _, lbl, c in SUBSETS],
        loc="upper left",
        frameon=False,
        fontsize=7,
        ncol=1,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        out = OUTDIR / f"{out_stem}.{fmt}"
        fig.savefig(out, dpi=300 if fmt == "png" else None, bbox_inches="tight")
        logger.info(f"saved {out}")
    plt.close(fig)


def main() -> None:
    adata = ad.read_h5ad(H5AD)
    dense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    sets = origin_sets(PEPTIDE_REPORT)
    subset_masks = {name: np.asarray(adata.var_names.isin(seqs)) for name, seqs in sets.items()}
    logger.info("; ".join(f"{name}: {int(m.sum()):,}" for name, m in subset_masks.items()) + f" of {adata.n_vars:,}")

    counts: dict[tuple[str, str], np.ndarray] = {}
    intensities: dict[tuple[str, str], np.ndarray] = {}
    for sub, mask in subset_masks.items():
        for cond, _ in CONDITIONS:
            rows = (adata.obs["condition"] == cond).to_numpy()
            block = dense[np.ix_(rows, mask)]
            counts[(sub, cond)] = (~np.isnan(block)).sum(axis=1).astype(float)
            with np.errstate(invalid="ignore"):
                intensities[(sub, cond)] = np.nanmean(block, axis=1)

    count_title = "IFN-γ peptide count by origin"  # noqa: RUF001
    intensity_title = "IFN-γ peptide intensity by origin"  # noqa: RUF001
    render_twoway(counts, "detected peptides per sample", count_title, "ifngamma_twoway_count", logy=True)
    render_twoway(
        intensities, "mean detected log-intensity per sample", intensity_title, "ifngamma_twoway_intensity", logy=False
    )


if __name__ == "__main__":
    main()
