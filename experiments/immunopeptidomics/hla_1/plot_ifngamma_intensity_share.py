"""Composition of the immunopeptidome by peptide origin: share of peptides, spectra, and MS intensity.

Pooled over the experiment (so each metric sums to 100%), peptides are classified by origin:
  - Reference   : maps only to reference proteins;
  - Shared      : maps to both reference and AlphaNovo (recovered/canonical);
  - AlphaNovo   : maps only to AlphaNovo entries (novel);
  - Unannotated : detected in the h5ad but absent from the new peptide_report (not in the new search).
Three metrics per origin: % of unique peptides, % of detections (the DIA analog of spectral count =
peptide x sample observations), and % of summed linear MS intensity (2^log2). 100%-stacked bars.
Reads h5ad + peptide_report via ifngamma_config.yaml. Pure plotting.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import yaml
from loguru import logger
from plot_ifngamma_twoway import origin_sets

from alphanovo.utils.figures.config import apply_style

HERE = Path(__file__).parent
CFG = yaml.safe_load((HERE / "ifngamma_config.yaml").read_text())
H5AD = Path(CFG["plate1_dir"]) / CFG["h5ad"]
PEPTIDE_REPORT = Path(CFG["plate1_dir"]) / CFG["peptide_report"]
OUTDIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_1/a375")

# stack order bottom -> top
CLASSES = [
    ("reference", "Reference", "#9e9e9e"),
    ("unannotated", "Unannotated", "#cbb89b"),
    ("shared", "Shared (recovered)", "#d9a441"),
    ("alphanovo", "AlphaNovo-specific", "#2a9d8f"),
]
METRICS = [("peptides", "% of\npeptides"), ("spectra", "% of\nspectra"), ("intensity", "% of MS\nintensity")]


def main() -> None:
    apply_style()
    adata = ad.read_h5ad(H5AD)
    dense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    det = ~np.isnan(dense)
    lin = np.where(det, np.power(2.0, dense), 0.0)
    masks = {k: np.asarray(adata.var_names.isin(v)) for k, v in origin_sets(PEPTIDE_REPORT).items()}
    masks["unannotated"] = ~(masks["reference"] | masks["shared"] | masks["alphanovo"])
    det_any = det.any(axis=0)

    totals = {"peptides": det_any.sum(), "spectra": det.sum(), "intensity": lin.sum()}
    frac = {}  # (metric, class) -> percent
    for cls, _, _ in CLASSES:
        m = masks[cls]
        frac[("peptides", cls)] = 100 * (det_any & m).sum() / totals["peptides"]
        frac[("spectra", cls)] = 100 * det[:, m].sum() / totals["spectra"]
        frac[("intensity", cls)] = 100 * lin[:, m].sum() / totals["intensity"]
        logger.info(
            f"{cls:12} peptides {frac[('peptides', cls)]:.2f}%  spectra {frac[('spectra', cls)]:.2f}%  intensity {frac[('intensity', cls)]:.2f}%"
        )

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    x = np.arange(len(METRICS))
    for metric, _ in METRICS:  # sanity: each sums to 100
        assert abs(sum(frac[(metric, c)] for c, _, _ in CLASSES) - 100) < 1e-6
    bottoms = np.zeros(len(METRICS))
    for cls, clabel, color in CLASSES:
        vals = np.array([frac[(m, cls)] for m, _ in METRICS])
        ax.bar(x, vals, bottom=bottoms, width=0.62, color=color, edgecolor="white", linewidth=0.6, label=clabel)
        for xi, (v, b) in enumerate(zip(vals, bottoms, strict=True)):
            if v >= 3.0:  # only label segments tall enough to hold text
                ax.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color="#2e3440")
        bottoms += vals

    # AlphaNovo + Shared are thin top slivers -> annotate their exact values above each bar
    for xi, (metric, _) in enumerate(METRICS):
        an, sh = frac[(metric, "alphanovo")], frac[(metric, "shared")]
        ax.annotate(
            f"AN {an:.1f}%\nshared {sh:.1f}%",
            xy=(xi, 100),
            xytext=(xi, 108),
            fontsize=6,
            color="#2a9d8f",
            ha="center",
            va="bottom",
            arrowprops={"arrowstyle": "-", "color": "#2a9d8f", "lw": 0.5},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in METRICS], fontsize=9)
    ax.set_ylabel("% of immunopeptidome (pooled)", fontsize=9)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title("Immunopeptidome composition by peptide origin", fontweight="bold", fontsize=10)
    ax.legend(
        loc="center left", bbox_to_anchor=(1.16, 0.5), frameon=False, fontsize=7.5, title="origin", title_fontsize=8
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        fig.savefig(
            OUTDIR / f"ifngamma_origin_composition.{fmt}", dpi=300 if fmt == "png" else None, bbox_inches="tight"
        )
    plt.close(fig)
    logger.info(f"saved ifngamma_origin_composition to {OUTDIR}")


if __name__ == "__main__":
    main()
