"""Venn diagrams of Reference vs AlphaNovo immunopeptides: one pooled over the experiment and one per sample.

Two sets: Reference (peptide maps to >=1 reference protein) and AlphaNovo (maps to >=1 AlphaNovo entry); the
intersection is the shared/recovered peptides. Circles are area-proportional with count labels (reference
peptides vastly outnumber AlphaNovo-specific ones, so the AlphaNovo circle is small). Per-sample panels are
restricted to peptides
detected (non-NaN) in that sample. Reads h5ad + peptide_report via ifngamma_config.yaml. Pure plotting.
"""

import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import yaml
from loguru import logger
from matplotlib_venn import venn2

from alphanovo.utils.figures.config import apply_style

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from plot_ifngamma_twoway import origin_sets  # noqa: E402  (reference/shared/alphanovo sequence sets)

CFG = yaml.safe_load((HERE / "ifngamma_config.yaml").read_text())
H5AD = Path(CFG["plate1_dir"]) / CFG["h5ad"]
PEPTIDE_REPORT = Path(CFG["plate1_dir"]) / CFG["peptide_report"]
OUTDIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_1/a375")
SET_COLORS = ("#9e9e9e", "#2a9d8f")  # Reference, AlphaNovo


def draw_venn(ax: plt.Axes, ref_only: int, an_only: int, shared: int, title: str, *, labels: bool, fs: float) -> None:  # noqa: PLR0913
    """Area-proportional Reference-vs-AlphaNovo Venn on ``ax`` (subsets = ref-only, AN-only, shared)."""
    v = venn2(
        subsets=(ref_only, an_only, shared),
        set_labels=("Reference", "AlphaNovo") if labels else ("", ""),
        set_colors=SET_COLORS,
        alpha=0.5,
        ax=ax,
    )
    for region in ("10", "01", "11"):
        lbl = v.get_label_by_id(region)
        if lbl is not None:
            lbl.set_fontsize(fs)
    # area-proportional makes the tiny AlphaNovo circle's labels (shared / AN-only) collide -> spread them
    l11, l01 = v.get_label_by_id("11"), v.get_label_by_id("01")
    if l11 is not None and l01 is not None:
        (x1, y1), (x0, y0) = l11.get_position(), l01.get_position()
        if abs(x0 - x1) < 0.15:
            l11.set_position((min(x0, x1) - 0.05, y1))
            l11.set_ha("right")
            l01.set_position((max(x0, x1) + 0.10, y0))
            l01.set_ha("left")
    if labels:
        for text in v.set_labels or []:
            if text is not None:
                text.set_fontsize(fs + 1)
    ax.set_title(title, fontsize=fs)


def counts(detected_row: np.ndarray, masks: dict[str, np.ndarray]) -> tuple[int, int, int]:
    """(reference-only, alphanovo-only, shared) detected-peptide counts for a boolean detection vector."""
    return (
        int((detected_row & masks["reference"]).sum()),
        int((detected_row & masks["alphanovo"]).sum()),
        int((detected_row & masks["shared"]).sum()),
    )


def main() -> None:
    apply_style()
    adata = ad.read_h5ad(H5AD)
    dense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    detected = ~np.isnan(dense)
    masks = {name: np.asarray(adata.var_names.isin(seqs)) for name, seqs in origin_sets(PEPTIDE_REPORT).items()}
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # pooled over the whole experiment (peptides detected in any sample)
    any_det = detected.any(axis=0)
    ro, ao, sh = counts(any_det, masks)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    draw_venn(ax, ro, ao, sh, f"All {adata.n_obs} samples pooled", labels=True, fs=11)
    fig.suptitle("Reference vs AlphaNovo immunopeptides", fontweight="bold", fontsize=11)
    for fmt in ("png", "pdf"):
        fig.savefig(OUTDIR / f"ifngamma_venn_overall.{fmt}", dpi=300 if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"overall pooled: reference-only={ro:,} shared={sh:,} alphanovo-only={ao:,}")

    # one Venn per sample, ordered by cell line then condition
    obs = adata.obs.reset_index(drop=True)
    order = obs.sort_values(["cell_line", "condition"]).index.to_list()
    ncol = 8
    nrow = math.ceil(len(order) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.7 * ncol, 1.7 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, idx in zip(axes, order, strict=False):
        ro, ao, sh = counts(detected[idx], masks)
        cond = "IFNγ" if obs.loc[idx, "condition"] == "treated" else "ctrl"  # noqa: RUF001
        draw_venn(ax, ro, ao, sh, f"{obs.loc[idx, 'cell_line']} {cond}", labels=False, fs=6)
    for ax in axes[len(order) :]:
        ax.set_visible(False)
    fig.suptitle("Reference (grey) vs AlphaNovo (teal) immunopeptides per sample", fontweight="bold", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    for fmt in ("png", "pdf"):
        fig.savefig(OUTDIR / f"ifngamma_venn_per_sample.{fmt}", dpi=200 if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"saved ifngamma_venn_overall + ifngamma_venn_per_sample ({len(order)} samples) to {OUTDIR}")


if __name__ == "__main__":
    main()
