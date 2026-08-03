"""Per-DRB1 binding-core motif mirror for PXD006939: reference (top) vs AlphaNovo de novo (bottom).

The reference motif is the eluted-ligand binding cores from ``mhc_classII_59alleles.zip``; the de novo
motif is built from AlphaNovo's NetMHCIIpan binding cores (peptides it predicted on carrying samples that
NetMHCIIpan calls binders, %Rank_EL<=5), aligned by the same NetMHCIIpan core register. A high match means
AlphaNovo's accepted binders carry the canonical allele motif. Reads the materialized cores table.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_core_motifs
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
from logo import Y_MAX_BITS, draw_logo_stack, style_axes
from motifs import (
    atlas_reference_cores,
    cores_to_heights,
    ic_weighted_similarity,
)
from panel_style import DBL_W, apply_panel_style, model_color, save_tile

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
CORES = f"{IMMUNO}/pxd6939_bench/nmii_cores.parquet"
DENOVO_SET = "alphanovo"
BINDER_RANK = 5.0


def main() -> None:
    apply_panel_style()
    df = pd.read_parquet(CORES)
    alleles = sorted(df["allele"].unique())

    ncols, nrows = 2, (len(alleles) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(DBL_W, DBL_W * 1.25))
    axes = axes.ravel()

    for ax, allele in zip(axes, alleles, strict=False):
        ref_heights, ref_freq = cores_to_heights(atlas_reference_cores(allele))
        dn = df[(df["allele"] == allele) & (df["set"] == DENOVO_SET) & (df["rank_el"] <= BINDER_RANK)]
        dn_heights, dn_freq = cores_to_heights(dn["core"].astype(str).tolist())

        draw_logo_stack(ax, ref_heights, baseline=0.0, direction=1)
        draw_logo_stack(ax, dn_heights, baseline=0.0, direction=-1)
        ax.axhline(0.0, color="#444444", linewidth=0.8)

        sim, _ = ic_weighted_similarity(dn_freq, ref_freq)
        ax.set_title(f"{allele}   (ρ={sim:.2f}, n={len(dn):,})")  # noqa: RUF001
        ax.set_xlim(0.5, 9.5)
        ax.set_ylim(-Y_MAX_BITS, Y_MAX_BITS)
        ax.set_xticks(range(1, 10))
        ax.set_xticklabels([str(p) for p in range(1, 10)], fontsize=6.5)
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.set_yticklabels(["4", "2", "0", "2", "4"], fontsize=6.5)
        style_axes(ax)

    for ax in axes[len(alleles) :]:
        ax.set_visible(False)

    fig.text(
        0.015,
        0.5,
        "reference (up) · AlphaNovo de novo (down)   —   bits",
        rotation=90,
        va="center",
        color=model_color("alphanovo"),
    )
    fig.suptitle("PXD006939 HLA-II per-DRB1 binding-core motifs: reference vs AlphaNovo de novo")
    fig.tight_layout(rect=(0.03, 0, 1, 0.99))

    out_path = save_tile(fig, "pxd6939_hla2_core_motifs")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
