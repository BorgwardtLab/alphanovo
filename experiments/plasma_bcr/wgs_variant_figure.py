"""Figure for the WGS personalized-proteome variant recovery (E6).

Reads ``21_wgs_variants/{recovery_matrix,recovered_variants,donor_mapping}.tsv`` and
renders one panel:

- a plasma-donor x WGS-donor recovery heatmap, columns reordered so the inferred mapping
  lands on the diagonal (diagonal >> off-diagonal = donor-specificity), with the matched
  cells outlined;
- a per-donor bar of private (cohort-unique) vs shared recovered variants;
- the worked donor-private recoveries (gene, change, de novo peptide) as a caption.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import panels
import typer
from loguru import logger
from matplotlib.patches import Rectangle
from plasma_bcr_data import RESULTS_DIR

app = typer.Typer(add_completion=False)


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results dir with 21_wgs_variants/"),
    figures_dir: Path = typer.Option(None, "--figures-dir", help="Output dir (default <results_dir>/figures)"),
    formats: str = typer.Option("png,pdf,svg", "--formats", help="Output formats (comma list)"),
) -> None:
    """Render the variant-recovery panel."""
    d = results_dir / "21_wgs_variants"
    figures_dir = figures_dir or results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fmts = [f.strip() for f in formats.split(",") if f.strip()]

    mat = pd.read_csv(d / "recovery_matrix.tsv", sep="\t", index_col=0)
    rec = pd.read_csv(d / "recovered_variants.tsv", sep="\t")
    mapping = pd.read_csv(d / "donor_mapping.tsv", sep="\t").set_index("plasma")
    # Strict identity pairing: rows = matched plasma donors (form the diagonal) then any
    # unmatched one (e.g. Ind4, no s04); columns = their WGS sample then the rest (e.g.
    # unmatched s19). Only the matched cells get outlined below.
    matched = [(p, mapping.loc[p, "wgs"]) for p in mat.index if p in mapping.index]
    plasma = [p for p, _ in matched] + [p for p in mat.index if p not in mapping.index]
    matched_cols = [s for _, s in matched]
    order = matched_cols + [c for c in mat.columns if c not in matched_cols]
    heat = mat.loc[plasma, order]

    panels.apply_style()  # share the A-E Nature/Science style: matched fonts, thin spines, pdf.fonttype 42
    fig, (axh, axb) = plt.subplots(1, 2, figsize=(10.6, 4.5), gridspec_kw={"width_ratios": [3.0, 1.4], "wspace": 0.13})
    im = axh.imshow(heat.to_numpy(), cmap="Blues", aspect="auto")
    axh.set_xticks(range(len(order)))
    axh.set_xticklabels(order, rotation=90, fontsize=6)
    axh.set_yticks(range(len(plasma)))
    axh.set_yticklabels(plasma, fontsize=6)
    axh.set_xlabel("WGS donor (mapped first)")
    axh.set_ylabel("plasma donor (de novo)")
    axh.set_title("AlphaNovo recovery of WGS variants (count)", fontsize=9)
    for i in range(len(matched)):  # outline only the identity-matched (Ind_i = s_i) diagonal cells
        axh.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#d62728", lw=1.4))
    fig.colorbar(im, ax=axh, fraction=0.046, pad=0.02, label="recovered variants")

    # per-donor private vs shared recovered variants
    by = (
        rec.assign(kind=rec["private"].map({True: "private", False: "shared"}))
        .groupby(["plasma", "kind"])["change"]
        .nunique()
        .unstack(fill_value=0)
    )
    by = by.reindex(plasma, fill_value=0)
    bottoms = by.get("shared", pd.Series(0, index=by.index))
    axb.barh(range(len(by)), bottoms, color="#9ecae1", label="shared")
    axb.barh(range(len(by)), by.get("private", 0), left=bottoms, color="#d62728", label="private")
    axb.set_yticks(range(len(by)))
    axb.set_yticklabels(by.index, fontsize=6)
    axb.invert_yaxis()
    axb.set_xlabel("recovered variants")
    axb.set_title("per donor", fontsize=9)
    axb.legend(fontsize=7, frameon=False)
    axb.spines[["top", "right"]].set_visible(False)

    heroes = rec[rec["private"]].drop_duplicates(["gene", "change"]).head(4)
    cap = "  |  ".join(f"{r.plasma}: {r.gene} {r.change}" for r in heroes.itertuples())
    fig.suptitle("Donor-private germline variants read off plasma by AlphaNovo:  " + cap, fontsize=8, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for fmt in fmts:
        fig.savefig(figures_dir / f"panel_F_wgs_variant_recovery.{fmt}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    logger.info(
        f"wrote {figures_dir}/panel_F_wgs_variant_recovery.* ({len(rec)} recoveries, "
        f"{int(rec['private'].sum())} private)"
    )


if __name__ == "__main__":
    app()
