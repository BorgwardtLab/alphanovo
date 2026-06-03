"""Supplementary figures for the biological-validation main figure.

- S1  matching null: observed donor-specific count vs shuffled-peptide and
      shuffled-repertoire nulls, with p-values and empirical FDR.
- S2  depth rarefaction/full-depth caveat: donor-specific vs public peptides as BCR
      repertoire depth increases.
- S3  UpSet sharing: exact donor-sharing patterns among same-donor BCR-supported
      non-canonical peptides.

Run the compute steps first so their TSVs exist::

    uv run python experiments/plasma_bcr/13_matching_null.py --n-shuffles 100 --workers 8
    uv run python experiments/plasma_bcr/12_depth_rarefaction.py --depths 2000,5000,10000,20000,34000,50000,100000,200000,500000,1000000,2000000

Outputs (under ``results/figures``)
-----------------------------------
supp_null.png  supp_upset_bcr_supported.png  supp_rarefaction.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import panels
import typer
from loguru import logger
from plasma_bcr_data import FIGURES_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory for null and UpSet inputs"),
    figures_dir: Path = typer.Option(FIGURES_DIR, "--figures-dir", help="Output figures directory"),
    rarefaction_results_dir: Path | None = typer.Option(
        None,
        "--rarefaction-results-dir",
        help="Results directory containing 12_depth_rarefaction; default uses sibling results_fulldepth when present.",
    ),
) -> None:
    """Render the null (S1) and depth-rarefaction (S2) supplementary figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    panels.apply_style()

    try:
        draws, summ = panels.load_null(results_dir)
        fig, ax = plt.subplots(figsize=(9.0, 4.2))
        panels.draw_null(ax, draws, summ)
        fig.suptitle("S1  Statistical support for donor-specific BCR matching", fontsize=9.5, fontweight="bold")
        panels.scale_figure_text(fig)
        fig.tight_layout()
        fig.savefig(figures_dir / "supp_null.png")
        plt.close(fig)
        logger.info(f"saved {figures_dir / 'supp_null.png'}")
    except FileNotFoundError as e:
        logger.warning(f"Skipping S1 null figure: {e}. Run 13_matching_null.py first.")

    try:
        memberships = panels.load_bcr_supported_memberships(results_dir)
        fig = plt.figure(figsize=(14.0, 8.0))
        panels.draw_bcr_supported_upset(fig, memberships)
        panels.scale_figure_text(fig)
        fig.savefig(figures_dir / "supp_upset_bcr_supported.png")
        plt.close(fig)
        logger.info(f"saved {figures_dir / 'supp_upset_bcr_supported.png'}")
    except FileNotFoundError as e:
        logger.warning(f"Skipping S2 UpSet figure: {e}. Run 05_match_peptides_to_bcr.py first.")

    if rarefaction_results_dir is None:
        sibling_full_depth = results_dir.parent / "results_fulldepth"
        rarefaction_results_dir = (
            sibling_full_depth if (sibling_full_depth / "12_depth_rarefaction").exists() else results_dir
        )
    logger.info(f"Using rarefaction results from {rarefaction_results_dir}")

    try:
        rare = panels.load_rarefaction(rarefaction_results_dir)
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        panels.draw_rarefaction(ax, rare)
        panels.scale_figure_text(fig)
        fig.tight_layout()
        fig.savefig(figures_dir / "supp_rarefaction.png")
        plt.close(fig)
        logger.info(f"saved {figures_dir / 'supp_rarefaction.png'}")
    except FileNotFoundError as e:
        logger.warning(f"Skipping S2 rarefaction figure: {e}. Run 12_depth_rarefaction.py first.")


if __name__ == "__main__":
    app()
