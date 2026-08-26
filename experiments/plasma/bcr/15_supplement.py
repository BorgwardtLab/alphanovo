"""Render compact standalone supplementary panels for Plasma BCR validation.

Outputs under ``results/figures``
-------------------------------
supp_rarefaction.png
supp_upset_bcr_supported.png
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
        help="Results directory containing 12_depth_rarefaction; defaults to --results-dir so the rarefaction "
        "curve always comes from the same population as the other panels.",
    ),
    formats: str = typer.Option("png,pdf,svg", "--formats", help="Comma-separated output formats (e.g. png,pdf,svg)"),
    only: str = typer.Option("all", "--panels", help="Subset to render: comma list of rarefaction,upset (default all)"),
) -> None:
    """Render the depth-rarefaction and sharing panels."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fmts = [f.strip() for f in formats.split(",") if f.strip()]
    wanted = (
        {"rarefaction", "upset"}
        if only.strip().lower() == "all"
        else {p.strip().lower() for p in only.split(",") if p.strip()}
    )
    panels.apply_style()

    def save(fig: plt.Figure, stem: str) -> None:
        for fmt in fmts:
            out = figures_dir / f"{stem}.{fmt}"
            fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
            logger.info(f"saved {out}")
        plt.close(fig)

    if "rarefaction" in wanted:
        if rarefaction_results_dir is None:
            rarefaction_results_dir = results_dir
        rarefaction_table = rarefaction_results_dir / "12_depth_rarefaction" / "rarefaction_by_depth.tsv"
        if not rarefaction_table.exists():
            raise FileNotFoundError(
                f"missing {rarefaction_table}; run 12_depth_rarefaction.py against {rarefaction_results_dir} "
                "or point --rarefaction-results-dir at a tree that has it"
            )
        logger.info(f"Using rarefaction results from {rarefaction_results_dir}")
        rare = panels.load_rarefaction(rarefaction_results_dir)
        fig, ax = plt.subplots(figsize=(4.6, 2.35))
        panels.draw_rarefaction(ax, rare)
        panels.scale_figure_text(fig)
        fig.tight_layout(pad=0.02)
        save(fig, "supp_rarefaction")

    if "upset" in wanted:
        try:
            memberships = panels.load_bcr_supported_memberships(results_dir)
            fig = plt.figure(figsize=(5.1, 4.4))
            panels.draw_bcr_supported_upset(fig, memberships, top_n=12)
            panels.scale_figure_text(fig)
            save(fig, "supp_upset_bcr_supported")
        except FileNotFoundError as e:
            logger.warning(f"Skipping UpSet figure: {e}. Run 05_match_peptides_to_bcr.py first.")


if __name__ == "__main__":
    app()
