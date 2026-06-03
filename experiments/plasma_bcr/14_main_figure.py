"""Assemble the main biological-validation figure (and its individual panels).

Narrative: de novo MS sequencing recovers each donor's own antibody variable-region
peptides from plasma.

- A  visual discovery flow (de novo → donor-specific antibody-V peptides)
- B  Johannes-style antibody V(D)J track map for retained peptides
- C  region localization (framework / CDR1 / CDR2 / CDR3, per locus)
- D  circular common/public vs donor-specific BCR-supported peptide summary

Statistical nulls, p-values, and the full-depth sampling caveat are kept in
``15_supplement.py`` so the main figure sells the biological discovery.

Outputs (under ``results/figures``)
-----------------------------------
main_figure.png
panel_A_funnel.png  panel_B_track_gallery.png  panel_B_tracks.png
panel_B_examples.png  panel_B_gallery.png  panel_C_region.png
panel_D_individual_common_circle.png  panel_D_retained_by_donor.png
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import panels
import typer
from loguru import logger
from plasma_bcr_data import FIGURES_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input)"),
    figures_dir: Path = typer.Option(FIGURES_DIR, "--figures-dir", help="Output figures directory"),
) -> None:
    """Render the composite main figure plus each panel as a standalone file."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    panels.apply_style()

    funnel = panels.load_funnel(results_dir)
    region = panels.load_region_matrix(results_dir)
    retained_by_donor = panels.load_retained_by_donor(results_dir)
    individual_common = panels.load_individual_common_summary(results_dir)

    logger.info("Building representative AIRR tracks and alignments ...")
    tracks = panels.representative_tracks(results_dir)
    aligns = panels.representative_alignments(results_dir)
    detailed, gallery = panels.select_examples(aligns)
    logger.info(
        f"Detailed examples: {[(a.individual, a.peptide, a.locus, a.consensus_region, a.n_shm) for a in detailed]}"
    )
    logger.info(f"Gallery: {[(a.individual, a.peptide, a.locus, a.consensus_region) for a in gallery]}")

    def save_panel(draw: Callable, *args, name: str, figsize: tuple[float, float]) -> None:
        fig, ax = plt.subplots(figsize=figsize)
        draw(ax, *args)
        panels.scale_figure_text(fig)
        fig.savefig(figures_dir / name)
        plt.close(fig)
        logger.info(f"saved {figures_dir / name}")

    save_panel(panels.draw_funnel, funnel, name="panel_A_funnel.png", figsize=(7.0, 3.5))
    save_panel(
        lambda ax, rows: panels.draw_track_gallery(ax, rows, max_tracks=12),
        tracks,
        name="panel_B_track_gallery.png",
        figsize=(8.3, 5.5),
    )
    save_panel(
        lambda ax, rows: panels.draw_track_map(ax, rows, max_tracks=60),
        tracks,
        name="panel_B_tracks.png",
        figsize=(8.0, 6.0),
    )
    save_panel(panels.draw_examples, detailed, name="panel_B_examples.png", figsize=(6.5, 4.0))
    save_panel(panels.draw_gallery, gallery, name="panel_B_gallery.png", figsize=(6.5, 4.0))
    save_panel(panels.draw_region, region, name="panel_C_region.png", figsize=(6.0, 3.7))
    save_panel(
        panels.draw_individual_common_circle,
        individual_common,
        name="panel_D_individual_common_circle.png",
        figsize=(7.0, 3.7),
    )
    save_panel(
        panels.draw_retained_by_donor, retained_by_donor, name="panel_D_retained_by_donor.png", figsize=(7.0, 3.7)
    )

    fig = plt.figure(figsize=(14.0, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24, top=0.90)
    panels.draw_funnel(fig.add_subplot(gs[0, 0]), funnel)
    panels.draw_track_gallery(fig.add_subplot(gs[0, 1]), tracks, max_tracks=12)
    panels.draw_region(fig.add_subplot(gs[1, 0]), region)
    panels.draw_individual_common_circle(fig.add_subplot(gs[1, 1]), individual_common)
    for label, xy in zip("ABCD", [(0.005, 0.905), (0.5, 0.905), (0.005, 0.45), (0.5, 0.45)]):
        fig.text(xy[0], xy[1], label, fontsize=12, fontweight="bold", va="top", color="black")
    fig.suptitle(
        "De novo MS sequencing reveals personal antibody variable-region peptides in plasma",
        fontsize=11.5,
        fontweight="bold",
        y=0.965,
    )
    panels.scale_figure_text(fig)
    fig.savefig(figures_dir / "main_figure.png")
    plt.close(fig)
    logger.info(f"saved {figures_dir / 'main_figure.png'}")


if __name__ == "__main__":
    app()
