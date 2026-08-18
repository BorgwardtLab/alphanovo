"""Render compact standalone discovery panels for Plasma BCR validation.

Narrative: de novo MS sequencing recovers each donor's own antibody variable-region
peptides from plasma.

Outputs under ``results/figures``
-------------------------------
panel_A_funnel.png  (Sankey-style AlphaNovo peptide disposition)
panel_B_track_gallery.png
panel_C_region.png
panel_D_individual_common_circle.png
panel_E_retained_by_donor.png

Statistical nulls, p-values, and the full-depth sampling caveat are kept in
``15_supplement.py`` so the discovery panels stay focused.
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
    formats: str = typer.Option("png,pdf,svg", "--formats", help="Comma-separated output formats (e.g. png,pdf,svg)"),
    only: str = typer.Option("all", "--panels", help="Subset to render: comma list of A,B,C,D,E (default all)"),
) -> None:
    """Render small, compact standalone discovery panels."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fmts = [f.strip() for f in formats.split(",") if f.strip()]
    wanted = (
        {"A", "B", "C", "D", "E"}
        if only.strip().lower() == "all"
        else {p.strip().upper() for p in only.split(",") if p.strip()}
    )
    panels.apply_style()

    def save_panel(draw: Callable, *args, name: str, figsize: tuple[float, float]) -> None:
        fig, ax = plt.subplots(figsize=figsize)
        draw(ax, *args)
        panels.scale_figure_text(fig)
        fig.tight_layout(pad=0.02)
        for fmt in fmts:
            out = figures_dir / f"{Path(name).stem}.{fmt}"
            fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
            logger.info(f"saved {out}")
        plt.close(fig)

    if "A" in wanted:
        save_panel(
            panels.draw_alphanovo_flow,
            panels.load_alphanovo_flow(results_dir),
            name="panel_A_funnel.png",
            figsize=(7.2, 2.55),
        )
    if "B" in wanted:
        logger.info("Building representative AIRR tracks ...")
        tracks = panels.representative_tracks(results_dir)
        save_panel(
            lambda ax, rows: panels.draw_track_gallery(ax, rows, max_tracks=3),
            tracks,
            name="panel_B_track_gallery.png",
            figsize=(5.9, 1.85),
        )
    if "C" in wanted:
        save_panel(
            panels.draw_region,
            panels.load_region_matrix(results_dir),
            name="panel_C_region.png",
            figsize=(3.95, 1.95),
        )
    if "D" in wanted:
        save_panel(
            panels.draw_individual_common_circle,
            panels.load_individual_common_summary(results_dir),
            name="panel_D_individual_common_circle.png",
            figsize=(3.7, 2.0),
        )
    if "E" in wanted:
        save_panel(
            panels.draw_retained_by_donor,
            panels.load_retained_by_donor(results_dir),
            name="panel_E_retained_by_donor.png",
            figsize=(4.25, 2.05),
        )


if __name__ == "__main__":
    app()
