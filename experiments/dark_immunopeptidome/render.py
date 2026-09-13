"""Reproduce Figure 6 from the frozen inputs and recorded MPNST search.

Run ``uv run --extra dev --extra dark-immunopeptidome python -m
experiments.dark_immunopeptidome.render`` from the repository root. Data and
outputs live under ``/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst``.
"""

import json
import os
import sys
from pathlib import Path

import cairosvg
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib import font_manager
from pypdf import PdfReader, PdfWriter, Transformation
from scipy.stats import spearmanr

from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS
from experiments.dark_immunopeptidome import data, figure6, mpnst_dia, phase1_orfs
from experiments.dark_immunopeptidome.evidence import draw_evidence

SCHEMATIC_SVG = data.INPUTS_DIR / "fig6_schematic.svg"
VARIANT_MATCHES = data.INPUTS_DIR / "detected_matches.csv"
STEM = "figure_6"
PT_PER_MM = 72 / 25.4
app = typer.Typer(add_completion=False)


def compose(output_dir: Path) -> None:
    """Merge the styled schematic into the plot layer at its allocated box."""
    layout = json.loads((output_dir / f"{STEM}_layout.json").read_text())
    schematic_pdf = output_dir / "figure_6_schematic.pdf"
    cairosvg.svg2pdf(url=str(SCHEMATIC_SVG), write_to=str(schematic_pdf))
    page = PdfReader(output_dir / f"{STEM}_plots.pdf").pages[0]
    schematic = PdfReader(schematic_pdf).pages[0]
    x, y, _, _ = (value * PT_PER_MM for value in layout["schematic_box_mm"])
    page.merge_transformed_page(schematic, Transformation().translate(x, y))
    writer = PdfWriter()
    writer.add_page(page)
    with (output_dir / f"{STEM}.pdf").open("wb") as handle:
        writer.write(handle)


@app.command()
def main(source_data: Path = data.SOURCE_DATA_PATH, output_dir: Path = data.ARTIFACTS_DIR) -> None:
    """Derive the tables and assemble the plots and schematic into figure_6.pdf."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    font_dir = data.INPUTS_DIR / "fonts"
    os.environ["FONTCONFIG_FILE"] = str(font_dir / "fonts.conf")
    # Arimo must resolve to the archived faces, regardless of the user's font cache.
    font_manager.fontManager.ttflist = [font for font in font_manager.fontManager.ttflist if font.name != "Arimo"]
    for face in ("Bold", "Regular"):
        font_manager.fontManager.addfont(font_dir / f"Arimo-{face}.ttf")
    plt.switch_backend("Agg")
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    plt.rcParams.update(figure6.STYLE_RCPARAMS)

    screen = data.library_screen(source_data)
    matrix = mpnst_dia.detection_matrix()
    counts, response = figure6.population_tables(matrix)
    class_shift = figure6.class_response(matrix)
    orfs = phase1_orfs.orf_table()
    phase1_hits = phase1_orfs.match_peptides(
        set(matrix.loc[matrix["population"].eq(mpnst_dia.NONCANONICAL), "peptide"]), orfs, phase1_orfs.canonical_index()
    )
    recovery = phase1_orfs.recovery_by_tier(phase1_hits, orfs)
    screen = figure6.mark_phase1_orfs(screen, phase1_hits)
    matrix = figure6.annotate_phase1(matrix, phase1_hits)
    matrix = figure6.annotate_variants(matrix, pd.read_csv(VARIANT_MATCHES))
    classes = figure6.category_counts(matrix)
    totals = {name: int(matrix["population"].eq(name).sum()) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    overlap = figure6.screen_overlap(screen, matrix)
    reidentified = figure6.reidentified_screen(overlap)
    tables = {
        "mpnst_detections": matrix,
        "cell_line_counts": counts,
        "orf_categories": classes,
        "c_terminal_response": response,
        "c_terminal_class_response": class_shift.reset_index(),
        "phase1_orf_hits": phase1_hits,
        "phase1_orf_recovery": recovery.reset_index(),
        "screen": screen,
        "screen_overlap": overlap,
        "screen_reidentified": reidentified,
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    figure6._render_sheet(
        output_dir,
        STEM,
        counts,
        classes,
        totals,
        class_shift,
        recovery,
        reidentified,
        data.binder_motifs(reidentified),
        draw_evidence,
    )
    compose(output_dir)
    logger.info(
        "MPNST DIA: {} canonical, {} noncanonical and {} source-match peptides; C-terminal rho={:.4f}, p={:.4g}",
        totals[mpnst_dia.CANONICAL],
        totals[mpnst_dia.NONCANONICAL],
        int(matrix["population"].eq(mpnst_dia.SOURCE_MATCH).sum()),
        *spearmanr(response.Canonical, response.Noncanonical),
    )
    logger.info(
        "GENCODE phase-1 ORFs: {} noncanonical peptides recover {} of {} ORFs",
        phase1_hits["peptide"].nunique(),
        phase1_hits["orf"].nunique(),
        len(orfs),
    )
    binders = overlap[overlap.is_binder]
    logger.info(
        "Screen overlap: {}/{} screened peptides in the noncanonical population, {} in canonical; "
        "binders {}/{} noncanonical, {} canonical",
        int(overlap.in_noncanonical.sum()),
        len(overlap),
        int(overlap.in_canonical.sum()),
        int(binders.in_noncanonical.sum()),
        len(binders),
        int(binders.in_canonical.sum()),
    )
    logger.info("wrote {}", output_dir / f"{STEM}.pdf")


if __name__ == "__main__":
    app()
