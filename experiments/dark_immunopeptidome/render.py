"""Reproduce Figure 6 from the frozen inputs and recorded MPNST search.

Run ``uv run --extra dev --extra dark-immunopeptidome python -m
experiments.dark_immunopeptidome.render`` from the repository root. Data and
outputs live under ``/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst``.
"""

import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cairosvg
import matplotlib.pyplot as plt
import pandas as pd
import typer
from defusedxml.ElementTree import parse
from loguru import logger
from matplotlib import font_manager
from matplotlib.colors import to_hex
from pypdf import PdfReader, PdfWriter, Transformation
from scipy.stats import spearmanr

from alphanovo.utils.figures.colors import BaseColors
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.fonts import MANUSCRIPT_FONT_FAMILY, MANUSCRIPT_RCPARAMS, assert_manuscript_font
from experiments.dark_immunopeptidome import data, figure6, mpnst_dia, phase1_orfs
from experiments.dark_immunopeptidome.evidence import draw_evidence

SCHEMATIC_SVG = data.INPUTS_DIR / "fig6_d.svg"
VARIANT_MATCHES = data.INPUTS_DIR / "detected_matches.csv"
STEM = "figure_6"
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
PT_PER_MM = 72 / 25.4
app = typer.Typer(add_completion=False)


def _label(parent: ET.Element, text: str, x: float, y: float) -> ET.Element:
    element = ET.SubElement(parent, f"{{{SVG}}}text", {"x": str(x), "y": str(y), "text-anchor": "middle"})
    element.text = text
    return element


def _restore_labels(root: ET.Element) -> None:
    """Restore the three label groups exported as glyph outlines in the supplied SVG."""
    artwork = root[1]
    library, cells, selection = artwork[4], artwork[7], root[2]
    for group in (library, cells, selection):
        if not all(child.tag == f"{{{SVG}}}path" for child in group):
            raise ValueError("The source SVG label groups have changed; inspect before replacing them")
        group.clear()
    _label(library, "Dark immunopeptidome library", 201, 58.89)
    _label(library, "(n=1,704 peptides, 3 barcodes/peptide)", 201, 67.89)
    _label(cells, "HLA-A*02:01⁺", 50, 92.04)
    _label(cells, "EpiScan 293T", 50, 103.26)
    _label(cells, "(HLA class I KO, TAP1/2 KO,", 50, 113.46)
    _label(cells, "ERAP1/2 KO, HM13 KO)", 50, 122.46)
    _label(selection, "Puromycin", 362, 89.73)
    _label(selection, "selection", 362, 100.95)
    # The separate superscript belonged to the outlined HLA label above.
    for child in list(artwork):
        if child.tag == f"{{{SVG}}}text" and "".join(child.itertext()) == "+":
            artwork.remove(child)


def _simplify_facs_ticks(root: ET.Element) -> None:
    """Keep the source's labeled major ticks without the crowded low-end minor ticks."""
    facs = root[1][9][0]
    # These coordinates are the source ticks labeled 10^0, 10^3, ..., 10^6.
    horizontal = {486.15, 510.44, 527.6, 544.12, 560.63}
    vertical = {82.52, 58.23, 41.07, 24.55, 8.36}
    for element in list(facs):
        if element.tag != f"{{{SVG}}}line" or element.get("class") != "cls-2":
            continue
        x1, y1, x2, y2 = (float(element.attrib[key]) for key in ("x1", "y1", "x2", "y2"))
        keep = (x1 == x2 and x1 in horizontal and abs(y2 - y1) > 2) or (
            y1 == y2 and y1 in vertical and abs(x2 - x1) > 2
        )
        if not keep:
            facs.remove(element)


def style_schematic(source: Path, output: Path, box_mm: list[float]) -> Path:
    """Restyle the supplied SVG at the physical size of its allocated figure box and return its PDF."""
    ET.register_namespace("", SVG)
    ET.register_namespace("xlink", XLINK)
    root = parse(source).getroot()
    _, _, source_width, source_height = map(float, root.attrib["viewBox"].split())
    width_mm, height_mm = box_mm[2:]
    point_scale = min(width_mm / source_width, height_mm / source_height) * PT_PER_MM
    font_size = plot_settings.font_sizes["small"] / point_scale
    thin = plot_settings.linewidths["small"] / point_scale
    normal = plot_settings.linewidths["medium"] / point_scale
    root.set("width", f"{width_mm}mm")
    root.set("height", f"{height_mm}mm")
    root.set("preserveAspectRatio", "xMidYMid meet")
    style = root.find(f"{{{SVG}}}defs/{{{SVG}}}style")
    peptide_color = to_hex(BaseColors.get("orange"))
    palette = {
        "#a71e22": peptide_color,
        "#0b8341": to_hex(BaseColors.get("green")),
        "#231f20": figure6.INK,
        "#010101": figure6.INK,
        "#575757": figure6.MUTED,
        "#e4e4e3": "#E8EAED",
    }
    css = re.sub(r"font-(?:family|size):[^;]+;", "", style.text)
    for old, new in palette.items():
        css = css.replace(old, new)
    css = re.sub(r"stroke-width:\s*[.\d]+px;", f"stroke-width: {normal:.9f}px;", css)
    css += f"\n.cls-2, .cls-4, .cls-5 {{ stroke-width: {thin:.9f}px; }}\n"
    style.text = css

    # Remove Illustrator's per-glyph offsets so Arimo uses its own spacing.
    for text in root.iter(f"{{{SVG}}}text"):
        content = "".join(text.itertext())
        for child in list(text):
            text.remove(child)
        text.text = content
        transform = text.get("transform", "")
        if "scale(.58)" in transform:
            text.set("transform", transform.replace("scale(.58)", "scale(.7)"))
        if content == "FACS":
            text.set("transform", "translate(422 39.7)")
            text.set("text-anchor", "middle")
        elif content == "Anti-β2M-APC":
            text.set("transform", "translate(458.67 49.34) rotate(-90)")
            text.set("text-anchor", "middle")
        elif content == "GFP" and text.get("class") == "cls-13":
            text.set("transform", "translate(519.5 112.35)")
            text.set("text-anchor", "middle")

    cassette = root[1][0]
    peptide_segment = next(
        element for element in cassette if element.tag == f"{{{SVG}}}rect" and element.get("x") == "138.57"
    )
    peptide_segment.set("style", f"fill:{peptide_color}")
    _simplify_facs_ticks(root)
    _restore_labels(root)
    for text in root.iter(f"{{{SVG}}}text"):
        text.set(
            "style",
            f"font-family:{MANUSCRIPT_FONT_FAMILY};font-size:{font_size:.9f}px;"
            f"font-weight:normal;font-style:normal;fill:{figure6.INK};stroke:none",
        )
    output.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    pdf = output.with_suffix(".pdf")
    cairosvg.svg2pdf(url=str(output), write_to=str(pdf))
    return pdf


def compose(output_dir: Path) -> None:
    """Merge the styled schematic into the plot layer at its allocated box."""
    layout = json.loads((output_dir / f"{STEM}_layout.json").read_text())
    schematic_pdf = style_schematic(SCHEMATIC_SVG, output_dir / "fig6_d_styled.svg", layout["schematic_box_mm"])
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
    """Derive the tables, draw the sheet, render panel k, style the schematic and write figure_6.pdf."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    font_dir = data.INPUTS_DIR / "fonts"
    os.environ["FONTCONFIG_FILE"] = str(font_dir / "fonts.conf")
    # Arimo must resolve to the archived faces, regardless of the user's font cache.
    font_manager.fontManager.ttflist = [font for font in font_manager.fontManager.ttflist if font.name != "Arimo"]
    for path in sorted(font_dir.glob("*.ttf")):
        font_manager.fontManager.addfont(path)
    plt.switch_backend("Agg")
    plt.rcParams.update(MANUSCRIPT_RCPARAMS)
    plt.rcParams.update(figure6.STYLE_RCPARAMS)
    assert_manuscript_font()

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
    figure6._export_tables(
        output_dir,
        mpnst_detections=matrix,
        cell_line_counts=counts,
        orf_categories=classes,
        c_terminal_response=response,
        c_terminal_class_response=class_shift.reset_index(),
        phase1_orf_hits=phase1_hits,
        phase1_orf_recovery=recovery.reset_index(),
        screen=screen,
        screen_overlap=overlap,
        screen_reidentified=reidentified,
    )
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
