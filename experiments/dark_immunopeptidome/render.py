"""Rebuild Figure 6 from frozen MS results, gated flow events and recorded provenance."""

import json
import re
import shutil
import sys
from functools import partial
from io import BytesIO
from pathlib import Path

import cairosvg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
import typer
from loguru import logger
from lxml import etree
from matplotlib import font_manager
from pypdf import PdfReader, PdfWriter, Transformation

from alphanovo.utils.figures.figure import apply_panel_style
from experiments.dark_immunopeptidome import data, figure6, flow, flow_display, logo, rna
from experiments.dark_immunopeptidome import tables as table_source
from experiments.dark_immunopeptidome.evidence import draw_evidence, load_evidence
from experiments.dark_immunopeptidome.shared.provenance import record_build

ASSETS = Path(__file__).parent / "assets"
STEM = "figure_6"
PT_PER_MM = 72 / 25.4
SVG = "http://www.w3.org/2000/svg"
app = typer.Typer(add_completion=False)


def _namespace_svg(root: etree._Element, prefix: str) -> None:
    identifiers = {node.attrib["id"]: f"{prefix}_{node.attrib['id']}" for node in root.iter() if "id" in node.attrib}
    assert len(identifiers) == len(root.xpath(".//*[@id]")) + ("id" in root.attrib)
    assert prefix
    for node in root.iter():
        if node.tag == f"{{{SVG}}}style" and node.text:
            node.text = re.sub(r"url\(#([^)]+)\)", lambda match: f"url(#{identifiers[match[1]]})", node.text)
        for key, value in tuple(node.attrib.items()):
            if key == "id":
                node.set(key, identifiers[value])
            elif value.startswith("#") and value[1:] in identifiers:
                node.set(key, "#" + identifiers[value[1:]])
            elif "url(#" in value:
                node.set(key, re.sub(r"url\(#([^)]+)\)", lambda match: f"url(#{identifiers[match[1]]})", value))


def compose(output_dir: Path, schematic_svg: Path, legends: list[dict], layout: dict) -> None:
    """Assemble editable workflow and independent keys without resizing their typography."""
    schematic = {"svg": schematic_svg.read_bytes(), "pdf": BytesIO(cairosvg.svg2pdf(url=str(schematic_svg)))}
    root = etree.fromstring(schematic["svg"])
    size_mm = [float(root.attrib[key].removesuffix("mm")) for key in ("width", "height")]
    if not np.allclose(size_mm, layout["schematic_box_mm"][2:]):
        raise ValueError("Prepared schematic dimensions differ from the figure layout")
    layers = [(schematic, layout["schematic_box_mm"])]
    layers.extend((key, layout["legend_boxes_mm"][key["name"]]) for key in legends)
    page = PdfReader(output_dir / f"{STEM}_plots.pdf").pages[0]
    plots = etree.parse(str(output_dir / f"{STEM}_plots.svg"), etree.XMLParser(resolve_entities=False))
    for index, (layer, (x, y, width, height)) in enumerate(layers):
        page.merge_transformed_page(
            PdfReader(layer["pdf"]).pages[0], Transformation().translate(x * PT_PER_MM, y * PT_PER_MM)
        )
        nested = etree.fromstring(layer["svg"])
        _namespace_svg(nested, f"layer_{index}")
        nested.set("x", str(x * PT_PER_MM))
        nested.set("y", str((layout["size_mm"][1] - y - height) * PT_PER_MM))
        nested.set("width", str(width * PT_PER_MM))
        nested.set("height", str(height * PT_PER_MM))
        plots.getroot().append(nested)
    writer = PdfWriter()
    writer.add_page(page)
    with (output_dir / f"{STEM}.pdf").open("wb") as handle:
        writer.write(handle)
    plots.write(str(output_dir / f"{STEM}.svg"), xml_declaration=True, encoding="utf-8")
    with pymupdf.open(output_dir / f"{STEM}.pdf") as document:
        document[0].get_pixmap(dpi=300).save(output_dir / f"{STEM}.png")


def frozen_ms_tables(ms_results: Path, genome_targets: Path) -> dict[str, pd.DataFrame]:
    """Read accepted results and change source attribution without rerunning MS searches."""
    names = (
        "mpnst_detections",
        "cell_line_counts",
        "orf_categories",
        "c_terminal_response",
        "c_terminal_class_response",
        "phase1_orf_hits",
        "phase1_orf_recovery",
        "screen",
        "screen_overlap",
        "screen_reidentified",
    )
    tables = {name: pd.read_csv(ms_results / f"{name}.csv", keep_default_na=False) for name in names}
    matrix = table_source.annotate_genome(tables["mpnst_detections"], pd.read_csv(genome_targets))
    tables["mpnst_detections"] = matrix
    tables["orf_categories"] = table_source.category_counts(matrix)
    return tables


def _load_cytometry(flow_root: Path, flow_samples: Path, sorting_display: Path, output_dir: Path) -> dict:
    events, histograms, records = flow.load_events(flow_root, flow_samples, output_dir / "flow")
    cytometry = {
        "events": events,
        "histograms": histograms,
        "records": records,
        "config": json.loads(flow_samples.read_text()),
    }
    contour_record = next(r for r in records if r["panel"] == "e")
    centres, density, levels, outliers = flow.contour_density(events[contour_record["sample_id"]], cytometry["config"])
    cytometry["contour"] = centres, density, levels, outliers
    cytometry["sorting_display"] = flow_display.calibrated_contour(
        cytometry["contour"], contour_record, sorting_display
    )
    np.savez_compressed(output_dir / "flow/contour_density.npz", centres=centres, density=density, levels=levels)
    pd.DataFrame(outliers, columns=["gfp_display", "apc_display"]).to_csv(
        output_dir / "flow/contour_outliers.csv", index=False
    )
    return cytometry


def _prepare_logo(screen: pd.DataFrame, library_fasta: Path, output_dir: Path) -> None:
    encoded = {"".join(block.splitlines()[1:]) for block in library_fasta.read_text().split(">") if block.strip()}
    if not set(screen.peptide).issubset(encoded):
        raise ValueError("Tested sequences differ from the assay-encoded library")
    background = logo.pooled_background(screen.peptide.tolist())
    logo_dir = output_dir / "logos"
    logo_dir.mkdir(exist_ok=True)
    background.rename("frequency").to_csv(logo_dir / "pooled_background.csv", index_label="amino_acid")
    for length, peptides in data.binder_motifs(screen, lengths=(9,)).items():
        weights, frequencies, heights = logo.logo_values(peptides, background)
        weights.to_csv(logo_dir / f"{length}mer_weights.csv", index=False)
        frequencies.to_csv(logo_dir / f"{length}mer_frequencies.csv")
        heights.to_csv(logo_dir / f"{length}mer_heights.csv")


def _validate_output(output_dir: Path, source_dirs: list[Path]) -> None:
    destination = output_dir.resolve()
    for source in [data.FIGURE_DATA_DIR.parents[2], *source_dirs]:
        if destination.is_relative_to(source.resolve()):
            raise ValueError(f"Figure outputs must be outside input storage: {source}")


@app.command()
def main(  # noqa: PLR0913
    flow_root: Path = typer.Option(..., exists=True, file_okay=False),
    flow_samples: Path = typer.Option(..., exists=True, dir_okay=False),
    genome_targets: Path = typer.Option(..., exists=True, dir_okay=False),
    rna_dir: Path = typer.Option(..., exists=True, file_okay=False),
    gene_reference: Path = typer.Option(..., exists=True, dir_okay=False),
    orf_gene_map: Path = typer.Option(..., exists=True, dir_okay=False),
    sorting_display: Path = ASSETS / "sorting_display.json",
    ms_results: Path = Path("results/fig6_mpnst_tables"),
    schematic: Path = ASSETS / "fig6_schematic.svg",
    evidence_dir: Path = data.INPUTS_DIR / "evidence",
    output_dir: Path = Path("results/fig6_mpnst"),
) -> None:
    """Render Figure 6 with explicit flow, RNA, gene-assignment and frozen MS inputs."""
    _validate_output(output_dir, [flow_root, rna_dir, ms_results, evidence_dir])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    plt.switch_backend("Agg")
    apply_panel_style()
    tables = frozen_ms_tables(ms_results, genome_targets)
    for name, table in tables.items():
        if name in ("mpnst_detections", "orf_categories"):
            table.to_csv(output_dir / f"{name}.csv", index=False)
        else:
            shutil.copyfile(ms_results / f"{name}.csv", output_dir / f"{name}.csv")
    matrix = tables["mpnst_detections"]
    comparison = rna.prepare_rna(
        rna_dir=rna_dir,
        gene_reference=gene_reference,
        orf_gene_map=orf_gene_map,
        matrix=matrix,
        ms_results=ms_results,
        output_dir=output_dir / "rna",
    )
    cytometry = _load_cytometry(flow_root, flow_samples, sorting_display, output_dir)
    screen = tables["screen_reidentified"]
    library_fasta = flow_root / "Logo/Figure 6j/libHL003_mpnst.fa"
    _prepare_logo(screen, library_fasta, output_dir)
    evidence = load_evidence(evidence_dir)
    legends = figure6.legend_layers(tables["c_terminal_class_response"].set_index("class"))
    motifs = {9: pd.read_csv(output_dir / "logos/9mer_heights.csv", index_col=0, float_precision="round_trip")}
    layout = figure6.render(
        output_dir, tables, cytometry, comparison.values, partial(draw_evidence, evidence=evidence), motifs
    )
    compose(output_dir, schematic, legends, layout)
    gating_source = ASSETS / "gating.pdf"
    gating_dir = output_dir / "gating"
    gating_dir.mkdir(exist_ok=True)
    shutil.copyfile(gating_source, gating_dir / "gating.pdf")
    with pymupdf.open(gating_source) as document:
        document[0].get_pixmap(dpi=300).save(gating_dir / "gating.png")
    inputs = [
        flow_samples,
        genome_targets,
        schematic,
        gating_source,
        ASSETS / "provenance.json",
        sorting_display,
        library_fasta,
        *ms_results.glob("*.csv"),
        *ms_results.glob("*.json"),
        *evidence_dir.iterdir(),
        *comparison.input_paths,
    ]
    inputs.append(flow_root / cytometry["config"]["workspace"])
    inputs.extend(flow_root / sample[key] for sample in cytometry["config"]["samples"] for key in ("csv", "fcs"))
    fonts = tuple(
        Path(
            font_manager.findfont(
                font_manager.FontProperties(family="Arimo", weight=weight, style=style), fallback_to_default=False
            )
        )
        for weight, style in (("normal", "normal"), ("bold", "normal"), ("normal", "italic"))
    )
    record_build(output_dir / "build.json", inputs, fonts)
    logger.info("Saved {}", output_dir / f"{STEM}.pdf")


if __name__ == "__main__":
    app()
