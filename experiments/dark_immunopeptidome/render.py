"""Rebuild Figure 6 from frozen MS results, gated flow events and recorded provenance."""

import hashlib
import json
import re
import shutil
import sys
from functools import partial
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
from matplotlib.textpath import TextToPath
from pypdf import PdfReader, PdfWriter, Transformation

from alphanovo.utils.figures.defaults import plot_settings
from experiments.dark_immunopeptidome import data, figure6, flow, flow_display, logo, mpnst_dia, rna
from experiments.dark_immunopeptidome.evidence import draw_evidence, export_evidence
from experiments.dark_immunopeptidome.gating import prepare_gating
from experiments.dark_immunopeptidome.legends import export_legends
from experiments.dark_immunopeptidome.shared.panel_style import ORANGE, TEXT_SIZE, apply_panel_style

STEM = "figure_6"
PT_PER_MM = 72 / 25.4
SVG = "http://www.w3.org/2000/svg"
app = typer.Typer(add_completion=False)


def digest(path: Path) -> str:
    """Return a file's SHA-256 for the build record."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _schematic_text_width(text: str, size: float) -> float:
    assert text
    assert size > 0
    prop = font_manager.FontProperties(family="Arimo", size=size)
    return TextToPath().get_text_width_height_descent(text, prop, ismath=False)[0]


def _schematic_construct_cell(
    construct: etree._Element, name: str, bounds: tuple[float, float], size: float, style: str
) -> float:
    assert name in ("pUBC", "SP", "PEPTIDE", "IRES", "GFP", "P2A", "PuroR")
    left, width = bounds
    assert width > 0
    middle, height, tip = 32.99, size * 1.3, size * 0.5
    top, bottom = middle - height / 2, middle + height / 2
    if name in ("GFP", "PuroR"):
        points = (
            (left, top),
            (left + width - tip, top),
            (left + width, middle),
            (left + width - tip, bottom),
            (left, bottom),
        )
        etree.SubElement(
            construct,
            f"{{{SVG}}}polygon",
            {
                "class": "cls-11" if name == "GFP" else "cls-20",
                "points": " ".join(f"{x},{y}" for x, y in points),
            },
        )
    else:
        rectangle = etree.SubElement(
            construct,
            f"{{{SVG}}}rect",
            {
                "class": "cls-20",
                "x": str(left),
                "y": str(top),
                "width": str(width),
                "height": str(height),
            },
        )
        if name == "PEPTIDE":
            rectangle.set("style", f"fill:{ORANGE}")
    center = left + (width - (tip if name in ("GFP", "PuroR") else 0)) / 2
    node = etree.SubElement(
        construct,
        f"{{{SVG}}}text",
        {
            "x": str(center),
            "y": str(middle + size * 0.32),
            "text-anchor": "middle",
            "style": style,
        },
    )
    node.text = name
    return center


def _reflow_schematic_construct(svg: etree._ElementTree, size: float) -> None:
    labels = {node.text: node for node in svg.findall(".//s:text", {"s": SVG})}
    construct = labels["pUBC"].getparent()
    promoter = construct.find("s:g", {"s": SVG})
    assert promoter is not None
    assert construct is labels["PEPTIDE"].getparent()
    style = labels["pUBC"].attrib["style"]
    padding, tip, stop_width = size * 0.18, size * 0.5, 4.38
    names = ("pUBC", "SP", "PEPTIDE", "IRES", "GFP", "P2A", "PuroR")
    widths = {name: _schematic_text_width(name, size) + 2 * padding for name in names}
    widths.update({name: widths[name] + tip for name in ("GFP", "PuroR")})
    left, right, middle, height = 90.0, 315.07, 32.99, size * 1.3
    required = sum(widths.values()) + stop_width + padding
    if left + required > right:
        raise ValueError("Workflow construct cannot hold its labels at the requested physical width")
    top = middle - height / 2
    for node in tuple(construct):
        construct.remove(node)
    etree.SubElement(
        construct,
        f"{{{SVG}}}line",
        {
            "class": "cls-6",
            "x1": "85.81",
            "x2": str(right),
            "y1": str(middle),
            "y2": str(middle),
        },
    )
    for name in names:
        width = widths[name]
        center = _schematic_construct_cell(construct, name, (left, width), size, style)
        left += width
        if name == "pUBC":
            promoter.set("transform", f"translate({center - 107.24} {top - 28.15})")
            construct.append(promoter)
            left += padding
        elif name == "PEPTIDE":
            etree.SubElement(
                construct,
                f"{{{SVG}}}rect",
                {
                    "class": "cls-18",
                    "x": str(left),
                    "y": str(top),
                    "width": str(stop_width),
                    "height": str(height),
                },
            )
            labels["STOP"].set("transform", f"translate({left + stop_width / 2} {top - size * 0.25})")
            construct.append(labels["STOP"])
            left += stop_width
    assert left <= right


def _reflow_schematic_captions(svg: etree._ElementTree, size: float, view_box: list[float]) -> None:
    labels = {node.text: node for node in svg.findall(".//s:text", {"s": SVG})}
    donor = labels["HLA-A*02:01⁺"].getparent()
    lines = donor.findall("s:text", {"s": SVG})
    assert len(lines) == 4
    assert labels["EpiScan 293T"].getparent() is donor
    padding, spacing = size * 0.25, size * 1.3
    center = max(50, max(_schematic_text_width(node.text, size) for node in lines) / 2 + padding)
    # The knockout caption may extend beneath the construct, where there is no drawing.
    baseline = min(92.04, view_box[3] - padding - size * 0.25 - spacing * (len(lines) - 1))
    for index, node in enumerate(lines):
        node.set("x", str(center))
        node.set("y", str(baseline + spacing * index))
    labels["selection"].set("y", str(float(labels["Puromycin"].attrib["y"]) + spacing))
    library = labels["Noncanonical immunopeptidome library"]
    labels["(n=1,704 peptides, 3 barcodes/peptide)"].set("y", str(float(library.attrib["y"]) + spacing))


def _validate_schematic_text(svg: etree._ElementTree, schematic_pdf: Path) -> None:
    expected = [node.text for node in svg.findall(".//s:text", {"s": SVG})]
    assert expected
    assert all(expected)
    with pymupdf.open(schematic_pdf) as document:
        page = document[0]
        rendered = "".join(page.get_text().split())
        for text in expected:
            if "".join(text.split()) not in rendered:
                raise ValueError(f"Workflow caption is clipped or missing: {text}")
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if not page.rect.contains(pymupdf.Rect(span["bbox"])):
                        raise ValueError(f"Workflow text overflows its canvas: {span['text']}")


def _scale_schematic_strokes(svg: etree._ElementTree, scale: float) -> None:
    assert scale > 0
    styles = svg.findall(".//s:style", {"s": SVG})
    assert styles
    minimum = plot_settings.linewidths["small"] / scale
    for style in styles:
        style.text = re.sub(
            r"stroke-width:\s*([\d.]+)px",
            lambda match: f"stroke-width: {max(float(match[1]), minimum)}px",
            style.text,
        )


def _prepare_schematic(output_dir: Path, schematic_svg: Path, size_mm: tuple[float, float]) -> etree._ElementTree:
    svg = etree.parse(str(schematic_svg), etree.XMLParser(resolve_entities=False))
    groups = [g for g in svg.findall("./s:g/s:g", {"s": SVG}) if g.find(".//s:image", {"s": SVG}) is not None]
    if len(groups) != 1:
        raise ValueError("Expected one embedded experimental plot in the supplied schematic")
    groups[0].getparent().remove(groups[0])
    root = svg.getroot()
    view_box = [float(value) for value in root.attrib["viewBox"].split()]
    assert len(view_box) == 4
    scale = min(size_mm[0] * PT_PER_MM / view_box[2], size_mm[1] * PT_PER_MM / view_box[3])
    assert scale > 0
    new_size = TEXT_SIZE / scale
    for node in svg.findall(".//s:text", {"s": SVG}):
        style = node.attrib["style"]
        old_size = float(re.search(r"font-size:([\d.]+)px", style)[1])
        transform = node.get("transform")
        if transform and node.get("text-anchor") != "middle":
            coordinates = re.fullmatch(r"translate\(([\d.]+) ([\d.]+)\)", transform)
            if coordinates is None:
                raise ValueError(f"Unsupported workflow text transform: {transform}")
            x, y = (float(value) for value in coordinates.groups())
            old_width = _schematic_text_width("".join(node.itertext()), old_size)
            node.set("transform", f"translate({x + old_width / 2} {y})")
            node.set("text-anchor", "middle")
        if node.text == "Dark immunopeptidome library":
            node.text = "Noncanonical immunopeptidome library"
        node.set("style", re.sub(r"font-size:[\d.]+px", f"font-size:{new_size}px", style))
    _reflow_schematic_construct(svg, new_size)
    _reflow_schematic_captions(svg, new_size, view_box)
    _scale_schematic_strokes(svg, scale)
    root.set("width", f"{size_mm[0]}mm")
    root.set("height", f"{size_mm[1]}mm")
    edited_svg = output_dir / "figure_6_schematic.svg"
    svg.write(str(edited_svg), xml_declaration=True, encoding="utf-8")
    schematic_pdf = output_dir / "figure_6_schematic.pdf"
    cairosvg.svg2pdf(url=str(edited_svg), write_to=str(schematic_pdf))
    _validate_schematic_text(svg, schematic_pdf)
    return svg


def _legend_placements(legends: list[dict], boxes: dict[str, list[float]]) -> list[dict]:
    keys = {legend["name"]: legend for legend in legends}
    assert set(boxes) == {"detection_sizes", "cterm_residue_classes", "residue_classes"}
    for name, box in boxes.items():
        assert np.allclose(box[2:], keys[name]["size_mm"])
    return [{**keys[name], "box_mm": box} for name, box in boxes.items()]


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


def _merge_svg(output_dir: Path, svg: etree._ElementTree, layout: dict) -> None:
    plots = etree.parse(str(output_dir / f"{STEM}_plots.svg"), etree.XMLParser(resolve_entities=False))
    layers = [(svg.getroot(), layout["schematic_box_mm"])]
    layers.extend(
        (etree.parse(str(output_dir / "legends" / f"{key['name']}.svg")).getroot(), key["box_mm"])
        for key in layout["legends"]
    )
    for index, (nested, (x, y, width, height)) in enumerate(layers):
        _namespace_svg(nested, f"layer_{index}")
        nested.set("x", str(x * PT_PER_MM))
        nested.set("y", str((layout["size_mm"][1] - y - height) * PT_PER_MM))
        nested.set("width", str(width * PT_PER_MM))
        nested.set("height", str(height * PT_PER_MM))
        plots.getroot().append(nested)
    plots.write(str(output_dir / f"{STEM}.svg"), xml_declaration=True, encoding="utf-8")


def compose(output_dir: Path, schematic_svg: Path, legends: list[dict]) -> None:
    """Assemble editable workflow and independent keys without resizing their typography.

    Parameters
    ----------
    output_dir : pathlib.Path
        Directory containing the rendered plot layer and layout.
    schematic_svg : pathlib.Path
        Original editable experimental workflow.
    legends : list of dict
        Independent key artifact sizes measured at the export resolution.
    """
    layout_path = output_dir / f"{STEM}_layout.json"
    layout = json.loads(layout_path.read_text())
    svg = _prepare_schematic(output_dir, schematic_svg, tuple(layout["schematic_box_mm"][2:]))
    layout["legends"] = _legend_placements(legends, layout["legend_boxes_mm"])
    layout_path.write_text(json.dumps(layout, indent=2) + "\n")
    page = PdfReader(output_dir / f"{STEM}_plots.pdf").pages[0]
    layers = [(output_dir / "figure_6_schematic.pdf", layout["schematic_box_mm"])]
    layers.extend((output_dir / "legends" / f"{key['name']}.pdf", key["box_mm"]) for key in layout["legends"])
    for path, box in layers:
        layer = PdfReader(path).pages[0]
        x, y = (value * PT_PER_MM for value in box[:2])
        page.merge_transformed_page(layer, Transformation().translate(x, y))
    writer = PdfWriter()
    writer.add_page(page)
    with (output_dir / f"{STEM}.pdf").open("wb") as handle:
        writer.write(handle)
    _merge_svg(output_dir, svg, layout)
    with pymupdf.open(output_dir / f"{STEM}.pdf") as document:
        document[0].get_pixmap(dpi=300).save(output_dir / f"{STEM}.png")


def frozen_ms_tables(ms_results: Path, genome_targets: Path) -> dict[str, pd.DataFrame]:
    """Read accepted results and change source attribution without rerunning MS searches.

    Parameters
    ----------
    ms_results : pathlib.Path
        Existing PR #287 result tables.
    genome_targets : pathlib.Path
        Recorded genome/transcriptome scan of the protein-unassigned population.

    Returns
    -------
    dict of pandas.DataFrame
        Preserved measurements and updated source counts.
    """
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
    screen = tables["screen_reidentified"]
    overlap = figure6.reidentified_screen(tables["screen_overlap"])
    pd.testing.assert_frame_equal(screen, overlap, check_dtype=False)
    if not np.array_equal(screen.is_binder, screen.weighted_log2fc > data.BINDER_LOG2FC_THRESHOLD):
        raise ValueError("Screen positive flags differ from the established assay criterion")
    matrix = figure6.annotate_genome(tables["mpnst_detections"], pd.read_csv(genome_targets))
    counts, response = figure6.population_tables(matrix)
    pd.testing.assert_frame_equal(counts, tables["cell_line_counts"], check_dtype=False)
    pd.testing.assert_frame_equal(response, tables["c_terminal_response"], check_dtype=False)
    tables["mpnst_detections"] = matrix
    tables["orf_categories"] = figure6.category_counts(matrix)
    return tables


def _load_cytometry(flow_root: Path, flow_samples: Path, sorting_artwork: Path, output_dir: Path) -> dict:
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
        cytometry["contour"], contour_record, sorting_artwork
    )
    np.savez_compressed(output_dir / "flow/contour_density.npz", centres=centres, density=density, levels=levels)
    pd.DataFrame(outliers, columns=["gfp_display", "apc_display"]).to_csv(
        output_dir / "flow/contour_outliers.csv", index=False
    )
    (output_dir / "flow/display_calibration.json").write_text(
        json.dumps(cytometry["sorting_display"]["calibration"], indent=2) + "\n"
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
    order = "ARNDCQEGHILKMFPSTWYV"
    (logo_dir / "pooled_background.pssm").write_text(
        "# Position Specific Reference Distribution (PSRD) - a lone position counts as a global distribution\n"
        + "\t".join(order)
        + "\n"
        + "\t".join(f"{background[aa]:.7f}" for aa in order)
        + "\n"
    )
    (logo_dir / "tested_assay_encoded.fa").write_text(
        "".join(f">tested_{i + 1}\n{p}\n" for i, p in enumerate(screen.peptide))
    )
    (logo_dir / "tested.fa").write_text(
        "".join(f">tested_{i + 1}\n{p.replace('I', 'L')}\n" for i, p in enumerate(screen.peptide))
    )
    for length, peptides in data.binder_motifs(screen, lengths=(9,)).items():
        weights, frequencies, heights = logo.logo_values(peptides, background)
        weights.to_csv(logo_dir / f"{length}mer_weights.csv", index=False)
        frequencies.to_csv(logo_dir / f"{length}mer_frequencies.csv")
        heights.to_csv(logo_dir / f"{length}mer_heights.csv")
        (logo_dir / f"{length}mer_hits.fa").write_text(
            "".join(f">hit_{i + 1}\n{p}\n" for i, p in enumerate(weights.peptide))
        )


def _record_build(
    output_dir: Path, inputs: list[Path], tables: dict, cytometry: dict, comparison: rna.RNAComparison
) -> None:
    screen = tables["screen_reidentified"]
    input_hashes = {str(p.resolve()): digest(p) for p in inputs if p.is_file()}
    source_files = sorted(
        {
            Path(module.__file__).resolve()
            for name, module in sys.modules.items()
            if (name == "alphanovo" or name.startswith(("alphanovo.", "experiments.dark_immunopeptidome")))
            and module.__file__ is not None
        }
        | {Path(__file__).resolve()}
    )
    record = {
        "command": sys.argv,
        "inputs": input_hashes,
        "code": {str(p.resolve()): digest(p) for p in source_files},
        "fonts": {
            weight: {"path": str(path), "sha256": digest(path)}
            for weight in ("normal", "bold", "italic")
            for path in [
                Path(
                    font_manager.findfont(
                        font_manager.FontProperties(
                            family="Arimo",
                            weight=weight if weight != "italic" else "normal",
                            style="italic" if weight == "italic" else "normal",
                        ),
                        fallback_to_default=False,
                    )
                )
            ]
        },
        "rna": comparison.summary,
        "sorting_display": cytometry["sorting_display"]["calibration"],
        "logo": {
            "type": "Kullback-Leibler",
            "weighting": "Hobohm1",
            "identity_threshold": 0.63,
            "threshold_comparison": ">",
            "pseudocount_weight": 0,
            "input_order": "screen rank, stable",
            "background": "pooled residues from all tested peptides, I merged into L",
            "sequence_normalization": "I to L before background, Hobohm1 clustering and frequencies",
            "implementation": "repository implementation of the published method; not Seq2Logo 2.2 binary",
        },
        "histogram_display": {
            "gaussian_sigma_log10": cytometry["config"]["histogram_smoothing_sigma_decades"],
            "gaussian_boundary": "reflect",
            "gaussian_truncate_sigma": 4.0,
            "peak_normalization": "after smoothing, independently per replicate",
            "line_opacities": {"1": 1.0, "2": 0.72, "3": 0.46},
            "fill_opacity": 0.12,
        },
        "screen_tested": len(screen),
        "screen_positive": int(screen.is_binder.sum()),
        "motif_counts": {str(k): len(v) for k, v in data.binder_motifs(screen, lengths=(9,)).items()},
        "source_counts": tables["orf_categories"].set_index("category")["count"].to_dict(),
        "recovered_orfs": int(tables["phase1_orf_recovery"].orfs.sum()),
    }
    (output_dir / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    logger.info(
        "Saved {} ({} positives / {} tested)", output_dir / f"{STEM}.pdf", record["screen_positive"], len(screen)
    )


def _validate_output(output_dir: Path, source_dirs: list[Path]) -> None:
    destination = output_dir.resolve()
    for source in [data.FIGURE_DATA_DIR.parents[2], *source_dirs]:
        if destination.is_relative_to(source.resolve()):
            raise ValueError(f"Figure outputs must be outside input storage: {source}")


def _draw_sheet(
    output_dir: Path, tables: dict, cytometry: dict, comparison: rna.RNAComparison, evidence_dir: Path
) -> list[dict]:
    matrix = tables["mpnst_detections"]
    export_evidence(output_dir / "evidence", evidence_dir)
    response = tables["c_terminal_class_response"].set_index("class")
    legends = export_legends(output_dir / "legends", response, pd.read_csv(evidence_dir / "ilwp_dia_fragments.csv"))
    totals = {name: int(matrix.population.eq(name).sum()) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    motifs = {9: pd.read_csv(output_dir / "logos/9mer_heights.csv", index_col=0, float_precision="round_trip")}
    figure6._render_sheet(
        output_dir,
        STEM,
        tables["cell_line_counts"],
        tables["orf_categories"],
        totals,
        response,
        tables["phase1_orf_recovery"].set_index("tier"),
        tables["screen_reidentified"],
        motifs,
        cytometry,
        partial(draw_evidence, evidence_dir=evidence_dir),
        partial(figure6.draw_rna, values=comparison.values),
        legends,
    )
    return legends


@app.command()
def main(  # noqa: PLR0913
    flow_root: Path = typer.Option(..., exists=True, file_okay=False),
    flow_samples: Path = typer.Option(..., exists=True, dir_okay=False),
    genome_targets: Path = typer.Option(..., exists=True, dir_okay=False),
    rna_dir: Path = typer.Option(..., exists=True, file_okay=False),
    gene_reference: Path = typer.Option(..., exists=True, dir_okay=False),
    orf_gene_map: Path = typer.Option(..., exists=True, dir_okay=False),
    sorting_artwork: Path = data.FIGURE_DATA_DIR / "provenance/fig6.pdf",
    ms_results: Path = data.ARTIFACTS_DIR,
    schematic: Path = data.INPUTS_DIR / "fig6_schematic.svg",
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
    cytometry = _load_cytometry(flow_root, flow_samples, sorting_artwork, output_dir)
    screen = tables["screen_reidentified"]
    library_fasta = flow_root / "Logo/Figure 6j/libHL003_mpnst.fa"
    _prepare_logo(screen, library_fasta, output_dir)
    legends = _draw_sheet(output_dir, tables, cytometry, comparison, evidence_dir)
    compose(output_dir, schematic, legends)
    gating_source = flow_root / "FACS/Supplementary Figure S3/Supplementary Figure S3.ai"
    prepare_gating(gating_source, output_dir / "gating")
    inputs = [
        flow_samples,
        genome_targets,
        schematic,
        gating_source,
        sorting_artwork,
        library_fasta,
        *ms_results.glob("*.csv"),
        *evidence_dir.iterdir(),
        *comparison.input_paths,
    ]
    inputs.append(flow_root / cytometry["config"]["workspace"])
    inputs.extend(flow_root / sample[key] for sample in cytometry["config"]["samples"] for key in ("csv", "fcs"))
    _record_build(output_dir, inputs, tables, cytometry, comparison)


if __name__ == "__main__":
    app()
