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
from pypdf import PdfReader, PdfWriter, Transformation

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import data, figure6, flow, flow_display, logo, mpnst_dia, rna
from experiments.dark_immunopeptidome import tables as table_source
from experiments.dark_immunopeptidome.evidence import draw_evidence, export_evidence, load_evidence
from experiments.dark_immunopeptidome.legends import export_legends
from experiments.dark_immunopeptidome.shared.panel_style import apply_panel_style

ASSETS = Path(__file__).parent / "assets"
STEM = "figure_6"
PT_PER_MM = 72 / 25.4
SVG = "http://www.w3.org/2000/svg"
app = typer.Typer(add_completion=False)


def digest(path: Path) -> str:
    """Return a file's SHA-256 for the build record."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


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
    svg = etree.parse(str(schematic_svg), etree.XMLParser(resolve_entities=False))
    root = svg.getroot()
    size_mm = [float(root.attrib[key].removesuffix("mm")) for key in ("width", "height")]
    if not np.allclose(size_mm, layout["schematic_box_mm"][2:]):
        raise ValueError("Prepared schematic dimensions differ from the figure layout")
    shutil.copyfile(schematic_svg, output_dir / "figure_6_schematic.svg")
    schematic_pdf = output_dir / "figure_6_schematic.pdf"
    cairosvg.svg2pdf(url=str(schematic_svg), write_to=str(schematic_pdf))
    _validate_schematic_text(svg, schematic_pdf)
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
    overlap = table_source.reidentified_screen(tables["screen_overlap"])
    pd.testing.assert_frame_equal(screen, overlap, check_dtype=False)
    if not np.array_equal(screen.is_binder, screen.weighted_log2fc > data.BINDER_LOG2FC_THRESHOLD):
        raise ValueError("Screen positive flags differ from the established assay criterion")
    matrix = table_source.annotate_genome(tables["mpnst_detections"], pd.read_csv(genome_targets))
    counts, response = table_source.population_tables(matrix)
    pd.testing.assert_frame_equal(counts, tables["cell_line_counts"], check_dtype=False)
    pd.testing.assert_frame_equal(response, tables["c_terminal_response"], check_dtype=False)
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
        "".join(
            f">tested_{i + 1}\n{normalize_peptide_sequence(p).replace('I', 'L')}\n"
            for i, p in enumerate(screen.peptide)
        )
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
    evidence = load_evidence(evidence_dir)
    export_evidence(output_dir / "evidence", evidence)
    response = tables["c_terminal_class_response"].set_index("class")
    legends = export_legends(output_dir / "legends", response, evidence["fragments"])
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
        partial(draw_evidence, evidence=evidence),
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
    legends = _draw_sheet(output_dir, tables, cytometry, comparison, evidence_dir)
    compose(output_dir, schematic, legends)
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
    _record_build(output_dir, inputs, tables, cytometry, comparison)


if __name__ == "__main__":
    app()
