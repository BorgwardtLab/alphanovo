"""Rebuild Figure 6 from frozen MS results, gated flow events and recorded provenance."""

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
import typer
from loguru import logger

from alphanovo.utils.figures.config import load_config
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import PT_PER_MM
from alphanovo.utils.io import read_fasta
from experiments.dark_immunopeptidome import data, figure6, flow, flow_display, logo, rna
from experiments.dark_immunopeptidome import tables as table_source
from experiments.dark_immunopeptidome.evidence import load_evidence

STEM = "figure_6"
app = typer.Typer(add_completion=False)


def compose(output_dir: Path, schematic_pdf: Path, legends: list[dict], layout: dict) -> None:
    """Place editable PDF layers at their authored dimensions and export the preview."""
    with pymupdf.open(output_dir / f"{STEM}_plots.pdf") as document, pymupdf.open(schematic_pdf) as schematic:
        if not np.allclose(np.array(schematic[0].rect)[2:] / PT_PER_MM, layout["schematic_box_mm"][2:]):
            raise ValueError("Prepared schematic dimensions differ from the figure layout")
        layers = [(schematic, layout["schematic_box_mm"])]
        legend_documents = [pymupdf.open(stream=key["pdf"].getvalue(), filetype="pdf") for key in legends]
        layers.extend(
            (layer, layout["legend_boxes_mm"][key["name"]])
            for layer, key in zip(legend_documents, legends, strict=True)
        )
        page = document[0]
        for layer, (x, y, width, height) in layers:
            top = layout["size_mm"][1] - y - height
            box = pymupdf.Rect(x * PT_PER_MM, top * PT_PER_MM, (x + width) * PT_PER_MM, (top + height) * PT_PER_MM)
            if not np.allclose([layer[0].rect.width, layer[0].rect.height], [box.width, box.height], atol=0.02):
                raise ValueError(f"PDF layer size differs from its configured placement: {box}")
            page.show_pdf_page(box, layer, 0)
        document.save(output_dir / f"{STEM}.pdf", garbage=4, deflate=True)
        page.get_pixmap(dpi=plot_settings.export["dpi"]).save(output_dir / f"{STEM}.png")
        for layer in legend_documents:
            layer.close()


def frozen_ms_tables(ms_results: Path, genome_targets: Path) -> dict[str, pd.DataFrame]:
    """Read accepted results and change source attribution without rerunning MS searches."""
    tables = {path.stem: pd.read_csv(path, keep_default_na=False) for path in sorted(ms_results.glob("*.csv"))}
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


def _prepare_logo(
    screen: pd.DataFrame, library_fasta: Path, output_dir: Path, identity_threshold: float
) -> pd.DataFrame:
    encoded = {sequence for _, sequence in read_fasta(library_fasta)}
    if not set(screen.peptide).issubset(encoded):
        raise ValueError("Tested sequences differ from the assay-encoded library")
    background = logo.pooled_background(screen.peptide.tolist())
    logo_dir = output_dir / "logos"
    logo_dir.mkdir(exist_ok=True)
    background.rename("frequency").to_csv(logo_dir / "pooled_background.csv", index_label="amino_acid")
    weights, frequencies, heights = logo.logo_values(data.binder_nonamers(screen), background, identity_threshold)
    weights.to_csv(logo_dir / "9mer_weights.csv", index=False)
    frequencies.to_csv(logo_dir / "9mer_frequencies.csv")
    heights.to_csv(logo_dir / "9mer_heights.csv")
    return heights


@app.command()
def main(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Render configured MS tables, measured flow events, RNA and the selected DIA example."""
    cfg = load_config(config)
    layout_settings = cfg["layout"]["figure6"]
    inputs, settings, outputs = (cfg["figure6"][key] for key in ("inputs", "settings", "outputs"))
    ms_results, output_dir = outputs["tables"], outputs["figure"]
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output_dir / "render.log")
    plt.switch_backend("Agg")
    apply_panel_style()
    tables = frozen_ms_tables(ms_results, inputs["genome_targets"])
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    matrix = tables["mpnst_detections"]
    sources = rna.RNASources(
        inputs["report"], inputs["reference_fasta"], inputs["manifest"], inputs["variant_hits"], inputs["phase1_fasta"]
    )
    comparison = rna.prepare_rna(
        rna_dir=inputs["rna_directory"],
        gene_reference=inputs["gene_reference"],
        orf_gene_map=ms_results / "orf_gene_map.tsv",
        matrix=matrix,
        ms_results=ms_results,
        output_dir=output_dir / "rna",
        sources=sources,
        settings=settings,
    )
    cytometry = _load_cytometry(inputs["flow_root"], inputs["flow_samples"], inputs["sorting_display"], output_dir)
    screen = tables["screen_reidentified"]
    motif = _prepare_logo(screen, inputs["library_fasta"], output_dir, settings["logo_identity_threshold"])
    evidence = load_evidence(inputs["evidence_directory"])
    legends = figure6.legend_layers(
        tables["c_terminal_class_response"].set_index("class"), layout_settings["legend_geometry"]
    )
    with pymupdf.open(inputs["schematic"]) as schematic:
        schematic_pt = (schematic[0].rect.width, schematic[0].rect.height)
    layout = figure6.render(
        output_dir,
        tables,
        cytometry,
        comparison.values,
        evidence,
        motif,
        layout_settings,
        settings["binder_log2fc_threshold"],
        schematic_pt,
    )
    compose(output_dir, inputs["schematic"], legends, layout)
    gating_dir = output_dir / "gating"
    gating_dir.mkdir(exist_ok=True)
    shutil.copyfile(inputs["gating"], gating_dir / "gating.pdf")
    with pymupdf.open(inputs["gating"]) as document:
        document[0].get_pixmap(dpi=plot_settings.export["dpi"]).save(gating_dir / "gating.png")
    logger.info("Saved {}", output_dir / f"{STEM}.pdf")


if __name__ == "__main__":
    app()
