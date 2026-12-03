"""Render Figure 6 from its tables, gated flow events, RNA expression and the DIA example."""

import json
import shutil
from pathlib import Path
from typing import cast

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
import typer
from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import here

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import PT_PER_MM
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.logging import configure_logging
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
    encoded = {sequence for _, sequence in read_fasta_records(library_fasta)}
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
def main(
    config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False),
    predicted_error: float = typer.Option(..., help="Predicted error level of the predictions"),
) -> None:
    """Render configured MS tables, measured flow events, RNA and the selected DIA example."""
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = hydra.compose(config.stem, overrides=[f"+predicted_error={predicted_error}"])
    cfg = cast("dict", OmegaConf.to_container(figures, resolve=True))
    layout_settings = cfg["layout"]["figure6"]
    inputs, settings, outputs = (cfg["figure6"][key] for key in ("inputs", "settings", "outputs"))
    ms_results, output_dir = Path(outputs["tables"]), Path(outputs["figure"])
    schematic_path, gating = here() / inputs["schematic"], here() / inputs["gating"]
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "render.log")
    plt.switch_backend("Agg")
    apply_panel_style()
    tables = {path.stem: pd.read_csv(path, keep_default_na=False) for path in sorted(ms_results.glob("*.csv"))}
    matrix = tables["mpnst_detections"]
    comparison = rna.prepare_rna(
        rna_dir=Path(inputs["rna_directory"]),
        gene_reference=Path(inputs["gene_reference"]),
        orf_gene_map=ms_results / "orf_gene_map.tsv",
        matrix=matrix,
        ms_results=ms_results,
        output_dir=output_dir / "rna",
        sources=table_source.rna_sources(inputs, ms_results),
        settings=settings,
    )
    cytometry = _load_cytometry(
        Path(inputs["flow_root"]), Path(inputs["flow_samples"]), here() / inputs["sorting_display"], output_dir
    )
    screen = tables["screen_reidentified"]
    motif = _prepare_logo(screen, Path(inputs["library_fasta"]), output_dir, settings["logo_identity_threshold"])
    evidence = load_evidence(Path(cfg["mpnst"]["outputs"]["exemplar"]), cfg["mpnst"]["settings"]["exemplars"])
    legends = figure6.legend_layers(
        tables["c_terminal_class_response"].set_index("class"), layout_settings["legend_geometry"]
    )
    with pymupdf.open(schematic_path) as schematic:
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
    compose(output_dir, schematic_path, legends, layout)
    gating_dir = output_dir / "gating"
    gating_dir.mkdir(exist_ok=True)
    shutil.copyfile(gating, gating_dir / "gating.pdf")
    with pymupdf.open(gating) as document:
        document[0].get_pixmap(dpi=plot_settings.export["dpi"]).save(gating_dir / "gating.png")
    logger.info("Saved {}", output_dir / f"{STEM}.pdf")


if __name__ == "__main__":
    app()
