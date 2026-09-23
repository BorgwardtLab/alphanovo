"""Rebuild Figure 6 from frozen MS results, gated flow events and recorded provenance."""

import hashlib
import json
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
from pypdf import PdfReader, PdfWriter, Transformation

from experiments.dark_immunopeptidome import data, figure6, flow, logo, mpnst_dia
from experiments.dark_immunopeptidome.evidence import draw_evidence
from experiments.dark_immunopeptidome.gating import prepare_gating
from experiments.dark_immunopeptidome.shared.panel_style import apply_panel_style

STEM = "figure_6"
PT_PER_MM = 72 / 25.4
SVG = "http://www.w3.org/2000/svg"
app = typer.Typer(add_completion=False)


def digest(path: Path) -> str:
    """Return a file's SHA-256 for the build record."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compose(output_dir: Path, schematic_svg: Path) -> None:
    """Preserve the supplied experimental schematic around the new event-derived inset.

    Parameters
    ----------
    output_dir : pathlib.Path
        Directory containing the rendered plot layer and layout.
    schematic_svg : pathlib.Path
        Original editable experimental schematic.
    """
    layout = json.loads((output_dir / f"{STEM}_layout.json").read_text())
    svg = etree.parse(str(schematic_svg), etree.XMLParser(resolve_entities=False))
    groups = [g for g in svg.findall("./s:g/s:g", {"s": SVG}) if g.find(".//s:image", {"s": SVG}) is not None]
    if len(groups) != 1:
        raise ValueError("Expected one embedded experimental plot in the supplied schematic")
    groups[0].getparent().remove(groups[0])
    for node in svg.findall(".//s:text", {"s": SVG}):
        if node.text == "Dark immunopeptidome library":
            node.text = "Noncanonical immunopeptidome library"
    edited_svg = output_dir / "figure_6_schematic.svg"
    svg.write(str(edited_svg), xml_declaration=True, encoding="utf-8")
    schematic_pdf = output_dir / "figure_6_schematic.pdf"
    cairosvg.svg2pdf(url=str(edited_svg), write_to=str(schematic_pdf))
    page = PdfReader(output_dir / f"{STEM}_plots.pdf").pages[0]
    schematic = PdfReader(schematic_pdf).pages[0]
    x, y, width, height = (value * PT_PER_MM for value in layout["schematic_box_mm"])
    page.merge_transformed_page(schematic, Transformation().translate(x, y))
    writer = PdfWriter()
    writer.add_page(page)
    with (output_dir / f"{STEM}.pdf").open("wb") as handle:
        writer.write(handle)
    plots = etree.parse(str(output_dir / f"{STEM}_plots.svg"), etree.XMLParser(resolve_entities=False))
    nested = svg.getroot()
    nested.set("x", str(x))
    nested.set("y", str(layout["size_mm"][1] * PT_PER_MM - y - height))
    nested.set("width", str(width))
    nested.set("height", str(height))
    plots.getroot().append(nested)
    plots.write(str(output_dir / f"{STEM}.svg"), xml_declaration=True, encoding="utf-8")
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


@app.command()
def main(  # noqa: PLR0913, PLR0915
    flow_root: Path = typer.Option(..., exists=True, file_okay=False),
    flow_samples: Path = typer.Option(..., exists=True, dir_okay=False),
    genome_targets: Path = typer.Option(..., exists=True, dir_okay=False),
    ms_results: Path = data.ARTIFACTS_DIR,
    schematic: Path = data.INPUTS_DIR / "fig6_schematic.svg",
    evidence_dir: Path = data.INPUTS_DIR / "evidence",
    output_dir: Path = Path("results/fig6_mpnst"),
) -> None:
    """Render the approved figure from explicit flow, source-mapping and frozen MS inputs."""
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
    cytometry["gfp_ticks"] = flow.biexponential(
        np.array([0, 1e3, 1e4, 1e5, 1e6]), contour_record["transforms"]["FL1-A"]
    )
    np.savez_compressed(output_dir / "flow/contour_density.npz", centres=centres, density=density, levels=levels)
    pd.DataFrame(outliers, columns=["gfp_display", "apc_display"]).to_csv(
        output_dir / "flow/contour_outliers.csv", index=False
    )
    screen = tables["screen_reidentified"]
    library_fasta = flow_root / "Logo/Figure 6j/libHL003_mpnst.fa"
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
    matrices = {}
    for length, peptides in data.binder_motifs(screen).items():
        weights, frequencies, heights = logo.logo_values(peptides, background)
        weights.to_csv(logo_dir / f"{length}mer_weights.csv", index=False)
        frequencies.to_csv(logo_dir / f"{length}mer_frequencies.csv")
        heights.to_csv(logo_dir / f"{length}mer_heights.csv")
        (logo_dir / f"{length}mer_hits.fa").write_text(
            "".join(f">hit_{i + 1}\n{p}\n" for i, p in enumerate(weights.peptide))
        )
        matrices[length] = heights
    matrix = tables["mpnst_detections"]
    totals = {name: int(matrix.population.eq(name).sum()) for name in (mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL)}
    figure6._render_sheet(
        output_dir,
        STEM,
        tables["cell_line_counts"],
        tables["orf_categories"],
        totals,
        tables["c_terminal_class_response"].set_index("class"),
        tables["phase1_orf_recovery"].set_index("tier"),
        screen,
        matrices,
        cytometry,
        partial(draw_evidence, evidence_dir=evidence_dir),
    )
    compose(output_dir, schematic)
    gating_source = flow_root / "FACS/Supplementary Figure S3/Supplementary Figure S3.ai"
    prepare_gating(gating_source, output_dir / "gating")
    inputs = [
        flow_samples,
        genome_targets,
        schematic,
        gating_source,
        *ms_results.glob("*.csv"),
        *evidence_dir.iterdir(),
    ]
    inputs.extend([library_fasta, flow_root / cytometry["config"]["workspace"]])
    inputs.extend(flow_root / sample[key] for sample in cytometry["config"]["samples"] for key in ("csv", "fcs"))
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
        "motif_counts": {str(k): len(v) for k, v in data.binder_motifs(screen).items()},
        "source_counts": tables["orf_categories"].set_index("category")["count"].to_dict(),
        "recovered_orfs": int(tables["phase1_orf_recovery"].orfs.sum()),
    }
    (output_dir / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    logger.info(
        "Saved {} ({} positives / {} tested)", output_dir / f"{STEM}.pdf", record["screen_positive"], len(screen)
    )


if __name__ == "__main__":
    app()
