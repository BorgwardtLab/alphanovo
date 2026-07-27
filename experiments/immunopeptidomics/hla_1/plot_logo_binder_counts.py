"""Render the A375 per-allele reference sequence logos with per-model binder-count tables.

One standalone figure over the A375 alleles, stacked one locus per row (A row, B row, C row): each cell
shows the NetMHCpan/DTU reference motif logo on top and a per-model binder-count table beneath, best binder
RATE bold and runner-up italic. Shared layout with the PXD006939 figures lives in ``shared/logo_binder_panel.py``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.hla_1.reference_binder_counts_data import (
    A375_ALLELES,
    FIGURE_DATA_DIR,
    REFERENCE_DIR,
    display_allele,
    reference_information_matrix,
)
from experiments.immunopeptidomics.shared.logo_binder_panel import render_locus_panel
from experiments.immunopeptidomics.shared.panel_style import apply_panel_style

app = typer.Typer()

MODEL_KEYS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo"]
# Map panel-style keys to the model names used in the A375 counts TSV.
DATA_NAMES = {
    "alphanovo": "AlphaNovo",
    "instanovoplus": "InstaNovo+",
    "casanovo": "CasaNovo",
    "modanovo": "Modanovo",
    "primenovo": "PiPrimeNovo",
}


@app.command()
def main(
    counts_input: Path = typer.Option(
        FIGURE_DATA_DIR / "reference_binder_counts_unfiltered.tsv",
        "--counts-input",
        help="Combined per-allele binder-count TSV (allele, model, n_binders, binder_ratio).",
    ),
    reference_dir: Path = typer.Option(
        REFERENCE_DIR, "--reference-dir", help="Directory with DTU reference .mat files."
    ),
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "figures" / "hla_1" / "a375", "--output-dir", help="Output directory (figures/hla_1/a375)."
    ),
    formats: str = typer.Option("pdf,png,svg", "--formats", help="Comma-separated output formats."),
) -> None:
    """Render the reference-logo + binder-count grid, one locus per row, as a single figure."""
    apply_panel_style()
    plt.rcParams["svg.fonttype"] = "path"  # flatten text to vector paths for font-independent SVG embedding
    counts = pd.read_csv(counts_input, sep="\t")

    fig = render_locus_panel(
        list(A375_ALLELES),
        counts,
        lambda a: reference_information_matrix(a, reference_dir),
        display_allele,
        MODEL_KEYS,
        DATA_NAMES,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in (f.strip().lstrip(".") for f in formats.split(",") if f.strip()):
        out_path = output_dir / f"logo_binder_counts.{fmt}"
        fig.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.02)
        logger.info(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    app()
