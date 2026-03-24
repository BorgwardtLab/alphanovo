"""Generate per-allele sequence logo plots from MHC binding predictions.

Pipeline
--------
::

    binding_predictions.tsv
              |
              v
    +---------------------+
    | Group by allele     |  Split peptides by the allele
    |                     |  column.
    +---------------------+
              |
              v
    +---------------------+
    | Min-count filter    |  Skip allele groups with fewer than
    |                     |  --min-peptides (default 20).
    +---------------------+
              |
              v
    +---------------------+
    | Information matrix  |  Build a position-weight matrix
    |                     |  (information content in bits)
    |                     |  via logomaker.alignment_to_matrix.
    +---------------------+
              |
              v
    +---------------------+
    | Render logo         |  Plot with logomaker.Logo using
    |                     |  chemistry color scheme. Apply
    |                     |  project rcParams for styling.
    +---------------------+
              |
              v
    {allele}_logo.pdf/png
    (one pair per allele)
"""

import json
from pathlib import Path

import logomaker
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

app = typer.Typer()

RCPARAMS_PATH = Path(__file__).parent.parent.parent / "alphanovo" / "utils" / "figures" / "rcparams.json"


def apply_style() -> None:
    """Apply the project's matplotlib rcParams for consistent styling."""
    if RCPARAMS_PATH.exists():
        with RCPARAMS_PATH.open() as f:
            mpl.rcParams.update(json.load(f))
    else:
        logger.warning(f"rcparams.json not found at {RCPARAMS_PATH}, using matplotlib defaults")


def sanitize_allele_name(allele: str) -> str:
    """Convert an allele name to a filesystem-safe string.

    Parameters
    ----------
    allele : str
        HLA allele name (e.g. ``HLA-A0201`` or ``HLA-A*02:01``).

    Returns
    -------
    str
        Sanitized name with ``*`` and ``:`` replaced by ``_``.
    """
    return allele.replace("*", "").replace(":", "_")


def plot_logo(
    peptides: list[str],
    allele: str,
    output_dir: Path,
    formats: list[str],
) -> None:
    """Create and save a sequence logo for a set of peptides.

    Parameters
    ----------
    peptides : list[str]
        Equal-length peptide sequences.
    allele : str
        HLA allele name for the plot title.
    output_dir : Path
        Directory to save output files.
    formats : list[str]
        File formats to save (e.g. ``["pdf", "png"]``).
    """
    info_mat = logomaker.alignment_to_matrix(
        sequences=peptides,
        to_type="information",
        pseudocount=1.0,
    )

    fig, ax = plt.subplots(figsize=(10, 2.5))
    logomaker.Logo(
        info_mat,
        ax=ax,
        color_scheme="chemistry",
        stack_order="big_on_top",
        show_spines=False,
        vsep=0.005,
    )

    ax.set_ylabel("Information (bits)")
    ax.set_xlabel("Position")
    ax.set_title(f"{allele}  (n = {len(peptides)})")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()

    safe_name = sanitize_allele_name(allele)
    for fmt in formats:
        out_path = output_dir / f"{safe_name}_logo.{fmt}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved {out_path}")

    plt.close(fig)


@app.command()
def main(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input TSV from step 2"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="Output directory for logo plots"),
    min_peptides: int = typer.Option(20, "--min-peptides", "-m", help="Minimum peptides per allele to plot"),
    output_format: str = typer.Option("pdf", "--format", "-f", help="Output formats (comma-separated)"),
) -> None:
    """Generate per-allele sequence logo plots."""
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        raise typer.Exit(code=1)

    apply_style()

    df = pd.read_csv(input_path, sep="\t")
    if df.empty:
        logger.warning("No binding predictions found, nothing to plot")
        raise typer.Exit(code=0)

    formats = [f.strip() for f in output_format.split(",")]
    output_dir.mkdir(parents=True, exist_ok=True)

    allele_col = "allele" if "allele" in df.columns else "best_allele"
    grouped = df.groupby(allele_col)
    plotted = 0

    for allele_name, group in grouped:
        allele = str(allele_name)
        peptides = group["peptide"].tolist()
        if len(peptides) < min_peptides:
            logger.warning(f"Skipping {allele}: only {len(peptides)} peptides (< {min_peptides})")
            continue

        logger.info(f"Plotting logo for {allele} ({len(peptides)} peptides)")
        plot_logo(peptides, allele, output_dir, formats)
        plotted += 1

    logger.info(f"Generated {plotted} logo plots in {output_dir}")


if __name__ == "__main__":
    app()
