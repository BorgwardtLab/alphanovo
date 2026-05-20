"""Compare observed binding motifs against DTU MHCMotifViewer reference PSSMs.

Pipeline
--------
::

    binding_predictions.tsv
              |
              v
    +------------------------+
    | Build observed PFMs    |  Position-frequency matrix from
    |                        |  pipeline binders, per allele.
    +------------------------+
              |
              v
    +------------------------+
    | Load reference PSSMs   |  Read .mat files from DTU
    |                        |  MHCMotifViewer. Convert PSSM
    |                        |  scores to probabilities.
    +------------------------+
              |
              v
    +------------------------+
    | Compare per position   |  Pearson correlation and
    |                        |  Jensen-Shannon divergence
    |                        |  between observed and reference.
    +------------------------+
              |
              v
    motif_comparison.tsv + summary plot (PDF) + mirrored reference/recovered logos
"""

import json
from pathlib import Path

import logomaker
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from _motif_utils import AMINO_ACIDS, build_pfm, compare_pfms, find_reference_mat, load_reference_pssm
from loguru import logger

from alphanovo.utils.figures.visual_config import BRIGHT_PALETTE, EDGE_COLORS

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
    """Convert an allele name to a filesystem-safe string."""
    return allele.replace("*", "").replace(":", "_")


def plot_comparison(results_df: pd.DataFrame, output_path: Path) -> None:
    """Plot per-position Spearman correlation and JS divergence per allele.

    Parameters
    ----------
    results_df : pd.DataFrame
        Comparison results.
    output_path : Path
        Output PDF path.
    """
    alleles = results_df["allele"].tolist()
    n_alleles = len(alleles)

    pos_cols = [c for c in results_df.columns if c.startswith("spearman_p")]
    n_positions = len(pos_cols)
    positions = list(range(n_positions))

    fig, axes = plt.subplots(n_alleles, 2, figsize=(12, 2.5 * n_alleles), squeeze=False)

    for row, allele in enumerate(alleles):
        data = results_df[results_df["allele"] == allele].iloc[0]

        spearman_vals = [data[f"spearman_p{p}"] for p in positions]
        js_vals = [data[f"js_p{p}"] for p in positions]

        axes[row, 0].bar(positions, spearman_vals, color=EDGE_COLORS["AlphaNovo"], edgecolor=EDGE_COLORS["AlphaNovo"])
        axes[row, 0].set_ylabel("Spearman rho")
        axes[row, 0].set_title(f"{allele} (mean rho = {data['spearman_mean']:.3f})")
        axes[row, 0].set_ylim(-0.2, 1.0)
        axes[row, 0].axhline(y=0, color="gray", linewidth=0.5)

        axes[row, 1].bar(positions, js_vals, color=BRIGHT_PALETTE[1], edgecolor=BRIGHT_PALETTE[1])
        axes[row, 1].set_ylabel("JS divergence")
        axes[row, 1].set_title(f"{allele} (mean JSD = {data['js_mean']:.3f})")
        axes[row, 1].set_ylim(0, 0.5)

    for ax in axes[-1]:
        ax.set_xlabel("Position")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved comparison plot to {output_path}")


def _reference_information_matrix(reference_pfm: np.ndarray) -> pd.DataFrame:
    prob_df = pd.DataFrame(reference_pfm, columns=list(AMINO_ACIDS))
    return logomaker.transform_matrix(prob_df, from_type="probability", to_type="information")


def _observed_information_matrix(peptides: list[str]) -> pd.DataFrame:
    info_df = logomaker.alignment_to_matrix(
        sequences=peptides,
        to_type="information",
        pseudocount=1.0,
    )
    return info_df.reindex(columns=list(AMINO_ACIDS), fill_value=0.0)


def plot_mirror_logo(
    observed_peptides: list[str],
    reference_pfm: np.ndarray,
    allele: str,
    output_dir: Path,
) -> Path:
    """Plot reference motif above the axis and recovered motif mirrored below it.

    Parameters
    ----------
    observed_peptides : list[str]
        Peptides assigned to the allele by the model pipeline.
    reference_pfm
        Reference probability matrix for the allele.
    allele : str
        HLA allele name for the plot title and output file.
    output_dir : Path
        Directory where the PDF should be written.

    Returns
    -------
    Path
        Path to the saved mirrored-logo PDF.
    """
    reference_info = _reference_information_matrix(reference_pfm)
    observed_info = _observed_information_matrix(observed_peptides)

    fig, ax = plt.subplots(figsize=(5, 1.5))
    logomaker.Logo(
        reference_info,
        ax=ax,
        color_scheme="chemistry",
        stack_order="big_on_top",
        show_spines=False,
        vsep=0.005,
    )
    logomaker.Logo(
        -observed_info,
        ax=ax,
        color_scheme="chemistry",
        stack_order="big_on_top",
        show_spines=False,
        vsep=0.005,
        flip_below=True,
    )

    reference_height = float(reference_info.sum(axis=1).max())
    observed_height = float(observed_info.sum(axis=1).max())
    y_limit = max(reference_height, observed_height, 1.0) * 1.15
    ax.set_ylim(-y_limit, y_limit)
    ax.axhline(y=0, color="gray", linewidth=0.8)
    ax.set_ylabel("Information (bits)")
    ax.set_xlabel("Position")
    ax.set_title(f"{allele}: reference / recovered (n = {len(observed_peptides)})")
    ax.text(0.01, 0.95, "Reference", transform=ax.transAxes, ha="left", va="top")
    ax.text(0.01, 0.05, "Recovered", transform=ax.transAxes, ha="left", va="bottom")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{sanitize_allele_name(allele)}_mirror_logo.pdf"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved mirror logo to {out_path}")
    return out_path


@app.command()
def main(
    input_path: Path = typer.Option(..., "--input", "-i", help="Binding predictions TSV from step 2"),
    reference_dir: Path = typer.Option(..., "--reference-dir", "-r", help="Directory with DTU .mat files"),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output comparison TSV"),
    min_peptides: int = typer.Option(20, "--min-peptides", "-m", help="Minimum peptides per allele"),
) -> None:
    """Compare observed motifs against DTU MHCMotifViewer reference PSSMs."""
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        raise typer.Exit(code=1)
    if not reference_dir.exists():
        logger.error(f"Reference directory not found: {reference_dir}")
        raise typer.Exit(code=1)

    apply_style()

    df = pd.read_csv(input_path, sep="\t")
    if df.empty:
        logger.warning("No binding predictions found")
        raise typer.Exit(code=0)

    alleles = sorted(df["allele"].unique())
    logger.info(f"Alleles in data: {', '.join(alleles)}")

    results = []
    mirror_logo_dir = output_path.parent / "mirror_logos"
    for allele in alleles:
        observed_peptides = df[df["allele"] == allele]["peptide"].tolist()

        if len(observed_peptides) < min_peptides:
            logger.warning(f"Skipping {allele}: only {len(observed_peptides)} observed peptides")
            continue

        mat_path = find_reference_mat(allele, reference_dir)
        if mat_path is None:
            logger.warning(f"Skipping {allele}: no reference .mat file found in {reference_dir}")
            continue

        obs_pfm = build_pfm(observed_peptides)
        ref_pfm = load_reference_pssm(mat_path)

        metrics = compare_pfms(obs_pfm, ref_pfm)
        metrics["allele"] = allele
        metrics["n_observed"] = len(observed_peptides)
        metrics["reference_file"] = mat_path.name
        results.append(metrics)
        plot_mirror_logo(observed_peptides, ref_pfm, allele, mirror_logo_dir)

        logger.info(
            f"{allele}: Spearman={metrics['spearman_mean']:.3f} (IC-weighted={metrics['spearman_ic_weighted']:.3f}), "
            f"JSD={metrics['js_mean']:.3f} (IC-weighted={metrics['js_ic_weighted']:.3f}), "
            f"n={len(observed_peptides)}"
        )

    if not results:
        logger.warning("No alleles with sufficient data for comparison")
        raise typer.Exit(code=0)

    results_df = pd.DataFrame(results)
    col_order = [
        "allele",
        "n_observed",
        "reference_file",
        "spearman_mean",
        "spearman_ic_weighted",
        "js_mean",
        "js_ic_weighted",
    ] + [
        c
        for c in results_df.columns
        if c
        not in {
            "allele",
            "n_observed",
            "reference_file",
            "spearman_mean",
            "spearman_ic_weighted",
            "js_mean",
            "js_ic_weighted",
        }
    ]
    results_df = results_df[col_order]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, sep="\t", index=False, float_format="%.4f")
    logger.info(f"Wrote comparison to {output_path}")

    plot_path = output_path.with_suffix(".pdf")
    plot_comparison(results_df, plot_path)


if __name__ == "__main__":
    app()
