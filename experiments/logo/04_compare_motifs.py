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
    motif_comparison.tsv + summary plot (PDF)
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr

app = typer.Typer()

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def build_pfm(peptides: list[str]) -> pd.DataFrame:
    """Build a position-frequency matrix from equal-length peptides.

    Parameters
    ----------
    peptides : list[str]
        Equal-length peptide sequences.

    Returns
    -------
    pd.DataFrame
        Frequency matrix with positions as rows and amino acids as columns.
        Each row sums to 1.
    """
    length = len(peptides[0])
    counts = np.zeros((length, len(AMINO_ACIDS)))
    aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    for pep in peptides:
        for pos, aa in enumerate(pep):
            if aa in aa_to_idx:
                counts[pos, aa_to_idx[aa]] += 1
    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    freqs = counts / row_sums
    return pd.DataFrame(freqs, columns=AMINO_ACIDS)


def load_reference_pssm(mat_path: Path, *, il_normalize: bool = True) -> pd.DataFrame:
    """Load a DTU MHCMotifViewer .mat file and convert to probabilities.

    The .mat files contain log-odds PSSM scores. We exponentiate to get
    relative probabilities, then normalize each row to sum to 1.

    Parameters
    ----------
    mat_path : Path
        Path to the .mat file.
    il_normalize : bool
        If True, merge L probability into I (matching pipeline I/L
        normalization) and set L to zero.

    Returns
    -------
    pd.DataFrame
        Probability matrix with positions as rows and amino acids as columns.
    """
    header_cols = None
    rows = []
    with open(mat_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "Last")):
                continue
            parts = stripped.split()
            if all(len(p) == 1 and p.isalpha() for p in parts):
                header_cols = parts
                continue
            scores = [float(x) for x in parts[2:]]
            rows.append(scores)

    if header_cols is None:
        header_cols = AMINO_ACIDS

    pssm = np.array(rows)
    probs = np.exp(pssm)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pfm = pd.DataFrame(probs, columns=header_cols)

    missing = [aa for aa in AMINO_ACIDS if aa not in pfm.columns]
    for aa in missing:
        pfm[aa] = 0.0
    pfm = pfm[AMINO_ACIDS]

    if il_normalize:
        pfm["I"] = pfm["I"] + pfm["L"]
        pfm["L"] = 0.0

    return pfm


def compare_pfms(observed: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    """Compare two position-frequency matrices.

    Parameters
    ----------
    observed : pd.DataFrame
        Observed PFM from pipeline binders.
    reference : pd.DataFrame
        Reference PFM from DTU MHCMotifViewer.

    Returns
    -------
    dict[str, float]
        Per-position Pearson correlations and Jensen-Shannon divergences,
        plus overall means.
    """
    metrics: dict[str, float] = {}
    pearson_values = []
    js_values = []
    ic_weights = []

    n_positions = min(len(observed), len(reference))

    for pos in range(n_positions):
        obs_row = observed.iloc[pos].to_numpy().astype(float)
        ref_row = reference.iloc[pos].to_numpy().astype(float)

        obs_row = np.clip(obs_row, 1e-10, None)
        ref_row = np.clip(ref_row, 1e-10, None)
        obs_row = obs_row / obs_row.sum()
        ref_row = ref_row / ref_row.sum()

        r, _ = pearsonr(obs_row, ref_row)
        js = jensenshannon(obs_row, ref_row)

        ic = float(np.log2(len(AMINO_ACIDS)) + np.sum(ref_row * np.log2(ref_row)))

        metrics[f"pearson_p{pos}"] = r
        metrics[f"js_p{pos}"] = js
        metrics[f"ic_p{pos}"] = ic
        pearson_values.append(r)
        js_values.append(js)
        ic_weights.append(ic)

    ic_arr = np.array(ic_weights)
    pearson_arr = np.array(pearson_values)
    js_arr = np.array(js_values)

    metrics["pearson_mean"] = float(np.mean(pearson_arr))
    metrics["js_mean"] = float(np.mean(js_arr))

    if ic_arr.sum() > 0:
        w = ic_arr / ic_arr.sum()
        metrics["pearson_ic_weighted"] = float(np.sum(w * pearson_arr))
        metrics["js_ic_weighted"] = float(np.sum(w * js_arr))
    else:
        metrics["pearson_ic_weighted"] = metrics["pearson_mean"]
        metrics["js_ic_weighted"] = metrics["js_mean"]

    return metrics


def plot_comparison(results_df: pd.DataFrame, output_path: Path) -> None:
    """Plot per-position Pearson correlation and JS divergence per allele.

    Parameters
    ----------
    results_df : pd.DataFrame
        Comparison results.
    output_path : Path
        Output PDF path.
    """
    alleles = results_df["allele"].tolist()
    n_alleles = len(alleles)
    positions = list(range(9))

    fig, axes = plt.subplots(n_alleles, 2, figsize=(12, 2.5 * n_alleles), squeeze=False)

    for row, allele in enumerate(alleles):
        data = results_df[results_df["allele"] == allele].iloc[0]

        pearson_vals = [data[f"pearson_p{p}"] for p in positions]
        js_vals = [data[f"js_p{p}"] for p in positions]

        axes[row, 0].bar(positions, pearson_vals, color="#36a4ae", edgecolor="#155e65")
        axes[row, 0].set_ylabel("Pearson r")
        axes[row, 0].set_title(f"{allele} (mean r = {data['pearson_mean']:.3f})")
        axes[row, 0].set_ylim(-0.2, 1.0)
        axes[row, 0].axhline(y=0, color="gray", linewidth=0.5)

        axes[row, 1].bar(positions, js_vals, color="#f55f74", edgecolor="#c0392b")
        axes[row, 1].set_ylabel("JS divergence")
        axes[row, 1].set_title(f"{allele} (mean JSD = {data['js_mean']:.3f})")
        axes[row, 1].set_ylim(0, 0.5)

    for ax in axes[-1]:
        ax.set_xlabel("Position")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved comparison plot to {output_path}")


def find_reference_mat(allele: str, reference_dir: Path) -> Path | None:
    """Find the .mat file for an allele in the reference directory.

    Parameters
    ----------
    allele : str
        Allele name (e.g. ``HLA-A02:01``).
    reference_dir : Path
        Directory containing .mat files.

    Returns
    -------
    Path or None
        Path to the .mat file, or None if not found.
    """
    sanitized = allele.replace(":", "").replace("*", "")
    mat_path = reference_dir / f"{sanitized}.mat"
    if mat_path.exists():
        return mat_path
    sanitized_alt = re.sub(r"HLA-([A-C])(\d)", r"HLA-\g<1>0\2", sanitized)
    mat_path_alt = reference_dir / f"{sanitized_alt}.mat"
    return mat_path_alt if mat_path_alt.exists() else None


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

    df = pd.read_csv(input_path, sep="\t")
    if df.empty:
        logger.warning("No binding predictions found")
        raise typer.Exit(code=0)

    allele_col = "allele" if "allele" in df.columns else "best_allele"
    alleles = sorted(df[allele_col].unique())
    logger.info(f"Alleles in data: {', '.join(alleles)}")

    results = []
    for allele in alleles:
        observed_peptides = df[df[allele_col] == allele]["peptide"].tolist()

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

        logger.info(
            f"{allele}: Pearson={metrics['pearson_mean']:.3f} (IC-weighted={metrics['pearson_ic_weighted']:.3f}), "
            f"JSD={metrics['js_mean']:.3f} (IC-weighted={metrics['js_ic_weighted']:.3f}), "
            f"n={len(observed_peptides)}"
        )

    if not results:
        logger.warning("No alleles with sufficient data for comparison")
        raise typer.Exit(code=0)

    results_df = pd.DataFrame(results)
    summary_cols = {
        "allele",
        "n_observed",
        "reference_file",
        "pearson_mean",
        "pearson_ic_weighted",
        "js_mean",
        "js_ic_weighted",
    }
    col_order = [
        "allele",
        "n_observed",
        "reference_file",
        "pearson_mean",
        "pearson_ic_weighted",
        "js_mean",
        "js_ic_weighted",
    ] + [c for c in results_df.columns if c not in summary_cols]
    results_df = results_df[col_order]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, sep="\t", index=False, float_format="%.4f")
    logger.info(f"Wrote comparison to {output_path}")

    plot_path = output_path.with_suffix(".pdf")
    plot_comparison(results_df, plot_path)


if __name__ == "__main__":
    app()
