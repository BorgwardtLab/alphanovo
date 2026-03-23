"""Predict MHC-I binding affinities for peptides using MHCflurry.

Pipeline
--------
::

    filtered_9mers.tsv
           |
           v
    +--------------------+
    | Load peptides      |  Read the peptide column from the TSV.
    +--------------------+
           |
           v
    +--------------------+
    | Predict per allele |  For each allele in the panel, run
    |                    |  MHCflurry Class1AffinityPredictor
    |                    |  to get predicted IC50 (nM).
    +--------------------+
           |
           v
    +--------------------+
    | Best allele        |  For each peptide, keep only the
    | assignment         |  allele with the lowest IC50.
    +--------------------+
           |
           v
    +--------------------+
    | Affinity filter    |  Discard peptides with IC50 above
    |                    |  --affinity-threshold (default 500 nM).
    +--------------------+
           |
           v
    binding_predictions.tsv
    (columns: peptide, best_allele, affinity)
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from mhcflurry import Class1AffinityPredictor

app = typer.Typer()

DEFAULT_ALLELES: list[str] = [
    "HLA-A0101",
    "HLA-A0201",
    "HLA-A0301",
    "HLA-A2402",
    "HLA-B0702",
    "HLA-B0801",
    "HLA-B2705",
    "HLA-B4402",
    "HLA-B5801",
    "HLA-B1501",
]


def predict_binding(
    peptides: list[str],
    alleles: list[str],
    affinity_threshold: float,
) -> pd.DataFrame:
    """Run MHCflurry binding predictions and filter to binders.

    Predicts each peptide against every allele, keeps the best allele per
    peptide, and filters by IC50 threshold.

    Parameters
    ----------
    peptides : list[str]
        Peptide sequences to predict.
    alleles : list[str]
        HLA allele names in MHCflurry format (e.g. ``HLA-A0201``).
    affinity_threshold : float
        Maximum predicted IC50 (nM) to classify as a binder.

    Returns
    -------
    pd.DataFrame
        Binding predictions with columns: ``peptide``, ``best_allele``,
        ``affinity``.
    """
    logger.info("Loading MHCflurry predictor")
    predictor = Class1AffinityPredictor.load()

    all_predictions: list[pd.DataFrame] = []
    for allele in alleles:
        logger.info(f"Predicting {len(peptides)} peptides against {allele}")
        df = predictor.predict_to_dataframe(allele=allele, peptides=peptides)
        all_predictions.append(df)

    results = pd.concat(all_predictions, ignore_index=True)

    idx = results.groupby("peptide")["prediction"].idxmin()
    best = results.loc[idx, ["peptide", "allele", "prediction"]].copy()
    best.columns = ["peptide", "best_allele", "affinity"]

    binders = best[best["affinity"] <= affinity_threshold].copy()
    binders = binders.sort_values(["best_allele", "affinity"]).reset_index(drop=True)

    logger.info(f"Binders (IC50 <= {affinity_threshold} nM): {len(binders)} / {len(peptides)} peptides")
    for allele in sorted(binders["best_allele"].unique()):
        count = (binders["best_allele"] == allele).sum()
        logger.info(f"  {allele}: {count} binders")

    return binders


def parse_alleles(alleles_str: str) -> list[str]:
    """Parse comma-separated allele string into a list.

    Parameters
    ----------
    alleles_str : str
        Comma-separated allele names. Accepts both ``HLA-A*02:01`` and
        ``HLA-A0201`` formats; asterisks and colons are stripped.

    Returns
    -------
    list[str]
        Allele names in MHCflurry format.
    """
    alleles = []
    for a in alleles_str.split(","):
        cleaned = a.strip().replace("*", "").replace(":", "")
        if cleaned:
            alleles.append(cleaned)
    return alleles


@app.command()
def main(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input TSV from step 1"),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output TSV file path"),
    alleles: str = typer.Option(
        "",
        "--alleles",
        "-a",
        help="Comma-separated HLA alleles (default: Sidney 2008 supertypes)",
    ),
    affinity_threshold: float = typer.Option(
        500.0,
        "--affinity-threshold",
        "-t",
        help="IC50 threshold in nM for binder classification",
    ),
) -> None:
    """Predict MHC-I binding for peptides and filter to binders."""
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        raise typer.Exit(code=1)

    df = pd.read_csv(input_path, sep="\t")
    if df.empty:
        logger.warning("Input TSV is empty, no peptides to predict")
        raise typer.Exit(code=0)

    peptides = df["peptide"].tolist()
    logger.info(f"Loaded {len(peptides)} peptides from {input_path}")

    allele_list = parse_alleles(alleles) if alleles else DEFAULT_ALLELES
    logger.info(f"Using alleles: {', '.join(allele_list)}")

    results = predict_binding(peptides, allele_list, affinity_threshold)

    if results.empty:
        logger.warning("No binders found at the given threshold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, sep="\t", index=False)
    logger.info(f"Wrote {len(results)} binding predictions to {output_path}")


if __name__ == "__main__":
    app()
