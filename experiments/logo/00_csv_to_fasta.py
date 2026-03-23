"""Convert AlphaNovo prediction CSVs to FASTA, with optional score filtering.

Pipeline
--------
::

    *_predictions.csv (N files)
            |
            v
    +-----------------+
    | Load & concat   |  Read all CSVs from input directory,
    | all CSV files    |  tag each row with its source file.
    +-----------------+
            |
            v
    +-----------------+
    | Score filter     |  If --min-score is set, discard rows
    | (optional)       |  where score < threshold.
    +-----------------+
            |
            v
    +-----------------+
    | Drop NaN &      |  Remove rows without a peptide sequence,
    | deduplicate      |  keep only unique peptide strings.
    +-----------------+
            |
            v
      peptides.fasta
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

app = typer.Typer()


def load_predictions(csv_paths: list[Path]) -> pd.DataFrame:
    """Load and concatenate AlphaNovo prediction CSVs.

    Parameters
    ----------
    csv_paths : list[Path]
        Paths to prediction CSV files.

    Returns
    -------
    pd.DataFrame
        Concatenated predictions.
    """
    dfs: list[pd.DataFrame] = []
    for path in csv_paths:
        logger.info(f"Reading {path.name} ...")
        df = pd.read_csv(path)
        df["source_file"] = path.name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def write_fasta(peptides: list[str], output_path: Path) -> None:
    """Write peptide sequences as a FASTA file.

    Parameters
    ----------
    peptides : list[str]
        Peptide sequences.
    output_path : Path
        Destination FASTA file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(f">peptide_{i}\n{pep}\n" for i, pep in enumerate(peptides, 1))


@app.command()
def main(
    input_dir: Path = typer.Option(..., "--input-dir", "-i", help="Directory containing prediction CSVs"),
    output: Path = typer.Option(..., "--output", "-o", help="Output FASTA file path"),
    min_score: float = typer.Option(
        None,
        "--min-score",
        "-s",
        help="Minimum score threshold (predictions below this are discarded)",
    ),
    peptide_column: str = typer.Option(
        "peptide_prediction_detokenized_unmodified",
        "--peptide-column",
        "-c",
        help="Column name containing peptide sequences",
    ),
) -> None:
    """Convert AlphaNovo prediction CSVs to FASTA with optional score filtering."""
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        raise typer.Exit(code=1)

    csv_files = sorted(input_dir.glob("*_predictions.csv"))
    if not csv_files:
        logger.error(f"No *_predictions.csv files found in {input_dir}")
        raise typer.Exit(code=1)

    logger.info(f"Found {len(csv_files)} prediction files")
    df = load_predictions(csv_files)
    total_predictions = len(df)
    logger.info(f"Total predictions: {total_predictions}")

    if min_score is not None:
        df = df[df["score"] >= min_score]
        logger.info(f"Score filter (>= {min_score}): {len(df)} / {total_predictions} predictions kept")

    df = df.dropna(subset=[peptide_column])
    peptides = sorted(df[peptide_column].unique())
    logger.info(f"Unique peptides: {len(peptides)}")

    write_fasta(peptides, output)
    logger.info(f"Wrote {len(peptides)} peptides to {output}")

    manifest = {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "input_dir": str(input_dir.resolve()),
        "input_files": [str(p.resolve()) for p in csv_files],
        "min_score": min_score,
        "peptide_column": peptide_column,
        "total_predictions": total_predictions,
        "after_score_filter": len(df),
        "unique_peptides": len(peptides),
        "output": str(output.resolve()),
    }
    manifest_path = output.with_suffix(".manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    app()
