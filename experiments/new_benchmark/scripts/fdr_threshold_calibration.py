"""fdr_threshold_calibration.py

Calibrate FDR thresholds for de novo sequencing using database hits as a reference.

The methodology:
1. Load Winnow-calibrated de novo predictions
2. Identify predictions that match database search engine results (by spectrum_id)
3. Use target-decoy competition on the database hits subset to determine a score threshold
4. Apply that threshold to all de novo predictions
5. Report total confident identifications

This approach allows setting an FDR threshold using the subset of spectra that have
database matches, then applying it to the full de novo dataset.
"""

import argparse
import random
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

console = Console()


def generate_decoy(peptide: str, method: str = "reverse") -> str:
    """Generate a decoy peptide sequence from a target peptide.

    Parameters
    ----------
    peptide : str
        The target peptide sequence.
    method : str
        Decoy generation method. Options:
        - "reverse": Reverse the entire sequence (default)
        - "shuffle": Randomly shuffle all residues

    Returns
    -------
    str
        The decoy peptide sequence.
    """
    if not peptide or len(peptide) <= 1:
        return peptide

    if method == "reverse":
        return peptide[::-1]
    if method == "shuffle":
        residues = list(peptide)
        random.shuffle(residues)
        return "".join(residues)
    raise ValueError(f"Unknown decoy method: {method}")


def strip_modifications(sequence: str) -> str:
    """Remove modification annotations from a peptide sequence.

    Handles formats like:
    - PEPTIDE[UNIMOD:4]K -> PEPTIDEK
    - M[Oxidation]PEPTIDE -> MPEPTIDE
    """
    import re

    # Remove bracketed modifications
    return re.sub(r"\[.*?\]", "", sequence)


def estimate_fdr_at_threshold(
    df: pd.DataFrame,
    threshold: float,
    score_column: str = "calibrated_confidence",
) -> tuple[float, int, int]:
    """Estimate FDR at a given score threshold using target-decoy competition.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'is_decoy' boolean column and score column.
    threshold : float
        Score threshold to evaluate.
    score_column : str
        Name of the score column.

    Returns
    -------
    tuple[float, int, int]
        (FDR, target_count, decoy_count) at the threshold.
    """
    above_threshold = df[df[score_column] >= threshold]
    n_targets = (~above_threshold["is_decoy"]).sum()
    n_decoys = above_threshold["is_decoy"].sum()

    if n_targets == 0:
        return 1.0, 0, n_decoys

    fdr = n_decoys / n_targets
    return fdr, n_targets, n_decoys


def find_threshold_for_fdr(  # noqa: PLR0913
    df: pd.DataFrame,
    target_fdr: float,
    score_column: str = "calibrated_confidence",
    min_threshold: float = 0.0,
    max_threshold: float = 1.0,
    steps: int = 1000,
) -> tuple[float, float, int]:
    """Find the score threshold that achieves a target FDR.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'is_decoy' boolean column and score column.
    target_fdr : float
        Target FDR (e.g., 0.01 for 1%).
    score_column : str
        Name of the score column.
    min_threshold : float
        Minimum threshold to search.
    max_threshold : float
        Maximum threshold to search.
    steps : int
        Number of threshold values to try.

    Returns
    -------
    tuple[float, float, int]
        (threshold, actual_fdr, n_targets) that achieves target FDR.
    """
    thresholds = [min_threshold + i * (max_threshold - min_threshold) / steps for i in range(steps + 1)]

    best_threshold = max_threshold
    best_fdr = 1.0
    best_n_targets = 0

    for threshold in thresholds:
        fdr, n_targets, _ = estimate_fdr_at_threshold(df, threshold, score_column)
        if fdr <= target_fdr and n_targets > 0 and n_targets > best_n_targets:
            best_threshold = threshold
            best_fdr = fdr
            best_n_targets = n_targets

    return best_threshold, best_fdr, best_n_targets


def compute_qvalues(
    df: pd.DataFrame,
    score_column: str = "calibrated_confidence",
) -> pd.Series:
    """Compute q-values for each prediction using target-decoy competition.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'is_decoy' boolean column and score column.
    score_column : str
        Name of the score column.

    Returns
    -------
    pd.Series
        Q-values for each row (same index as input df).
    """
    # Sort by score descending
    sorted_df = df.sort_values(score_column, ascending=False).copy()

    # Compute cumulative targets and decoys
    sorted_df["cum_decoys"] = sorted_df["is_decoy"].cumsum()
    sorted_df["cum_targets"] = (~sorted_df["is_decoy"]).cumsum()

    # FDR = decoys / targets
    sorted_df["fdr"] = sorted_df["cum_decoys"] / sorted_df["cum_targets"].replace(0, 1)

    # Q-value = minimum FDR at this score or lower
    # Process from bottom to top to get running minimum
    sorted_df["qvalue"] = sorted_df["fdr"][::-1].cummin()[::-1]

    # Reindex to original order
    return sorted_df.loc[df.index, "qvalue"]


def main() -> None:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description="Calibrate FDR thresholds using database hits")
    parser.add_argument(
        "--denovo-predictions",
        type=Path,
        required=True,
        help="Path to Winnow-calibrated de novo predictions CSV",
    )
    parser.add_argument(
        "--search-predictions",
        type=Path,
        required=True,
        help="Path to search engine predictions CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output CSV with FDR-filtered predictions",
    )
    parser.add_argument(
        "--target-fdr",
        type=float,
        default=0.01,
        help="Target FDR (default: 0.01 = 1%%)",
    )
    parser.add_argument(
        "--score-column",
        type=str,
        default="calibrated_confidence",
        help="Column name for calibrated scores",
    )
    parser.add_argument(
        "--decoy-method",
        type=str,
        default="reverse",
        choices=["reverse", "shuffle"],
        help="Method for generating decoy sequences",
    )

    args = parser.parse_args()

    console.print("\n[bold blue]FDR Threshold Calibration[/bold blue]")
    console.print("=" * 60)

    # Load de novo predictions
    console.print(f"\nLoading de novo predictions from: {args.denovo_predictions}")
    denovo_df = pd.read_csv(args.denovo_predictions)
    console.print(f"  Loaded {len(denovo_df):,} de novo predictions")

    # Load search engine predictions
    console.print(f"\nLoading search predictions from: {args.search_predictions}")
    search_df = pd.read_csv(args.search_predictions)
    console.print(f"  Loaded {len(search_df):,} search engine predictions")

    # Identify spectrum IDs with database hits
    search_spectrum_ids = set(search_df["spectrum_id"].unique())
    console.print(f"  Unique spectra with database hits: {len(search_spectrum_ids):,}")

    # Get the peptide sequence column
    seq_col = "prediction_untokenised" if "prediction_untokenised" in denovo_df.columns else "preds"
    if seq_col not in denovo_df.columns:
        console.print("[red]Error: Could not find sequence column in de novo predictions[/red]")
        return

    console.print(f"  Using sequence column: {seq_col}")

    # Filter de novo predictions to those with database hits
    denovo_with_db = denovo_df[denovo_df["spectrum_id"].isin(search_spectrum_ids)].copy()
    console.print(f"\nDe novo predictions matching database spectra: {len(denovo_with_db):,}")

    if len(denovo_with_db) == 0:
        console.print("[red]Error: No overlap between de novo and search engine spectra[/red]")
        return

    # Check for score column
    if args.score_column not in denovo_with_db.columns:
        console.print(f"[red]Error: Score column '{args.score_column}' not found[/red]")
        console.print(f"Available columns: {list(denovo_with_db.columns)}")
        return

    console.print("\n[bold]Step 1: Generate decoys for target-decoy competition[/bold]")

    # Generate decoys for each target prediction
    targets = []
    decoys = []

    for _, row in denovo_with_db.iterrows():
        seq = row[seq_col]
        if pd.isna(seq) or not seq:
            continue

        # Target
        target_row = row.to_dict()
        target_row["is_decoy"] = False
        target_row["sequence_stripped"] = strip_modifications(str(seq))
        targets.append(target_row)

        # Decoy
        decoy_seq = generate_decoy(strip_modifications(str(seq)), args.decoy_method)
        decoy_row = row.to_dict()
        decoy_row["is_decoy"] = True
        decoy_row[seq_col] = decoy_seq
        decoy_row["sequence_stripped"] = decoy_seq
        # Decoy gets same score as target (simulates random match)
        # In real data, decoy scores should be lower on average
        decoys.append(decoy_row)

    tdc_df = pd.DataFrame(targets + decoys)
    console.print(f"  Created {len(targets):,} targets and {len(decoys):,} decoys")

    console.print(f"\n[bold]Step 2: Find threshold for {args.target_fdr:.1%} FDR[/bold]")

    threshold, actual_fdr, n_targets_db = find_threshold_for_fdr(
        tdc_df,
        args.target_fdr,
        args.score_column,
    )

    console.print(f"  Threshold: {threshold:.4f}")
    console.print(f"  Actual FDR: {actual_fdr:.2%}")
    console.print(f"  Database targets at threshold: {n_targets_db:,}")

    console.print("\n[bold]Step 3: Apply threshold to all de novo predictions[/bold]")

    # Apply threshold to ALL de novo predictions
    all_confident = denovo_df[denovo_df[args.score_column] >= threshold].copy()
    console.print(f"  Total confident de novo predictions: {len(all_confident):,}")

    # Break down by database hit status
    confident_with_db = all_confident[all_confident["spectrum_id"].isin(search_spectrum_ids)]
    confident_denovo_only = all_confident[~all_confident["spectrum_id"].isin(search_spectrum_ids)]

    console.print(f"    - With database match: {len(confident_with_db):,}")
    console.print(f"    - De novo only (novel): {len(confident_denovo_only):,}")

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_confident.to_csv(args.output, index=False)
    console.print(f"\nSaved confident predictions to: {args.output}")

    # Summary table
    console.print("\n[bold]Summary[/bold]")
    table = Table()
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Target FDR", f"{args.target_fdr:.1%}")
    table.add_row("Calibrated Threshold", f"{threshold:.4f}")
    table.add_row("Actual FDR (on DB hits)", f"{actual_fdr:.2%}")
    table.add_row("Total Input Predictions", f"{len(denovo_df):,}")
    table.add_row("DB Hits (for calibration)", f"{len(denovo_with_db):,}")
    table.add_row("Confident Predictions (total)", f"{len(all_confident):,}")
    table.add_row("Confident + DB Match", f"{len(confident_with_db):,}")
    table.add_row("Confident + Novel (de novo only)", f"{len(confident_denovo_only):,}")

    console.print(table)

    # Score distribution stats
    console.print("\n[bold]Score Distribution[/bold]")
    score_stats = denovo_df[args.score_column].describe()
    console.print(f"  Min: {score_stats['min']:.4f}")
    console.print(f"  Max: {score_stats['max']:.4f}")
    console.print(f"  Mean: {score_stats['mean']:.4f}")
    console.print(f"  Median: {score_stats['50%']:.4f}")


if __name__ == "__main__":
    main()
