#!/usr/bin/env python3
"""Run FDR benchmark on real proteomics data.

This script implements the same FDR estimation methodology as simulate_benchmark.py
but operates on real search engine results (e.g., from AlphaPept, MaxQuant, etc.)
instead of simulated data.

The key difference from simulated data:
- We don't have absolute ground truth for real data
- The search engine results serve as our reference
- FDR is estimated using target-decoy competition
- We compare de novo predictions against the search space (FASTA database)

Data requirements:
- Search results HDF file (SpecLibFlat format from alphabase)
- FASTA file defining the search space
- Optionally, de novo model predictions

Usage:
    uv run experiments/new_benchmark/run_real_benchmark.py \
        --search-results /path/to/search_results.hdf \
        --fasta /path/to/database.fasta \
        --output-dir /path/to/output
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import h5py
import typer
from Bio import SeqIO
from rich.console import Console
from rich.table import Table

console = Console()
app = typer.Typer()

# Decoy generation settings
DECOY_METHOD: str = "reverse"


def load_fasta_sequences(fasta_path: Path) -> set[str]:
    """Load all peptide sequences from a FASTA file.

    For now, this loads the full protein sequences. In a real application,
    you would typically perform in-silico digestion to get peptides.

    Parameters
    ----------
    fasta_path : Path
        Path to the FASTA file.

    Returns
    -------
    set[str]
        Set of protein sequences from the FASTA file.
    """
    sequences = set()
    for record in SeqIO.parse(fasta_path, "fasta"):
        sequences.add(str(record.seq))
    return sequences


def digest_protein(  # noqa: C901, PLR0912
    sequence: str,
    enzyme: str = "trypsin",
    missed_cleavages: int = 2,
    min_length: int = 7,
    max_length: int = 50,
) -> list[str]:
    """Perform in-silico digestion of a protein sequence.

    Parameters
    ----------
    sequence : str
        Protein sequence to digest.
    enzyme : str
        Enzyme for digestion. Currently supports 'trypsin', 'chymotrypsin',
        'elastase', 'proteinasek', and 'nonspecific'.
    missed_cleavages : int
        Number of allowed missed cleavages.
    min_length : int
        Minimum peptide length.
    max_length : int
        Maximum peptide length.

    Returns
    -------
    list[str]
        List of peptide sequences after digestion.
    """
    # Define cleavage rules
    if enzyme.lower() == "trypsin":
        # Cleave after K or R, unless followed by P
        cleavage_sites = []
        for i, aa in enumerate(sequence[:-1]):
            if aa in "KR" and sequence[i + 1] != "P":
                cleavage_sites.append(i + 1)
    elif enzyme.lower() == "chymotrypsin":
        # Cleave after F, Y, W, L (high specificity)
        cleavage_sites = []
        for i, aa in enumerate(sequence[:-1]):
            if aa in "FYWL":
                cleavage_sites.append(i + 1)
    elif enzyme.lower() == "elastase":
        # Cleave after A, V, S, G, L, I
        cleavage_sites = []
        for i, aa in enumerate(sequence[:-1]):
            if aa in "AVSGLI":
                cleavage_sites.append(i + 1)
    elif enzyme.lower() == "proteinasek":
        # Nonspecific, cleaves after any amino acid
        cleavage_sites = list(range(1, len(sequence)))
    elif enzyme.lower() == "nonspecific":
        cleavage_sites = list(range(1, len(sequence)))
    else:
        raise ValueError(f"Unknown enzyme: {enzyme}")

    # Add start and end positions
    positions = [0, *cleavage_sites, len(sequence)]

    # Generate peptides with missed cleavages
    peptides = []
    for i in range(len(positions) - 1):
        for mc in range(missed_cleavages + 1):
            if i + mc + 1 < len(positions):
                start = positions[i]
                end = positions[i + mc + 1]
                peptide = sequence[start:end]
                if min_length <= len(peptide) <= max_length:
                    peptides.append(peptide)

    return peptides


def build_peptide_database(
    fasta_path: Path,
    enzymes: list[str] | None = None,
    missed_cleavages: int = 2,
    min_length: int = 7,
    max_length: int = 50,
) -> set[str]:
    """Build a peptide database by digesting all proteins in a FASTA file.

    Parameters
    ----------
    fasta_path : Path
        Path to the FASTA file.
    enzymes : list[str] | None
        List of enzymes to use for digestion. If None, uses trypsin.
    missed_cleavages : int
        Number of allowed missed cleavages.
    min_length : int
        Minimum peptide length.
    max_length : int
        Maximum peptide length.

    Returns
    -------
    set[str]
        Set of all possible peptides after digestion.
    """
    if enzymes is None:
        enzymes = ["trypsin"]

    peptides = set()
    for record in SeqIO.parse(fasta_path, "fasta"):
        protein_seq = str(record.seq)
        for enzyme in enzymes:
            digested = digest_protein(
                protein_seq,
                enzyme=enzyme,
                missed_cleavages=missed_cleavages,
                min_length=min_length,
                max_length=max_length,
            )
            peptides.update(digested)

    return peptides


@dataclass
class SearchResult:
    """A single search result (PSM) from a search engine."""

    spec_idx: int
    raw_name: str
    sequence: str
    charge: int
    score: float
    precursor_mz: float
    rt: float
    proteins: str
    mods: str = ""
    mod_sites: str = ""
    in_search_space: bool = True
    is_decoy: bool = False

    @property
    def is_target(self) -> bool:
        """Check if this is a target (not decoy) hit."""
        return not self.is_decoy


@dataclass
class BenchmarkPrediction:
    """A prediction for benchmark evaluation."""

    spec_id: str
    raw_name: str
    approach: str
    predicted_sequence: str
    score: float
    in_target_library: bool
    is_decoy: bool = False
    reference_sequence: str | None = None  # From search engine if available

    @property
    def is_correct(self) -> bool:
        """Check if prediction matches reference (if available)."""
        if self.reference_sequence is None:
            return False
        return self.predicted_sequence == self.reference_sequence


def generate_decoy(
    peptide: str,
    method: str = "reverse",
    target_database: set[str] | None = None,
) -> str:
    """Generate a decoy peptide sequence from a target peptide.

    Parameters
    ----------
    peptide : str
        The target peptide sequence.
    method : str
        Decoy generation method: 'reverse', 'reverse_keep_terminals',
        'shuffle', or 'shuffle_keep_terminals'.
    target_database : set[str] | None
        If provided, ensures the decoy is not in this set.

    Returns
    -------
    str
        The decoy peptide sequence.
    """
    if len(peptide) <= 2 or method == "reverse":
        decoy = peptide[::-1]
    elif method == "reverse_keep_terminals":
        decoy = peptide[0] + peptide[-2:0:-1] + peptide[-1]
    elif method == "shuffle":
        residues = list(peptide)
        random.shuffle(residues)
        decoy = "".join(residues)
    elif method == "shuffle_keep_terminals":
        if len(peptide) <= 2:
            decoy = peptide
        else:
            internal = list(peptide[1:-1])
            random.shuffle(internal)
            decoy = peptide[0] + "".join(internal) + peptide[-1]
    else:
        raise ValueError(f"Unknown decoy method: {method}")

    if target_database is not None and decoy in target_database:
        decoy = "_" + decoy

    return decoy


def load_search_results(hdf_path: Path) -> list[SearchResult]:
    """Load search results from an HDF file (SpecLibFlat format).

    Parameters
    ----------
    hdf_path : Path
        Path to the HDF file containing search results.

    Returns
    -------
    list[SearchResult]
        List of search results.
    """
    results = []

    with h5py.File(hdf_path, "r") as f:
        precursor_df = f["library/precursor_df"]

        n_entries = len(precursor_df["sequence"])

        # Load arrays
        sequences = precursor_df["sequence"][:]
        spec_indices = precursor_df["spec_idx"][:]
        raw_names = precursor_df["raw_name"][:]
        charges = precursor_df["charge"][:]
        scores = precursor_df["score"][:]
        precursor_mzs = precursor_df["precursor_mz"][:]
        rts = precursor_df["rt"][:]
        proteins = precursor_df["proteins"][:]

        # Optional fields
        mods = precursor_df["mods"][:] if "mods" in precursor_df else [b""] * n_entries
        mod_sites = precursor_df["mod_sites"][:] if "mod_sites" in precursor_df else [b""] * n_entries

        for i in range(n_entries):
            # Decode bytes to strings if necessary
            seq = sequences[i].decode() if isinstance(sequences[i], bytes) else str(sequences[i])
            raw = raw_names[i].decode() if isinstance(raw_names[i], bytes) else str(raw_names[i])
            prot = proteins[i].decode() if isinstance(proteins[i], bytes) else str(proteins[i])
            mod = mods[i].decode() if isinstance(mods[i], bytes) else str(mods[i])
            mod_site = mod_sites[i].decode() if isinstance(mod_sites[i], bytes) else str(mod_sites[i])

            results.append(
                SearchResult(
                    spec_idx=int(spec_indices[i]),
                    raw_name=raw,
                    sequence=seq,
                    charge=int(charges[i]),
                    score=float(scores[i]),
                    precursor_mz=float(precursor_mzs[i]),
                    rt=float(rts[i]),
                    proteins=prot,
                    mods=mod,
                    mod_sites=mod_site,
                )
            )

    return results


def create_benchmark_predictions(
    search_results: list[SearchResult],
    peptide_database: set[str],
    approach_name: str = "search",
) -> list[BenchmarkPrediction]:
    """Convert search results to benchmark predictions with decoys.

    Parameters
    ----------
    search_results : list[SearchResult]
        List of search results from the search engine.
    peptide_database : set[str]
        Set of peptides in the search space (from FASTA digestion).
    approach_name : str
        Name of the approach (e.g., 'search', 'denovo1').

    Returns
    -------
    list[BenchmarkPrediction]
        List of benchmark predictions (targets and decoys).
    """
    predictions = []

    for sr in search_results:
        # Check if sequence is in the target database
        in_library = sr.sequence in peptide_database

        spec_id = f"{sr.raw_name}_scan{sr.spec_idx}"

        # Target prediction
        target = BenchmarkPrediction(
            spec_id=spec_id,
            raw_name=sr.raw_name,
            approach=approach_name,
            predicted_sequence=sr.sequence,
            score=sr.score,
            in_target_library=in_library,
            is_decoy=False,
            reference_sequence=sr.sequence,  # For search results, prediction = reference
        )
        predictions.append(target)

        # Generate corresponding decoy
        decoy_seq = generate_decoy(sr.sequence, method=DECOY_METHOD, target_database=peptide_database)

        decoy = BenchmarkPrediction(
            spec_id=spec_id,
            raw_name=sr.raw_name,
            approach=approach_name,
            predicted_sequence=decoy_seq,
            score=-sr.score,  # Invert score for decoy (lower is worse)
            in_target_library=False,  # Decoys are not in target library
            is_decoy=True,
            reference_sequence=sr.sequence,
        )
        predictions.append(decoy)

    return predictions


def compute_fdr_at_threshold(
    predictions: list[BenchmarkPrediction],
    threshold: float,
) -> float | None:
    """Compute FDR at a given score threshold using target-decoy competition.

    Parameters
    ----------
    predictions : list[BenchmarkPrediction]
        Predictions (both targets and decoys).
    threshold : float
        Score threshold to apply.

    Returns
    -------
    float | None
        FDR value, or None if no target predictions above threshold.
    """
    above_threshold = [p for p in predictions if p.score >= threshold]

    if not above_threshold:
        return None

    target_hits = sum(1 for p in above_threshold if not p.is_decoy)
    decoy_hits = sum(1 for p in above_threshold if p.is_decoy)

    if target_hits == 0:
        return None

    return decoy_hits / target_hits


def find_threshold_for_fdr(
    predictions: list[BenchmarkPrediction],
    target_fdr: float,
    score_steps: int = 100,
) -> float | None:
    """Find the score threshold that achieves target FDR.

    Parameters
    ----------
    predictions : list[BenchmarkPrediction]
        Predictions (targets and decoys).
    target_fdr : float
        Target FDR (e.g., 0.01 for 1%).
    score_steps : int
        Number of threshold steps to evaluate.

    Returns
    -------
    float | None
        Threshold achieving target FDR, or None if not achievable.
    """
    if not predictions:
        return None

    scores = [p.score for p in predictions if not p.is_decoy]
    if not scores:
        return None

    min_score = min(scores)
    max_score = max(scores)
    score_range = max_score - min_score

    if score_range == 0:
        return None

    best_threshold = None
    for i in range(score_steps, -1, -1):
        threshold = min_score + (i / score_steps) * score_range
        fdr = compute_fdr_at_threshold(predictions, threshold)
        if fdr is not None and fdr <= target_fdr:
            best_threshold = threshold

    return best_threshold


def count_confident_ids(predictions: list[BenchmarkPrediction], threshold: float) -> int:
    """Count target predictions above the score threshold."""
    return sum(1 for p in predictions if p.score >= threshold and not p.is_decoy)


def compute_q_values(predictions: list[BenchmarkPrediction]) -> dict[str, float]:
    """Compute q-values for target predictions using target-decoy competition.

    Parameters
    ----------
    predictions : list[BenchmarkPrediction]
        All predictions (both targets and decoys).

    Returns
    -------
    dict[str, float]
        Mapping from spec_id to q-value for target predictions.
    """
    if not predictions:
        return {}

    targets = sorted([p for p in predictions if not p.is_decoy], key=lambda p: p.score, reverse=True)
    decoys = sorted([p for p in predictions if p.is_decoy], key=lambda p: p.score, reverse=True)

    if not targets:
        return {}

    cumulative_fdrs = []
    decoy_idx = 0
    decoy_count = 0

    for i, target in enumerate(targets, 1):
        while decoy_idx < len(decoys) and decoys[decoy_idx].score >= target.score:
            decoy_count += 1
            decoy_idx += 1

        fdr = decoy_count / i
        cumulative_fdrs.append(fdr)

    # Convert to q-values (running minimum from bottom up)
    q_values_list = cumulative_fdrs.copy()
    min_fdr = 1.0
    for i in range(len(q_values_list) - 1, -1, -1):
        min_fdr = min(min_fdr, q_values_list[i])
        q_values_list[i] = min_fdr

    q_value_map = {}
    for pred, q_val in zip(targets, q_values_list, strict=True):
        q_value_map[pred.spec_id] = q_val

    return q_value_map


def run_benchmark(
    predictions: list[BenchmarkPrediction],
    target_fdr: float = 0.01,
) -> dict[str, dict]:
    """Run the benchmark for all approaches using target-decoy FDR estimation.

    Parameters
    ----------
    predictions : list[BenchmarkPrediction]
        All predictions from the benchmark data.
    target_fdr : float
        Target FDR for threshold selection.

    Returns
    -------
    dict[str, dict]
        Results per approach.
    """
    approaches = sorted({p.approach for p in predictions})
    results = {}

    for approach in approaches:
        approach_preds = [p for p in predictions if p.approach == approach]
        target_preds = [p for p in approach_preds if not p.is_decoy]

        threshold = find_threshold_for_fdr(approach_preds, target_fdr)

        if threshold is None:
            results[approach] = {
                "threshold": None,
                "achieved_fdr": None,
                "confident_ids": 0,
                "total_predictions": len(target_preds),
            }
        else:
            achieved_fdr = compute_fdr_at_threshold(approach_preds, threshold)
            confident_ids = count_confident_ids(approach_preds, threshold)

            results[approach] = {
                "threshold": threshold,
                "achieved_fdr": achieved_fdr,
                "confident_ids": confident_ids,
                "total_predictions": len(target_preds),
            }

    return results


def run_benchmark_qvalue(
    predictions: list[BenchmarkPrediction],
    target_fdr: float = 0.01,
) -> dict[str, dict]:
    """Run the benchmark using q-value filtering.

    Parameters
    ----------
    predictions : list[BenchmarkPrediction]
        All predictions from the benchmark data.
    target_fdr : float
        Target FDR for q-value filtering.

    Returns
    -------
    dict[str, dict]
        Results per approach.
    """
    approaches = sorted({p.approach for p in predictions})
    results = {}

    for approach in approaches:
        approach_preds = [p for p in predictions if p.approach == approach]
        target_preds = [p for p in approach_preds if not p.is_decoy]

        q_value_map = compute_q_values(approach_preds)

        # Count accepted predictions
        confident_ids = sum(1 for p in target_preds if q_value_map.get(p.spec_id, 1.0) <= target_fdr)

        # Compute achieved FDR
        accepted = [p for p in target_preds if q_value_map.get(p.spec_id, 1.0) <= target_fdr]
        if accepted:
            min_score = min(p.score for p in accepted)
            decoy_count = sum(1 for p in approach_preds if p.is_decoy and p.score >= min_score)
            achieved_fdr = decoy_count / len(accepted)
        else:
            achieved_fdr = None

        results[approach] = {
            "achieved_fdr": achieved_fdr,
            "confident_ids": confident_ids,
            "total_predictions": len(target_preds),
        }

    return results


def print_results(results: dict[str, dict], target_fdr: float, method: str = "threshold") -> None:
    """Print benchmark results in a formatted table."""
    title = f"Benchmark Results - {method} (target FDR: {target_fdr:.1%})"
    table = Table(title=title)

    table.add_column("Approach", style="cyan", no_wrap=True)
    if method == "threshold":
        table.add_column("Threshold", justify="right", style="magenta")
    table.add_column("Est. FDR", justify="right", style="yellow")
    table.add_column("Confident IDs", justify="right", style="green")
    table.add_column("Total", justify="right", style="dim")

    for approach, data in sorted(results.items()):
        row = [approach]
        if method == "threshold":
            threshold_str = f"{data['threshold']:.2f}" if data["threshold"] else "[red]N/A[/red]"
            row.append(threshold_str)
        est_fdr_str = f"{data['achieved_fdr']:.2%}" if data["achieved_fdr"] is not None else "[red]N/A[/red]"
        row.extend([est_fdr_str, str(data["confident_ids"]), str(data["total_predictions"])])
        table.add_row(*row)

    console.print()
    console.print(table)


def save_results_csv(
    predictions: list[BenchmarkPrediction],
    output_path: Path,
) -> None:
    """Save benchmark predictions to CSV file.

    Parameters
    ----------
    predictions : list[BenchmarkPrediction]
        List of predictions to save.
    output_path : Path
        Output CSV file path.
    """
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "spec_id",
                "raw_name",
                "approach",
                "predicted_sequence",
                "score",
                "in_target_library",
                "is_decoy",
                "reference_sequence",
            ]
        )

        for pred in predictions:
            writer.writerow(
                [
                    pred.spec_id,
                    pred.raw_name,
                    pred.approach,
                    pred.predicted_sequence,
                    pred.score,
                    pred.in_target_library,
                    pred.is_decoy,
                    pred.reference_sequence or "",
                ]
            )


@app.command()
def run(  # noqa: PLR0913
    search_results: Annotated[
        Path,
        typer.Option("--search-results", "-s", help="Path to search results HDF file"),
    ],
    fasta: Annotated[
        Path,
        typer.Option("--fasta", "-f", help="Path to FASTA file (search space)"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for results"),
    ],
    enzymes: Annotated[
        str,
        typer.Option("--enzymes", "-e", help="Comma-separated list of enzymes for digestion"),
    ] = "trypsin,chymotrypsin,elastase,proteinasek",
    missed_cleavages: Annotated[
        int,
        typer.Option("--missed-cleavages", "-m", help="Number of missed cleavages"),
    ] = 2,
    target_fdr: Annotated[
        float,
        typer.Option("--fdr", help="Target FDR level"),
    ] = 0.01,
) -> None:
    """Run FDR benchmark on real proteomics search results.

    This command loads search results from an HDF file, builds a peptide database
    from the FASTA file, and runs FDR estimation using target-decoy competition.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load FASTA and build peptide database
    console.print(f"[cyan]Loading FASTA file:[/cyan] {fasta}")
    enzyme_list = [e.strip() for e in enzymes.split(",")]
    peptide_db = build_peptide_database(
        fasta,
        enzymes=enzyme_list,
        missed_cleavages=missed_cleavages,
    )
    console.print(f"[green]Built peptide database:[/green] {len(peptide_db):,} unique peptides")

    # Load search results
    console.print(f"[cyan]Loading search results:[/cyan] {search_results}")
    search_res = load_search_results(search_results)
    console.print(f"[green]Loaded:[/green] {len(search_res):,} PSMs")

    # Convert to benchmark predictions
    console.print("[cyan]Creating benchmark predictions...[/cyan]")
    predictions = create_benchmark_predictions(
        search_res,
        peptide_db,
        approach_name="search",
    )
    console.print(f"[green]Created:[/green] {len(predictions):,} predictions (incl. decoys)")

    # Check in-library statistics
    targets = [p for p in predictions if not p.is_decoy]
    in_library = sum(1 for p in targets if p.in_target_library)
    console.print(
        f"[yellow]In target library:[/yellow] {in_library:,} / {len(targets):,} ({100 * in_library / len(targets):.1f}%)"
    )

    # Run benchmark at multiple FDR levels (include user-specified level)
    fdr_levels = sorted({target_fdr, 0.01, 0.05, 0.10})

    # Method 1: Threshold-based filtering
    console.print("\n[bold]Method 1: Score Threshold Filtering[/bold]")
    for fdr in fdr_levels:
        results = run_benchmark(predictions, fdr)
        print_results(results, fdr, method="threshold")

    # Method 2: Q-value filtering
    console.print("\n[bold]Method 2: Q-value Filtering[/bold]")
    for fdr in fdr_levels:
        results = run_benchmark_qvalue(predictions, fdr)
        print_results(results, fdr, method="q-value")

    # Save results
    output_csv = output_dir / "benchmark_predictions.csv"
    save_results_csv(predictions, output_csv)
    console.print(f"\n[green]Saved predictions to:[/green] {output_csv}")


@app.command()
def info(
    search_results: Annotated[
        Path,
        typer.Option("--search-results", "-s", help="Path to search results HDF file"),
    ],
) -> None:
    """Display information about search results HDF file."""
    console.print(f"[cyan]Loading:[/cyan] {search_results}")

    search_res = load_search_results(search_results)
    console.print(f"[green]Total PSMs:[/green] {len(search_res):,}")

    # Statistics
    raw_files = {sr.raw_name for sr in search_res}
    console.print(f"[green]Unique raw files:[/green] {len(raw_files)}")

    sequences = {sr.sequence for sr in search_res}
    console.print(f"[green]Unique sequences:[/green] {len(sequences):,}")

    charges = [sr.charge for sr in search_res]
    console.print(f"[green]Charge distribution:[/green] min={min(charges)}, max={max(charges)}")

    scores = [sr.score for sr in search_res]
    console.print(f"[green]Score range:[/green] {min(scores):.4f} to {max(scores):.4f}")


def main() -> None:
    """Run the CLI application."""
    app()


if __name__ == "__main__":
    main()
