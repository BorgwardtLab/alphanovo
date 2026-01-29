"""simulate_benchmark.py

The objective of this file is to propose a new approach to evaluating denovo models and search engines
and combinations of both. The idea behind this benchmark is to ask the question: "what can we
confidently pick out of this measurement run?" instead of the more traditional question "how closely
can we recover reference search engine performance?"

The reason for this benchmark is threefold:
1. This reflects the reality of how denovo models are used in practice.
2. This way, models that more closely follow search engine biases are not unfairly rewarded
3. It compares search engines with experimental priors (e.g. search space definition)

FDR Estimation:

FDR is estimated using target-decoy competition, the standard approach in proteomics:
- For each target prediction, a corresponding decoy is generated (reversed sequence)
- FDR at a given threshold = decoy_hits / target_hits
- Decoys serve as a null model for random matches

Two FDR control methods are implemented:

Method 1: Score Threshold Filtering
    1. For each approach, use the `in_target_library=True` subset to estimate FDR at various thresholds
    2. FDR = (decoy hits above threshold) / (target hits above threshold)
    3. Find the lowest score threshold that achieves target FDR (e.g., 1%)
    4. Count confident target identifications across the full dataset at that threshold

Method 2: Q-value Filtering
    1. Sort target predictions by score descending
    2. At each target's score, compute FDR as decoys_above_score / targets_above_score
    3. Convert to q-values by taking running minimum from bottom up (ensures monotonicity)
    4. Accept target predictions where q-value <= target FDR
    5. For non-library predictions, estimate q-value from library predictions with similar scores

To generate the benchmark data, run:
```bash
uv run experiments/new_benchmark/generate_benchmark_data.py
```
"""

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()

# Decoy generation settings
DECOY_METHOD: str = "reverse"

# Fragmentation simulation parameters (must match generate_benchmark_data.py)
FRAGMENTATION_EFFICIENCY: float = 0.95  # Fraction of theoretical fragments observed
FRAGMENTATION_NOISE_STD: float = 0.05  # Noise in coverage measurement

# Scoring function power (0.0 = simple coverage, 1.0 = perfect discrimination)
# Models ML-based rescoring tools like Winnow/Percolator that learn additional
# discriminative features beyond simple coverage
SCORING_DISCRIMINATION_POWER: float = 0.7  # Based on Winnow-like rescoring performance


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
        Decoy generation method. Options:
        - "reverse": Reverse the entire sequence (default)
        - "reverse_keep_terminals": Reverse internal residues, keep N/C-terminal
        - "shuffle": Randomly shuffle all residues
        - "shuffle_keep_terminals": Shuffle internal residues, keep N/C-terminal
    target_database : set[str] | None
        If provided, ensures the decoy is not in this set by appending
        a prefix character if collision occurs.

    Returns
    -------
    str
        The decoy peptide sequence.
    """
    if len(peptide) <= 2:
        # Too short to meaningfully reverse/shuffle internals
        decoy = peptide[::-1]
    elif method == "reverse":
        decoy = peptide[::-1]
    elif method == "reverse_keep_terminals":
        # Keep N-terminal and C-terminal, reverse the middle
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

    # Ensure decoy is not in target database
    if target_database is not None and decoy in target_database:
        # Prefix with underscore to mark as synthetic decoy
        decoy = "_" + decoy

    return decoy


@dataclass
class Prediction:
    """A single prediction from an approach for a spectrum."""

    spec_id: str
    true_sequence: str
    in_target_library: bool
    approach: str
    predicted_sequence: str
    sequence_coverage: float
    confidence_score: float
    is_decoy: bool = False

    @property
    def is_correct(self) -> bool:
        """Check if prediction exactly matches ground truth."""
        return self.predicted_sequence == self.true_sequence

    @property
    def score(self) -> float:
        """Scoring function for ranking predictions. Uses sequence coverage."""
        return self.sequence_coverage


def compute_lcs_coverage(true_seq: str, pred_seq: str) -> float:
    """Compute sequence coverage using longest common subsequence.

    Returns the fraction of true sequence amino acids found in prediction.
    """
    if not true_seq or not pred_seq:
        return 0.0

    true_len, pred_len = len(true_seq), len(pred_seq)
    lcs_table = [[0] * (pred_len + 1) for _ in range(true_len + 1)]

    for i in range(1, true_len + 1):
        for j in range(1, pred_len + 1):
            if true_seq[i - 1] == pred_seq[j - 1]:
                lcs_table[i][j] = lcs_table[i - 1][j - 1] + 1
            else:
                lcs_table[i][j] = max(lcs_table[i - 1][j], lcs_table[i][j - 1])

    return lcs_table[true_len][pred_len] / true_len


def compute_positional_accuracy(true_seq: str, pred_seq: str) -> float:
    """Compute fraction of amino acids in exactly correct positions.

    This is a stricter metric than LCS coverage - it requires exact position matching.
    Correct predictions score ~1.0, random/reversed sequences score ~0.05 (1/20 AA).
    """
    if not true_seq or not pred_seq:
        return 0.0
    min_len = min(len(true_seq), len(pred_seq))
    matches = sum(1 for i in range(min_len) if true_seq[i] == pred_seq[i])
    return matches / len(true_seq)


def compute_coverage_score(
    true_seq: str,
    pred_seq: str,
    fragmentation_efficiency: float = FRAGMENTATION_EFFICIENCY,
    noise_std: float = FRAGMENTATION_NOISE_STD,
    discrimination_power: float = SCORING_DISCRIMINATION_POWER,
) -> float:
    """Compute coverage score with optional discriminative power.

    This is the scoring function used for both targets and decoys.

    With discrimination_power=0: simple LCS coverage (baseline)
    With discrimination_power=1: combines coverage with positional accuracy,
        simulating ML-based rescoring (Winnow/Percolator) that learns
        additional discriminative features.

    Parameters
    ----------
    true_seq : str
        The ground truth peptide sequence.
    pred_seq : str
        The predicted (or decoy) peptide sequence.
    fragmentation_efficiency : float
        Fraction of theoretical fragments observed.
    noise_std : float
        Standard deviation of Gaussian noise.
    discrimination_power : float
        Blend between simple coverage (0) and discriminative scoring (1).

    Returns
    -------
    float
        Score between 0 and 1.
    """
    # Base coverage (LCS-based)
    base_coverage = compute_lcs_coverage(true_seq, pred_seq)

    # Positional accuracy (stricter - requires exact position match)
    positional_acc = compute_positional_accuracy(true_seq, pred_seq)

    # Blend based on discrimination power
    # Higher power = more weight on positional accuracy = better separation
    blended = (1 - discrimination_power) * base_coverage + discrimination_power * positional_acc

    # Apply fragmentation and noise
    score = blended * fragmentation_efficiency
    if noise_std > 0:
        score += random.gauss(0, noise_std)

    return round(max(0.0, min(1.0, score)), 2)


def load_benchmark_data(path: str | Path) -> list[Prediction]:
    """Load benchmark results from CSV file and generate decoys.

    For each target prediction, a corresponding decoy is generated using
    the configured DECOY_METHOD. Both target and decoy scores are computed
    using the same scoring function with configurable discrimination power.
    """
    predictions = []

    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("is_decoy", "False") == "True":
                continue

            true_sequence = row["true_sequence"]
            approach = row["approach"]
            predicted_sequence = row["predicted_sequence"]

            # Compute target score using the scoring function
            # (recompute instead of using CSV to apply discrimination_power)
            target_score = compute_coverage_score(
                true_sequence,
                predicted_sequence,
                fragmentation_efficiency=FRAGMENTATION_EFFICIENCY,
                noise_std=FRAGMENTATION_NOISE_STD,
                discrimination_power=SCORING_DISCRIMINATION_POWER,
            )

            target = Prediction(
                spec_id=row["spec_id"],
                true_sequence=true_sequence,
                in_target_library=row["in_target_library"] == "True",
                approach=approach,
                predicted_sequence=predicted_sequence,
                sequence_coverage=target_score,
                confidence_score=float(row["confidence_score"]),
                is_decoy=False,
            )
            predictions.append(target)

            # Generate corresponding decoy
            decoy_sequence = generate_decoy(predicted_sequence, method=DECOY_METHOD)

            # Decoy score computed using the SAME scoring function as targets
            decoy_score = compute_coverage_score(
                true_sequence,
                decoy_sequence,
                fragmentation_efficiency=FRAGMENTATION_EFFICIENCY,
                noise_std=FRAGMENTATION_NOISE_STD,
                discrimination_power=SCORING_DISCRIMINATION_POWER,
            )

            decoy = Prediction(
                spec_id=row["spec_id"],
                true_sequence=true_sequence,
                in_target_library=row["in_target_library"] == "True",
                approach=approach,
                predicted_sequence=decoy_sequence,
                sequence_coverage=decoy_score,
                confidence_score=0.0,
                is_decoy=True,
            )
            predictions.append(decoy)

    return predictions


def compute_fdr_at_threshold(
    predictions: list[Prediction],
    threshold: float,
) -> float | None:
    """Compute FDR at a given score threshold using target-decoy competition.

    FDR is estimated as: decoy_hits / target_hits at the given threshold.
    Only predictions in the target library are used for FDR estimation.

    Parameters
    ----------
    predictions : list[Prediction]
        Predictions filtered to in_target_library=True (both targets and decoys).
    threshold : float
        Score threshold to apply.

    Returns
    -------
    float | None
        FDR value, or None if no target predictions above threshold.
    """
    above_threshold = [p for p in predictions if p.score >= threshold and p.in_target_library]

    if not above_threshold:
        return None

    target_hits = sum(1 for p in above_threshold if not p.is_decoy)
    decoy_hits = sum(1 for p in above_threshold if p.is_decoy)

    if target_hits == 0:
        return None

    return decoy_hits / target_hits


def find_threshold_for_fdr(
    predictions: list[Prediction],
    target_fdr: float,
    score_steps: int = 100,
) -> float | None:
    """Find the score threshold that achieves target FDR.

    Searches from high to low thresholds to find the lowest threshold
    that maintains FDR <= target_fdr.

    Parameters
    ----------
    predictions : list[Prediction]
        Predictions filtered to in_target_library=True only.
    target_fdr : float
        Target FDR (e.g., 0.01 for 1%).
    score_steps : int
        Number of threshold steps to evaluate between 0 and 1.

    Returns
    -------
    float | None
        Threshold achieving target FDR, or None if not achievable.
    """
    thresholds = [i / score_steps for i in range(score_steps, -1, -1)]

    best_threshold = None
    for threshold in thresholds:
        fdr = compute_fdr_at_threshold(predictions, threshold)
        if fdr is not None and fdr <= target_fdr:
            best_threshold = threshold

    return best_threshold


def count_confident_ids(predictions: list[Prediction], threshold: float) -> int:
    """Count target predictions above the score threshold (excludes decoys)."""
    return sum(1 for p in predictions if p.score >= threshold and not p.is_decoy)


def compute_q_values(predictions: list[Prediction]) -> dict[str, float]:
    """Compute q-values for target predictions using target-decoy competition.

    Q-value is the minimum FDR at which a prediction would be accepted.
    FDR at each score level is computed as decoy_hits / target_hits,
    then q-values are the running minimum from bottom up for monotonicity.

    Parameters
    ----------
    predictions : list[Prediction]
        All predictions (both targets and decoys).

    Returns
    -------
    dict[str, float]
        Mapping from (spec_id, score) tuple string to q-value for target predictions.
    """
    if not predictions:
        return {}

    # Separate targets and decoys, sort by score descending
    targets = sorted([p for p in predictions if not p.is_decoy], key=lambda p: p.score, reverse=True)
    decoys = sorted([p for p in predictions if p.is_decoy], key=lambda p: p.score, reverse=True)

    if not targets:
        return {}

    # Compute FDR at each target's score threshold
    # FDR(t) = decoys_above_t / targets_above_t
    cumulative_fdrs = []
    decoy_idx = 0
    decoy_count = 0

    for i, target in enumerate(targets, 1):
        # Count decoys with score >= this target's score
        while decoy_idx < len(decoys) and decoys[decoy_idx].score >= target.score:
            decoy_count += 1
            decoy_idx += 1

        fdr = decoy_count / i
        cumulative_fdrs.append(fdr)

    # Convert to q-values: running minimum from bottom up (ensures monotonicity)
    q_values_list = cumulative_fdrs.copy()
    min_fdr = 1.0
    for i in range(len(q_values_list) - 1, -1, -1):
        min_fdr = min(min_fdr, q_values_list[i])
        q_values_list[i] = min_fdr

    # Map target predictions to their q-values
    q_value_map = {}
    for pred, q_val in zip(targets, q_values_list, strict=True):
        key = f"{pred.spec_id}_{pred.score}"
        q_value_map[key] = q_val

    return q_value_map


def count_ids_by_qvalue(
    all_preds: list[Prediction],
    library_preds: list[Prediction],
    target_fdr: float,
) -> int:
    """Count target predictions that pass q-value threshold.

    Parameters
    ----------
    all_preds : list[Prediction]
        All predictions for this approach (targets and decoys).
    library_preds : list[Prediction]
        Library predictions (targets and decoys) used to compute q-values.
    target_fdr : float
        Maximum q-value to accept.

    Returns
    -------
    int
        Number of target predictions with q-value <= target_fdr.
    """
    q_value_map = compute_q_values(library_preds)

    # Get library target predictions sorted by score for q-value interpolation
    library_targets = sorted(
        [(p.score, f"{p.spec_id}_{p.score}") for p in library_preds if not p.is_decoy],
        reverse=True,
    )

    count = 0
    for pred in all_preds:
        # Skip decoys - we only count target identifications
        if pred.is_decoy:
            continue

        key = f"{pred.spec_id}_{pred.score}"
        if key in q_value_map:
            # This prediction is in library, use its q-value
            if q_value_map[key] <= target_fdr:
                count += 1
        else:
            # Estimate q-value from library predictions with similar score
            # Find the q-value at this score level
            estimated_qval = 1.0
            for lib_score, lib_key in library_targets:
                if lib_score <= pred.score:
                    estimated_qval = q_value_map[lib_key]
                    break
            if estimated_qval <= target_fdr:
                count += 1

    return count


def run_benchmark_qvalue(  # noqa: C901, PLR0912
    predictions: list[Prediction],
    target_fdr: float = 0.01,
) -> dict[str, dict]:
    """Run the benchmark using q-value filtering with target-decoy competition.

    Parameters
    ----------
    predictions : list[Prediction]
        All predictions from the benchmark data (targets and decoys).
    target_fdr : float
        Target FDR for q-value filtering (default 1%).

    Returns
    -------
    dict[str, dict]
        Results per approach with q-value filtered ID count.
    """
    approaches = sorted({p.approach for p in predictions})
    results = {}

    for approach in approaches:
        approach_preds = [p for p in predictions if p.approach == approach]
        library_preds = [p for p in approach_preds if p.in_target_library]
        target_preds = [p for p in approach_preds if not p.is_decoy]

        if not library_preds:
            results[approach] = {
                "confident_ids": 0,
                "total_predictions": len(target_preds),
            }
            continue

        confident_ids = count_ids_by_qvalue(approach_preds, library_preds, target_fdr)

        # Compute achieved FDR on library subset (using decoy-based estimation)
        q_value_map = compute_q_values(library_preds)
        library_targets = [p for p in library_preds if not p.is_decoy]
        accepted_library = [p for p in library_targets if q_value_map.get(f"{p.spec_id}_{p.score}", 1.0) <= target_fdr]

        # Report decoy-based FDR for accepted predictions
        if accepted_library:
            # Use the score threshold of the lowest accepted target to count decoys
            min_score = min(p.score for p in accepted_library)
            decoy_count = sum(1 for p in library_preds if p.is_decoy and p.score >= min_score)
            achieved_fdr = decoy_count / len(accepted_library)
        else:
            achieved_fdr = None

        # Compute true FDR using ground truth for all accepted targets
        # Get all accepted target predictions (not just library)
        accepted_targets = []
        for pred in approach_preds:
            if pred.is_decoy:
                continue
            key = f"{pred.spec_id}_{pred.score}"
            if key in q_value_map:
                if q_value_map[key] <= target_fdr:
                    accepted_targets.append(pred)
            else:
                # Estimate q-value from library predictions
                estimated_qval = 1.0
                library_targets_sorted = sorted(
                    [(p.score, f"{p.spec_id}_{p.score}") for p in library_preds if not p.is_decoy],
                    reverse=True,
                )
                for lib_score, lib_key in library_targets_sorted:
                    if lib_score <= pred.score:
                        estimated_qval = q_value_map[lib_key]
                        break
                if estimated_qval <= target_fdr:
                    accepted_targets.append(pred)

        if accepted_targets:
            false_positives = sum(1 for p in accepted_targets if not p.is_correct)
            true_fdr = false_positives / len(accepted_targets)
        else:
            true_fdr = None

        results[approach] = {
            "achieved_fdr": achieved_fdr,
            "true_fdr": true_fdr,
            "confident_ids": confident_ids,
            "total_predictions": len(target_preds),
        }

    return results


def run_benchmark(
    predictions: list[Prediction],
    target_fdr: float = 0.01,
) -> dict[str, dict]:
    """Run the benchmark for all approaches using target-decoy FDR estimation.

    Parameters
    ----------
    predictions : list[Prediction]
        All predictions from the benchmark data (targets and decoys).
    target_fdr : float
        Target FDR for threshold selection (default 1%).

    Returns
    -------
    dict[str, dict]
        Results per approach with threshold, FDR, and confident ID count.
    """
    approaches = sorted({p.approach for p in predictions})
    results = {}

    for approach in approaches:
        approach_preds = [p for p in predictions if p.approach == approach]
        library_preds = [p for p in approach_preds if p.in_target_library]
        target_preds = [p for p in approach_preds if not p.is_decoy]

        threshold = find_threshold_for_fdr(library_preds, target_fdr)

        if threshold is None:
            results[approach] = {
                "threshold": None,
                "achieved_fdr": None,
                "true_fdr": None,
                "confident_ids": 0,
                "total_predictions": len(target_preds),
            }
        else:
            achieved_fdr = compute_fdr_at_threshold(library_preds, threshold)
            confident_ids = count_confident_ids(approach_preds, threshold)

            # Compute true FDR using ground truth
            accepted_targets = [p for p in approach_preds if p.score >= threshold and not p.is_decoy]
            if accepted_targets:
                false_positives = sum(1 for p in accepted_targets if not p.is_correct)
                true_fdr = false_positives / len(accepted_targets)
            else:
                true_fdr = None

            results[approach] = {
                "threshold": threshold,
                "achieved_fdr": achieved_fdr,
                "true_fdr": true_fdr,
                "confident_ids": confident_ids,
                "total_predictions": len(target_preds),
            }

    return results


def print_results(results: dict[str, dict], target_fdr: float) -> None:
    """Print benchmark results in a formatted table using rich."""
    table = Table(title=f"Benchmark Results (target FDR: {target_fdr:.1%})")

    table.add_column("Approach", style="cyan", no_wrap=True)
    table.add_column("Threshold", justify="right", style="magenta")
    table.add_column("Est. FDR", justify="right", style="yellow")
    table.add_column("True FDR", justify="right", style="red")
    table.add_column("Confident IDs", justify="right", style="green")
    table.add_column("Total", justify="right", style="dim")

    for approach, data in sorted(results.items()):
        threshold_str = f"{data['threshold']:.2f}" if data["threshold"] else "[red]N/A[/red]"
        est_fdr_str = f"{data['achieved_fdr']:.2%}" if data["achieved_fdr"] is not None else "[red]N/A[/red]"
        true_fdr_str = f"{data['true_fdr']:.2%}" if data.get("true_fdr") is not None else "[red]N/A[/red]"

        table.add_row(
            approach,
            threshold_str,
            est_fdr_str,
            true_fdr_str,
            str(data["confident_ids"]),
            str(data["total_predictions"]),
        )

    console.print()
    console.print(table)


def print_qvalue_results(results: dict[str, dict], target_fdr: float) -> None:
    """Print q-value benchmark results in a formatted table."""
    table = Table(title=f"Q-value Filtered Results (q <= {target_fdr:.1%})")

    table.add_column("Approach", style="cyan", no_wrap=True)
    table.add_column("Est. FDR", justify="right", style="yellow")
    table.add_column("True FDR", justify="right", style="red")
    table.add_column("Confident IDs", justify="right", style="green")
    table.add_column("Total", justify="right", style="dim")

    for approach, data in sorted(results.items()):
        est_fdr_str = f"{data['achieved_fdr']:.2%}" if data.get("achieved_fdr") is not None else "[dim]N/A[/dim]"
        true_fdr_str = f"{data['true_fdr']:.2%}" if data.get("true_fdr") is not None else "[dim]N/A[/dim]"

        table.add_row(
            approach,
            est_fdr_str,
            true_fdr_str,
            str(data["confident_ids"]),
            str(data["total_predictions"]),
        )

    console.print()
    console.print(table)


def print_summary_table(all_results: dict[float, dict[str, dict]], method: str = "threshold") -> None:
    """Print a summary table showing confident IDs across all FDR levels."""
    table = Table(title=f"Summary: Confident IDs by FDR Level ({method})")

    # Get approaches from first result set
    first_fdr = next(iter(all_results))
    approaches = sorted(all_results[first_fdr].keys())

    table.add_column("Approach", style="cyan", no_wrap=True)
    for fdr in sorted(all_results.keys()):
        table.add_column(f"FDR {fdr:.0%}", justify="right", style="green")

    for approach in approaches:
        row = [approach]
        for fdr in sorted(all_results.keys()):
            data = all_results[fdr].get(approach, {})
            confident_ids = data.get("confident_ids", 0)
            row.append(str(confident_ids))
        table.add_row(*row)

    console.print()
    console.print(table)


def main() -> None:
    """Run the benchmark on generated data."""
    data_path = Path("experiments/new_benchmark/data/benchmark_results.csv")

    if not data_path.exists():
        console.print(f"[red]Error:[/red] {data_path} not found. Run generate_benchmark_data.py first.")
        return

    console.print(f"Loading data from [cyan]{data_path}[/cyan]...")
    predictions = load_benchmark_data(data_path)
    console.print(f"Loaded [green]{len(predictions)}[/green] predictions")

    # Test at multiple FDR levels
    fdr_levels = [0.01, 0.05, 0.10]

    # Method 1: Threshold-based filtering
    console.print("\n[bold]Method 1: Score Threshold Filtering[/bold]")
    console.print("[dim]Find lowest threshold where FDR <= target on library subset[/dim]")
    all_results_threshold = {}

    for target_fdr in fdr_levels:
        results = run_benchmark(predictions, target_fdr)
        all_results_threshold[target_fdr] = results
        print_results(results, target_fdr)

    print_summary_table(all_results_threshold, method="threshold")

    # Method 2: Q-value filtering
    console.print("\n[bold]Method 2: Q-value Filtering[/bold]")
    console.print("[dim]Accept predictions where q-value <= target FDR[/dim]")
    all_results_qvalue = {}

    for target_fdr in fdr_levels:
        results = run_benchmark_qvalue(predictions, target_fdr)
        all_results_qvalue[target_fdr] = results
        print_qvalue_results(results, target_fdr)

    print_summary_table(all_results_qvalue, method="q-value")


if __name__ == "__main__":
    main()
