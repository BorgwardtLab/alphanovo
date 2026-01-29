#!/usr/bin/env python3
"""Generate toy benchmark data for MS2 spectra analysis.

This script generates simulated outputs from de novo models and search engines to test
the FDR benchmark methodology in simulate_benchmark.py.

Data generation process:
1. Generate a pool of random ground truth peptides
2. Create a "target library" as a subset of these peptides (simulating a FASTA database)
3. For each spectrum, assign a ground truth peptide (some from library, some not)
4. Each approach independently decides whether to produce a prediction based on its annotation rate
5. Predictions are either exact matches (correct) or mutations of the true sequence (incorrect)
6. Confidence scores are drawn from Gaussian distributions that differ for correct vs incorrect predictions

Approaches simulated:
- denovo1, denovo2, denovo3: De novo sequencing models with varying accuracy and annotation rates
- search: Database search engine that only predicts for spectra with peptides in the target library

The `in_target_library` flag indicates whether the true peptide is in the search space,
enabling FDR estimation on this subset where ground truth is known.

Output columns:
spec_id, true_sequence, in_target_library, approach, predicted_sequence, sequence_coverage, confidence_score
"""

import csv
import random
from typing import TypedDict

AMINO_ACIDS: str = "ACDEFGHIKLMNPQRSTVWY"
NUM_SPECTRA: int = 10000
NUM_TRUE_PEPTIDES: int = 1000  # Pool of unique ground truth peptides
NUM_IN_TARGET_LIBRARY: int = 3000  # Number of spectra with true sequence in target library
TARGET_LIBRARY_SIZE: int = 200  # Number of peptides in the target library

# Fragmentation simulation parameters
FRAGMENTATION_EFFICIENCY: float = 0.95  # 95% of theoretical fragments observed on average
FRAGMENTATION_NOISE_STD: float = 0.05  # Noise in coverage measurement


class ApproachConfig(TypedDict):
    """Configuration for a de novo sequencing approach."""

    annotation_rate: float  # Probability of producing a prediction
    correct_rate: float  # Probability of predicting the exact correct sequence
    random_error_rate: float  # Probability that incorrect prediction is completely random (not mutation)
    swap_prob: float  # Per-position probability of swapping an amino acid (when incorrect)
    insert_prob: float  # Per-position probability of inserting an amino acid (when incorrect)
    delete_prob: float  # Per-position probability of deleting an amino acid (when incorrect)
    avg_score_correct: float  # Average confidence score when correct
    score_std_correct: float  # Std dev of score when correct
    avg_score_incorrect: float  # Average confidence score when incorrect
    score_std_incorrect: float  # Std dev of score when incorrect
    library_only: bool  # If True, only produces predictions for in_target_library spectra


APPROACH_CONFIG: dict[str, ApproachConfig] = {
    "denovo1": {
        "annotation_rate": 0.30,
        "correct_rate": 0.40,
        # Poor model: almost all errors are completely random
        "random_error_rate": 0.95,
        "swap_prob": 0.60,
        "insert_prob": 0.15,
        "delete_prob": 0.15,
        "avg_score_correct": 0.85,
        "score_std_correct": 0.10,
        "avg_score_incorrect": 0.55,
        "score_std_incorrect": 0.15,
        "library_only": False,
    },
    "denovo2": {
        "annotation_rate": 0.50,
        "correct_rate": 0.55,
        # Medium model: most errors are random
        "random_error_rate": 0.80,
        "swap_prob": 0.45,
        "insert_prob": 0.10,
        "delete_prob": 0.10,
        "avg_score_correct": 0.88,
        "score_std_correct": 0.08,
        "avg_score_incorrect": 0.60,
        "score_std_incorrect": 0.12,
        "library_only": False,
    },
    "denovo3": {
        "annotation_rate": 0.70,
        "correct_rate": 0.70,
        # Better model: many errors are random, some partial
        "random_error_rate": 0.60,
        "swap_prob": 0.35,
        "insert_prob": 0.08,
        "delete_prob": 0.08,
        "avg_score_correct": 0.92,
        "score_std_correct": 0.06,
        "avg_score_incorrect": 0.65,
        "score_std_incorrect": 0.10,
        "library_only": False,
    },
    "search": {
        "annotation_rate": 0.95,  # High annotation rate when in library
        "correct_rate": 0.98,  # Very high accuracy when it predicts
        # Search engine: errors are typically from database (low random rate)
        "random_error_rate": 0.10,
        "swap_prob": 0.30,
        "insert_prob": 0.05,
        "delete_prob": 0.05,
        "avg_score_correct": 0.95,
        "score_std_correct": 0.04,
        "avg_score_incorrect": 0.70,
        "score_std_incorrect": 0.15,
        "library_only": True,  # Only works on spectra in target library
    },
}


def generate_random_sequence(min_len: int = 7, max_len: int = 30) -> str:
    """Generate a random peptide sequence."""
    length = random.randint(min_len, max_len)  # noqa: S311
    return "".join(random.choices(AMINO_ACIDS, k=length))  # noqa: S311


def mutate_sequence(
    sequence: str,
    swap_prob: float,
    insert_prob: float,
    delete_prob: float,
) -> str:
    """Mutate a peptide sequence with random swaps, insertions, and deletions.

    Parameters
    ----------
    sequence : str
        The original peptide sequence.
    swap_prob : float
        Per-position probability of swapping to a different amino acid.
    insert_prob : float
        Per-position probability of inserting a random amino acid after this position.
    delete_prob : float
        Per-position probability of deleting this amino acid.

    Returns
    -------
    str
        The mutated peptide sequence.
    """
    result = []

    for aa in sequence:
        # Deletion: skip this amino acid
        if random.random() < delete_prob:  # noqa: S311
            continue

        # Swap: replace with a different amino acid
        if random.random() < swap_prob:  # noqa: S311
            other_aas = AMINO_ACIDS.replace(aa, "")
            current_aa = random.choice(other_aas)  # noqa: S311
        else:
            current_aa = aa

        result.append(current_aa)

        # Insertion: add a random amino acid after this position
        if random.random() < insert_prob:  # noqa: S311
            result.append(random.choice(AMINO_ACIDS))  # noqa: S311

    # Ensure we don't return an empty sequence
    if not result:
        return random.choice(AMINO_ACIDS)  # noqa: S311

    return "".join(result)


def compute_sequence_coverage(
    true_seq: str,
    pred_seq: str,
    fragmentation_efficiency: float = 1.0,
    noise_std: float = 0.0,
) -> float:
    """Compute sequence coverage as fraction of true amino acids found in prediction.

    Uses the longest common subsequence (LCS) algorithm. LCS finds the longest
    sequence of characters that appear in the same order (but not necessarily
    contiguously) in both strings. Coverage is LCS length divided by true sequence
    length.

    Example: true="ACDEF", pred="ACDXF" -> LCS="ACDF" (length 4) -> coverage=0.8

    Parameters
    ----------
    true_seq : str
        The ground truth peptide sequence.
    pred_seq : str
        The predicted peptide sequence.
    fragmentation_efficiency : float
        Fraction of theoretical fragments observed (1.0 = perfect fragmentation).
        Simulates incomplete fragmentation by scaling down coverage.
    noise_std : float
        Standard deviation of Gaussian noise to add to coverage.
        Simulates measurement noise and ion suppression effects.

    Returns
    -------
    float
        Coverage score between 0 and 1, rounded to 2 decimal places.
    """
    if not true_seq or not pred_seq:
        return 0.0

    true_len, pred_len = len(true_seq), len(pred_seq)

    # Build DP table where lcs_table[i][j] = LCS length of true_seq[:i] and pred_seq[:j]
    lcs_table = [[0] * (pred_len + 1) for _ in range(true_len + 1)]

    for true_idx in range(1, true_len + 1):
        for pred_idx in range(1, pred_len + 1):
            if true_seq[true_idx - 1] == pred_seq[pred_idx - 1]:
                # Characters match: extend the LCS from the diagonal
                lcs_table[true_idx][pred_idx] = lcs_table[true_idx - 1][pred_idx - 1] + 1
            else:
                # No match: take the best LCS from excluding one character
                lcs_table[true_idx][pred_idx] = max(
                    lcs_table[true_idx - 1][pred_idx],  # Exclude from true
                    lcs_table[true_idx][pred_idx - 1],  # Exclude from pred
                )

    lcs_length = lcs_table[true_len][pred_len]
    base_coverage = lcs_length / true_len

    # Apply fragmentation efficiency (simulates missing fragments)
    coverage = base_coverage * fragmentation_efficiency

    # Add noise (simulates measurement variability)
    if noise_std > 0:
        coverage += random.gauss(0, noise_std)

    return round(max(0.0, min(1.0, coverage)), 2)


def generate_coverage(avg: float, std: float = 0.1) -> float:
    """Generate a coverage score centered around avg with some variance."""
    value = random.gauss(avg, std)
    return round(max(0.0, min(1.0, value)), 2)  # Clamp to [0, 1]


def main() -> None:
    """Generate benchmark data with ground truth peptides and approach predictions."""
    output_path = "experiments/new_benchmark/data/benchmark_results.csv"
    approaches = list(APPROACH_CONFIG.keys())

    # Generate pool of ground truth peptides
    print(f"Generating {NUM_TRUE_PEPTIDES} ground truth peptides...")
    true_peptides = [generate_random_sequence() for _ in range(NUM_TRUE_PEPTIDES)]

    # Create target library as a subset of true peptides
    target_library = set(random.sample(true_peptides, TARGET_LIBRARY_SIZE))

    # Pre-select which spectra will have sequences from the target library
    spectra_in_library = set(random.sample(range(1, NUM_SPECTRA + 1), NUM_IN_TARGET_LIBRARY))
    target_library_list = list(target_library)
    non_target_peptides = [p for p in true_peptides if p not in target_library]

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "spec_id",
                "true_sequence",
                "in_target_library",
                "approach",
                "predicted_sequence",
                "sequence_coverage",
                "confidence_score",
            ]
        )

        for i in range(1, NUM_SPECTRA + 1):
            spec_id = f"spec_{i:05d}"
            # Assign a ground truth peptide based on whether this spectrum is in the target library
            if i in spectra_in_library:
                true_sequence = random.choice(target_library_list)  # noqa: S311
                in_target_library = True
            else:
                true_sequence = random.choice(non_target_peptides)  # noqa: S311
                in_target_library = False

            # Each approach independently decides whether to predict
            for approach in approaches:
                config = APPROACH_CONFIG[approach]

                # Skip if this approach only works on library spectra
                if config["library_only"] and not in_target_library:
                    continue

                if random.random() < config["annotation_rate"]:  # noqa: S311
                    # Decide if this prediction is correct or incorrect
                    is_correct = random.random() < config["correct_rate"]  # noqa: S311

                    if is_correct:
                        # Exact correct prediction with noisy score
                        predicted_sequence = true_sequence
                        confidence_score = generate_coverage(
                            config["avg_score_correct"],
                            config["score_std_correct"],
                        )
                    else:
                        # Incorrect prediction: either random or mutated
                        if random.random() < config["random_error_rate"]:  # noqa: S311
                            # Completely random sequence (model failed entirely)
                            predicted_sequence = generate_random_sequence(
                                min_len=max(7, len(true_sequence) - 5),
                                max_len=len(true_sequence) + 5,
                            )
                        else:
                            # Mutated sequence (model was partially right)
                            predicted_sequence = mutate_sequence(
                                true_sequence,
                                swap_prob=config["swap_prob"],
                                insert_prob=config["insert_prob"],
                                delete_prob=config["delete_prob"],
                            )
                        confidence_score = generate_coverage(
                            config["avg_score_incorrect"],
                            config["score_std_incorrect"],
                        )

                    # Calculate coverage with fragmentation noise
                    seq_coverage = compute_sequence_coverage(
                        true_sequence,
                        predicted_sequence,
                        fragmentation_efficiency=FRAGMENTATION_EFFICIENCY,
                        noise_std=FRAGMENTATION_NOISE_STD,
                    )

                    writer.writerow(
                        [
                            spec_id,
                            true_sequence,
                            in_target_library,
                            approach,
                            predicted_sequence,
                            seq_coverage,
                            confidence_score,
                        ]
                    )

    print(f"Generated {NUM_SPECTRA} spectra to {output_path}")


if __name__ == "__main__":
    main()
