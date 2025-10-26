#!/usr/bin/env python
# ruff: noqa: E402

"""CLI to extend a FASTA file with high-confidence peptide predictions.

The script aggregates peptide prediction CSV files, filters entries by a minimum
score, collapses substrings to representative sequences, and appends novel
peptides to an existing FASTA while printing a summary report.
"""

import argparse
import sys
from collections.abc import Iterable
from glob import glob
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import alphanovo

LOCAL_ALPHANOVO_PATH = PROJECT_ROOT / "alphanovo"
if str(LOCAL_ALPHANOVO_PATH) not in alphanovo.__path__:
    alphanovo.__path__.insert(0, str(LOCAL_ALPHANOVO_PATH))

from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.fasta_mapping import peptide_search

PREDICTION_COLUMNS = ["peptide_prediction_detokenized_unmodified", "score"]


def normalize_il_agnostic(sequence: str) -> str:
    """
    Normalize peptide strings by trimming, uppercasing, and collapsing L/I.

    Parameters
    ----------
    sequence : str
        Raw peptide prediction string that may contain lowercase characters or
        leading/trailing whitespace.

    Returns
    -------
    str
        Normalized peptide string suitable for I/L-insensitive comparisons.
    """
    return sequence.strip().upper().replace("L", "I")


def _resolve_prediction_paths(patterns: Iterable[str]) -> list[Path]:
    """
    Expand glob patterns into unique, existing file paths.

    Parameters
    ----------
    patterns : Iterable[str]
        Paths or glob-style patterns supplied on the command line.

    Returns
    -------
    list[pathlib.Path]
        Resolved prediction file paths. Paths that do not exist generate a
        warning and are excluded from the result.
    """
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        if any(ch in pattern for ch in "*?[]"):
            expanded_iter = glob(pattern)
        else:
            expanded_iter = [pattern]
        expanded = [Path(p) for p in expanded_iter]
        if not expanded:
            print(f"[warn] Pattern produced no files: {pattern}", file=sys.stderr)
        for path in expanded:
            if path.is_file():
                resolved = path.resolve()
                if resolved not in seen:
                    paths.append(resolved)
                    seen.add(resolved)
            else:
                print(f"[warn] Ignoring non-file path: {path}", file=sys.stderr)
    return paths


def _load_filtered_peptides(path: Path, min_score: float) -> tuple[list[str], int, int]:
    """
    Load a prediction CSV and return peptides passing the score cutoff.

    Parameters
    ----------
    path : pathlib.Path
        File path to the predictions CSV.
    min_score : float
        Minimum score threshold that a prediction must meet to be retained.

    Returns
    -------
    tuple[list[str], int, int]
        * List of normalized peptide strings that satisfy the score condition.
        * Total number of rows loaded from the CSV.
        * Number of rows that passed the score filter.
    """
    df = pd.read_csv(path, usecols=PREDICTION_COLUMNS)
    df = df.dropna(subset=PREDICTION_COLUMNS)

    total = len(df)
    df = df[df["score"] >= min_score]
    passed = len(df)

    peptides = df["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper().tolist()
    return peptides, total, passed


def _append_to_fasta(input_fasta_path: Path, output_fasta_path: Path, peptides: list[str]) -> None:
    """
    Write an augmented FASTA containing the original records and new peptides.

    Parameters
    ----------
    input_fasta_path : pathlib.Path
        Path to the source FASTA that will be copied as the prefix of the
        output file.
    output_fasta_path : pathlib.Path
        Destination FASTA file to (re)write.
    peptides : list[str]
        Normalized peptide sequences that should be appended with synthetic
        headers of the form ``>alphanovo_peptide_{n}``.
    """
    input_text = input_fasta_path.read_text(encoding="utf-8")
    if peptides and not input_text.endswith("\n"):
        input_text += "\n"

    with output_fasta_path.open("w", encoding="utf-8") as handle:
        handle.write(input_text)
        for idx, peptide in enumerate(peptides, start=1):
            handle.write(f">a|alphanovo_{idx}|alphanovo_{idx}\n{peptide}\n")


def build_summary_line(label: str, total: int, passed: int) -> str:
    """
    Format a summary line describing how many predictions passed filtering.

    Parameters
    ----------
    label : str
        Identifier for the prediction batch, typically the filename.
    total : int
        Number of rows inspected in the CSV.
    passed : int
        Number of rows retained after applying the score threshold.

    Returns
    -------
    str
        Human-readable summary string suitable for printing.
    """
    return f"- {label}: total={total:,} | score_pass={passed:,}"


def main(argv: list[str] | None = None) -> int:
    """
    Entry point for filtering predictions and appending novel peptides to a FASTA.

    Parameters
    ----------
    argv : list[str] | None, optional
        Optional argument vector for testing; defaults to ``sys.argv[1:]`` when
        ``None``.

    Returns
    -------
    int
        Exit status code; ``0`` on success, non-zero if errors were encountered.
    """
    parser = argparse.ArgumentParser(
        description="Filter high-confidence peptides, collapse substrings, and append novel sequences to a FASTA."
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="Paths or glob patterns to predictions.csv files.",
    )
    parser.add_argument(
        "--fasta",
        required=True,
        help="Reference FASTA file to extend.",
    )
    parser.add_argument(
        "--output-fasta",
        required=True,
        help="Destination FASTA file with appended peptides.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        required=True,
        help="Minimum prediction score to consider.",
    )

    args = parser.parse_args(argv)

    prediction_paths = _resolve_prediction_paths(args.predictions)
    if not prediction_paths:
        print("No prediction files found. Aborting.", file=sys.stderr)
        return 1

    input_fasta_path = Path(args.fasta).resolve()
    if not input_fasta_path.is_file():
        print(f"FASTA file not found: {input_fasta_path}", file=sys.stderr)
        return 1

    output_fasta_path = Path(args.output_fasta).resolve()

    aggregated_peptides: list[str] = []
    summary_entries: list[str] = []
    total_rows = 0
    total_passed = 0

    for path in prediction_paths:
        peptides, rows, passed = _load_filtered_peptides(path, args.min_score)
        aggregated_peptides.extend(peptides)
        summary_entries.append(build_summary_line(path.name, rows, passed))
        total_rows += rows
        total_passed += passed

    aggregated_peptides = [pep for pep in aggregated_peptides if pep]

    if not aggregated_peptides:
        print("No peptides passed the score filter; FASTA remains unchanged.", file=sys.stderr)
        _append_to_fasta(input_fasta_path, output_fasta_path, [])
        print("Summary:")
        print("\n".join(summary_entries))
        print(
            f"Overall: total={total_rows:,} | score_pass={total_passed:,} | unique_after_score=0 | "
            "collapsed=0 | existing_in_fasta=0 | appended=0"
        )
        return 0

    representative_map = map_substrings_to_superstrings(aggregated_peptides)
    collapsed_peptides: list[str] = []
    seen_representatives: set[str] = set()
    for peptide in aggregated_peptides:
        key = peptide.strip().upper()
        representative = representative_map.get(key, key)
        if representative not in seen_representatives:
            collapsed_peptides.append(representative)
            seen_representatives.add(representative)

    not_found, _, _ = peptide_search(collapsed_peptides, input_fasta_path, normalizer=normalize_il_agnostic)
    novel_peptides = [peptide for peptide in collapsed_peptides if peptide in not_found]

    _append_to_fasta(input_fasta_path, output_fasta_path, novel_peptides)

    collapsed_count = len(collapsed_peptides)
    appended_count = len(novel_peptides)
    existing_count = collapsed_count - appended_count
    unique_input_peptides = len({normalize_il_agnostic(pep) for pep in aggregated_peptides})

    print("Summary:")
    for line in summary_entries:
        print(line)
    print(
        f"Overall: total={total_rows:,} | score_pass={total_passed:,} | unique_after_score={unique_input_peptides:,} | "
        f"collapsed={collapsed_count:,} | "
        f"existing_in_fasta={existing_count:,} | appended={appended_count:,}"
    )
    print(f"Wrote augmented FASTA to {output_fasta_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
