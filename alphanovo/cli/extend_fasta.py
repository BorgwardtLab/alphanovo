"""CLI to extend a FASTA file with high-confidence peptide predictions.

The script aggregates peptide prediction CSV files, filters entries by a minimum
score, collapses substrings to representative sequences, and appends novel
peptides to an existing FASTA while printing a summary report.
"""

import argparse
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

import pandas as pd

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_search,
    is_searchable_pattern,
    normalize_il,
)
from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.fasta_mapping import peptide_search, validate_fasta_format

PREDICTION_COLUMNS = ["peptide_prediction_detokenized_unmodified", "score"]
PREDICTION_COLUMNS_WITH_BAGS = ["peptide_prediction_detokenized_unmodified", "score", "sequence_with_bags"]

# Pattern to extract well position (e.g., B3, C9) from directory names like HumanP1_B3
WELL_POSITION_PATTERN = re.compile(r"_([A-H]\d{1,2})(?:_|$)")


def _extract_sample_id(path: Path) -> str:
    """Extract sample ID (well position) from prediction file path.

    Looks for well position pattern (A1-H12) in the parent directory name.
    Falls back to parent directory name if no well position found.

    Examples:
        .../HumanP1_B3/predictions.csv -> "B3"
        .../20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_B3/... -> "B3"
        .../sample_A12/... -> "A12"
        .../unknown_dir/... -> "unknown_dir"
    """
    parent_name = path.parent.name
    match = WELL_POSITION_PATTERN.search(parent_name)
    if match:
        return match.group(1)
    return parent_name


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


@dataclass(slots=True)
class LoadOptions:
    """Configuration for loading prediction files."""

    load_bags: bool = False
    require_full_coverage: bool = False


def _load_filtered_peptides(
    path: Path,
    min_score: float,
    options: LoadOptions,
) -> tuple[list[str], list[str], int, int, int]:
    """Load a prediction CSV and return peptides passing the score cutoff."""
    columns = PREDICTION_COLUMNS_WITH_BAGS if options.load_bags else PREDICTION_COLUMNS

    df = pd.read_csv(path, usecols=columns)
    df = df.dropna(subset=PREDICTION_COLUMNS)

    total = len(df)
    df = df[df["score"] >= min_score]
    passed_score = len(df)

    # Apply coverage filter if requested
    if options.require_full_coverage:
        df = df[~df["sequence_with_bags"].astype(str).str.contains(r"\[", regex=True, na=False)]
    passed_coverage = len(df)

    peptides = df["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper().tolist()
    peptides = [normalize_il(p) for p in peptides]
    bags = df["sequence_with_bags"].astype(str).str.strip().tolist() if options.load_bags else []

    return peptides, bags, total, passed_score, passed_coverage


def _format_samples(samples: set[str] | None) -> str:
    """Format samples set as sorted comma-separated string for FASTA header."""
    if not samples:
        return ""
    # Sort naturally: A1, A2, ..., A12, B1, B2, ..., H12
    return ",".join(sorted(samples, key=lambda s: (s[0], int(s[1:]) if s[1:].isdigit() else 0)))


def _append_to_fasta(
    input_fasta_path: Path,
    output_fasta_path: Path,
    peptides: list[str],
    peptide_to_samples: dict[str, set[str]] | None = None,
) -> None:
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
        headers of the form ``>alphanovo_peptide_{n} samples=A1,B3``.
    peptide_to_samples : dict[str, set[str]] | None
        Optional mapping of peptide -> set of sample IDs for header annotation.
    """
    input_text = input_fasta_path.read_text(encoding="utf-8")
    if peptides and not input_text.endswith("\n"):
        input_text += "\n"

    with output_fasta_path.open("w", encoding="utf-8") as handle:
        handle.write(input_text)
        for idx, peptide in enumerate(peptides, start=1):
            samples = peptide_to_samples.get(peptide) if peptide_to_samples else None
            samples_str = _format_samples(samples)
            if samples_str:
                handle.write(f">alphanovo_peptide_{idx} samples={samples_str}\n{peptide}\n")
            else:
                handle.write(f">alphanovo_peptide_{idx}\n{peptide}\n")


def build_summary_line(label: str, total: int, passed_score: int, passed_coverage: int | None = None) -> str:
    """
    Format a summary line describing how many predictions passed filtering.

    Parameters
    ----------
    label : str
        Identifier for the prediction batch, typically the filename.
    total : int
        Number of rows inspected in the CSV.
    passed_score : int
        Number of rows retained after applying the score threshold.
    passed_coverage : int | None
        Number of rows retained after coverage filter (None if not filtering).

    Returns
    -------
    str
        Human-readable summary string suitable for printing.
    """
    if passed_coverage is not None and passed_coverage != passed_score:
        return f"- {label}: total={total:,} | score_pass={passed_score:,} | coverage_pass={passed_coverage:,}"
    return f"- {label}: total={total:,} | score_pass={passed_score:,}"


def _create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser."""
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
    parser.add_argument(
        "--use-anchor-bags",
        action="store_true",
        default=False,
        help="Use anchor-bag matching to find partial matches in FASTA. "
        "Requires sequence_with_bags column in predictions CSV.",
    )
    parser.add_argument(
        "--require-full-coverage",
        action="store_true",
        default=False,
        help="Only include peptides with full sequence coverage (no brackets in sequence_with_bags). "
        "Implies loading the sequence_with_bags column.",
    )
    return parser


def _process_prediction_file(
    path: Path,
    min_score: float,
    options: LoadOptions,
) -> tuple[list[str], list[str], int, int, int]:
    """Process a single prediction file and return peptides, bags, rows, passed_score, passed_coverage."""
    return _load_filtered_peptides(path, min_score, options)


def _perform_anchor_bag_search(
    not_found_exact: set[str],
    peptide_to_bag: dict[str, str],
    fasta_path: Path,
) -> tuple[set[str], set[str], int]:
    """Perform anchor-bag search for peptides not found by exact match.

    Returns:
        Tuple of (found_by_bags, unsearchable_peptides, patterns_searched_count)
    """
    patterns_to_search: list[str] = []
    pattern_to_peptide: dict[str, str] = {}
    unsearchable: set[str] = set()

    for peptide in not_found_exact:
        bag = peptide_to_bag.get(peptide)
        if bag and "[" in bag:
            if is_searchable_pattern(bag):
                patterns_to_search.append(bag)
                pattern_to_peptide[bag] = peptide
            else:
                unsearchable.add(peptide)

    if not patterns_to_search:
        return set(), unsearchable, 0

    _, pattern_to_proteins, _ = anchor_bag_search(patterns_to_search, fasta_path, find_any=True)
    found_by_bags = {pattern_to_peptide[pattern] for pattern in pattern_to_proteins if pattern in pattern_to_peptide}
    return found_by_bags, unsearchable, len(patterns_to_search)


@dataclass
class _AggregatedData:
    """Container for aggregated prediction data."""

    peptides: list[str]
    bags: list[str]
    summary_entries: list[str]
    total_rows: int
    total_passed_score: int
    total_passed_coverage: int
    peptide_to_samples: dict[str, set[str]] = field(default_factory=dict)


def _aggregate_predictions(
    prediction_paths: list[Path],
    min_score: float,
    options: LoadOptions,
) -> _AggregatedData:
    """Aggregate peptides from all prediction files."""
    peptides: list[str] = []
    bags: list[str] = []
    summary_entries: list[str] = []
    peptide_to_samples: dict[str, set[str]] = defaultdict(set)
    total_rows = 0
    total_passed_score = 0
    total_passed_coverage = 0

    for path in prediction_paths:
        sample_id = _extract_sample_id(path)
        file_peptides, file_bags, rows, passed_score, passed_coverage = _process_prediction_file(
            path, min_score, options
        )
        for pep in file_peptides:
            if pep:
                peptide_to_samples[pep].add(sample_id)
        peptides.extend(file_peptides)
        bags.extend(file_bags)
        summary_entries.append(
            build_summary_line(
                path.name, rows, passed_score, passed_coverage if options.require_full_coverage else None
            )
        )
        total_rows += rows
        total_passed_score += passed_score
        total_passed_coverage += passed_coverage

    return _AggregatedData(
        peptides=[pep for pep in peptides if pep],
        bags=bags,
        summary_entries=summary_entries,
        total_rows=total_rows,
        total_passed_score=total_passed_score,
        total_passed_coverage=total_passed_coverage,
        peptide_to_samples=dict(peptide_to_samples),
    )


@dataclass
class _SummaryStats:
    """Container for summary statistics."""

    total_rows: int
    total_passed_score: int
    total_passed_coverage: int
    unique_count: int
    collapsed_count: int
    exact_match: int
    bag_match: int
    bag_patterns_searched: int
    unsearchable_skipped: int
    appended: int


def _print_final_summary(
    summary_entries: list[str],
    stats: _SummaryStats,
    output_path: Path,
    options: LoadOptions,
    *,
    use_anchor_bags: bool,
) -> None:
    """Print the final summary report."""
    print("Summary:")
    for line in summary_entries:
        print(line)

    # Build filter string
    if options.require_full_coverage:
        filter_str = f"total={stats.total_rows:,} | score_pass={stats.total_passed_score:,} | coverage_pass={stats.total_passed_coverage:,}"
    else:
        filter_str = f"total={stats.total_rows:,} | score_pass={stats.total_passed_score:,}"

    if use_anchor_bags:
        print(
            f"Overall: {filter_str} | unique_after_filters={stats.unique_count:,} | "
            f"collapsed={stats.collapsed_count:,} | "
            f"exact_match={stats.exact_match:,} | bag_match={stats.bag_match:,} (of {stats.bag_patterns_searched:,} searched) | "
            f"unsearchable_skipped={stats.unsearchable_skipped:,} | appended={stats.appended:,}"
        )
    else:
        print(
            f"Overall: {filter_str} | unique_after_filters={stats.unique_count:,} | "
            f"collapsed={stats.collapsed_count:,} | "
            f"existing_in_fasta={stats.exact_match:,} | appended={stats.appended:,}"
        )
    print(f"Wrote augmented FASTA to {output_path}")


def _build_peptide_bag_map(peptides: list[str], bags: list[str]) -> dict[str, str]:
    """Build peptide -> bag mapping if bags are available."""
    if not bags or len(bags) != len(peptides):
        return {}
    return {pep: bag for pep, bag in zip(peptides, bags, strict=False) if bag and bag != "nan"}


def _build_representative_to_originals(
    unique_peptides: list[str],
    representative_map: dict[str, str],
) -> dict[str, set[str]]:
    """Build mapping from representative -> set of original peptides that collapse to it."""
    rep_to_originals: dict[str, set[str]] = defaultdict(set)
    for peptide in unique_peptides:
        representative = representative_map.get(peptide, peptide)
        rep_to_originals[representative].add(peptide)
    return dict(rep_to_originals)


def main(argv: list[str] | None = None) -> int:
    """Entry point for filtering predictions and appending novel peptides to a FASTA."""
    parser = _create_argument_parser()
    args = parser.parse_args(argv)

    prediction_paths = _resolve_prediction_paths(args.predictions)
    if not prediction_paths:
        print("No prediction files found. Aborting.", file=sys.stderr)
        return 1

    input_fasta_path = Path(args.fasta).resolve()
    if not input_fasta_path.is_file():
        print(f"FASTA file not found: {input_fasta_path}", file=sys.stderr)
        return 1

    is_valid, validation_msg = validate_fasta_format(input_fasta_path)
    if not is_valid:
        print(f"FASTA validation failed: {validation_msg}", file=sys.stderr)
        return 1

    output_fasta_path = Path(args.output_fasta).resolve()

    options = LoadOptions(
        load_bags=args.use_anchor_bags or args.require_full_coverage,
        require_full_coverage=args.require_full_coverage,
    )
    data = _aggregate_predictions(prediction_paths, args.min_score, options)
    peptide_to_bag = _build_peptide_bag_map(data.peptides, data.bags)

    if not data.peptides:
        print("No peptides passed the filters; FASTA remains unchanged.", file=sys.stderr)
        _append_to_fasta(input_fasta_path, output_fasta_path, [])
        print("Summary:")
        print("\n".join(data.summary_entries))
        if options.require_full_coverage:
            print(
                f"Overall: total={data.total_rows:,} | score_pass={data.total_passed_score:,} | coverage_pass={data.total_passed_coverage:,} | unique_after_filters=0 | collapsed=0 | existing_in_fasta=0 | appended=0"
            )
        else:
            print(
                f"Overall: total={data.total_rows:,} | score_pass={data.total_passed_score:,} | unique_after_filters=0 | collapsed=0 | existing_in_fasta=0 | appended=0"
            )
        return 0

    # Step 1: Get unique peptides (order-preserving) and compute representative mapping
    unique_peptides = [p for p in dict.fromkeys(data.peptides) if p]
    representative_map = map_substrings_to_superstrings(unique_peptides)
    rep_to_originals = _build_representative_to_originals(unique_peptides, representative_map)

    # Step 2: Search ORIGINAL peptides first (before collapsing)
    not_found_exact, _, _ = peptide_search(unique_peptides, input_fasta_path, normalizer=normalize_il)
    found_exact = set(unique_peptides) - not_found_exact

    # Step 3: Bag search on originals not found exactly
    found_by_bags, unsearchable, bag_patterns_searched = (
        _perform_anchor_bag_search(not_found_exact, peptide_to_bag, input_fasta_path)
        if args.use_anchor_bags and peptide_to_bag
        else (set(), set(), 0)
    )

    # Step 4: A representative is "covered" if ANY of its originals was found or unsearchable
    all_found = found_exact | found_by_bags
    representatives = list(rep_to_originals.keys())
    covered_representatives = {rep for rep, originals in rep_to_originals.items() if originals & all_found}
    # Also exclude representatives where ANY original was unsearchable (can't verify in FASTA)
    unsearchable_representatives = {rep for rep, originals in rep_to_originals.items() if originals & unsearchable}

    # Step 5: Only append representatives that are NOT covered and NOT unsearchable
    novel_peptides = [
        rep for rep in representatives if rep not in covered_representatives and rep not in unsearchable_representatives
    ]

    # Build sample mapping for novel peptides (merge samples from all originals)
    collapsed_samples: dict[str, set[str]] = {}
    for rep in novel_peptides:
        samples: set[str] = set()
        for orig in rep_to_originals.get(rep, set()):
            samples.update(data.peptide_to_samples.get(orig, set()))
        if samples:
            collapsed_samples[rep] = samples

    _append_to_fasta(input_fasta_path, output_fasta_path, novel_peptides, collapsed_samples)

    stats = _SummaryStats(
        total_rows=data.total_rows,
        total_passed_score=data.total_passed_score,
        total_passed_coverage=data.total_passed_coverage,
        unique_count=len(unique_peptides),
        collapsed_count=len(representatives),
        exact_match=len(found_exact),
        bag_match=len(found_by_bags),
        bag_patterns_searched=bag_patterns_searched,
        unsearchable_skipped=len(unsearchable),
        appended=len(novel_peptides),
    )
    _print_final_summary(
        data.summary_entries,
        stats,
        output_fasta_path,
        options,
        use_anchor_bags=args.use_anchor_bags,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
