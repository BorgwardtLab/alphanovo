"""CLI to extend a FASTA file with high-confidence peptide predictions.

The script aggregates peptide prediction CSV files, filters entries by a minimum
score, collapses substrings to representative sequences, and appends novel
peptides to an existing FASTA while printing a summary report.
"""

import argparse
import gzip
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_search,
    is_searchable_pattern,
    normalize_il,
)
from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search, validate_fasta_format
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants

PREDICTION_COLUMNS = ["peptide_prediction_detokenized_unmodified", "score"]
PREDICTION_COLUMNS_WITH_BAGS = [*PREDICTION_COLUMNS, "sequence_with_bags"]

WELL_POSITION_PATTERN = re.compile(r"_([A-H]\d{1,2})(?:_|$)")


def _extract_sample_id(path: Path) -> str:
    """Extract sample ID (well position) from prediction file path.

    Looks for well position pattern (A1-H12) first in the parent directory
    name, then in the filename stem (before ``_predictions``).  Falls back
    to the parent directory name if no well position is found in either.

    Examples:
        .../HumanP1_B3/predictions.csv -> "B3"
        .../20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_B3/... -> "B3"
        .../sample_A12/... -> "A12"
        .../alphanovo/Mouse_A10_predictions.csv -> "A10"
        .../unknown_dir/... -> "unknown_dir"
    """
    parent_name = path.parent.name
    match = WELL_POSITION_PATTERN.search(parent_name)
    if match:
        return match.group(1)
    file_stem = path.stem.replace("_predictions", "")
    match = WELL_POSITION_PATTERN.search(file_stem)
    if match:
        return match.group(1)
    return parent_name


def _resolve_prediction_paths(patterns: Iterable[str]) -> list[Path]:
    """Expand glob patterns into unique, existing file paths.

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
            logger.warning(f"Pattern produced no files: {pattern}")
        for path in expanded:
            if path.is_file():
                resolved = path.resolve()
                if resolved not in seen:
                    paths.append(resolved)
                    seen.add(resolved)
            else:
                logger.warning(f"Ignoring non-file path: {path}")
    return paths


@dataclass(slots=True)
class FilterOptions:
    """Options for the peptide filtering pipeline."""

    use_anchor_bags: bool = True
    mass_equiv: bool = True
    require_full_coverage: bool = False
    remove_precursor_penalty: bool = False


def _load_filtered_peptides(
    path: Path,
    min_score: float,
    options: FilterOptions,
) -> tuple[list[str], list[str], int, int, int]:
    """Load a prediction CSV and return peptides passing the score cutoff."""
    load_bags = options.use_anchor_bags or options.require_full_coverage
    columns = PREDICTION_COLUMNS_WITH_BAGS if load_bags else PREDICTION_COLUMNS

    df = pd.read_csv(path, usecols=columns)
    df = df.dropna(subset=PREDICTION_COLUMNS)

    total = len(df)
    if options.remove_precursor_penalty:
        df["score"] = df["score"].where(df["score"] >= 0, df["score"] + 1)
    df = df[df["score"] >= min_score]
    passed_score = len(df)

    if options.require_full_coverage:
        df = df[~df["sequence_with_bags"].astype(str).str.contains(r"\[", regex=True, na=False)]
    passed_coverage = len(df)

    peptides = df["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper().tolist()
    peptides = [normalize_il(p) for p in peptides]
    bags = df["sequence_with_bags"].astype(str).str.strip().tolist() if load_bags else []

    return peptides, bags, total, passed_score, passed_coverage


def _format_samples(samples: set[str] | None) -> str:
    """Format samples set as sorted comma-separated string for FASTA header."""
    if not samples:
        return ""
    return ",".join(sorted(samples, key=lambda s: (s[0], int(s[1:]) if s[1:].isdigit() else 0)))


def _append_to_fasta(
    input_fasta_path: Path,
    output_fasta_path: Path,
    peptides: list[str],
    peptide_to_samples: dict[str, set[str]] | None = None,
    prefix: str = "alphanovo",
) -> None:
    """Write an augmented FASTA containing the original records and new peptides.

    Parameters
    ----------
    input_fasta_path : pathlib.Path
        Path to the source FASTA that will be copied as the prefix of the
        output file.
    output_fasta_path : pathlib.Path
        Destination FASTA file to (re)write.
    peptides : list[str]
        Normalized peptide sequences that should be appended with synthetic
        headers of the form ``>a|{prefix}_{n}|{prefix}_{n}``.
    peptide_to_samples : dict[str, set[str]] | None
        Optional mapping of peptide -> set of sample IDs for header annotation.
    prefix : str
        Prefix for the FASTA header identifiers (default: "alphanovo").
    """
    if str(input_fasta_path).lower().endswith(".gz"):
        with gzip.open(input_fasta_path, "rt", encoding="utf-8") as handle:
            input_text = handle.read()
    else:
        input_text = input_fasta_path.read_text(encoding="utf-8")
    if peptides and not input_text.endswith("\n"):
        input_text += "\n"

    with output_fasta_path.open("w", encoding="utf-8") as handle:
        handle.write(input_text)
        for idx, peptide in enumerate(peptides, start=1):
            samples = peptide_to_samples.get(peptide) if peptide_to_samples else None
            samples_str = _format_samples(samples)
            tag = f"{prefix}_{idx}"
            if samples_str:
                handle.write(f">a|{tag}|{tag} samples={samples_str}\n{peptide}\n")
            else:
                handle.write(f">a|{tag}|{tag}\n{peptide}\n")


def build_summary_line(label: str, total: int, passed_score: int, passed_coverage: int | None = None) -> str:
    """Format a summary line describing how many predictions passed filtering.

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


def _perform_anchor_bag_search(
    not_found_exact: set[str],
    peptide_to_bag: dict[str, str],
    fasta: dict[str, str],
) -> tuple[set[str], set[str], int]:
    """Perform anchor-bag search for peptides not found by exact match.

    Returns
    -------
    tuple[set[str], set[str], int]
        (found_by_bags, unsearchable_peptides, patterns_searched_count)
    """
    patterns_to_search: list[str] = []
    pattern_to_peptides: dict[str, set[str]] = defaultdict(set)
    unsearchable: set[str] = set()

    for peptide in not_found_exact:
        bag = peptide_to_bag.get(peptide)
        if bag and "[" in bag:
            if is_searchable_pattern(bag):
                patterns_to_search.append(bag)
                pattern_to_peptides[bag].add(peptide)
            else:
                unsearchable.add(peptide)

    if not patterns_to_search:
        return set(), unsearchable, 0

    _, pattern_to_proteins, _ = anchor_bag_search(patterns_to_search, fasta, find_any=True)
    found_by_bags: set[str] = set()
    for pattern in pattern_to_proteins:
        found_by_bags.update(pattern_to_peptides.get(pattern, set()))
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
    options: FilterOptions,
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
        file_peptides, file_bags, rows, passed_score, passed_coverage = _load_filtered_peptides(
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
class FilterStats:
    """Statistics from the filtering pipeline."""

    total_rows: int
    total_passed_score: int
    total_passed_coverage: int
    unique_count: int
    collapsed_count: int
    exact_match: int
    bag_match: int
    bag_patterns_searched: int
    unsearchable_skipped: int
    mass_equiv_match: int
    appended: int


@dataclass
class FilterResult:
    """Result of the peptide filtering pipeline."""

    novel_peptides: list[str]
    peptide_to_samples: dict[str, set[str]]
    stats: FilterStats
    summary_entries: list[str]
    options: FilterOptions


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


def _find_mass_equivalent_matches(
    peptides: set[str],
    fasta: dict[str, str],
) -> set[str]:
    """Find peptides whose mass-equivalent variants exist in the FASTA.

    Parameters
    ----------
    peptides : set[str]
        Original peptide sequences to check.
    fasta : dict[str, str]
        Parsed FASTA as ``{header: sequence}`` mapping.

    Returns
    -------
    set[str]
        Original peptides that are explained by a mass-equivalent FASTA hit.
    """
    swap_table = build_swap_table()

    variant_to_peptides: dict[str, set[str]] = {}
    for peptide in peptides:
        for variant in generate_variants(normalize_il(peptide), swap_table):
            variant_to_peptides.setdefault(variant, set()).add(peptide)

    if not variant_to_peptides:
        return set()

    all_variants = list(variant_to_peptides.keys())
    logger.info(f"Searching {len(all_variants):,} mass-equivalent variants against FASTA (Aho-Corasick)")
    not_found, _, _ = peptide_search(all_variants, fasta, normalizer=normalize_il)
    found_variants = set(all_variants) - not_found

    removed: set[str] = set()
    for variant in found_variants:
        removed.update(variant_to_peptides[variant])
    if removed:
        logger.info(f"Mass-equivalent variant match removed: {len(removed):,}")
    return removed


def filter_novel_peptides(
    prediction_paths: list[Path],
    fasta: dict[str, str],
    min_score: float,
    options: FilterOptions,
) -> FilterResult:
    """Run the full peptide filtering pipeline.

    Loads predictions, deduplicates, collapses substrings, then filters against
    the reference FASTA via subsequence search, anchor-bag matching, and
    mass-equivalent variant search.

    Parameters
    ----------
    prediction_paths : list[Path]
        Resolved paths to prediction CSV files.
    fasta : dict[str, str]
        Parsed FASTA as ``{header: sequence}`` mapping.
    min_score : float
        Minimum prediction score threshold.
    options : FilterOptions
        Filtering options controlling anchor-bag, mass-equivalent, coverage,
        and precursor penalty behavior.

    Returns
    -------
    FilterResult
        Novel peptides, sample mapping, statistics, and summary entries.
    """
    data = _aggregate_predictions(prediction_paths, min_score, options)
    peptide_to_bag = _build_peptide_bag_map(data.peptides, data.bags)

    if not data.peptides:
        logger.warning("No peptides passed the filters.")
        empty_stats = FilterStats(
            total_rows=data.total_rows,
            total_passed_score=data.total_passed_score,
            total_passed_coverage=data.total_passed_coverage,
            unique_count=0,
            collapsed_count=0,
            exact_match=0,
            bag_match=0,
            bag_patterns_searched=0,
            unsearchable_skipped=0,
            mass_equiv_match=0,
            appended=0,
        )
        return FilterResult(
            novel_peptides=[],
            peptide_to_samples={},
            stats=empty_stats,
            summary_entries=data.summary_entries,
            options=options,
        )

    unique_peptides = [p for p in dict.fromkeys(data.peptides) if p]
    representative_map = map_substrings_to_superstrings(unique_peptides)
    rep_to_originals = _build_representative_to_originals(unique_peptides, representative_map)

    not_found_exact, _, _ = peptide_search(unique_peptides, fasta, normalizer=normalize_il)
    found_exact = set(unique_peptides) - not_found_exact

    found_by_bags, unsearchable, bag_patterns_searched = (
        _perform_anchor_bag_search(not_found_exact, peptide_to_bag, fasta)
        if options.use_anchor_bags and peptide_to_bag
        else (set(), set(), 0)
    )

    mass_equiv_candidates = not_found_exact - found_by_bags - unsearchable
    found_by_mass_equiv = _find_mass_equivalent_matches(mass_equiv_candidates, fasta) if options.mass_equiv else set()

    # A representative is "covered" if ANY of its originals was found
    all_found = found_exact | found_by_bags | found_by_mass_equiv
    representatives = list(rep_to_originals.keys())
    covered_representatives = {rep for rep, originals in rep_to_originals.items() if originals & all_found}
    unsearchable_representatives = {rep for rep, originals in rep_to_originals.items() if originals & unsearchable}

    novel_peptides = [
        rep for rep in representatives if rep not in covered_representatives and rep not in unsearchable_representatives
    ]

    collapsed_samples: dict[str, set[str]] = {}
    for rep in novel_peptides:
        samples: set[str] = set()
        for orig in rep_to_originals.get(rep, set()):
            samples.update(data.peptide_to_samples.get(orig, set()))
        if samples:
            collapsed_samples[rep] = samples

    stats = FilterStats(
        total_rows=data.total_rows,
        total_passed_score=data.total_passed_score,
        total_passed_coverage=data.total_passed_coverage,
        unique_count=len(unique_peptides),
        collapsed_count=len(representatives),
        exact_match=len(found_exact),
        bag_match=len(found_by_bags),
        bag_patterns_searched=bag_patterns_searched,
        unsearchable_skipped=len(unsearchable),
        mass_equiv_match=len(found_by_mass_equiv),
        appended=len(novel_peptides),
    )

    return FilterResult(
        novel_peptides=novel_peptides,
        peptide_to_samples=collapsed_samples,
        stats=stats,
        summary_entries=data.summary_entries,
        options=options,
    )


def _print_filter_summary(result: FilterResult, output_path: Path) -> None:
    """Print the filtering summary report."""
    print("Summary:")
    for line in result.summary_entries:
        print(line)

    stats = result.stats
    if result.options.require_full_coverage:
        filter_str = f"total={stats.total_rows:,} | score_pass={stats.total_passed_score:,} | coverage_pass={stats.total_passed_coverage:,}"
    else:
        filter_str = f"total={stats.total_rows:,} | score_pass={stats.total_passed_score:,}"

    if result.options.use_anchor_bags:
        print(
            f"Overall: {filter_str} | unique_after_filters={stats.unique_count:,} | "
            f"collapsed={stats.collapsed_count:,} | "
            f"exact_match={stats.exact_match:,} | bag_match={stats.bag_match:,} (of {stats.bag_patterns_searched:,} searched) | "
            f"unsearchable_skipped={stats.unsearchable_skipped:,} | mass_equiv={stats.mass_equiv_match:,} | "
            f"appended={stats.appended:,}"
        )
    else:
        print(
            f"Overall: {filter_str} | unique_after_filters={stats.unique_count:,} | "
            f"collapsed={stats.collapsed_count:,} | "
            f"existing_in_fasta={stats.exact_match:,} | mass_equiv={stats.mass_equiv_match:,} | "
            f"appended={stats.appended:,}"
        )
    print(f"Wrote augmented FASTA to {output_path}")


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
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use anchor-bag matching to find partial matches in FASTA. "
        "Requires sequence_with_bags column in predictions CSV. (default: enabled)",
    )
    parser.add_argument(
        "--require-full-coverage",
        action="store_true",
        default=False,
        help="Only include peptides with full sequence coverage (no brackets in sequence_with_bags). "
        "Implies loading the sequence_with_bags column.",
    )
    parser.add_argument(
        "--prefix",
        default="alphanovo",
        help="Prefix for FASTA header identifiers (default: alphanovo). "
        "Headers are written as >a|{prefix}_{n}|{prefix}_{n}.",
    )
    parser.add_argument(
        "--mass-equiv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove peptides whose mass-equivalent variant is a subsequence "
        "of the reference FASTA (default: enabled).",
    )
    parser.add_argument(
        "--remove-precursor-penalty",
        action="store_true",
        default=False,
        help="Add +1 to negative scores before filtering (removes the precursor-mass "
        "mismatch penalty). Spectra penalised for precursor disagreement are treated "
        "by their underlying confidence instead.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for filtering predictions and appending novel peptides to a FASTA."""
    parser = _create_argument_parser()
    args = parser.parse_args(argv)

    prediction_paths = _resolve_prediction_paths(args.predictions)
    if not prediction_paths:
        logger.error("No prediction files found. Aborting.")
        return 1

    input_fasta_path = Path(args.fasta).resolve()
    if not input_fasta_path.is_file():
        logger.error(f"FASTA file not found: {input_fasta_path}")
        return 1

    is_valid, validation_msg = validate_fasta_format(input_fasta_path)
    if not is_valid:
        logger.error(f"FASTA validation failed: {validation_msg}")
        return 1

    fasta = parse_fasta(input_fasta_path)
    output_fasta_path = Path(args.output_fasta).resolve()

    options = FilterOptions(
        use_anchor_bags=args.use_anchor_bags,
        mass_equiv=args.mass_equiv,
        require_full_coverage=args.require_full_coverage,
        remove_precursor_penalty=args.remove_precursor_penalty,
    )

    result = filter_novel_peptides(prediction_paths, fasta, args.min_score, options)

    _append_to_fasta(
        input_fasta_path, output_fasta_path, result.novel_peptides, result.peptide_to_samples, prefix=args.prefix
    )
    _print_filter_summary(result, output_fasta_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
