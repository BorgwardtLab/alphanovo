#!/usr/bin/env python
# ruff: noqa: E402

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import alphanovo

LOCAL_ALPHANOVO_PATH = PROJECT_ROOT / "alphanovo"
if str(LOCAL_ALPHANOVO_PATH) not in alphanovo.__path__:
    alphanovo.__path__.insert(0, str(LOCAL_ALPHANOVO_PATH))

from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.anchor_bag_matcher import (
    MIN_ANCHOR_LENGTH,
    anchor_bag_search,
    normalize_il,
    parse_pattern,
)
from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.fasta_mapping import peptide_search

PREDICTION_COLUMNS = ["peptide_prediction_detokenized_unmodified", "score"]
PREDICTION_COLUMNS_WITH_BAGS = ["peptide_prediction_detokenized_unmodified", "score", "sequence_with_bags"]
PREDICTION_COLUMNS_WITH_SPECIDX = ["peptide_prediction_detokenized_unmodified", "score", "spec_idx"]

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


def _load_speclib_for_bags(speclib_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Load speclib and prepare for on-the-fly anchor-bag computation.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict]
        * precursor_df with spec_idx, frag_start_idx, frag_stop_idx
        * fragment_intensity_df (dense matrix)
        * spec_idx -> (frag_start_idx, frag_stop_idx) mapping
    """
    from alphabase.spectral_library.flat import SpecLibFlat

    speclib = SpecLibFlat()
    speclib.load_hdf(str(speclib_path))

    precursor_df = speclib.precursor_df
    fragment_intensity_df = speclib._fragment_intensity_df

    if fragment_intensity_df is None:
        raise ValueError(
            f"Speclib {speclib_path} has no dense fragment intensity matrix. "
            "Re-export with add_dense_lib or use inference with save_speclib=true."
        )

    # Build spec_idx -> fragment indices mapping
    spec_to_frag = {}
    for _, row in precursor_df.iterrows():
        spec_idx = int(row["spec_idx"])
        frag_start = int(row["frag_start_idx"])
        frag_stop = int(row["frag_stop_idx"])
        spec_to_frag[spec_idx] = (frag_start, frag_stop)

    return precursor_df, fragment_intensity_df, spec_to_frag


def _compute_bags_from_speclib(
    peptides: list[str],
    spec_idxs: list[int],
    fragment_intensity_df: pd.DataFrame,
    spec_to_frag: dict,
) -> list[str]:
    """
    Compute sequence_with_bags for each peptide using speclib fragment coverage.

    Returns
    -------
    list[str]
        List of sequence_with_bags strings, same length as peptides.
    """
    bags = []
    for peptide, spec_idx in zip(peptides, spec_idxs, strict=False):
        if spec_idx not in spec_to_frag:
            bags.append(peptide)  # No fragment info, use raw sequence
            continue

        frag_start, frag_stop = spec_to_frag[spec_idx]
        try:
            ab = compute_anchor_bag(
                sequence=peptide,
                fragment_intensity_df=fragment_intensity_df,
                frag_start_idx=frag_start,
                frag_stop_idx=frag_stop,
            )
            bags.append(ab.to_string())
        except (ValueError, KeyError, IndexError):
            bags.append(peptide)  # Fallback to raw sequence on error

    return bags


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


def _load_filtered_peptides(
    path: Path,
    min_score: float,
    *,
    load_bags: bool = False,
    load_spec_idx: bool = False,
) -> tuple[list[str], list[str], list[int], int, int]:
    """
    Load a prediction CSV and return peptides passing the score cutoff.

    Parameters
    ----------
    path : pathlib.Path
        File path to the predictions CSV.
    min_score : float
        Minimum score threshold that a prediction must meet to be retained.
    load_bags : bool
        If True, also load the sequence_with_bags column.
    load_spec_idx : bool
        If True, also load the spec_idx column for on-the-fly bag computation.

    Returns
    -------
    tuple[list[str], list[str], list[int], int, int]
        * List of normalized peptide strings that satisfy the score condition.
        * List of sequence_with_bags strings (empty if load_bags=False or column missing).
        * List of spec_idx values (empty if load_spec_idx=False).
        * Total number of rows loaded from the CSV.
        * Number of rows that passed the score filter.
    """
    # Determine columns to load
    if load_bags:
        columns = PREDICTION_COLUMNS_WITH_BAGS
    elif load_spec_idx:
        columns = PREDICTION_COLUMNS_WITH_SPECIDX
    else:
        columns = PREDICTION_COLUMNS

    try:
        df = pd.read_csv(path, usecols=columns)
    except ValueError:
        # Required column not present, fall back
        if load_bags:
            # Try with spec_idx instead
            try:
                df = pd.read_csv(path, usecols=PREDICTION_COLUMNS_WITH_SPECIDX)
                load_bags = False
                load_spec_idx = True
            except ValueError:
                df = pd.read_csv(path, usecols=PREDICTION_COLUMNS)
                load_bags = False
                load_spec_idx = False
        else:
            df = pd.read_csv(path, usecols=PREDICTION_COLUMNS)
            load_spec_idx = False

    df = df.dropna(subset=PREDICTION_COLUMNS)

    total = len(df)
    df = df[df["score"] >= min_score]
    passed = len(df)

    peptides = df["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper().tolist()

    if load_bags and "sequence_with_bags" in df.columns:
        bags = df["sequence_with_bags"].astype(str).str.strip().tolist()
    else:
        bags = []

    if load_spec_idx and "spec_idx" in df.columns:
        spec_idxs = df["spec_idx"].astype(int).tolist()
    else:
        spec_idxs = []

    return peptides, bags, spec_idxs, total, passed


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
        "Requires sequence_with_bags column in predictions CSV or --speclib.",
    )
    parser.add_argument(
        "--speclib",
        default=None,
        help="Path to speclib HDF file to compute sequence_with_bags on the fly. "
        "Use this if predictions CSV lacks sequence_with_bags column.",
    )
    parser.add_argument(
        "--auto-speclib",
        action="store_true",
        default=False,
        help="Auto-detect speclib HDF path from each prediction file. "
        "Expects <dir>/<name>_predictions.csv with matching <dir>/<name>.hdf.",
    )
    return parser


def _load_single_speclib(speclib_arg: str | None) -> tuple[pd.DataFrame, dict] | None:
    """Load single speclib for on-the-fly bag computation if path is provided."""
    if not speclib_arg:
        return None
    speclib_path = Path(speclib_arg).resolve()
    if not speclib_path.is_file():
        print(f"Speclib file not found: {speclib_path}", file=sys.stderr)
        raise FileNotFoundError(speclib_path)
    print(f"Loading speclib from {speclib_path}...")
    _, fragment_intensity_df, spec_to_frag = _load_speclib_for_bags(speclib_path)
    print(f"  Loaded {len(spec_to_frag):,} spectra with fragment data")
    return (fragment_intensity_df, spec_to_frag)


def _process_prediction_file(
    path: Path,
    min_score: float,
    *,
    load_bags: bool,
    load_spec_idx: bool,
    use_auto_speclib: bool,
) -> tuple[list[str], list[str], list[int], int, int]:
    """Process a single prediction file and return peptides, bags, spec_idxs, rows, passed."""
    peptides, bags, spec_idxs, rows, passed = _load_filtered_peptides(
        path, min_score, load_bags=load_bags, load_spec_idx=load_spec_idx
    )

    # Auto-speclib: load speclib per file and compute bags immediately
    if use_auto_speclib and spec_idxs:
        speclib_path = path.parent / path.name.replace("_predictions.csv", ".hdf")
        if speclib_path.is_file():
            _, frag_df, s2f = _load_speclib_for_bags(speclib_path)
            bags = _compute_bags_from_speclib(peptides, spec_idxs, frag_df, s2f)
        else:
            print(f"  [warn] No speclib found for {path.name}, using raw sequences", file=sys.stderr)
            bags = peptides

    return peptides, bags, spec_idxs, rows, passed


def _has_searchable_anchor(pattern: str) -> bool:
    """Check if pattern has at least one anchor >= MIN_ANCHOR_LENGTH."""
    elements = parse_pattern(pattern, normalizer=normalize_il)
    return any(isinstance(e, str) and len(e) >= MIN_ANCHOR_LENGTH for e in elements)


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
            if _has_searchable_anchor(bag):
                patterns_to_search.append(bag)
                pattern_to_peptide[bag] = peptide
            else:
                unsearchable.add(peptide)

    if not patterns_to_search:
        return set(), unsearchable, 0

    _, pattern_to_proteins, _ = anchor_bag_search(patterns_to_search, fasta_path)
    found_by_bags = {pattern_to_peptide[pattern] for pattern in pattern_to_proteins if pattern in pattern_to_peptide}
    return found_by_bags, unsearchable, len(patterns_to_search)


@dataclass
class _AggregatedData:
    """Container for aggregated prediction data."""

    peptides: list[str]
    bags: list[str]
    spec_idxs: list[int]
    summary_entries: list[str]
    total_rows: int
    total_passed: int
    peptide_to_samples: dict[str, set[str]] = field(default_factory=dict)


def _aggregate_predictions(
    prediction_paths: list[Path],
    min_score: float,
    *,
    load_bags: bool,
    load_spec_idx: bool,
    use_auto_speclib: bool,
) -> _AggregatedData:
    """Aggregate peptides from all prediction files."""
    peptides: list[str] = []
    bags: list[str] = []
    spec_idxs: list[int] = []
    summary_entries: list[str] = []
    peptide_to_samples: dict[str, set[str]] = defaultdict(set)
    total_rows = 0
    total_passed = 0

    for path in prediction_paths:
        sample_id = _extract_sample_id(path)
        file_peptides, file_bags, file_spec_idxs, rows, passed = _process_prediction_file(
            path, min_score, load_bags=load_bags, load_spec_idx=load_spec_idx, use_auto_speclib=use_auto_speclib
        )
        for pep in file_peptides:
            if pep:
                peptide_to_samples[pep.strip().upper()].add(sample_id)
        peptides.extend(file_peptides)
        bags.extend(file_bags)
        spec_idxs.extend(file_spec_idxs)
        summary_entries.append(build_summary_line(path.name, rows, passed))
        total_rows += rows
        total_passed += passed

    return _AggregatedData(
        peptides=[pep for pep in peptides if pep],
        bags=bags,
        spec_idxs=spec_idxs,
        summary_entries=summary_entries,
        total_rows=total_rows,
        total_passed=total_passed,
        peptide_to_samples=dict(peptide_to_samples),
    )


def _collapse_peptides(
    aggregated_peptides: list[str],
    peptide_to_samples: dict[str, set[str]],
) -> tuple[list[str], dict[str, set[str]]]:
    """Collapse peptides by mapping substrings to their representative superstrings.

    Merges sample sets when collapsing: if "PEPTIDE" from B3 is collapsed
    into "APEPTIDEK" from A1, the representative gets samples={A1, B3}.

    Returns:
        Tuple of (collapsed_peptides, collapsed_peptide_to_samples).
    """
    representative_map = map_substrings_to_superstrings(aggregated_peptides)
    collapsed: list[str] = []
    collapsed_samples: dict[str, set[str]] = defaultdict(set)
    seen: set[str] = set()

    for peptide in aggregated_peptides:
        key = peptide.strip().upper()
        representative = representative_map.get(key, key)
        # Merge samples from original peptide into the representative
        if key in peptide_to_samples:
            collapsed_samples[representative].update(peptide_to_samples[key])
        if representative not in seen:
            collapsed.append(representative)
            seen.add(representative)

    return collapsed, dict(collapsed_samples)


@dataclass
class _SummaryStats:
    """Container for summary statistics."""

    total_rows: int
    total_passed: int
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
    *,
    use_anchor_bags: bool,
) -> None:
    """Print the final summary report."""
    print("Summary:")
    for line in summary_entries:
        print(line)

    if use_anchor_bags:
        print(
            f"Overall: total={stats.total_rows:,} | score_pass={stats.total_passed:,} | unique_after_score={stats.unique_count:,} | "
            f"collapsed={stats.collapsed_count:,} | "
            f"exact_match={stats.exact_match:,} | bag_match={stats.bag_match:,} (of {stats.bag_patterns_searched:,} searched) | "
            f"unsearchable_skipped={stats.unsearchable_skipped:,} | appended={stats.appended:,}"
        )
    else:
        print(
            f"Overall: total={stats.total_rows:,} | score_pass={stats.total_passed:,} | unique_after_score={stats.unique_count:,} | "
            f"collapsed={stats.collapsed_count:,} | "
            f"existing_in_fasta={stats.exact_match:,} | appended={stats.appended:,}"
        )
    print(f"Wrote augmented FASTA to {output_path}")


def _compute_bags_with_speclib(
    data: _AggregatedData, speclib_data: tuple[pd.DataFrame, dict] | None, *, use_auto_speclib: bool
) -> list[str]:
    """Compute bags from speclib if needed, return updated bags list."""
    if speclib_data and data.spec_idxs:
        fragment_intensity_df, spec_to_frag = speclib_data
        print(f"Computing sequence_with_bags for {len(data.peptides):,} peptides...")
        bags = _compute_bags_from_speclib(data.peptides, data.spec_idxs, fragment_intensity_df, spec_to_frag)
        print(f"  {sum(1 for b in bags if '[' in b):,} peptides have unresolved bags")
        return bags
    if use_auto_speclib and data.bags:
        print(f"Auto-speclib: {sum(1 for b in data.bags if '[' in b):,} peptides have unresolved bags")
    return data.bags


def _build_peptide_bag_map(peptides: list[str], bags: list[str]) -> dict[str, str]:
    """Build peptide -> bag mapping if bags are available."""
    if not bags or len(bags) != len(peptides):
        return {}
    return {pep: bag for pep, bag in zip(peptides, bags, strict=False) if bag and bag != "nan"}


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

    output_fasta_path = Path(args.output_fasta).resolve()
    use_single_speclib = args.speclib and not args.auto_speclib
    use_auto_speclib = args.auto_speclib

    speclib_data = None
    if use_single_speclib:
        try:
            speclib_data = _load_single_speclib(args.speclib)
        except FileNotFoundError:
            return 1

    load_bags = args.use_anchor_bags and not use_single_speclib and not use_auto_speclib
    load_spec_idx = args.use_anchor_bags and (use_single_speclib or use_auto_speclib)
    data = _aggregate_predictions(
        prediction_paths,
        args.min_score,
        load_bags=load_bags,
        load_spec_idx=load_spec_idx,
        use_auto_speclib=use_auto_speclib,
    )

    bags = _compute_bags_with_speclib(data, speclib_data, use_auto_speclib=use_auto_speclib)
    peptide_to_bag = _build_peptide_bag_map(data.peptides, bags)

    if not data.peptides:
        print("No peptides passed the score filter; FASTA remains unchanged.", file=sys.stderr)
        _append_to_fasta(input_fasta_path, output_fasta_path, [])
        print("Summary:")
        print("\n".join(data.summary_entries))
        print(
            f"Overall: total={data.total_rows:,} | score_pass={data.total_passed:,} | unique_after_score=0 | collapsed=0 | existing_in_fasta=0 | appended=0"
        )
        return 0

    collapsed_peptides, collapsed_samples = _collapse_peptides(data.peptides, data.peptide_to_samples)
    not_found_exact, _, _ = peptide_search(collapsed_peptides, input_fasta_path, normalizer=normalize_il)
    found_exact = set(collapsed_peptides) - not_found_exact

    found_by_bags, unsearchable, bag_patterns_searched = (
        _perform_anchor_bag_search(not_found_exact, peptide_to_bag, input_fasta_path)
        if args.use_anchor_bags and peptide_to_bag
        else (set(), set(), 0)
    )

    # Exclude peptides that matched exactly, matched by bags, or couldn't be searched (no anchor >= 4)
    novel_peptides = [
        p for p in collapsed_peptides if p not in found_exact and p not in found_by_bags and p not in unsearchable
    ]
    _append_to_fasta(input_fasta_path, output_fasta_path, novel_peptides, collapsed_samples)

    stats = _SummaryStats(
        total_rows=data.total_rows,
        total_passed=data.total_passed,
        unique_count=len({normalize_il(pep) for pep in data.peptides}),
        collapsed_count=len(collapsed_peptides),
        exact_match=len(found_exact),
        bag_match=len(found_by_bags),
        bag_patterns_searched=bag_patterns_searched,
        unsearchable_skipped=len(unsearchable),
        appended=len(novel_peptides),
    )
    _print_final_summary(data.summary_entries, stats, output_fasta_path, use_anchor_bags=args.use_anchor_bags)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
