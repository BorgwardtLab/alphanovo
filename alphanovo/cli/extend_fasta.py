"""CLI to extend a FASTA file with high-confidence peptide predictions.

The script aggregates peptide prediction CSV files, filters entries by a minimum
score, collapses substrings to representative sequences, and appends novel
peptides to an existing FASTA while logging a summary report.

Pass multiple prediction files by repeating ``--predictions`` once per file, or by
giving a single quoted glob pattern (e.g. ``--predictions "results/*/predictions.csv"``)
which the tool expands internally.
"""

import gzip
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_search,
    is_searchable_pattern,
)
from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_SCORE,
)
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search, validate_fasta_format
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import (
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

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


def resolve_prediction_paths(patterns: Iterable[str]) -> list[Path]:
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
    """Options for the peptide filtering pipeline.

    Parameters
    ----------
    score_min : float
        Minimum prediction score threshold.
    use_anchor_bags : bool
        Search partial sequence anchor bags against the reference FASTA.
    use_mass_equiv : bool
        Exclude peptides with a mass-equivalent reference sequence.
    require_full_coverage : bool
        Require predictions without unresolved anchor bags.
    remove_precursor_penalty : bool
        Remove the negative precursor-mass penalty before score filtering.
    """

    score_min: float
    use_anchor_bags: bool = True
    use_mass_equiv: bool = True
    require_full_coverage: bool = False
    remove_precursor_penalty: bool = False


def _load_filtered_peptides(
    path: Path,
    options: FilterOptions,
) -> tuple[list[str], list[str], list[str], int, int, int]:
    """Load a prediction CSV and return peptides passing the configured filters."""
    prediction_cols = [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_SCORE]
    prediction_cols_with_bags = [*prediction_cols, PREDICTION_COLUMN_BAGS]

    load_bags = options.use_anchor_bags or options.require_full_coverage
    columns = prediction_cols_with_bags if load_bags else prediction_cols
    available_columns = set(pd.read_csv(path, nrows=0).columns)
    load_modified = options.use_mass_equiv and PREDICTION_COLUMN_PEPTIDE_MODIFIED in available_columns
    if load_modified:
        columns = [*columns, PREDICTION_COLUMN_PEPTIDE_MODIFIED]

    df = pd.read_csv(path, usecols=columns)
    df = df.dropna(subset=prediction_cols)

    scores = df[PREDICTION_COLUMN_SCORE]
    rows_total = len(df)
    if options.remove_precursor_penalty:
        scores = scores.where(scores >= 0, scores + 1)
    df = df[scores >= options.score_min]
    rows_passed_score = len(df)

    if options.require_full_coverage:
        df = df[~df[PREDICTION_COLUMN_BAGS].astype(str).str.contains(r"\[", regex=True, na=False)]
    rows_passed_coverage = len(df)

    peptides = [normalize_peptide_sequence(peptide) for peptide in df[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].astype(str)]
    bags = df[PREDICTION_COLUMN_BAGS].astype(str).str.strip().tolist() if load_bags else []
    modified = df[PREDICTION_COLUMN_PEPTIDE_MODIFIED].astype(str).str.strip().tolist() if load_modified else []

    assert rows_passed_score <= rows_total
    assert rows_passed_coverage <= rows_passed_score
    return peptides, bags, modified, rows_total, rows_passed_score, rows_passed_coverage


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


def build_summary_line(
    label: str, rows_total: int, rows_passed_score: int, rows_passed_coverage: int | None = None
) -> str:
    """Format a summary line describing how many predictions passed filtering.

    Parameters
    ----------
    label : str
        Identifier for the prediction batch, typically the filename.
    rows_total : int
        Number of rows inspected in the CSV.
    rows_passed_score : int
        Number of rows retained after applying the score threshold.
    rows_passed_coverage : int | None
        Number of rows retained after coverage filter (None if not filtering).

    Returns
    -------
    str
        Human-readable summary string suitable for printing.
    """
    if rows_passed_coverage is not None and rows_passed_coverage != rows_passed_score:
        return (
            f"- {label}: rows_total={rows_total:,} | rows_passed_score={rows_passed_score:,}"
            f" | rows_passed_coverage={rows_passed_coverage:,}"
        )
    return f"- {label}: rows_total={rows_total:,} | rows_passed_score={rows_passed_score:,}"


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
    rows_total: int
    rows_passed_score: int
    rows_passed_coverage: int
    peptide_to_samples: dict[str, set[str]] = field(default_factory=dict)
    peptide_to_modified: dict[str, set[str]] = field(default_factory=dict)


def _aggregate_predictions(
    prediction_paths: list[Path],
    options: FilterOptions,
) -> _AggregatedData:
    """Aggregate peptides from all prediction files."""
    peptides: list[str] = []
    bags: list[str] = []
    summary_entries: list[str] = []
    peptide_to_samples: dict[str, set[str]] = defaultdict(set)
    peptide_to_modified: dict[str, set[str]] = defaultdict(set)
    rows_total = 0
    rows_passed_score = 0
    rows_passed_coverage = 0

    for path in prediction_paths:
        sample_id = _extract_sample_id(path)
        file_peptides, file_bags, file_modified, file_rows, file_passed_score, file_passed_coverage = (
            _load_filtered_peptides(path, options)
        )
        for pep in file_peptides:
            if pep:
                peptide_to_samples[pep].add(sample_id)
        if file_modified:
            for unmodified, modified in zip(file_peptides, file_modified, strict=True):
                if unmodified and "[Carbamidomethyl@C]" in modified:
                    peptide_to_modified[unmodified].add(modified)
        peptides.extend(file_peptides)
        bags.extend(file_bags)
        summary_entries.append(
            build_summary_line(
                path.name,
                file_rows,
                file_passed_score,
                file_passed_coverage if options.require_full_coverage else None,
            )
        )
        rows_total += file_rows
        rows_passed_score += file_passed_score
        rows_passed_coverage += file_passed_coverage

    # Drop empty normalized peptides from both parallel lists so peptides and
    # bags stay aligned index-for-index downstream.
    if bags:
        assert len(bags) == len(peptides)
        kept = [(pep, bag) for pep, bag in zip(peptides, bags, strict=True) if pep]
        peptides = [pep for pep, _ in kept]
        bags = [bag for _, bag in kept]
    else:
        peptides = [pep for pep in peptides if pep]

    return _AggregatedData(
        peptides=peptides,
        bags=bags,
        summary_entries=summary_entries,
        rows_total=rows_total,
        rows_passed_score=rows_passed_score,
        rows_passed_coverage=rows_passed_coverage,
        peptide_to_samples=dict(peptide_to_samples),
        peptide_to_modified=dict(peptide_to_modified),
    )


@dataclass
class FilterStats:
    """Statistics from the filtering pipeline."""

    rows_total: int
    rows_passed_score: int
    rows_passed_coverage: int
    peptide_count_unique: int
    peptide_count_collapsed: int
    match_exact: int
    match_bag: int
    bag_patterns_searched: int
    unsearchable_skipped: int
    match_mass_equiv: int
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
    if not bags:
        return {}
    # A length mismatch is a programmer error in aggregation, not missing data;
    # swallowing it would silently disable anchor-bag search for the whole run.
    assert len(bags) == len(peptides)
    return {pep: bag for pep, bag in zip(peptides, bags, strict=True) if bag and bag != "nan"}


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
    peptide_to_modified: dict[str, set[str]] | None = None,
) -> set[str]:
    """Find peptides whose mass-equivalent variants exist in the FASTA.

    Generates two kinds of variants:

    1. Swap-table variants such as GV/A and deamidation equivalences.
    2. Carbamidomethyl-to-CG/GC variants, because carbamidomethyl has the same
       nominal mass as glycine. These are generated only when modified peptide
       strings are available.

    Parameters
    ----------
    peptides : set[str]
        Original peptide sequences to check.
    fasta : dict[str, str]
        Parsed FASTA as ``{header: sequence}`` mapping.
    peptide_to_modified : dict[str, set[str]] | None
        Mapping from unmodified peptides to modified prediction strings.

    Returns
    -------
    set[str]
        Original peptides that are explained by a mass-equivalent FASTA hit.
    """
    swap_table = build_swap_table()

    variant_to_peptides: dict[str, set[str]] = {}
    for peptide in peptides:
        for variant in generate_variants(normalize_peptide_sequence(peptide), swap_table):
            variant_to_peptides.setdefault(variant, set()).add(peptide)

    if peptide_to_modified:
        for peptide in peptides:
            for modified in peptide_to_modified.get(peptide, ()):
                for variant in generate_modified_mass_equivalent_variants(modified):
                    variant_to_peptides.setdefault(normalize_peptide_sequence(variant), set()).add(peptide)

    if not variant_to_peptides:
        return set()

    all_variants = list(variant_to_peptides)
    logger.info(f"Searching {len(all_variants):,} mass-equivalent variants against FASTA (Aho-Corasick)")
    not_found, _, _ = peptide_search(all_variants, fasta, normalizer=normalize_peptide_sequence)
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
    options : FilterOptions
        Filtering options controlling the score threshold and anchor-bag,
        mass-equivalent, coverage, and precursor penalty behavior.

    Returns
    -------
    FilterResult
        Novel peptides, sample mapping, statistics, and summary entries.
    """
    data = _aggregate_predictions(prediction_paths, options)
    peptide_to_bag = _build_peptide_bag_map(data.peptides, data.bags)

    if not data.peptides:
        logger.warning("No peptides passed the filters.")
        empty_stats = FilterStats(
            rows_total=data.rows_total,
            rows_passed_score=data.rows_passed_score,
            rows_passed_coverage=data.rows_passed_coverage,
            peptide_count_unique=0,
            peptide_count_collapsed=0,
            match_exact=0,
            match_bag=0,
            bag_patterns_searched=0,
            unsearchable_skipped=0,
            match_mass_equiv=0,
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

    not_found_exact, _, _ = peptide_search(unique_peptides, fasta, normalizer=normalize_peptide_sequence)
    found_exact = set(unique_peptides) - not_found_exact

    found_bag, unsearchable, bag_patterns_searched = (
        _perform_anchor_bag_search(not_found_exact, peptide_to_bag, fasta)
        if options.use_anchor_bags and peptide_to_bag
        else (set(), set(), 0)
    )

    mass_equiv_candidates = not_found_exact - found_bag - unsearchable
    found_mass_equiv = (
        _find_mass_equivalent_matches(
            mass_equiv_candidates,
            fasta,
            peptide_to_modified=data.peptide_to_modified,
        )
        if options.use_mass_equiv
        else set()
    )

    assert found_bag <= not_found_exact
    assert found_mass_equiv <= mass_equiv_candidates

    # A representative is "covered" if ANY of its originals was found
    all_found = found_exact | found_bag | found_mass_equiv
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
        rows_total=data.rows_total,
        rows_passed_score=data.rows_passed_score,
        rows_passed_coverage=data.rows_passed_coverage,
        peptide_count_unique=len(unique_peptides),
        peptide_count_collapsed=len(representatives),
        match_exact=len(found_exact),
        match_bag=len(found_bag),
        bag_patterns_searched=bag_patterns_searched,
        unsearchable_skipped=len(unsearchable),
        match_mass_equiv=len(found_mass_equiv),
        appended=len(novel_peptides),
    )

    return FilterResult(
        novel_peptides=novel_peptides,
        peptide_to_samples=collapsed_samples,
        stats=stats,
        summary_entries=data.summary_entries,
        options=options,
    )


def _log_filter_summary(result: FilterResult, output_path: Path) -> None:
    """Log the filtering summary report."""
    logger.info("Summary:")
    for line in result.summary_entries:
        logger.info(line)

    stats = result.stats
    if result.options.require_full_coverage:
        filter_str = (
            f"rows_total={stats.rows_total:,} | rows_passed_score={stats.rows_passed_score:,}"
            f" | rows_passed_coverage={stats.rows_passed_coverage:,}"
        )
    else:
        filter_str = f"rows_total={stats.rows_total:,} | rows_passed_score={stats.rows_passed_score:,}"

    parts = [
        f"Overall: {filter_str}",
        f"peptide_count_unique={stats.peptide_count_unique:,}",
        f"peptide_count_collapsed={stats.peptide_count_collapsed:,}",
        f"match_exact={stats.match_exact:,}",
    ]
    if result.options.use_anchor_bags:
        parts.append(f"match_bag={stats.match_bag:,} (of {stats.bag_patterns_searched:,} searched)")
        parts.append(f"unsearchable_skipped={stats.unsearchable_skipped:,}")
    parts.append(f"match_mass_equiv={stats.match_mass_equiv:,}")
    parts.append(f"appended={stats.appended:,}")
    logger.info(" | ".join(parts))
    logger.info(f"Wrote augmented FASTA to {output_path}")


def extend_fasta(
    prediction_patterns: Iterable[str],
    input_fasta_path: Path,
    output_fasta_path: Path,
    options: FilterOptions,
    prefix: str = "alphanovo",
) -> FilterResult:
    """Extend a reference FASTA with filtered novel peptide predictions.

    Parameters
    ----------
    prediction_patterns : Iterable[str]
        Prediction CSV paths or glob patterns.
    input_fasta_path : pathlib.Path
        Existing reference FASTA.
    output_fasta_path : pathlib.Path
        Destination for the augmented FASTA.
    options : FilterOptions
        Controls for filtering and reference matching.
    prefix : str
        Prefix used in synthetic FASTA headers.

    Returns
    -------
    FilterResult
        Filtering result for the peptides appended to ``output_fasta_path``.

    Raises
    ------
    FileNotFoundError
        If the reference FASTA does not exist.
    ValueError
        If no prediction files resolve or the FASTA is invalid.
    """
    prediction_paths = resolve_prediction_paths(prediction_patterns)
    if not prediction_paths:
        raise ValueError("No prediction files matched the supplied paths or glob patterns.")
    if not input_fasta_path.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {input_fasta_path}")

    is_valid, validation_message = validate_fasta_format(input_fasta_path)
    if not is_valid:
        raise ValueError(f"Reference FASTA validation failed: {validation_message}")

    result = filter_novel_peptides(prediction_paths, parse_fasta(input_fasta_path), options)
    _append_to_fasta(
        input_fasta_path,
        output_fasta_path,
        result.novel_peptides,
        result.peptide_to_samples,
        prefix=prefix,
    )
    return result


app = typer.Typer()


@app.command()
def main(  # noqa: PLR0913
    predictions: list[str] = typer.Option(
        ...,
        help="Paths or glob patterns to predictions.csv files. Repeat the flag for "
        "multiple files, or pass a single quoted glob pattern.",
    ),
    fasta: Path = typer.Option(..., help="Reference FASTA file to extend."),
    output_fasta: Path = typer.Option(..., help="Destination FASTA file with appended peptides."),
    score_min: float = typer.Option(..., help="Minimum prediction score to consider."),
    use_anchor_bags: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Use anchor-bag matching to find partial matches in FASTA. "
        "Requires sequence_with_bags column in predictions CSV.",
    ),
    require_full_coverage: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Only include peptides with full sequence coverage (no brackets in sequence_with_bags). "
        "Implies loading the sequence_with_bags column.",
    ),
    prefix: str = typer.Option(
        "alphanovo",
        help="Prefix for FASTA header identifiers. Headers are written as >a|{prefix}_{n}|{prefix}_{n}.",
    ),
    mass_equiv: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Remove peptides whose mass-equivalent variant is a subsequence of the reference FASTA.",
    ),
    remove_precursor_penalty: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Add +1 to negative scores before filtering (removes the precursor-mass mismatch penalty). "
        "Spectra penalised for precursor disagreement are treated by their underlying confidence instead.",
    ),
    log_file: Path | None = typer.Option(
        None,
        help="Log file destination. Defaults to <output-fasta> with an .extend_fasta.log suffix.",
    ),
) -> None:
    """Filter high-confidence peptides, collapse substrings, and append novel sequences to a FASTA."""
    output_fasta_path = output_fasta.resolve()
    configure_logging(log_file or output_fasta_path.with_suffix(".extend_fasta.log"))

    options = FilterOptions(
        score_min=score_min,
        use_anchor_bags=use_anchor_bags,
        use_mass_equiv=mass_equiv,
        require_full_coverage=require_full_coverage,
        remove_precursor_penalty=remove_precursor_penalty,
    )

    try:
        result = extend_fasta(predictions, fasta.resolve(), output_fasta_path, options, prefix=prefix)
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error
    _log_filter_summary(result, output_fasta_path)


if __name__ == "__main__":
    app()
