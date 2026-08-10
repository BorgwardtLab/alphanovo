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
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from glob import glob
from itertools import product
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_search,
    is_searchable_pattern,
    iter_distinct_orderings,
    normalize_il,
    parse_pattern,
)
from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search, validate_fasta_format
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import (
    SWAP_TOLERANCE_PPM,
    generate_modified_mass_equivalent_variants,
    generate_variants,
    peptide_neutral_mass,
    swap_table_for_precursor,
)

PREDICTION_COLUMNS = ["peptide_prediction_detokenized_unmodified", "score"]
PREDICTION_COLUMNS_WITH_BAGS = [*PREDICTION_COLUMNS, "sequence_with_bags"]

WELL_POSITION_PATTERN = re.compile(r"_([A-H]\d{1,2})(?:_|$)")


def _distinct_realizations_up_to(bag: Counter, maximum: int | None) -> int:
    """Count multiset orderings, stopping as soon as a finite maximum is exceeded."""
    assert maximum is None or maximum >= 0
    total = 1
    placed = 0
    for count in sorted(bag.values(), reverse=True):
        assert count > 0, "bag residue counts must be positive"
        choose = min(placed, count)
        combination = 1
        for index in range(1, choose + 1):
            combination = combination * (placed + count - index + 1) // index
            if maximum is not None and combination > maximum // total:
                return maximum + 1
        total *= combination
        placed += count
    return total


def distinct_realizations(bag: Counter) -> int:
    """Return how many distinct orderings a bag of unresolved residues has.

    The multinomial coefficient, not ``k!``: a bag is a multiset, so repeated residues
    collapse orderings that are the same string. ``[AAG]`` has three, not six.

    Parameters
    ----------
    bag : collections.Counter
        Residue counts for one unresolved region.

    Returns
    -------
    int
        Number of distinct orderings.

    Example
    -------
    >>> from collections import Counter
    >>> from alphanovo.cli.extend_fasta import distinct_realizations
    >>> distinct_realizations(Counter("QV")), distinct_realizations(Counter("AAG"))
    (2, 3)
    """
    return _distinct_realizations_up_to(bag, None)


def expand_bag_pattern(pattern: str, max_realizations: int) -> list[str]:
    """Return every sequence an anchor-bag pattern could stand for, or none if too many.

    A bag states that the spectrum fixed a region's composition but not its order, so the
    honest library entry is not one guess but every ordering the model left open. The
    search then decides between them against real spectra, which is the only evidence that
    can. Peptides whose expansion exceeds ``max_realizations`` return an empty list rather
    than a truncated one: an arbitrary subset would assert a resolution nothing supports,
    and the combinatorial tail is unpayable anyway -- a nine-residue bag has tens of
    thousands of orderings.

    The count is checked before anything is generated, so an explosive pattern costs
    arithmetic rather than memory.

    Parameters
    ----------
    pattern : str
        ``sequence_with_bags`` value, e.g. ``KVP[QV]STPTLVEVSR``.
    max_realizations : int
        Largest number of orderings to accept for one peptide.

    Returns
    -------
    list[str]
        Distinct realizations, sorted; empty when over the cap or unparseable.

    Example
    -------
    >>> from alphanovo.cli.extend_fasta import expand_bag_pattern
    >>> expand_bag_pattern("KVP[QV]ST", 24)
    ['KVPQVST', 'KVPVQST']
    >>> expand_bag_pattern("KVP[QV]ST", 1)
    []
    """
    assert max_realizations >= 0, "a realization cap cannot be negative"
    try:
        elements = parse_pattern(pattern)
    except ValueError:
        return []
    if not elements:
        return []
    total = 1
    choices: list[list[str]] = []
    for element in elements:
        if isinstance(element, str):
            choices.append([element])
            continue
        remaining = max_realizations // total
        count = _distinct_realizations_up_to(element, remaining)
        if count > remaining:
            return []
        total *= count
        orderings = list(iter_distinct_orderings(element))
        assert len(orderings) == count, "a bag must yield exactly as many orderings as it was counted for"
        choices.append(orderings)
    return ["".join(parts) for parts in product(*choices)]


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
    use_anchor_bags : bool
        Search partial sequence anchor bags against the reference FASTA.
    mass_equiv : bool
        Exclude peptides with a mass-equivalent reference sequence.
    require_full_coverage : bool
        Require predictions without unresolved anchor bags. Mutually exclusive with
        ``expand_bags_max``: one discards a bagged prediction, the other keeps every
        ordering it allows.
    expand_bags_max : int
        Emit one library entry per distinct ordering of a bagged prediction, for
        predictions with at most this many orderings. Zero disables expansion, which is
        the historical behaviour: the single best-guess sequence is emitted instead.
    remove_precursor_penalty : bool
        Remove the negative precursor-mass penalty before score filtering.
    """

    use_anchor_bags: bool = True
    mass_equiv: bool = True
    require_full_coverage: bool = False
    expand_bags_max: int = 0
    remove_precursor_penalty: bool = False


def _load_filtered_peptides(
    path: Path,
    min_score: float,
    options: FilterOptions,
) -> tuple[list[str], list[str], list[str], int, int, int]:
    """Load a prediction CSV and return peptides passing the score cutoff."""
    load_bags = options.use_anchor_bags or options.require_full_coverage or options.expand_bags_max > 0
    columns = PREDICTION_COLUMNS_WITH_BAGS if load_bags else PREDICTION_COLUMNS
    available_columns = set(pd.read_csv(path, nrows=0).columns)
    load_modified = options.mass_equiv and "peptide_prediction_detokenized" in available_columns
    if load_modified:
        columns = [*columns, "peptide_prediction_detokenized"]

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

    best_guess = df["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper()
    bags = df["sequence_with_bags"].astype(str).str.strip().tolist() if load_bags else []
    modified = df["peptide_prediction_detokenized"].astype(str).str.strip().tolist() if load_modified else []

    if options.expand_bags_max <= 0:
        return [normalize_il(p) for p in best_guess], bags, modified, total, passed_score, passed_coverage

    # An unbagged prediction expands to itself, so the two paths stay one code path and a
    # peptide can never be dropped merely because it had nothing to expand.
    peptides: list[str] = []
    for pattern, guess in zip(bags, best_guess, strict=True):
        if "[" not in pattern:
            peptides.append(normalize_il(guess))
            continue
        peptides.extend(expand_bag_pattern(pattern, options.expand_bags_max))

    return peptides, bags, modified, total, passed_score, passed_coverage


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
    peptide_to_modified: dict[str, set[str]] = field(default_factory=dict)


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
    peptide_to_modified: dict[str, set[str]] = defaultdict(set)
    total_rows = 0
    total_passed_score = 0
    total_passed_coverage = 0

    for path in prediction_paths:
        sample_id = _extract_sample_id(path)
        file_peptides, file_bags, file_modified, rows, passed_score, passed_coverage = _load_filtered_peptides(
            path, min_score, options
        )
        for pep in file_peptides:
            if pep:
                peptide_to_samples[pep].add(sample_id)
        for unmodified, modified in zip(file_peptides, file_modified, strict=False):
            if unmodified and "[Carbamidomethyl@C]" in modified:
                peptide_to_modified[unmodified].add(modified)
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
        peptide_to_modified=dict(peptide_to_modified),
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
    peptide_to_modified: dict[str, set[str]] | None = None,
    tolerance_ppm: float = SWAP_TOLERANCE_PPM,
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
    tolerance_ppm : float
        Mass accuracy assumed when deciding whether a substitution is a real confusion.
        Only substitutions the instrument could not have separated on that peptide count.

    Returns
    -------
    set[str]
        Original peptides that are explained by a mass-equivalent FASTA hit.
    """
    variant_to_peptides: dict[str, set[str]] = {}
    for peptide in peptides:
        # Narrowed per peptide, because the tolerance that decides whether a substitution
        # is a real confusion is relative. R/GV differ by 0.0112 Da: invisible on a 2000 Da
        # peptide at 10 ppm, plainly resolved on an 800 Da one. A single table for all
        # peptides has to assume the worst case and so discards light peptides that the
        # instrument had in fact separated.
        swap_table = swap_table_for_precursor(peptide_neutral_mass(peptide), tolerance_ppm)
        for variant in generate_variants(normalize_il(peptide), swap_table):
            variant_to_peptides.setdefault(variant, set()).add(peptide)

    if peptide_to_modified:
        for peptide in peptides:
            for modified in peptide_to_modified.get(peptide, ()):
                for variant in generate_modified_mass_equivalent_variants(modified):
                    variant_to_peptides.setdefault(normalize_il(variant), set()).add(peptide)

    if not variant_to_peptides:
        return set()

    all_variants = list(variant_to_peptides)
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
    found_by_mass_equiv = (
        _find_mass_equivalent_matches(
            mass_equiv_candidates,
            fasta,
            peptide_to_modified=data.peptide_to_modified,
        )
        if options.mass_equiv
        else set()
    )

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


def _log_filter_summary(result: FilterResult, output_path: Path) -> None:
    """Log the filtering summary report."""
    logger.info("Summary:")
    for line in result.summary_entries:
        logger.info(line)

    stats = result.stats
    if result.options.require_full_coverage:
        filter_str = f"total={stats.total_rows:,} | score_pass={stats.total_passed_score:,} | coverage_pass={stats.total_passed_coverage:,}"
    else:
        filter_str = f"total={stats.total_rows:,} | score_pass={stats.total_passed_score:,}"

    parts = [
        f"Overall: {filter_str}",
        f"unique_after_filters={stats.unique_count:,}",
        f"collapsed={stats.collapsed_count:,}",
        f"exact_match={stats.exact_match:,}",
    ]
    if result.options.use_anchor_bags:
        parts.append(f"bag_match={stats.bag_match:,} (of {stats.bag_patterns_searched:,} searched)")
        parts.append(f"unsearchable_skipped={stats.unsearchable_skipped:,}")
    parts.append(f"mass_equiv={stats.mass_equiv_match:,}")
    parts.append(f"appended={stats.appended:,}")
    logger.info(" | ".join(parts))
    logger.info(f"Wrote augmented FASTA to {output_path}")


def extend_fasta(  # noqa: PLR0913
    prediction_patterns: Iterable[str],
    input_fasta_path: Path,
    output_fasta_path: Path,
    min_score: float,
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
    min_score : float
        Minimum prediction score to retain.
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

    result = filter_novel_peptides(prediction_paths, parse_fasta(input_fasta_path), min_score, options)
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
    min_score: float = typer.Option(..., help="Minimum prediction score to consider."),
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
    expand_bags_max: int = typer.Option(
        default=0,
        help="Emit one entry per distinct ordering of a bagged prediction, for predictions with at "
        "most this many orderings; 0 disables expansion. Cannot be combined with "
        "--require-full-coverage, which discards bagged predictions instead.",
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
) -> None:
    """Filter high-confidence peptides, collapse substrings, and append novel sequences to a FASTA."""
    output_fasta_path = output_fasta.resolve()
    configure_logging(output_fasta_path.with_suffix(".extend_fasta.log"))

    if require_full_coverage and expand_bags_max > 0:
        logger.error("--require-full-coverage discards bagged predictions and --expand-bags-max keeps them; pick one")
        raise typer.Exit(code=1)

    options = FilterOptions(
        use_anchor_bags=use_anchor_bags,
        mass_equiv=mass_equiv,
        require_full_coverage=require_full_coverage,
        expand_bags_max=expand_bags_max,
        remove_precursor_penalty=remove_precursor_penalty,
    )

    try:
        result = extend_fasta(predictions, fasta.resolve(), output_fasta_path, min_score, options, prefix=prefix)
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error
    _log_filter_summary(result, output_fasta_path)


if __name__ == "__main__":
    app()
