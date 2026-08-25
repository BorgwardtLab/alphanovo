"""CLI to extend a FASTA file with high-confidence peptide predictions.

The script aggregates peptide prediction CSV files, filters entries by a minimum
score, collapses substrings to representative sequences, and appends novel
peptides to an existing FASTA while logging a summary report.

Pass multiple prediction files by repeating ``--predictions`` once per file, or by
giving a single quoted glob pattern (e.g. ``--predictions "results/*/predictions.csv"``)
which the tool expands internally.
"""

import ast
import concurrent.futures
import gzip
import multiprocessing
import os
import re
import resource
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag_matcher import (
    is_searchable_pattern,
    normalize_il,
)
from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search, validate_fasta_format
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_bag_matcher import (
    FixedMassQuery,
    clear_query_caches,
    fixed_mass_search,
    query_seed_variant_bound,
)
from alphanovo.utils.mass_equivalent import (
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)

PREDICTION_COLUMNS = ["peptide_prediction_detokenized_unmodified", "score"]
PREDICTION_COLUMNS_WITH_BAGS = [*PREDICTION_COLUMNS, "sequence_with_bags"]

FIXED_MASS_QUERY_CHUNK_SIZE = 10_000
"""Queries per fixed_mass_search call. Bounds the seed-variant position index held in
memory at once; chunks are independent, so results are unaffected."""

HEAVY_QUERY_VARIANT_LIMIT = 100_000
"""Seed-variant fan-out bound above which a query is not searched at all.
Materializing such queries can exhaust process memory, so they are
skipped with a logged count. Their peptides are excluded from FASTA extension because
an unsearched query cannot establish novelty. The bound overestimates, so only true
pathologies are excluded."""


def _process_memory_gib() -> tuple[float, float]:
    """Return current and peak resident set size in GiB (Linux)."""
    current_pages = int(Path("/proc/self/statm").read_text().split()[1])
    current = current_pages * os.sysconf("SC_PAGESIZE") / 2**30
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return current, peak


WELL_POSITION_PATTERN = re.compile(r"_([A-H]\d{1,2})(?:_|$)")
INVALID_PREDICTION_TOKEN_PATTERN = re.compile(r"<(?:unk|sep|mask)>", re.IGNORECASE)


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
    use_fixed_mass : bool
        Match fixed prediction-token masses against reference-side explanations.
    mass_equiv : bool
        Exclude peptides with a mass-equivalent reference sequence.
    require_full_coverage : bool
        Require predictions without unresolved anchor bags.
    remove_precursor_penalty : bool
        Remove the negative precursor-mass penalty before score filtering.
    """

    use_fixed_mass: bool = True
    mass_equiv: bool = True
    require_full_coverage: bool = False
    remove_precursor_penalty: bool = False


def _parse_prediction_tokens(value: object) -> list[int]:
    """Parse one token-ID sequence serialized by pandas CSV output."""
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"Invalid peptide_prediction token-ID list: {value!r}.") from error
    if not isinstance(parsed, (list, tuple)):
        raise TypeError(f"Expected peptide_prediction to contain a token-ID list, got {value!r}.")
    try:
        return [int(token_id) for token_id in parsed]
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid peptide_prediction token-ID list: {value!r}.") from error


def _load_filtered_peptides(
    path: Path,
    min_score: float,
    options: FilterOptions,
) -> tuple[list[str], list[tuple[str, str] | None], list[str], int, int, int, int]:
    """Load a prediction CSV and return peptides passing the score cutoff."""
    load_bags = options.use_fixed_mass or options.require_full_coverage
    columns = PREDICTION_COLUMNS_WITH_BAGS if load_bags else PREDICTION_COLUMNS
    if options.use_fixed_mass:
        columns = [*columns, "peptide_prediction"]
    available_columns = set(pd.read_csv(path, nrows=0).columns)
    load_modified = (
        options.mass_equiv and not options.use_fixed_mass and "peptide_prediction_detokenized" in available_columns
    )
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

    invalid_mask = (
        df["peptide_prediction_detokenized_unmodified"]
        .astype(str)
        .str.contains(
            INVALID_PREDICTION_TOKEN_PATTERN,
            na=False,
        )
    )
    invalid_dropped = int(invalid_mask.sum())
    df = df[~invalid_mask]

    peptides = df["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper().tolist()
    peptides = [normalize_il(p) for p in peptides]
    patterns = df["sequence_with_bags"].astype(str).str.strip().tolist() if load_bags else []
    modified = df["peptide_prediction_detokenized"].astype(str).str.strip().tolist() if load_modified else []
    mass_query_rows: list[tuple[str, str] | None]
    if options.use_fixed_mass:
        token_values = df["peptide_prediction"].astype(str).tolist()
        mass_query_rows = [
            (pattern if pattern and pattern != "nan" else peptide, tokens)
            for peptide, pattern, tokens in zip(peptides, patterns, token_values, strict=True)
        ]
    else:
        mass_query_rows = [None] * len(peptides)

    return peptides, mass_query_rows, modified, total, passed_score, passed_coverage, invalid_dropped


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
    label: str,
    total: int,
    passed_score: int,
    passed_coverage: int | None = None,
    invalid_dropped: int = 0,
) -> str:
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
    parts = [f"- {label}: total={total:,}", f"score_pass={passed_score:,}"]
    if passed_coverage is not None and passed_coverage != passed_score:
        parts.append(f"coverage_pass={passed_coverage:,}")
    if invalid_dropped:
        parts.append(f"invalid_dropped={invalid_dropped:,}")
    return " | ".join(parts)


def _partition_queries_by_seed_bound(
    queries: Iterable[FixedMassQuery],
) -> tuple[list[FixedMassQuery], list[FixedMassQuery], list[FixedMassQuery]]:
    """Partition fixed-mass queries into zero-seed, searchable, and heavy groups."""
    zero_seed_queries: list[FixedMassQuery] = []
    light_queries: list[FixedMassQuery] = []
    heavy_queries: list[FixedMassQuery] = []
    for query in queries:
        seed_bound = query_seed_variant_bound(query)
        if seed_bound == 0:
            target = zero_seed_queries
        elif seed_bound > HEAVY_QUERY_VARIANT_LIMIT:
            target = heavy_queries
        else:
            target = light_queries
        target.append(query)
    return zero_seed_queries, light_queries, heavy_queries


def _perform_fixed_mass_search(
    not_found_exact: set[str],
    peptide_to_mass_queries: dict[str, set[tuple[str, str]]],
    fasta: dict[str, str],
    workers: int,
) -> tuple[set[str], set[str], int]:
    """Search fixed prediction masses for peptides not found by exact match.

    Fixed-mass queries are materialized here, once per unique searchable
    ``(pattern, serialized token IDs)`` pair, so per-row token lists are never
    parsed for peptides already settled by exact matching or the searchability
    rule. Query chunks are independent; with ``workers > 1`` they run in a
    spawn-based process pool that receives the parsed FASTA once per worker.

    Returns
    -------
    tuple[set[str], set[str], int]
        (found_by_fixed_mass, unsearchable_peptides, patterns_searched_count)
    """
    pair_to_peptides: dict[tuple[str, str], set[str]] = defaultdict(set)
    unsearchable: set[str] = set()

    for peptide in not_found_exact:
        pairs = peptide_to_mass_queries.get(peptide, set())
        searchable = {pair for pair in pairs if is_searchable_pattern(pair[0])}
        for pair in searchable:
            pair_to_peptides[pair].add(peptide)
        if pairs and not searchable:
            unsearchable.add(peptide)

    if not pair_to_peptides:
        return set(), unsearchable, 0

    alphabet = Alphabet()
    query_to_peptides: dict[FixedMassQuery, set[str]] = defaultdict(set)
    for (pattern, tokens), peptides in pair_to_peptides.items():
        query = FixedMassQuery.from_tokens(pattern, _parse_prediction_tokens(tokens), alphabet)
        query_to_peptides[query].update(peptides)

    ordered_queries = sorted(query_to_peptides, key=lambda query: (query.pattern, query.residue_masses))
    zero_seed_queries, light_queries, heavy_queries = _partition_queries_by_seed_bound(ordered_queries)
    if zero_seed_queries:
        zero_seed_peptides = set().union(*(query_to_peptides[query] for query in zero_seed_queries))
        unsearchable.update(zero_seed_peptides)
        logger.warning(
            f"Skipping {len(zero_seed_queries):,} queries with no usable resolved seed; excluding "
            f"their {len(zero_seed_peptides):,} peptides from FASTA extension."
        )

    if heavy_queries:
        heavy_peptides = set().union(*(query_to_peptides[query] for query in heavy_queries))
        unsearchable.update(heavy_peptides)
        logger.warning(
            f"Skipping {len(heavy_queries):,} queries whose seed fan-out bound exceeds "
            f"{HEAVY_QUERY_VARIANT_LIMIT:,}; indexing them is memory-unsafe. Excluding "
            f"their {len(heavy_peptides):,} peptides from FASTA extension."
        )

    chunks = [
        light_queries[chunk_start : chunk_start + FIXED_MASS_QUERY_CHUNK_SIZE]
        for chunk_start in range(0, len(light_queries), FIXED_MASS_QUERY_CHUNK_SIZE)
    ]
    found_by_fixed_mass: set[str] = set()
    searched = 0
    for chunk, (matched_queries, worker_peak_gib) in zip(chunks, _search_chunks(chunks, fasta, workers), strict=True):
        searched += len(chunk)
        for query in matched_queries:
            found_by_fixed_mass.update(query_to_peptides[query])
        current_gib, peak_gib = _process_memory_gib()
        logger.info(
            f"Fixed-mass chunk {searched:,}/{len(light_queries):,} queries: "
            f"{len(found_by_fixed_mass):,} peptides matched so far | "
            f"rss={current_gib:.1f}GiB peak={peak_gib:.1f}GiB worker_peak={worker_peak_gib:.1f}GiB"
        )

    return found_by_fixed_mass, unsearchable, len(light_queries)


_WORKER_STATE: dict[str, dict[str, str]] = {}


def _init_search_worker(fasta: dict[str, str]) -> None:
    """Provide the parsed FASTA to a spawned pool worker."""
    _WORKER_STATE["fasta"] = fasta


def _search_chunk_worker(chunk: list[FixedMassQuery]) -> tuple[set[FixedMassQuery], float]:
    """Search one chunk against the worker FASTA and report peak memory."""
    fasta = _WORKER_STATE.get("fasta")
    if fasta is None:
        raise RuntimeError("Worker FASTA is not set; _search_chunk_worker requires an initialized FASTA.")
    _, query_to_proteins, _ = fixed_mass_search(chunk, fasta, find_any=True)
    clear_query_caches()
    _, peak_gib = _process_memory_gib()
    return set(query_to_proteins), peak_gib


def _search_chunks(
    chunks: list[list[FixedMassQuery]],
    fasta: dict[str, str],
    workers: int,
) -> Iterable[tuple[set[FixedMassQuery], float]]:
    """Yield per-chunk matched queries, in order, sequentially or via a spawn pool.

    Workers are spawned rather than forked: the matcher imports torch, and forking
    a process with live library threads deadlocked the pool after its first wave of
    tasks. Spawned workers receive the parsed FASTA once via the initializer.

    A worker dying (e.g. OOM-killed) breaks the executor instead of hanging the
    run; chunks whose results were lost are re-run sequentially in the parent so
    the search stays complete, with a warning identifying the offending chunks.
    """
    _WORKER_STATE["fasta"] = fasta
    try:
        pool_size = min(workers, len(chunks))
        if pool_size <= 1:
            for chunk in chunks:
                yield _search_chunk_worker(chunk)
            return
        context = multiprocessing.get_context("spawn")
        results: dict[int, tuple[set[FixedMassQuery], float]] = {}
        try:
            with concurrent.futures.ProcessPoolExecutor(
                pool_size,
                mp_context=context,
                initializer=_init_search_worker,
                initargs=(fasta,),
            ) as executor:
                futures = {executor.submit(_search_chunk_worker, chunk): index for index, chunk in enumerate(chunks)}
                for future in concurrent.futures.as_completed(futures):
                    results[futures[future]] = future.result()
        except concurrent.futures.process.BrokenProcessPool:
            lost = sorted(set(range(len(chunks))) - set(results))
            logger.warning(
                f"Worker pool broke (worker died, likely out-of-memory); re-running chunks {lost} sequentially."
            )
        for index, chunk in enumerate(chunks):
            if index not in results:
                logger.warning(f"Re-running lost chunk {index} ({len(chunk):,} queries) sequentially")
                results[index] = _search_chunk_worker(chunk)
            yield results[index]
    finally:
        _WORKER_STATE.pop("fasta", None)


@dataclass
class _AggregatedData:
    """Container for aggregated prediction data.

    Tokenized rows stay as raw ``(pattern, serialized token IDs)`` string pairs so that
    fixed-mass queries are only materialized for peptides that survive exact and
    searchability filtering. A row without bags uses its fully resolved peptide as
    the pattern.
    """

    peptides: list[str]
    peptide_to_mass_queries: dict[str, set[tuple[str, str]]]
    summary_entries: list[str]
    total_rows: int
    total_passed_score: int
    total_passed_coverage: int
    total_invalid_dropped: int
    peptide_to_samples: dict[str, set[str]] = field(default_factory=dict)
    peptide_to_modified: dict[str, set[str]] = field(default_factory=dict)
    swap_eligible_peptides: set[str] = field(default_factory=set)
    """Legacy peptides whose files lack token masses and whose visible letters may
    therefore be used to generate mass-equivalent variants."""


def _classify_modified_rows(
    file_peptides: list[str],
    file_modified: list[str],
    peptide_to_modified: dict[str, set[str]],
    swap_eligible_peptides: set[str],
) -> None:
    """Record legacy CAM strings and swap eligibility when token masses are absent.

    Tokenized rows are handled exclusively by reference-side fixed-mass matching.
    For legacy rows, CAM variant strings are recorded only when carbamidomethyl is the sole
    modification: ``generate_modified_mass_equivalent_variants`` restores every
    other modified token to its canonical residue, which silently drops that
    token's mass delta.

    Legacy files without either source of modification evidence keep blanket
    eligibility, under the documented assumption that they contain unmodified
    predictions.
    """
    if not file_modified:
        swap_eligible_peptides.update(peptide for peptide in file_peptides if peptide)
        return
    for unmodified, modified in zip(file_peptides, file_modified, strict=True):
        if not unmodified:
            continue
        if "[Carbamidomethyl@C]" in modified and "[" not in modified.replace("[Carbamidomethyl@C]", ""):
            peptide_to_modified[unmodified].add(modified)
        if "[" not in modified:
            swap_eligible_peptides.add(unmodified)


def _aggregate_predictions(
    prediction_paths: list[Path],
    min_score: float,
    options: FilterOptions,
) -> _AggregatedData:
    """Aggregate peptides from all prediction files."""
    peptides: list[str] = []
    peptide_to_mass_queries: dict[str, set[tuple[str, str]]] = defaultdict(set)
    summary_entries: list[str] = []
    peptide_to_samples: dict[str, set[str]] = defaultdict(set)
    peptide_to_modified: dict[str, set[str]] = defaultdict(set)
    swap_eligible_peptides: set[str] = set()
    total_rows = 0
    total_passed_score = 0
    total_passed_coverage = 0
    total_invalid_dropped = 0

    for path in prediction_paths:
        sample_id = _extract_sample_id(path)
        (
            file_peptides,
            file_mass_query_rows,
            file_modified,
            rows,
            passed_score,
            passed_coverage,
            invalid_dropped,
        ) = _load_filtered_peptides(path, min_score, options)
        for pep in file_peptides:
            if pep:
                peptide_to_samples[pep].add(sample_id)
        if options.mass_equiv and not options.use_fixed_mass:
            _classify_modified_rows(
                file_peptides,
                file_modified,
                peptide_to_modified,
                swap_eligible_peptides,
            )
        for peptide, mass_query_row in zip(file_peptides, file_mass_query_rows, strict=True):
            if peptide and mass_query_row is not None:
                peptide_to_mass_queries[peptide].add(mass_query_row)
        peptides.extend(file_peptides)
        summary_entries.append(
            build_summary_line(
                path.name,
                rows,
                passed_score,
                passed_coverage if options.require_full_coverage else None,
                invalid_dropped,
            )
        )
        total_rows += rows
        total_passed_score += passed_score
        total_passed_coverage += passed_coverage
        total_invalid_dropped += invalid_dropped

    return _AggregatedData(
        peptides=[peptide for peptide in peptides if peptide],
        peptide_to_mass_queries=dict(peptide_to_mass_queries),
        summary_entries=summary_entries,
        total_rows=total_rows,
        total_passed_score=total_passed_score,
        total_passed_coverage=total_passed_coverage,
        total_invalid_dropped=total_invalid_dropped,
        peptide_to_samples=dict(peptide_to_samples),
        peptide_to_modified=dict(peptide_to_modified),
        swap_eligible_peptides=swap_eligible_peptides,
    )


@dataclass
class FilterStats:
    """Statistics from the filtering pipeline."""

    total_rows: int
    total_passed_score: int
    total_passed_coverage: int
    invalid_dropped: int
    unique_count: int
    collapsed_count: int
    exact_match: int
    fixed_mass_match: int
    fixed_mass_queries_searched: int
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
    swap_eligible: set[str],
    peptide_to_modified: dict[str, set[str]] | None = None,
) -> set[str]:
    """Find peptides whose mass-equivalent variants exist in the FASTA.

    Generates two kinds of variants for legacy input without prediction-token masses:

    1. Swap-table variants such as GV/A and deamidation equivalences. These are
       generated only for ``swap_eligible`` peptides. Tokenized rows never reach
       this path.
    2. Carbamidomethyl-to-CG/GC variants, because carbamidomethyl has the same
       nominal mass as glycine. These are generated only when modified peptide
       strings are available.

    Parameters
    ----------
    peptides : set[str]
        Original peptide sequences to check.
    fasta : dict[str, str]
        Parsed FASTA as ``{header: sequence}`` mapping.
    swap_eligible : set[str]
        Legacy peptides whose input rows do not provide prediction-token masses.
    peptide_to_modified : dict[str, set[str]] | None
        Mapping from unmodified peptides to modified prediction strings.

    Returns
    -------
    set[str]
        Original peptides that are explained by a mass-equivalent FASTA hit.
    """
    swap_table = build_swap_table()

    variant_to_peptides: dict[str, set[str]] = {}
    for peptide in peptides & swap_eligible:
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
    workers: int = 8,
) -> FilterResult:
    """Run the full peptide filtering pipeline.

    Loads predictions, deduplicates, collapses substrings, then filters against
    the reference FASTA via subsequence search, fixed-mass matching, and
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
        Filtering options controlling fixed-mass, mass-equivalent, coverage,
        and precursor penalty behavior.
    workers : int
        Process count for fixed-mass search chunks; 1 runs sequentially.

    Returns
    -------
    FilterResult
        Novel peptides, sample mapping, statistics, and summary entries.
    """
    start = time.perf_counter()
    data = _aggregate_predictions(prediction_paths, min_score, options)
    logger.info(f"Aggregated {len(prediction_paths)} prediction files in {time.perf_counter() - start:.0f}s")

    if not data.peptides:
        logger.warning("No peptides passed the filters.")
        empty_stats = FilterStats(
            total_rows=data.total_rows,
            total_passed_score=data.total_passed_score,
            total_passed_coverage=data.total_passed_coverage,
            invalid_dropped=data.total_invalid_dropped,
            unique_count=0,
            collapsed_count=0,
            exact_match=0,
            fixed_mass_match=0,
            fixed_mass_queries_searched=0,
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

    start = time.perf_counter()
    not_found_exact, _, _ = peptide_search(unique_peptides, fasta, normalizer=normalize_il)
    found_exact = set(unique_peptides) - not_found_exact
    logger.info(
        f"Exact search: {len(found_exact):,}/{len(unique_peptides):,} found in {time.perf_counter() - start:.0f}s"
    )

    start = time.perf_counter()
    found_by_fixed_mass, unsearchable, fixed_mass_queries_searched = (
        _perform_fixed_mass_search(not_found_exact, data.peptide_to_mass_queries, fasta, workers)
        if options.use_fixed_mass and data.peptide_to_mass_queries
        else (set(), set(), 0)
    )
    if options.use_fixed_mass:
        logger.info(
            f"Fixed-mass search: {len(found_by_fixed_mass):,} peptides found "
            f"({fixed_mass_queries_searched:,} queries) in {time.perf_counter() - start:.0f}s"
        )

    start = time.perf_counter()
    mass_equiv_candidates = not_found_exact - found_by_fixed_mass - unsearchable
    found_by_mass_equiv = (
        _find_mass_equivalent_matches(
            mass_equiv_candidates,
            fasta,
            data.swap_eligible_peptides,
            peptide_to_modified=data.peptide_to_modified,
        )
        if options.mass_equiv
        else set()
    )
    if options.mass_equiv:
        logger.info(f"Mass-equivalent search: {len(found_by_mass_equiv):,} found in {time.perf_counter() - start:.0f}s")

    # A representative is "covered" if ANY of its originals was found
    all_found = found_exact | found_by_fixed_mass | found_by_mass_equiv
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
        invalid_dropped=data.total_invalid_dropped,
        unique_count=len(unique_peptides),
        collapsed_count=len(representatives),
        exact_match=len(found_exact),
        fixed_mass_match=len(found_by_fixed_mass),
        fixed_mass_queries_searched=fixed_mass_queries_searched,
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
        f"invalid_dropped={stats.invalid_dropped:,}",
        f"unique_after_filters={stats.unique_count:,}",
        f"collapsed={stats.collapsed_count:,}",
        f"exact_match={stats.exact_match:,}",
    ]
    if result.options.use_fixed_mass:
        parts.append(f"fixed_mass_match={stats.fixed_mass_match:,} (of {stats.fixed_mass_queries_searched:,} searched)")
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
    workers: int = 8,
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
    workers : int
        Process count for fixed-mass search chunks; 1 runs sequentially.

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

    result = filter_novel_peptides(prediction_paths, parse_fasta(input_fasta_path), min_score, options, workers)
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
    use_fixed_mass: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Use fixed prediction-token masses to find reference matches, including unresolved bags. "
        "Requires sequence_with_bags and peptide_prediction columns in predictions CSV.",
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
    workers: int = typer.Option(
        8,
        help="Process count for fixed-mass search chunks (spawned process pool). Each worker holds one "
        "chunk's proteome index, so memory scales roughly linearly; use 1 for sequential.",
    ),
) -> None:
    """Filter high-confidence peptides, collapse substrings, and append novel sequences to a FASTA."""
    output_fasta_path = output_fasta.resolve()
    configure_logging(output_fasta_path.with_suffix(".extend_fasta.log"))

    options = FilterOptions(
        use_fixed_mass=use_fixed_mass,
        mass_equiv=mass_equiv,
        require_full_coverage=require_full_coverage,
        remove_precursor_penalty=remove_precursor_penalty,
    )

    try:
        result = extend_fasta(
            predictions, fasta.resolve(), output_fasta_path, min_score, options, prefix=prefix, workers=workers
        )
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error
    _log_filter_summary(result, output_fasta_path)


if __name__ == "__main__":
    app()
