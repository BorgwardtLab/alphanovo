"""Append peptide predictions that the reference does not explain to a FASTA.

A prediction is explained when its I/L-normalised sequence, one of its anchor-bag patterns or a
mass-equivalent variant occurs in the reference, and one of its predicted modification forms can
be placed on that reference spelling. Unexplained predictions above the score cutoff are appended
as ``{prefix}_{n}`` entries. ``<output>.extend_manifest.json`` maps every appended entry to the
predicted sequences and samples behind it. ``<output>.reference_forms.tsv`` lists, for every
explained prediction, the reference spelling with the modifications that make it weigh what the
predicted form weighs, so a spectral library can search the reference peptide as it was predicted.

Pass several prediction files by repeating ``--predictions`` or by one quoted glob pattern.
"""

import gzip
import json
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.constants.search import APPENDED_PREFIX
from alphanovo.tokenizers import Alphabet
from alphanovo.tokenizers.tokenizers import encode_predictions
from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_locations,
    anchor_bag_matches,
    is_searchable_pattern,
)
from alphanovo.utils.data import (
    PREDICTION_COLUMN_ACQUISITION,
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
)
from alphanovo.utils.fasta_mapping import matched_peptides, parse_fasta, peptide_search, validate_fasta_format
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import (
    CAM_MODIFICATION,
    PYROGLUTAMATE,
    READINGS,
    MassEquivalentSearchOptions,
    anchor_bag_reference_forms,
    build_swap_table,
    matching_mass_equivalent_variants,
    reference_forms,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.plate_wells import row_samples

REFERENCE_FORM_COLUMNS = ["sequence", "mods", "mod_sites", PREDICTION_COLUMN_PEPTIDE_MODIFIED]
ALPHABET = Alphabet()
LIBRARY_FORM_MODIFICATIONS = frozenset({*READINGS.values(), *PYROGLUTAMATE.values(), CAM_MODIFICATION, "Oxidation@M"})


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


@dataclass(slots=True, kw_only=True)
class FilterOptions:
    """Options for the peptide filtering pipeline.

    Parameters
    ----------
    score_min : float or None
        Minimum prediction score. None applies no cutoff, for predictions already filtered by score.
    use_anchor_bags : bool
        Search partial sequence anchor bags against the reference FASTA.
    use_mass_equiv : bool
        Exclude peptides with a mass-equivalent reference sequence.
    mass_equiv_max_substitutions : int
        Substitutions that may be composed when generating mass-equivalent
        variants. Two reaches reference peptides differing by two independent
        confusions, such as doubly deamidated peptidoforms; every further level
        multiplies the variant count by roughly an order of magnitude.
    mass_equiv_chunk_size : int or None
        Peptides per mass-equivalent search batch. None searches all candidates
        together; smaller batches limit memory use without changing matches.
    carbamidomethyl_amines : bool
        The sample is alkylated with iodoacetamide or chloroacetamide. Exclude peptides that
        are a reference sequence plus one glycine at the start or beside a lysine or histidine,
        which is how a prediction spells carbamidomethyl on a peptide N-terminus or on one of
        these residues; the glycine takes one of the ``mass_equiv_max_substitutions``.
        A predicted carbamidomethyl cysteine is not read as ``CG`` or ``GC``. Turn it off
        for samples without alkylation.
    require_full_coverage : bool
        Append a novel peptide only when one of its predictions has no unresolved
        anchor bag. A noncanonical match is written in the reference's spelling,
        which resolves the bag, so it is appended either way.
    remove_precursor_penalty : bool
        Remove the negative precursor-mass penalty before score filtering.
    canonical_prefixes : tuple of str or None
        Protein ID prefixes of the entries that explain a peptide. None lets every
        reference entry explain it and appends novel peptides only. Another entry is a
        noncanonical match only where a predicted form of the peptide fits its spelling.
    """

    score_min: float | None = None
    use_anchor_bags: bool = True
    use_mass_equiv: bool = True
    mass_equiv_max_substitutions: int = 2
    mass_equiv_chunk_size: int | None = None
    carbamidomethyl_amines: bool = True
    require_full_coverage: bool = False
    remove_precursor_penalty: bool = False
    canonical_prefixes: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class ReferenceMatch:
    """Noncanonical reference entries that explain a predicted peptide.

    Parameters
    ----------
    sequence : str
        The reference's own spelling of the matched window.
    protein : str
        Entry the spelling is taken from: the first matched entry, in sorted order,
        where a matching query locates.
    proteins : tuple of str
        Every noncanonical entry with a window, reached in the peptide's matching layer,
        that a predicted form of the peptide fits.
    forms : frozenset of tuple
        The peptide's predicted forms placed on ``sequence``, each as sorted
        ``(site, AlphaBase name)`` pairs.
    """

    sequence: str
    protein: str
    proteins: tuple[str, ...]
    forms: frozenset[tuple[tuple[int, str], ...]]


def _scored_prediction_rows(
    path: Path, options: FilterOptions, extra_columns: tuple[str, ...] = ()
) -> tuple[pd.DataFrame, int, pd.Series]:
    """Read rows passing the score filter and mark the fully covered observations."""
    prediction_cols = [
        PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
        PREDICTION_COLUMN_PEPTIDE_MODIFIED,
        PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    ]
    prediction_cols_with_bags = [*prediction_cols, PREDICTION_COLUMN_BAGS]

    load_bags = options.use_anchor_bags or options.require_full_coverage
    columns = [*(prediction_cols_with_bags if load_bags else prediction_cols), *extra_columns]
    available_columns = set(pd.read_csv(path, nrows=0).columns)
    pooled = PREDICTION_COLUMN_ACQUISITION in available_columns
    if pooled and PREDICTION_COLUMN_ACQUISITION not in columns:
        columns = [*columns, PREDICTION_COLUMN_ACQUISITION]

    df = pd.read_csv(path, usecols=columns)
    df = df.dropna(subset=prediction_cols)

    scores = df[PREDICTION_COLUMN_UNCALIBRATED_SCORE]
    rows_total = len(df)
    if options.remove_precursor_penalty:
        scores = scores.where(scores >= 0, scores + 1)
    if options.score_min is not None:
        df = df[scores >= options.score_min]
    covered = pd.Series(data=True, index=df.index)
    if options.require_full_coverage:
        bags_column = df[PREDICTION_COLUMN_BAGS]
        missing_bags = bags_column.isna() | (bags_column.astype(str).str.strip() == "")
        if missing_bags.any():
            logger.warning(
                f"{int(missing_bags.sum())} predictions without {PREDICTION_COLUMN_BAGS} count as not covered; "
                "coverage cannot be established for them."
            )
        covered = ~missing_bags & ~bags_column.astype(str).str.contains("[", regex=False)
    return df, rows_total, covered


def load_filtered_prediction_rows(
    path: Path, options: FilterOptions, extra_columns: tuple[str, ...] = ()
) -> tuple[pd.DataFrame, int, int]:
    """Read score- and coverage-filtered prediction rows with any requested source columns."""
    frame, total, covered = _scored_prediction_rows(path, options, extra_columns)
    return frame[covered], total, len(frame)


def prediction_sequences(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return aligned normalized sequences, recorded anchor bags and modified sequences."""
    peptides = [normalize_peptide_sequence(peptide) for peptide in df[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].astype(str)]
    bags = df[PREDICTION_COLUMN_BAGS].astype(str).str.strip().tolist() if PREDICTION_COLUMN_BAGS in df else []
    modified = (
        df[PREDICTION_COLUMN_PEPTIDE_MODIFIED].astype(str).str.strip().tolist()
        if PREDICTION_COLUMN_PEPTIDE_MODIFIED in df
        else []
    )

    return peptides, bags, modified


def _format_samples(samples: set[str] | None) -> str:
    """Format samples set as sorted comma-separated string for FASTA header."""
    if not samples:
        return ""
    return ",".join(sorted(samples, key=lambda s: (s[0], int(s[1:]) if s[1:].isdigit() else 0)))


def _appended_entries(
    peptides: list[str],
    peptide_to_samples: dict[str, set[str]] | None,
    prefix: str,
    noncanonical: dict[str, ReferenceMatch],
) -> dict[str, dict]:
    """Number novel peptides, then the distinct reference spellings of the noncanonical matches."""
    samples = peptide_to_samples or {}
    entries = {
        f"{prefix}_{index}": {
            "class": "novel",
            "sequence": peptide,
            "predicted_sequences": [peptide],
            "matched_protein": None,
            "noncanonical_proteins": [],
            "samples": sorted(samples.get(peptide, ())),
        }
        for index, peptide in enumerate(peptides, start=1)
    }
    by_spelling: dict[str, list[str]] = defaultdict(list)
    for peptide, match in noncanonical.items():
        by_spelling[match.sequence].append(peptide)
    for index, (sequence, predicted) in enumerate(by_spelling.items(), start=1):
        entries[f"{prefix}_nc_{index}"] = {
            "class": "noncanonical",
            "sequence": sequence,
            "predicted_sequences": predicted,
            "matched_protein": noncanonical[predicted[0]].protein,
            "noncanonical_proteins": sorted({protein for p in predicted for protein in noncanonical[p].proteins}),
            "forms": [
                {"mods": ";".join(name for _, name in form), "mod_sites": ";".join(str(site) for site, _ in form)}
                for form in sorted(set().union(*(noncanonical[p].forms for p in predicted)))
            ],
            "samples": sorted(set().union(*(samples.get(p, set()) for p in predicted))),
        }
    return entries


def appended_accession(tag: str) -> str:
    """Name an appended FASTA entry with its tag as both identifier and entry name.

    Parameters
    ----------
    tag : str
        Unique identifier of the appended entry.

    Returns
    -------
    str
        Accession ``a|{tag}|{tag}``.

    Example
    -------
    >>> from alphanovo.cli.extend_fasta import appended_accession
    >>> appended_accession("alphanovo_1")
    'a|alphanovo_1|alphanovo_1'
    """
    return f"{APPENDED_PREFIX}{tag}|{tag}"


def _append_to_fasta(  # noqa: PLR0913
    input_fasta_paths: list[Path],
    output_fasta_path: Path,
    peptides: list[str],
    peptide_to_samples: dict[str, set[str]] | None = None,
    prefix: str = "alphanovo",
    noncanonical: dict[str, ReferenceMatch] | None = None,
) -> dict[str, dict]:
    """Write an augmented FASTA containing the original records and new peptides.

    Parameters
    ----------
    input_fasta_paths : list[pathlib.Path]
        Source FASTAs copied in order before the new peptides.
    output_fasta_path : pathlib.Path
        Destination FASTA file to (re)write.
    peptides : list[str]
        Normalized peptide sequences that should be appended with synthetic
        headers of the form ``>a|{prefix}_{n}|{prefix}_{n}``.
    peptide_to_samples : dict[str, set[str]] | None
        Optional mapping of peptide -> set of sample IDs for header annotation.
    prefix : str
        Prefix for the FASTA header identifiers (default: "alphanovo").
    noncanonical : dict[str, ReferenceMatch] | None
        Predicted peptides explained only by noncanonical entries, appended once per
        reference spelling as ``{prefix}_nc_{n}``.

    Returns
    -------
    dict of str to dict
        Appended accession mapped to its class, sequence, predicted sequences,
        matched entries and samples.
    """
    entries = _appended_entries(peptides, peptide_to_samples, prefix, noncanonical or {})
    with output_fasta_path.open("w", encoding="utf-8") as handle:
        for input_fasta_path in input_fasta_paths:
            if str(input_fasta_path).lower().endswith(".gz"):
                with gzip.open(input_fasta_path, "rt", encoding="utf-8") as source:
                    input_text = source.read()
            else:
                input_text = input_fasta_path.read_text(encoding="utf-8")
            handle.write(input_text)
            if not input_text.endswith("\n"):
                handle.write("\n")
        for tag, entry in entries.items():
            samples_str = _format_samples(set(entry["samples"]))
            if samples_str:
                handle.write(f">{appended_accession(tag)} samples={samples_str}\n{entry['sequence']}\n")
            else:
                handle.write(f">{appended_accession(tag)}\n{entry['sequence']}\n")
    return entries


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
        Rows whose prediction has no unresolved anchor bag (None when coverage is not required).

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
    not_found_exact: Iterable[str],
    peptide_to_bags: dict[str, set[str]],
    fasta: dict[str, str],
    workers: int,
) -> tuple[dict[str, set[str]], set[str], int]:
    """Perform anchor-bag search for peptides not found by exact match.

    A peptide is unsearchable only when it has no fully covered observation and every one of
    its ambiguity patterns is too short to search. A fully covered observation fixes the
    residue order, so its exact and mass-equivalent checks decide; a peptide with any
    searchable pattern is searched, so the found and unsearchable peptides are disjoint.

    Returns
    -------
    tuple[dict[str, set[str]], set[str], int]
        (peptide mapped to its matching patterns, unsearchable_peptides, patterns_searched_count)
    """
    pattern_to_peptides: dict[str, set[str]] = defaultdict(set)
    unsearchable: set[str] = set()
    for peptide in not_found_exact:
        bags = peptide_to_bags.get(peptide, set())
        ambiguous = [bag for bag in bags if "[" in bag]
        searchable = [bag for bag in ambiguous if is_searchable_pattern(bag)]
        for bag in searchable:
            pattern_to_peptides[bag].add(peptide)
        if ambiguous and not searchable and len(ambiguous) == len(bags):
            unsearchable.add(peptide)
    if not pattern_to_peptides:
        return {}, unsearchable, 0

    patterns_to_search = sorted(pattern_to_peptides)
    found_by_bags: dict[str, set[str]] = defaultdict(set)
    for pattern in anchor_bag_matches(patterns_to_search, fasta, workers=workers):
        for peptide in pattern_to_peptides[pattern]:
            found_by_bags[peptide].add(pattern)
    return dict(found_by_bags), unsearchable, len(patterns_to_search)


@dataclass
class _ReferenceMatches:
    """Peptides a reference explains, each with the queries of the first layer that reaches it."""

    queries: dict[str, set[str]]
    exact: set[str]
    bag: set[str]
    mass_equiv: set[str]
    unsearchable: set[str]
    bag_patterns_searched: int


def _match_reference(  # noqa: PLR0913
    peptides: list[str],
    peptide_to_bag: dict[str, set[str]],
    peptide_to_modified: dict[str, set[str]],
    reference: dict[str, str],
    options: FilterOptions,
    workers: int,
) -> _ReferenceMatches:
    """Explain peptides by a reference in three layers, each searching what the earlier ones left.

    The layers are the I/L-normalised sequence, the anchor-bag patterns and the
    mass-equivalent variants. A peptide whose ambiguity patterns are all too short to
    search skips the mass-equivalent layer and stays unexplained.
    """
    queries = {
        peptide: {peptide} for peptide in matched_peptides(peptides, reference, normalize_peptide_sequence, workers)
    }
    exact = set(queries)
    pending = [peptide for peptide in peptides if peptide not in queries]
    by_pattern, unsearchable, bag_patterns_searched = (
        _perform_anchor_bag_search(pending, peptide_to_bag, reference, workers)
        if options.use_anchor_bags and peptide_to_bag
        else ({}, set(), 0)
    )
    queries |= by_pattern
    pending = [peptide for peptide in pending if peptide not in queries and peptide not in unsearchable]
    by_variant = (
        matching_mass_equivalent_variants(
            pending,
            reference,
            peptide_to_modified=peptide_to_modified,
            options=MassEquivalentSearchOptions(
                max_substitutions=options.mass_equiv_max_substitutions,
                chunk_size=options.mass_equiv_chunk_size,
                # Each batch scans the reference across all workers.
                batch_workers=1,
                carbamidomethyl_amines=options.carbamidomethyl_amines,
            ),
            workers=workers,
        )
        if options.use_mass_equiv and pending
        else {}
    )
    queries |= by_variant
    return _ReferenceMatches(queries, exact, set(by_pattern), set(by_variant), unsearchable, bag_patterns_searched)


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
    covered: set[str] = field(default_factory=set)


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
    covered: set[str] = set()
    rows_total = 0
    rows_passed_score = 0
    rows_passed_coverage = 0

    for path in prediction_paths:
        frame, file_rows, coverage = _scored_prediction_rows(path, options)
        file_peptides, file_bags, file_modified = prediction_sequences(frame)
        file_samples = row_samples(frame, path)
        file_passed_score = len(frame)
        file_passed_coverage = int(coverage.sum())
        covered.update(peptide for peptide, full in zip(file_peptides, coverage, strict=True) if full)
        for pep, sample in zip(file_peptides, file_samples, strict=True):
            if pep:
                peptide_to_samples[pep].add(sample)
        for unmodified, modified in zip(file_peptides, file_modified, strict=True):
            if unmodified:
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
        covered=covered,
    )


@dataclass
class FilterStats:
    """Statistics from the filtering pipeline."""

    rows_total: int
    rows_passed_score: int
    rows_passed_coverage: int
    peptide_count_unique: int
    match_exact: int
    match_bag: int
    bag_patterns_searched: int
    unsearchable_skipped: int
    match_mass_equiv: int
    match_without_form: int
    match_noncanonical: int
    reference_forms: int
    reference_forms_left_out: int
    appended: int


@dataclass
class FilterResult:
    """Result of the peptide filtering pipeline."""

    novel_peptides: list[str]
    peptide_to_samples: dict[str, set[str]]
    stats: FilterStats
    noncanonical: dict[str, ReferenceMatch]
    reference_forms: pd.DataFrame
    summary_entries: list[str]
    options: FilterOptions


def _build_peptide_bag_map(peptides: list[str], bags: list[str]) -> dict[str, set[str]]:
    """Keep every observed ambiguity pattern for each normalized peptide."""
    if not bags:
        return {}
    assert len(bags) == len(peptides)
    patterns: dict[str, set[str]] = defaultdict(set)
    for peptide, bag in zip(peptides, bags, strict=True):
        if bag and bag != "nan":
            patterns[peptide].add(bag)
    return dict(patterns)


def _query_windows(queries: set[str], reference: dict[str, str]) -> dict[str, dict[str, tuple[int, int]]]:
    """First window of each query in every entry that contains it, as start and end.

    Peptides and mass-equivalent variants are I/L-normalised substrings. An anchor-bag
    pattern's window comes from :func:`anchor_bag_locations` and gives the reference order
    inside each bag.
    """
    patterns = {query for query in queries if "[" in query}
    sequences = queries - patterns
    _, sequence_proteins, _ = (
        peptide_search(sequences, reference, normalize_peptide_sequence) if sequences else (set(), {}, {})
    )
    windows: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
    for query, proteins in sequence_proteins.items():
        for protein in proteins:
            start = normalize_peptide_sequence(reference[protein]).find(query)
            windows[query][protein] = (start, start + len(query))
    for pattern, matches in anchor_bag_locations(patterns, reference).items():
        for match in matches:
            windows[pattern].setdefault(match.protein_id, (match.start, match.end))
    return dict(windows)


def _reference_spelling(
    queries: set[str],
    windows: dict[str, dict[str, tuple[int, int]]],
    reference: dict[str, str],
    forms: dict[str, set[tuple[tuple[int, str], ...]]],
) -> ReferenceMatch:
    """Raw reference window behind a match, from the first sorted entry and its first sorted query."""
    proteins = sorted(set().union(*(windows[query] for query in queries)))
    protein = proteins[0]
    start, end = windows[min(query for query in queries if protein in windows[query])][protein]
    spelling = reference[protein][start:end]
    return ReferenceMatch(spelling, protein, tuple(proteins), frozenset(forms[spelling]))


def _decoded_forms(modified: set[str]) -> dict[str, tuple[str, tuple[tuple[int, str], ...]]]:
    """Read each detokenized prediction as its sequence and AlphaBase modification sites."""
    ordered = sorted(modified)
    decoded = {}
    for string, tokens in zip(ordered, encode_predictions(ordered, ALPHABET), strict=True):
        _, sequence, mods, sites = ALPHABET.decode_peptidoform(tokens)
        names = [name for name in mods.split(";") if name]
        positions = [int(site) for site in sites.split(";") if site]
        decoded[string] = (sequence, tuple(sorted(zip(positions, names, strict=True))))
    return decoded


def _placed_forms(
    queries: dict[str, set[str]],
    windows: dict[str, dict[str, tuple[int, int]]],
    peptide_to_modified: dict[str, set[str]],
    reference: dict[str, str],
    options: FilterOptions,
) -> Iterator[tuple[str, str, str, tuple[tuple[int, str], ...]]]:
    """Yield peptide, reference spelling, prediction and placed form wherever a predicted form fits.

    Each window a matching query reaches gives a literal spelling, so a library attaching forms by
    literal containment sees every I/L spelling the match covers. A spelling found through an
    anchor-bag pattern may hold a bag's residues in another order. A spelling yields nothing for a
    prediction whose form :func:`reference_forms` or :func:`anchor_bag_reference_forms` cannot
    place on it.
    """
    decoded = _decoded_forms(set().union(*(peptide_to_modified[peptide] for peptide in queries)))
    table = build_swap_table()
    search = MassEquivalentSearchOptions(
        max_substitutions=options.mass_equiv_max_substitutions if options.use_mass_equiv else 0,
        carbamidomethyl_amines=options.carbamidomethyl_amines,
    )
    for peptide, peptide_queries in queries.items():
        spellings = {
            (reference[protein][start:end], "[" in query)
            for query in peptide_queries
            for protein, (start, end) in windows[query].items()
        }
        for modified in peptide_to_modified[peptide]:
            sequence, form = decoded[modified]
            if normalize_peptide_sequence(sequence) != peptide:
                raise ValueError(f"Prediction {modified} does not spell {peptide}")
            for spelling, from_anchor_bag in spellings:
                placements = (
                    anchor_bag_reference_forms(sequence, form, spelling)
                    if from_anchor_bag
                    else reference_forms(sequence, form, spelling, table, search)
                )
                for placed in placements:
                    yield peptide, spelling, modified, placed


def _reference_form_rows(
    matches: _ReferenceMatches,
    peptide_to_modified: dict[str, set[str]],
    reference: dict[str, str],
    options: FilterOptions,
) -> tuple[pd.DataFrame, set[str], int]:
    """Place every predicted form of the matched peptides on each reference spelling that matches.

    A form is written only when the library writes its modifications itself or a reading explains
    them (:data:`LIBRARY_FORM_MODIFICATIONS`). A peptide whose forms all carry another predicted
    modification still counts as reference. Returns the written forms, the peptides that have a
    form, and the number of forms left out.
    """
    windows = _query_windows(set().union(*matches.queries.values()), reference)
    rows = set()
    left_out = set()
    formed = set()
    for peptide, spelling, modified, placed in _placed_forms(
        matches.queries, windows, peptide_to_modified, reference, options
    ):
        names = ";".join(name for _, name in placed)
        sites = ";".join(str(site) for site, _ in placed)
        written = {name for _, name in placed} <= LIBRARY_FORM_MODIFICATIONS
        (rows if written else left_out).add((spelling, names, sites, modified))
        formed.add(peptide)
    return pd.DataFrame(sorted(rows), columns=REFERENCE_FORM_COLUMNS), formed, len(left_out)


def _noncanonical_matches(  # noqa: PLR0913
    peptides: list[str],
    peptide_to_bag: dict[str, set[str]],
    peptide_to_modified: dict[str, set[str]],
    reference: dict[str, str],
    options: FilterOptions,
    workers: int,
) -> dict[str, ReferenceMatch]:
    """Match peptides without a canonical explanation to the noncanonical entries.

    The layered search of :func:`_match_reference` decides which queries explain each
    peptide. Only those queries are then located in the entries, once. A window counts when
    one of the peptide's predicted forms fits its spelling (:func:`_placed_forms`), and those
    windows name the entries and give the reference spelling.
    """
    queries = _match_reference(peptides, peptide_to_bag, peptide_to_modified, reference, options, workers).queries
    if not queries:
        return {}
    windows = _query_windows(set().union(*queries.values()), reference)
    fitting: defaultdict[str, defaultdict[str, set[tuple[tuple[int, str], ...]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for peptide, spelling, _, placed in _placed_forms(queries, windows, peptide_to_modified, reference, options):
        fitting[peptide][spelling].add(placed)
    matches = {}
    for peptide in peptides:
        if peptide not in fitting:
            continue
        located = {
            query: {
                protein: (start, end)
                for protein, (start, end) in windows[query].items()
                if reference[protein][start:end] in fitting[peptide]
            }
            for query in queries[peptide]
        }
        located = {query: entries for query, entries in located.items() if entries}
        matches[peptide] = _reference_spelling(set(located), located, reference, fitting[peptide])
    return matches


def filter_novel_peptides(
    prediction_paths: list[Path],
    fasta: dict[str, str],
    options: FilterOptions,
    workers: int = 1,
) -> FilterResult:
    """Run the full peptide filtering pipeline.

    Loads predictions, deduplicates identical normalized sequences, then filters
    each peptide independently against the reference FASTA via subsequence search,
    anchor-bag matching, and mass-equivalent variant search.

    Parameters
    ----------
    prediction_paths : list[Path]
        Resolved paths to prediction CSV files.
    fasta : dict[str, str]
        Parsed FASTA as ``{header: sequence}`` mapping.
    options : FilterOptions
        Filtering options controlling the score threshold and anchor-bag,
        mass-equivalent, coverage, and precursor penalty behavior.
    workers : int, optional
        Processes scanning disjoint slices of the reference in each search.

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
            match_exact=0,
            match_bag=0,
            bag_patterns_searched=0,
            unsearchable_skipped=0,
            match_mass_equiv=0,
            match_without_form=0,
            match_noncanonical=0,
            reference_forms=0,
            reference_forms_left_out=0,
            appended=0,
        )
        return FilterResult(
            novel_peptides=[],
            peptide_to_samples={},
            stats=empty_stats,
            noncanonical={},
            reference_forms=pd.DataFrame(columns=REFERENCE_FORM_COLUMNS),
            summary_entries=data.summary_entries,
            options=options,
        )

    unique_peptides = [p for p in dict.fromkeys(data.peptides) if p]
    prefixes = None if options.canonical_prefixes is None else tuple(options.canonical_prefixes)
    explaining, other = fasta, {}
    if prefixes is not None:
        explaining = {}
        for key, sequence in fasta.items():
            (explaining if key.startswith(prefixes) else other)[key] = sequence

    canonical = _match_reference(
        unique_peptides, peptide_to_bag, data.peptide_to_modified, explaining, options, workers
    )
    forms, formed, left_out = _reference_form_rows(canonical, data.peptide_to_modified, explaining, options)
    unexplained = [
        peptide for peptide in unique_peptides if peptide not in formed and peptide not in canonical.unsearchable
    ]
    noncanonical = (
        {}
        if prefixes is None
        else _noncanonical_matches(unexplained, peptide_to_bag, data.peptide_to_modified, other, options, workers)
    )
    novel_peptides = [
        peptide
        for peptide in unexplained
        if peptide not in noncanonical and (not options.require_full_coverage or peptide in data.covered)
    ]

    stats = FilterStats(
        rows_total=data.rows_total,
        rows_passed_score=data.rows_passed_score,
        rows_passed_coverage=data.rows_passed_coverage,
        peptide_count_unique=len(unique_peptides),
        match_exact=len(canonical.exact),
        match_bag=len(canonical.bag),
        bag_patterns_searched=canonical.bag_patterns_searched,
        unsearchable_skipped=len(canonical.unsearchable),
        match_mass_equiv=len(canonical.mass_equiv),
        match_without_form=len(canonical.queries.keys() - formed),
        match_noncanonical=len(noncanonical),
        reference_forms=len(forms),
        reference_forms_left_out=left_out,
        appended=len(novel_peptides) + len({match.sequence for match in noncanonical.values()}),
    )

    return FilterResult(
        novel_peptides=novel_peptides,
        peptide_to_samples={peptide: data.peptide_to_samples[peptide] for peptide in [*novel_peptides, *noncanonical]},
        stats=stats,
        noncanonical=noncanonical,
        reference_forms=forms,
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
        f"match_exact={stats.match_exact:,}",
    ]
    if result.options.use_anchor_bags:
        parts.append(f"match_bag={stats.match_bag:,} (of {stats.bag_patterns_searched:,} searched)")
        parts.append(f"unsearchable_skipped={stats.unsearchable_skipped:,}")
    parts.append(f"match_mass_equiv={stats.match_mass_equiv:,}")
    parts.append(f"match_without_form={stats.match_without_form:,}")
    if result.options.canonical_prefixes is not None:
        parts.append(f"match_noncanonical={stats.match_noncanonical:,}")
    parts.append(f"reference_forms={stats.reference_forms:,} (left out {stats.reference_forms_left_out:,})")
    parts.append(f"appended={stats.appended:,}")
    logger.info(" | ".join(parts))
    logger.info(f"Wrote augmented FASTA to {output_path}")


def load_reference_fasta(input_fasta_paths: list[Path]) -> dict[str, str]:
    """Load validated reference proteins, rejecting conflicting accessions.

    Parameters
    ----------
    input_fasta_paths : list of Path
        Plain or gzip-compressed reference FASTAs.

    Returns
    -------
    dict of str to str
        Protein accessions and sequences from every supplied reference.
    """
    if not input_fasta_paths:
        raise ValueError("At least one reference FASTA is required.")

    reference: dict[str, str] = {}
    for path in input_fasta_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Reference FASTA not found: {path}")
        is_valid, message = validate_fasta_format(path)
        if not is_valid:
            raise ValueError(f"Reference FASTA validation failed for {path}: {message}")
        for protein_id, sequence in parse_fasta(path).items():
            if protein_id in reference and reference[protein_id] != sequence:
                raise ValueError(f"Conflicting sequences for protein ID {protein_id!r} in {path}")
            reference[protein_id] = sequence

    return reference


def extend_fasta(  # noqa: PLR0913
    prediction_patterns: Iterable[str],
    input_fasta_paths: list[Path],
    output_fasta_path: Path,
    options: FilterOptions,
    prefix: str = "alphanovo",
    workers: int = 1,
) -> FilterResult:
    """Combine reference FASTAs and append filtered novel peptide predictions.

    With canonical prefixes, only entries whose ID starts with one of them explain a peptide. A
    peptide that reaches only other entries is appended once per reference spelling of the matched
    window as ``{prefix}_nc_{n}``, so the search scores the reference peptide itself.

    Parameters
    ----------
    prediction_patterns : Iterable[str]
        Prediction CSV paths or glob patterns.
    input_fasta_paths : list[pathlib.Path]
        Reference FASTAs, including any contaminant databases, in output order.
        Plain and gzip-compressed inputs can be mixed.
    output_fasta_path : pathlib.Path
        Destination for the augmented FASTA.
    options : FilterOptions
        Controls for filtering and reference matching.
    prefix : str
        Prefix used in synthetic FASTA headers.
    workers : int, optional
        Processes scanning disjoint slices of the reference in each search.

    Returns
    -------
    FilterResult
        Filtering result for the peptides appended to ``output_fasta_path``.

    Raises
    ------
    FileNotFoundError
        If any reference FASTA does not exist.
    ValueError
        If no prediction files resolve, no references are given, a FASTA is
        invalid, references disagree on a protein ID's sequence, or the output
        would overwrite an input.
    """
    prediction_paths = resolve_prediction_paths(prediction_patterns)
    if not prediction_paths:
        raise ValueError("No prediction files matched the supplied paths or glob patterns.")
    for input_fasta_path in input_fasta_paths:
        if output_fasta_path.resolve() == input_fasta_path.resolve() or (
            output_fasta_path.exists() and output_fasta_path.samefile(input_fasta_path)
        ):
            raise ValueError(f"Output FASTA must not overwrite a reference: {input_fasta_path}")

    reference = load_reference_fasta(input_fasta_paths)
    result = filter_novel_peptides(prediction_paths, reference, options, workers)
    entries = _append_to_fasta(
        input_fasta_paths,
        output_fasta_path,
        result.novel_peptides,
        result.peptide_to_samples,
        prefix=prefix,
        noncanonical=result.noncanonical,
    )
    output_fasta_path.with_suffix(".extend_manifest.json").write_text(json.dumps(entries, indent=1) + "\n")
    result.reference_forms.to_csv(output_fasta_path.with_suffix(".reference_forms.tsv"), sep="\t", index=False)
    return result


app = typer.Typer()


@app.command()
def main(  # noqa: PLR0913
    predictions: list[str] = typer.Option(
        ...,
        help="Paths or glob patterns to predictions.csv files. Repeat the flag for "
        "multiple files, or pass a single quoted glob pattern.",
    ),
    fasta: list[Path] = typer.Option(
        ...,
        help="Reference FASTA files to combine and extend. Repeat for multiple references or contaminant databases.",
    ),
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
    mass_equiv_max_substitutions: int = typer.Option(
        2,
        help="Substitutions composed per mass-equivalent variant. Two catches reference peptides differing "
        "by two confusions, such as doubly deamidated peptidoforms; each further level multiplies the "
        "variant count by roughly an order of magnitude.",
    ),
    carbamidomethyl_amines: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="The sample is alkylated with iodoacetamide or chloroacetamide. Remove peptides that are a "
        "reference sequence plus one glycine at the start or beside a lysine or histidine, the "
        "spelling of carbamidomethyl on these sites; the glycine takes one of the mass-equivalent "
        "substitutions. A predicted carbamidomethyl cysteine is not read as CG or GC. Turn it off for samples "
        "without alkylation.",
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
    workers: int = typer.Option(1, min=1, help="Processes scanning disjoint slices of the reference."),
) -> None:
    """Filter high-confidence peptides independently and append novel sequences to a FASTA."""
    output_fasta_path = output_fasta.resolve()
    configure_logging(log_file or output_fasta_path.with_suffix(".extend_fasta.log"))

    options = FilterOptions(
        score_min=score_min,
        use_anchor_bags=use_anchor_bags,
        use_mass_equiv=mass_equiv,
        mass_equiv_max_substitutions=mass_equiv_max_substitutions,
        carbamidomethyl_amines=carbamidomethyl_amines,
        require_full_coverage=require_full_coverage,
        remove_precursor_penalty=remove_precursor_penalty,
    )

    try:
        result = extend_fasta(
            predictions, [path.resolve() for path in fasta], output_fasta_path, options, prefix=prefix, workers=workers
        )
    except (FileNotFoundError, ValueError) as error:
        logger.error(str(error))
        raise typer.Exit(code=1) from error
    _log_filter_summary(result, output_fasta_path)


if __name__ == "__main__":
    app()
