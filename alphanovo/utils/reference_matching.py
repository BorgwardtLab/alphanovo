"""Match predicted peptides to a reference and place their predicted forms on it.

A peptide is explained when its I/L-normalised sequence, one of its anchor-bag patterns or a
mass-equivalent variant occurs in the reference. The queries that explain it are located in the
reference entries, and every predicted modification form that fits a reference spelling is placed
on that spelling.
"""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import pandas as pd

from alphanovo.tokenizers import Alphabet
from alphanovo.tokenizers.tokenizers import decode_prediction_form, encode_predictions
from alphanovo.utils.anchor_bag_matcher import (
    anchor_bag_locations,
    anchor_bag_matches,
    is_searchable_pattern,
)
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_MODIFIED
from alphanovo.utils.fasta_mapping import matched_peptides, peptide_search
from alphanovo.utils.mass_equivalent import (
    CAM_MODIFICATION,
    PYROGLUTAMATE,
    READINGS,
    Form,
    MassEquivalentSearchOptions,
    anchor_bag_reference_forms,
    build_swap_table,
    matching_mass_equivalent_variants,
    reference_forms,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

REFERENCE_FORM_COLUMNS = ["sequence", "mods", "mod_sites", PREDICTION_COLUMN_PEPTIDE_MODIFIED]
ALPHABET = Alphabet()
LIBRARY_FORM_MODIFICATIONS = frozenset({*READINGS.values(), *PYROGLUTAMATE.values(), CAM_MODIFICATION, "Oxidation@M"})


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
    forms: frozenset[Form]


@dataclass(frozen=True, slots=True)
class PeptideEvidence:
    """Deduplicated peptides with their observed anchor-bag patterns and modified predictions."""

    peptides: list[str]
    bags: dict[str, set[str]]
    modified: dict[str, set[str]]


def perform_anchor_bag_search(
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


type _Spellings = dict[str, list[tuple[str, str]]]


@dataclass
class _ReferenceMatches:
    """Queries and literal reference spellings reached by each peptide's matching layer."""

    queries: dict[str, set[str]]
    spellings: _Spellings
    exact: set[str]
    bag: set[str]
    mass_equiv: set[str]
    unsearchable: set[str]
    bag_patterns_searched: int


def match_reference(
    evidence: PeptideEvidence,
    reference: dict[str, str],
    options: FilterOptions,
    workers: int,
) -> _ReferenceMatches:
    """Explain peptides by a reference in three layers, each searching what the earlier ones left.

    An anchor-bag match must accommodate an observed form before it can rule out the
    mass-equivalent search. Peptides with only unsearchable patterns skip both layers.
    """
    queries = {
        peptide: {peptide}
        for peptide in matched_peptides(evidence.peptides, reference, normalize_peptide_sequence, workers)
    }
    exact = set(queries)
    pending = [peptide for peptide in evidence.peptides if peptide not in queries]
    by_pattern, unsearchable, bag_patterns_searched = (
        perform_anchor_bag_search(pending, evidence.bags, reference, workers)
        if options.use_anchor_bags and evidence.bags
        else ({}, set(), 0)
    )
    spellings = _query_spellings(set().union(*by_pattern.values()), reference)
    if by_pattern:
        fitted = {p for p, *_ in _placed_forms(by_pattern, spellings, evidence.modified, options)}
        by_pattern = {p: patterns for p, patterns in by_pattern.items() if p in fitted}
        queries |= by_pattern
    pending = [peptide for peptide in pending if peptide not in queries and peptide not in unsearchable]
    by_variant = (
        matching_mass_equivalent_variants(
            pending,
            reference,
            peptide_to_modified=evidence.modified,
            options=MassEquivalentSearchOptions(
                max_substitutions=options.mass_equiv_max_substitutions,
                chunk_size=options.mass_equiv_chunk_size,
                carbamidomethyl_amines=options.carbamidomethyl_amines,
            ),
            workers=workers,
        )
        if options.use_mass_equiv and pending
        else {}
    )
    queries |= by_variant
    spellings |= _query_spellings(exact.union(*by_variant.values()), reference)
    return _ReferenceMatches(
        queries, spellings, exact, set(by_pattern), set(by_variant), unsearchable, bag_patterns_searched
    )


def build_peptide_bag_map(peptides: list[str], bags: list[str]) -> dict[str, set[str]]:
    """Keep every observed ambiguity pattern for each normalized peptide."""
    if not bags:
        return {}
    assert len(bags) == len(peptides)
    patterns: dict[str, set[str]] = defaultdict(set)
    for peptide, bag in zip(peptides, bags, strict=True):
        if bag and bag != "nan":
            patterns[peptide].add(bag)
    return dict(patterns)


def _query_spellings(queries: set[str], reference: dict[str, str]) -> _Spellings:
    """Keep the protein and sequence for each hit, including repeated bag matches within a protein."""
    patterns = {query for query in queries if "[" in query}
    sequences = queries - patterns
    _, sequence_proteins, _ = (
        peptide_search(sequences, reference, normalize_peptide_sequence) if sequences else (set(), {}, {})
    )
    spellings: _Spellings = defaultdict(list)
    for query, proteins in sequence_proteins.items():
        for protein in proteins:
            sequence = reference[protein]
            start = normalize_peptide_sequence(sequence).find(query)
            spellings[query].append((protein, sequence[start : start + len(query)]))
    for pattern, matches in anchor_bag_locations(patterns, reference).items():
        for match in matches:
            sequence = reference[match.protein_id]
            spellings[pattern].append((match.protein_id, sequence[match.start : match.end]))
    return dict(spellings)


def _reference_spelling(
    queries: set[str],
    spellings: _Spellings,
    forms: dict[str, set[Form]],
) -> ReferenceMatch:
    """First fitting spelling in the first sorted entry and its first sorted query."""
    located = [
        (protein, query, spelling) for query in queries for protein, spelling in spellings[query] if spelling in forms
    ]
    protein, _, spelling = min(located, key=lambda hit: hit[:2])
    proteins = tuple(sorted({entry for entry, _, _ in located}))
    return ReferenceMatch(spelling, protein, proteins, frozenset(forms[spelling]))


def _decoded_forms(modified: set[str]) -> dict[str, tuple[str, Form]]:
    """Read each detokenized prediction as its sequence and AlphaBase modification sites."""
    ordered = sorted(modified)
    encoded = encode_predictions(ordered, ALPHABET)
    return {string: decode_prediction_form(tokens, ALPHABET) for string, tokens in zip(ordered, encoded, strict=True)}


def _placed_forms(
    queries: dict[str, set[str]],
    windows: _Spellings,
    peptide_to_modified: dict[str, set[str]],
    options: FilterOptions,
) -> Iterator[tuple[str, str, str, Form, set[str]]]:
    """Yield peptide, reference spelling, prediction, placed form and the entries with that spelling.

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
        spellings: dict[tuple[str, bool], set[str]] = defaultdict(set)
        for query in peptide_queries:
            for protein, spelling in windows[query]:
                spellings[spelling, "[" in query].add(protein)
        for modified in peptide_to_modified[peptide]:
            sequence, form = decoded[modified]
            if normalize_peptide_sequence(sequence) != peptide:
                raise ValueError(f"Prediction {modified} does not spell {peptide}")
            for (spelling, from_anchor_bag), proteins in spellings.items():
                placements = (
                    anchor_bag_reference_forms(sequence, form, spelling)
                    if from_anchor_bag
                    else reference_forms(sequence, form, spelling, table, search)
                )
                for placed in placements:
                    yield peptide, spelling, modified, placed, proteins


def reference_placements(
    matches: _ReferenceMatches,
    peptide_to_modified: dict[str, set[str]],
    options: FilterOptions,
) -> Iterator[tuple[str, str, str, Form, set[str]]]:
    """Locate matched queries and retain only spellings that accommodate the observed modifications.

    Yields
    ------
    tuple
        Normalized peptide, literal reference sequence, modified prediction, placed modification
        sites and the reference entries containing that spelling.
    """
    if matches.queries:
        yield from _placed_forms(matches.queries, matches.spellings, peptide_to_modified, options)


def reference_form_rows(
    matches: _ReferenceMatches,
    peptide_to_modified: dict[str, set[str]],
    options: FilterOptions,
) -> tuple[pd.DataFrame, set[str], int]:
    """Place every predicted form of the matched peptides on each reference spelling that matches.

    A form is written only when the library writes its modifications itself or a reading explains
    them (:data:`LIBRARY_FORM_MODIFICATIONS`). A peptide whose forms all carry another predicted
    modification still counts as reference. Returns the written forms, the peptides that have a
    form, and the number of forms left out.
    """
    rows = set()
    left_out = set()
    formed = set()
    for peptide, spelling, modified, placed, _ in reference_placements(matches, peptide_to_modified, options):
        names = ";".join(name for _, name in placed)
        sites = ";".join(str(site) for site, _ in placed)
        written = {name for _, name in placed} <= LIBRARY_FORM_MODIFICATIONS
        (rows if written else left_out).add((spelling, names, sites, modified))
        formed.add(peptide)
    return pd.DataFrame(sorted(rows), columns=REFERENCE_FORM_COLUMNS), formed, len(left_out)


def noncanonical_matches(
    evidence: PeptideEvidence,
    reference: dict[str, str],
    options: FilterOptions,
    workers: int,
) -> dict[str, ReferenceMatch]:
    """Match peptides without a canonical explanation to the noncanonical entries.

    The layered search of :func:`match_reference` decides which queries explain each
    peptide. Only those queries are then located in the entries, once. A window counts when
    one of the peptide's predicted forms fits its spelling (:func:`_placed_forms`), and those
    windows name the entries and give the reference spelling.
    """
    result = match_reference(evidence, reference, options, workers)
    fitting: defaultdict[str, defaultdict[str, set[Form]]] = defaultdict(lambda: defaultdict(set))
    for peptide, spelling, _, placed, _ in reference_placements(result, evidence.modified, options):
        fitting[peptide][spelling].add(placed)
    return {
        peptide: _reference_spelling(result.queries[peptide], result.spellings, fitting[peptide])
        for peptide in evidence.peptides
        if peptide in fitting
    }
