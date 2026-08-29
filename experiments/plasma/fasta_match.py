"""Apply the FASTA extension's matching procedure throughout the plasma analyses.

Every stage must use the same exact, mass-equivalent, carbamidomethyl-expanded, and
unresolved-region matches. Otherwise one panel can count a peptide as explained while another
calls it unassigned. These are the same operations that decided which peptides entered the search
FASTA.

The match types call the FASTA extension's functions in the same order. This module also
locates a :class:`Witness` on its matched sequence so every coordinate analysis uses the matched
sequence or unresolved-region witness rather than the original query.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from alphanovo.cli.extend_fasta import (
    FilterOptions,
    _aggregate_predictions,
    _build_peptide_bag_map,
    _find_mass_equivalent_matches,
    _perform_anchor_bag_search,
)
from alphanovo.utils.anchor_bag_matcher import (
    AnchorBagSearchOptions,
    anchor_bag_search,
    is_searchable_pattern,
    parse_pattern,
)
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.mass_equivalent import build_swap_table, build_variant_index
from experiments.plasma.plasma_config import MIN_RESOLVED_RESIDUES

DONOR_PATTERN = re.compile(r"_(Ind\d+)_")


# Match-type identifiers in descending evidence strength. Consumers report the identifier rather
# than assuming the strongest match, so the order is named once here.
MATCH_LAYERS = ("exact", "mass_equivalent", "anchor_bag")


@dataclass(frozen=True)
class Witness:
    """One reference entry that explains a peptide, and the spelling it holds.

    Attributes
    ----------
    layer : str
        Match-type identifier, one of :data:`MATCH_LAYERS`.
    entry : str
        The reference identifier that holds the spelling.
    spelling : str
        What the entry actually spells: the peptide for an exact match, the reference spelling for
        a mass-equivalent match, and the pattern for an unresolved-region match.
    """

    layer: str
    entry: str
    spelling: str


def unresolved_region_span(read: str, pattern: str) -> tuple[int, int] | None:
    """Locate one unresolved-region witness uniquely on a matched sequence."""
    elements = parse_pattern(pattern)
    assert elements, f"{pattern} parses to no element"
    width = sum(len(element) if isinstance(element, str) else sum(element.values()) for element in elements)
    assert width > 0, "a pattern spanning nothing matches everywhere"
    found: list[int] = []
    for start in range(len(read) - width + 1):
        cursor = start
        for element in elements:
            if isinstance(element, str):
                if read[cursor : cursor + len(element)] != element:
                    break
                cursor += len(element)
            else:
                size = sum(element.values())
                if Counter(read[cursor : cursor + size]) != element:
                    break
                cursor += size
        else:
            found.append(start)
    if len(found) != 1:
        return None
    return found[0], found[0] + width


def matched_span(read: str, spelling: str, layer: str) -> tuple[int, int] | None:
    """Locate a matched sequence or unresolved-region witness uniquely on its reference entry."""
    assert layer in MATCH_LAYERS, f"{layer} is not one of the configured match types"
    if layer == "anchor_bag":
        return unresolved_region_span(read, spelling)
    start = read.find(spelling)
    if start < 0:
        return None
    if read.find(spelling, start + 1) >= 0:
        return None
    return start, start + len(spelling)


# An unresolved-region pattern marks residues the spectrum did not order. Those positions carry
# mass but cannot identify a protein. Every plasma analysis applies one minimum to resolved residues.


def anchored_positions(peptide: str, bag: str | None) -> int:
    """Return how many of a peptide's positions its prediction anchored.

    Parameters
    ----------
    peptide : str
        The peptide as the search reports it, every residue spelled out.
    bag : str | None
        Its ``sequence_with_bags`` pattern, or ``None`` when the prediction ordered the whole
        sequence and there is nothing bracketed to discount.

    Returns
    -------
    int
        Positions outside every bag: the anchor part of the pattern, or the whole peptide when the
        prediction carries no pattern.

    Example
    -------
    >>> from experiments.plasma.fasta_match import anchored_positions
    >>> anchored_positions("PEPTIDEKR", None)
    9
    >>> anchored_positions("PEPTIDEKR", "PEPT[IDE]KR")
    6
    """
    assert peptide, "a peptide with no residues anchors nothing"
    if not bag or "[" not in bag:
        return len(peptide)
    anchored = sum(len(element) for element in parse_pattern(bag) if isinstance(element, str))
    assert anchored <= len(bag), "a pattern cannot anchor more positions than it spells"
    return anchored


def long_enough(
    peptides: Iterable[str],
    bags: Mapping[str, str],
    minimum_resolved_residues: int = MIN_RESOLVED_RESIDUES,
) -> set[str]:
    """Keep peptides with at least ``minimum_resolved_residues`` resolved residues.

    Parameters
    ----------
    peptides : Iterable[str]
        Candidate peptides.
    bags : Mapping[str, str]
        Peptide to its ``sequence_with_bags`` pattern. A peptide absent from it is fully resolved.
    minimum_resolved_residues : int
        Resolved-residue minimum.

    Returns
    -------
    set[str]
        Peptides that meet the minimum.
    """
    assert minimum_resolved_residues > 0, "the minimum must require sequence evidence"
    kept = {
        peptide for peptide in peptides if anchored_positions(peptide, bags.get(peptide)) >= minimum_resolved_residues
    }
    assert kept <= set(peptides), "the minimum selects from the queried peptides"
    return kept


@dataclass(frozen=True)
class QuerySet:
    """Peptides to look for, with unresolved-region and modified-sequence evidence.

    Attributes
    ----------
    peptides : set[str]
        Normalized query peptides.
    bags : dict[str, str]
        Peptide to its ``sequence_with_bags`` pattern. A peptide absent from this mapping has no
        unresolved-region match to ask.
    modified : dict[str, set[str]]
        Peptide to the modified prediction strings carrying a carbamidomethyl site, which is
        expanded into its equal-mass CG/GC spellings.
    """

    peptides: set[str]
    bags: dict[str, str]
    modified: dict[str, set[str]]

    def restricted_to(self, peptides: set[str]) -> "QuerySet":
        """Return the same query set narrowed to ``peptides``."""
        return QuerySet(peptides=set(peptides), bags=self.bags, modified=self.modified)


def combine_owner_queries(queries: Mapping[str, QuerySet]) -> tuple[QuerySet, dict[str, set[str]]]:
    """Combine query sets for one reference scan while retaining every peptide owner.

    Parameters
    ----------
    queries : collections.abc.Mapping[str, QuerySet]
        Owner label to its peptide relation queries.

    Returns
    -------
    tuple[QuerySet, dict[str, set[str]]]
        The union query and each peptide's owner labels.

    Raises
    ------
    ValueError
        If no owner contributes a peptide.
    """
    owners: dict[str, set[str]] = defaultdict(set)
    patterns: dict[str, set[str]] = defaultdict(set)
    modified: dict[str, set[str]] = defaultdict(set)
    for owner, entry in queries.items():
        for peptide in entry.peptides:
            owners[peptide].add(owner)
            if peptide in entry.bags:
                patterns[peptide].add(entry.bags[peptide])
            modified[peptide].update(entry.modified.get(peptide, ()))
    if not owners:
        raise ValueError("owner query union contains no peptide")
    bags = {
        peptide: max(options, key=lambda pattern: (anchored_positions(peptide, pattern), pattern))
        for peptide, options in patterns.items()
    }
    combined = QuerySet(peptides=set(owners), bags=bags, modified=dict(modified))
    assert combined.peptides == set(owners), "every union query must retain its owners"
    return combined, dict(owners)


@dataclass(frozen=True)
class MatchResult:
    """Which peptides each match type explained, kept apart so a caller can report the evidence.

    Attributes
    ----------
    exact : set[str]
        Peptides the reference spells verbatim.
    bags : set[str]
        Peptides whose unresolved region the reference can fill.
    mass_equiv : set[str]
        Peptides with a mass-equivalent match.
    unsearchable : set[str]
        Peptides whose unresolved-region pattern has no anchor long enough to search.
    """

    exact: set[str]
    bags: set[str]
    mass_equiv: set[str]
    unsearchable: set[str]

    @property
    def found(self) -> set[str]:
        """Peptides explained by any configured match."""
        return self.exact | self.bags | self.mass_equiv


def match(queries: QuerySet, reference: dict[str, str]) -> MatchResult:
    """Ask one reference which query peptides it explains.

    The experiment uses the unchanged FASTA extension's single-rewrite, one-or-two-residue
    mass-equivalent relation. There is no per-call override, so every panel classifies the same
    peptides as explained.

    Parameters
    ----------
    queries : QuerySet
        Peptides and their bag and modified-string side inputs.
    reference : dict[str, str]
        Reference as ``{identifier: sequence}``, the shape the FASTA matchers take. A single
        entry holding separator-joined records is fine: no peptide contains the separator, so a
        hit cannot span two records.

    Returns
    -------
    MatchResult
        The peptides each match type explained.
    """
    not_found, _, _ = peptide_search(queries.peptides, reference, normalizer=normalize_peptide_sequence)
    exact = queries.peptides - not_found
    by_bags, unsearchable, _ = _perform_anchor_bag_search(not_found, queries.bags, reference)
    by_mass = _find_mass_equivalent_matches(
        not_found - by_bags - unsearchable,
        reference,
        peptide_to_modified=queries.modified,
    )
    return MatchResult(exact=exact, bags=by_bags, mass_equiv=by_mass, unsearchable=unsearchable)


def load_queries(prediction_csv: Path, min_score: float) -> QuerySet:
    """Read one prediction CSV the way the FASTA extension reads it.

    Parameters
    ----------
    prediction_csv : pathlib.Path
        A ``*_predictions.csv`` written by ``scripts/inference.py``.
    min_score : float
        Minimum prediction score.

    Returns
    -------
    QuerySet
        Peptides at or above the score minimum that resolve at least :data:`MIN_RESOLVED_RESIDUES`
        residues, with their unresolved-region patterns and modified strings.
    """
    data = _aggregate_predictions([prediction_csv], min_score, FilterOptions(use_anchor_bags=True, mass_equiv=True))
    bags = _build_peptide_bag_map(data.peptides, data.bags)
    return QuerySet(peptides=long_enough(data.peptides, bags), bags=bags, modified=data.peptide_to_modified)


def load_donor_queries(predictions_dir: Path, min_score: float) -> dict[str, QuerySet]:
    """Read one prediction CSV per donor, keyed by the donor its filename names.

    Parameters
    ----------
    predictions_dir : pathlib.Path
        Directory holding one ``*_predictions.csv`` per donor.
    min_score : float
        Minimum prediction score.

    Returns
    -------
    dict[str, QuerySet]
        Donor label to its query set.

    Raises
    ------
    ValueError
        If a filename names no donor, or a donor has more than one prediction file.
    """
    queries: dict[str, QuerySet] = {}
    for path in sorted(predictions_dir.glob("*_predictions.csv")):
        match_donor = DONOR_PATTERN.search(path.name)
        if match_donor is None:
            raise ValueError(f"prediction file does not name a donor: {path}")
        donor = match_donor.group(1)
        if donor in queries:
            raise ValueError(f"{donor} has more than one prediction file in {predictions_dir}")
        queries[donor] = load_queries(path, min_score)
    if not queries:
        raise ValueError(f"no prediction files in {predictions_dir}")
    logger.info("loaded {} donors from {}", len(queries), predictions_dir)
    return queries


def private_queries(queries: dict[str, QuerySet]) -> dict[str, QuerySet]:
    """Narrow each donor's query set to the peptides no other donor detected.

    Parameters
    ----------
    queries : dict[str, QuerySet]
        Per-donor query sets.

    Returns
    -------
    dict[str, QuerySet]
        The same donors, each restricted to its private peptides.

    Raises
    ------
    ValueError
        If a donor is left with no private peptide, which means the caller's filters dropped the
        donor's entire contribution rather than selecting from it.
    """
    detections: dict[str, int] = {}
    for entry in queries.values():
        for peptide in entry.peptides:
            detections[peptide] = detections.get(peptide, 0) + 1
    private: dict[str, QuerySet] = {}
    for donor, entry in queries.items():
        own = {peptide for peptide in entry.peptides if detections[peptide] == 1}
        if not own:
            raise ValueError(f"{donor} has no private peptide")
        private[donor] = entry.restricted_to(own)
    logger.info(
        "{:,} distinct peptides, {:,} private",
        len(detections),
        sum(len(entry.peptides) for entry in private.values()),
    )
    return private


def queries_for(
    peptides: set[str],
    predictions_dir: Path,
    min_score: float,
    minimum_resolved_residues: int = MIN_RESOLVED_RESIDUES,
) -> QuerySet:
    """Recover prediction evidence for observed peptides.

    A DIA report names a stripped sequence and nothing else. This joins an observed peptide back
    to the unresolved-region pattern and modified spelling carried by the de novo prediction.
    Peptides absent from the predictions are not de novo observations and cannot enter the origin
    denominator.

    Parameters
    ----------
    peptides : set[str]
        Normalized observed peptides from one search.
    predictions_dir : pathlib.Path
        Directory of the ``*_predictions.csv`` files used to build the search FASTA.
    min_score : float
        Minimum prediction score used to build the FASTA.
    minimum_resolved_residues : int
        Resolved-residue minimum. The randomized-peptide analysis reads lower lengths to
        characterize the boundary, then reports the configured minimum.

    Returns
    -------
    QuerySet
        Observed peptides shared with the de novo predictions that meet the resolved-residue
        minimum, with their unresolved-region and modified-sequence evidence.

    Raises
    ------
    ValueError
        If no prediction file is found, no observed peptide is shared with the predictions, or no
        shared peptide meets the resolved-residue minimum.
    """
    paths = sorted(predictions_dir.glob("*_predictions.csv"))
    if not paths:
        raise ValueError(f"no prediction files in {predictions_dir}")

    data = _aggregate_predictions(paths, min_score, FilterOptions(use_anchor_bags=True, mass_equiv=True))
    predicted = set(data.peptides)
    shared = peptides & predicted
    if not shared:
        raise ValueError(
            f"none of the {len(peptides):,} observed peptides appear among the {len(predicted):,} "
            f"de novo predictions in {predictions_dir}"
        )

    bags = {
        peptide: bag for peptide, bag in _build_peptide_bag_map(data.peptides, data.bags).items() if peptide in shared
    }
    modified = {peptide: strings for peptide, strings in data.peptide_to_modified.items() if peptide in shared}
    kept = long_enough(shared, bags, minimum_resolved_residues=minimum_resolved_residues)
    logger.info(
        "{:,} of {:,} observed peptides are shared with the de novo predictions; {:,} carry an unresolved region, "
        "{:,} carry a carbamidomethyl site; {:,} meet the {}-resolved-residue minimum and {:,} are below it",
        len(shared),
        len(peptides),
        len(bags),
        len(modified),
        len(kept),
        minimum_resolved_residues,
        len(shared) - len(kept),
    )
    if not kept:
        raise ValueError(f"no shared peptide resolves {minimum_resolved_residues} residues")
    return QuerySet(
        peptides=kept,
        bags={peptide: bag for peptide, bag in bags.items() if peptide in kept},
        modified={peptide: strings for peptide, strings in modified.items() if peptide in kept},
    )


def bag_entries(queries: QuerySet, reference: dict[str, str]) -> dict[str, set[str]]:
    """Which reference entries can fill each peptide's unresolved region.

    :func:`match` answers presence only, which is all the FASTA extension needed. A stage that has
    to say *where* a peptide landed -- which donor's repertoire, which record, which protein --
    needs each unresolved-region match's reference entry.

    Only the first entry found per pattern is reported, because the extension establishes that the
    reference can spell the peptide rather than counting every spelling.

    Parameters
    ----------
    queries : QuerySet
        Peptides and their unresolved-region patterns. Peptides with no pattern are skipped.
    reference : dict[str, str]
        Reference as ``{identifier: sequence}``.

    Returns
    -------
    dict[str, set[str]]
        Peptide to the reference identifiers whose sequence can fill its unresolved region.
    """
    patterns: dict[str, set[str]] = {}
    for peptide in queries.peptides:
        bag = queries.bags.get(peptide)
        if bag and "[" in bag and is_searchable_pattern(bag):
            patterns.setdefault(bag, set()).add(peptide)
    if not patterns:
        return {}

    _, pattern_to_proteins, _ = anchor_bag_search(
        list(patterns), reference, options=AnchorBagSearchOptions(find_any=True)
    )
    entries: dict[str, set[str]] = {}
    for pattern, proteins in pattern_to_proteins.items():
        for peptide in patterns[pattern]:
            entries.setdefault(peptide, set()).update(proteins)
    return entries


def match_entries(queries: QuerySet, reference: dict[str, str]) -> dict[str, list[Witness]]:
    """Which reference entries explain each peptide, and what each of them spells.

    :func:`match` answers presence, which is all the FASTA extension needed to decide novelty. A
    stage that has to name the matched repertoire record, V gene, or CDR3 needs the entry and
    spelling. This function applies the same three match types with the same settings and keeps
    their attribution.

    Exact, mass-equivalent, and unresolved-region matching are each applied to every queried
    peptide. One record can provide an exact match and another a mass-equivalent match; both are
    retained as evidence.

    Parameters
    ----------
    queries : QuerySet
        Peptides and their bag and modified-string side inputs.
    reference : dict[str, str]
        Reference as ``{identifier: sequence}``, one entry per sequence a hit may be attributed to.
        A single joined entry answers presence but names nothing, so it is the wrong shape here.

    Returns
    -------
    dict[str, list[Witness]]
        Peptide to the witnesses that explain it, ordered by evidence strength: exact,
        mass-equivalent, then unresolved-region matches.
    """
    assert reference, "no reference entry to attribute a match to"
    witnesses: dict[str, list[Witness]] = {}

    _, exact_entries, _ = peptide_search(queries.peptides, reference, normalizer=normalize_peptide_sequence)
    for peptide, entries in exact_entries.items():
        witnesses.setdefault(peptide, []).extend(Witness("exact", entry, peptide) for entry in sorted(entries))

    variants = build_variant_index(
        queries.peptides,
        build_swap_table(),
        modified=queries.modified,
    )
    for peptide in queries.peptides:
        variants[peptide].discard(peptide)
        if not variants[peptide]:
            del variants[peptide]
    if variants:
        _, variant_entries, _ = peptide_search(list(variants), reference, normalizer=normalize_peptide_sequence)
        for variant, entries in variant_entries.items():
            for peptide in variants[variant]:
                witnesses.setdefault(peptide, []).extend(
                    Witness("mass_equivalent", entry, variant) for entry in sorted(entries)
                )

    for peptide, entries in bag_entries(queries, reference).items():
        pattern = queries.bags[peptide]
        witnesses.setdefault(peptide, []).extend(Witness("anchor_bag", entry, pattern) for entry in sorted(entries))

    return {peptide: sorted(found, key=_witness_rank) for peptide, found in witnesses.items()}


def _witness_rank(witness: Witness) -> tuple[int, str, str]:
    """Sort key putting the strongest evidence for a peptide first."""
    return (MATCH_LAYERS.index(witness.layer), witness.entry, witness.spelling)
