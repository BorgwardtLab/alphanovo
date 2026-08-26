"""The one matching relation the plasma analyses ask a reference for.

Every stage that asks "does this reference explain this de novo peptide?" has to ask it the same
way, or a peptide counted as explained in one panel is unexplained in the next. The relation is
`alphanovo.cli.extend_fasta`'s, because that is what decided which peptides entered the search
FASTA in the first place: an exact substring hit, then an anchor-bag hit for a prediction whose
sequence carries an unresolved region, then a mass-equivalent hit for a reference that spells the
same mass with different residues.

The three layers are the FASTA extension's own functions, called in its order and on peptides
normalized the way it normalizes them. Nothing here reimplements matching; this module only names
the relation and the inputs it needs, so a caller cannot accidentally run two of the three layers.

A caller that needs *where* a hit landed -- the residue a variant peptide spans, the run length a
near miss shares -- cannot use this module for that part: the anchor-bag layer answers presence
only. Those callers keep their own positional scan and use this relation for the presence question.
"""

import re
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
from alphanovo.utils.anchor_bag_matcher import anchor_bag_search, is_searchable_pattern, parse_pattern
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence

DONOR_PATTERN = re.compile(r"_(Ind\d+)_")

# A bag stands for residues the spectrum did not order, so they carry mass and nothing else: they
# cannot seed a match and they cannot say which protein the peptide came from. Nine resolved
# residues is the floor every plasma stage applies, so a peptide whose prediction resolved fewer
# leaves the analysis rather than entering it with a weaker claim than its neighbours. Nine, not
# eight: `ig_promiscuity_null.py` measures how often a scrambled peptide of the same length and
# composition still lands in some donor's repertoire, and that promiscuity rate is what sets the
# floor.
MIN_RESOLVED_LENGTH = 9


def resolved_length(peptide: str, bag: str | None) -> int:
    """Return how many of a peptide's residues its prediction resolved.

    Parameters
    ----------
    peptide : str
        The peptide as the search reports it, every residue spelled out.
    bag : str | None
        Its ``sequence_with_bags`` pattern, or ``None`` when the prediction resolved the whole
        sequence and there is nothing bracketed to discount.

    Returns
    -------
    int
        Residues outside every bag: the anchor part of the pattern, or the whole peptide when the
        prediction carries no pattern.

    Example
    -------
    >>> from experiments.plasma.fasta_match import resolved_length
    >>> resolved_length("PEPTIDEKR", None)
    9
    >>> resolved_length("PEPTIDEKR", "PEPT[IDE]KR")
    6
    """
    assert peptide, "a peptide with no residues has no resolved length"
    if not bag or "[" not in bag:
        return len(peptide)
    resolved = sum(len(element) for element in parse_pattern(bag) if isinstance(element, str))
    assert resolved <= len(bag), "a pattern cannot resolve more residues than it spells"
    return resolved


def long_enough(
    peptides: Iterable[str],
    bags: Mapping[str, str],
    min_resolved: int = MIN_RESOLVED_LENGTH,
) -> set[str]:
    """Keep the peptides whose prediction resolved at least ``min_resolved`` residues.

    Parameters
    ----------
    peptides : Iterable[str]
        Candidate peptides.
    bags : Mapping[str, str]
        Peptide to its bag pattern. A peptide absent from it is fully resolved.
    min_resolved : int
        Resolved-residue floor, defaulting to the analysis floor.

    Returns
    -------
    set[str]
        The peptides that clear the floor.
    """
    assert min_resolved > 0, "a floor of zero residues admits a peptide with no sequence evidence"
    kept = {peptide for peptide in peptides if resolved_length(peptide, bags.get(peptide)) >= min_resolved}
    assert kept <= set(peptides), "the floor selects from the queried peptides, it cannot invent one"
    return kept


@dataclass(frozen=True)
class QuerySet:
    """Peptides to look for, with the two side inputs the bag and mass layers need.

    Attributes
    ----------
    peptides : set[str]
        Normalized query peptides.
    bags : dict[str, str]
        Peptide to its ``sequence_with_bags`` pattern. A peptide absent from this mapping simply
        never reaches the anchor-bag layer.
    modified : dict[str, set[str]]
        Peptide to the modified prediction strings carrying a carbamidomethyl site, which the
        mass-equivalent layer expands into its CG/GC spellings.
    """

    peptides: set[str]
    bags: dict[str, str]
    modified: dict[str, set[str]]

    def restricted_to(self, peptides: set[str]) -> "QuerySet":
        """Return the same query set narrowed to ``peptides``."""
        return QuerySet(peptides=set(peptides), bags=self.bags, modified=self.modified)


@dataclass(frozen=True)
class MatchResult:
    """Which peptides each layer explained, kept apart so a caller can report the evidence.

    Attributes
    ----------
    exact : set[str]
        Peptides the reference spells verbatim.
    bags : set[str]
        Peptides whose unresolved region the reference can fill.
    mass_equiv : set[str]
        Peptides the reference spells with an equal-mass substitution.
    unsearchable : set[str]
        Peptides whose bag pattern has no anchor long enough to search, which are excluded from
        the bag layer rather than silently counted as absent.
    """

    exact: set[str]
    bags: set[str]
    mass_equiv: set[str]
    unsearchable: set[str]

    @property
    def found(self) -> set[str]:
        """Peptides explained by any layer."""
        return self.exact | self.bags | self.mass_equiv


def match(queries: QuerySet, reference: dict[str, str]) -> MatchResult:
    """Ask one reference which query peptides it explains.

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
        The peptides each layer explained.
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
        Prediction score floor.

    Returns
    -------
    QuerySet
        Peptides above the score floor that resolved at least :data:`MIN_RESOLVED_LENGTH`
        residues, with their bag patterns and modified strings.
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
        Prediction score floor.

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
        If a donor is left with no private peptide, which means the caller's floors dropped its
        whole contribution rather than selecting from it.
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
    min_resolved: int = MIN_RESOLVED_LENGTH,
) -> QuerySet:
    """Recover the bag and modified side inputs for peptides a search already identified.

    A DIA report names a stripped sequence and nothing else, so a stage reading one cannot see the
    unresolved region or the carbamidomethyl site that the prediction it came from carried. Without
    those two inputs such a stage can only ask the swap layer, which is a narrower relation than the
    one that decided these peptides were novel in the first place -- so it reports peptides as
    unexplained that the FASTA extension had already explained. This joins them back.

    Parameters
    ----------
    peptides : set[str]
        Normalized peptides to describe, typically the identifications of one search.
    predictions_dir : pathlib.Path
        Directory of the ``*_predictions.csv`` files the search FASTA was built from.
    min_score : float
        Prediction score floor, matching the floor the FASTA extension ran at.
    min_resolved : int
        Resolved-residue floor. Defaults to the analysis floor; the promiscuity null lowers it
        because the curve the floor is chosen from has to include the lengths the floor excludes.

    Returns
    -------
    QuerySet
        The queried peptides that resolved at least ``min_resolved`` residues, carrying whatever
        bags and modified strings the predictions hold for them.

    Raises
    ------
    ValueError
        If no prediction file is found, or if no queried peptide appears in the predictions at all,
        which means the directory or the normalization does not correspond to these peptides.
    """
    paths = sorted(predictions_dir.glob("*_predictions.csv"))
    if not paths:
        raise ValueError(f"no prediction files in {predictions_dir}")

    data = _aggregate_predictions(paths, min_score, FilterOptions(use_anchor_bags=True, mass_equiv=True))
    predicted = set(data.peptides)
    shared = peptides & predicted
    if not shared:
        raise ValueError(
            f"none of the {len(peptides):,} queried peptides appear among the {len(predicted):,} "
            f"predicted in {predictions_dir}"
        )

    bags = {
        peptide: bag for peptide, bag in _build_peptide_bag_map(data.peptides, data.bags).items() if peptide in peptides
    }
    modified = {peptide: strings for peptide, strings in data.peptide_to_modified.items() if peptide in peptides}
    kept = long_enough(peptides, bags, min_resolved=min_resolved)
    logger.info(
        "{:,} of {:,} queried peptides are predicted here; {:,} carry a bag, {:,} a carbamidomethyl site; "
        "{:,} resolve at least {} residues and {:,} are dropped below that floor",
        len(shared),
        len(peptides),
        len(bags),
        len(modified),
        len(kept),
        min_resolved,
        len(peptides) - len(kept),
    )
    if not kept:
        raise ValueError(f"no queried peptide resolves {min_resolved} residues")
    return QuerySet(
        peptides=kept,
        bags={peptide: bag for peptide, bag in bags.items() if peptide in kept},
        modified={peptide: strings for peptide, strings in modified.items() if peptide in kept},
    )


def bag_entries(queries: QuerySet, reference: dict[str, str]) -> dict[str, set[str]]:
    """Which reference entries can fill each peptide's unresolved region.

    :func:`match` answers presence only, which is all the FASTA extension needed. A stage that has
    to say *where* a peptide landed -- which donor's repertoire, which record, which protein --
    needs the entry back, so this returns the bag layer's own attribution rather than discarding it.

    Only the first entry found per pattern is reported, because that is what the extension resolves:
    the layer establishes that the reference can spell the peptide, not how many ways it can.

    Parameters
    ----------
    queries : QuerySet
        Peptides and their bag patterns. Peptides with no pattern never reach the layer.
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

    _, pattern_to_proteins, _ = anchor_bag_search(list(patterns), reference, find_any=True)
    entries: dict[str, set[str]] = {}
    for pattern, proteins in pattern_to_proteins.items():
        for peptide in patterns[pattern]:
            entries.setdefault(peptide, set()).update(proteins)
    return entries
