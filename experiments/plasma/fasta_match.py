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
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence

DONOR_PATTERN = re.compile(r"_(Ind\d+)_")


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


def load_queries(prediction_csv: Path, min_score: float, min_length: int) -> QuerySet:
    """Read one prediction CSV the way the FASTA extension reads it.

    Parameters
    ----------
    prediction_csv : pathlib.Path
        A ``*_predictions.csv`` written by ``scripts/inference.py``.
    min_score : float
        Prediction score floor.
    min_length : int
        Peptide length floor.

    Returns
    -------
    QuerySet
        Peptides above both floors, with their bag patterns and modified strings.
    """
    data = _aggregate_predictions([prediction_csv], min_score, FilterOptions(use_anchor_bags=True, mass_equiv=True))
    return QuerySet(
        peptides={peptide for peptide in data.peptides if len(peptide) >= min_length},
        bags=_build_peptide_bag_map(data.peptides, data.bags),
        modified=data.peptide_to_modified,
    )


def load_donor_queries(predictions_dir: Path, min_score: float, min_length: int) -> dict[str, QuerySet]:
    """Read one prediction CSV per donor, keyed by the donor its filename names.

    Parameters
    ----------
    predictions_dir : pathlib.Path
        Directory holding one ``*_predictions.csv`` per donor.
    min_score : float
        Prediction score floor.
    min_length : int
        Peptide length floor.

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
        queries[donor] = load_queries(path, min_score, min_length)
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
