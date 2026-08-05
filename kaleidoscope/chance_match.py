"""Prior probability that an arbitrary peptide matches a search stratum by chance.

A match is only evidence to the extent that matches are hard to come by. pXg makes this
concrete: an arbitrary 8-mer hits protein-coding CDS with probability about 6.7e-4, but hits
the six-frame translation of all transcripts with probability about 1.5e-2 — roughly 23 times
more often. The existence of a match therefore cannot validate a noncanonical peptide on its
own.

Kaleidoscope searches a strictly larger space than pXg: reference ORFs, per-donor variant
paths, intronic and intergenic strata, and an AIRR arm. This module quantifies that per
annotation category so a category whose chance-match rate swamps its true-hit rate can be
reported as unquantified rather than handed a Q-value.

The alphabet is 19 letters, not 20, because the searcher collapses I onto L before matching
(``search.normalize_il``); the two residues are isobaric and no spectrum distinguishes them.
"""

from dataclasses import dataclass

import pandas as pd

from kaleidoscope.annotate import CATEGORY_PRIORITY

# I and L are isobaric and the searcher collapses them, so a position carries 19 distinguishable
# residues rather than 20. pXg uses the same 19 (its 1.67e10 space for length 8 is 19**8).
SEARCH_ALPHABET_SIZE = 19

CHANCE_MATCH_COLUMNS = ("category", "length", "residues", "distinct_kmers_upper_bound", "chance_match_prior")


@dataclass(frozen=True)
class StratumSize:
    """Translatable residue content of one annotation category.

    Attributes
    ----------
    category : str
        Annotation category from ``annotate.CATEGORY_PRIORITY``.
    residues : int
        Total translated residues the searcher can match within this category, summed over
        every frame and strand it searches.
    """

    category: str
    residues: int


def peptide_space_size(length: int) -> int:
    """Return the number of distinguishable peptides of ``length`` residues.

    Parameters
    ----------
    length : int
        Peptide length in residues.

    Returns
    -------
    int
        ``19 ** length``, the I/L-collapsed sequence space.

    Example
    -------
    >>> from kaleidoscope.chance_match import peptide_space_size
    >>> peptide_space_size(8)
    16983563041
    """
    assert length >= 1, "a peptide has at least one residue"
    assert length <= 64, "a peptide length beyond 64 is not a search target here"
    return SEARCH_ALPHABET_SIZE**length


def kmer_positions(residues: int, length: int) -> int:
    """Return how many ``length``-mers a contiguous residue run contains.

    Parameters
    ----------
    residues : int
        Translated residues in the stratum.
    length : int
        Peptide length.

    Returns
    -------
    int
        Number of start positions, or zero when the stratum is shorter than the peptide.

    Example
    -------
    >>> from kaleidoscope.chance_match import kmer_positions
    >>> kmer_positions(10, 8)
    3
    >>> kmer_positions(4, 8)
    0
    """
    assert residues >= 0, "a residue count cannot be negative"
    assert length >= 1, "a peptide has at least one residue"
    return max(0, residues - length + 1)


def chance_match_prior(residues: int, length: int) -> float:
    """Return the probability an arbitrary peptide of ``length`` matches this stratum.

    The count of start positions is an upper bound on distinct k-mers, since repeated
    sequence collapses. The prior is therefore conservative: it overstates how easily a match
    occurs, which is the safe direction when the number is used to withhold a claim.

    Parameters
    ----------
    residues : int
        Translated residues in the stratum.
    length : int
        Peptide length.

    Returns
    -------
    float
        Probability in ``[0, 1]``.

    Example
    -------
    >>> from kaleidoscope.chance_match import chance_match_prior
    >>> round(chance_match_prior(11_200_000, 8), 6)
    0.000659
    """
    space = peptide_space_size(length)
    positions = kmer_positions(residues, length)
    assert space > 0, "the peptide space cannot be empty"
    assert positions >= 0, "a position count cannot be negative"
    return min(1.0, positions / space)


def chance_match_table(strata: tuple[StratumSize, ...], lengths: tuple[int, ...]) -> pd.DataFrame:
    """Tabulate chance-match priors for every stratum and peptide length.

    Parameters
    ----------
    strata : tuple[StratumSize, ...]
        Translatable residue content per annotation category.
    lengths : tuple[int, ...]
        Peptide lengths to report.

    Returns
    -------
    pandas.DataFrame
        One row per category and length, ordered by annotation priority then length.

    Example
    -------
    >>> from kaleidoscope.chance_match import StratumSize, chance_match_table
    >>> table = chance_match_table((StratumSize("CDS", 11_200_000),), (8,))
    >>> table.loc[0, "category"], round(table.loc[0, "chance_match_prior"], 6)
    ('CDS', 0.000659)
    """
    assert strata, "at least one stratum must be sized"
    assert lengths, "at least one peptide length must be requested"
    assert len({stratum.category for stratum in strata}) == len(strata), "each category is sized once"
    rank = {category: position for position, category in enumerate(CATEGORY_PRIORITY)}
    rows = [
        {
            "category": stratum.category,
            "length": length,
            "residues": stratum.residues,
            "distinct_kmers_upper_bound": kmer_positions(stratum.residues, length),
            "chance_match_prior": chance_match_prior(stratum.residues, length),
        }
        for stratum in sorted(strata, key=lambda item: rank.get(item.category, len(CATEGORY_PRIORITY)))
        for length in sorted(lengths)
    ]
    table = pd.DataFrame(rows, columns=list(CHANCE_MATCH_COLUMNS))
    assert len(table) == len(strata) * len(lengths), "every stratum and length pair is reported once"
    return table
