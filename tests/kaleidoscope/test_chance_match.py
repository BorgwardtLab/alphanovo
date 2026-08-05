"""Chance-match priors per annotation category.

The number exists to withhold claims, so it must be conservative in a known direction and
must reproduce the published arithmetic it is derived from.
"""

from itertools import pairwise

import pytest

from kaleidoscope.chance_match import (
    SEARCH_ALPHABET_SIZE,
    StratumSize,
    chance_match_prior,
    chance_match_table,
    kmer_positions,
    peptide_space_size,
)

# pXg (Choi and Paek 2024) reports these for its own search spaces. Reproducing them to two
# significant figures confirms this arithmetic sits on the same footing as the published one.
PXG_CDS_RESIDUES = 11_200_000
PXG_CDS_PRIOR = 6.71e-4
PXG_SIX_FRAME_RESIDUES = 255_000_000
PXG_SIX_FRAME_PRIOR = 1.53e-2


def test_alphabet_collapses_isoleucine_onto_leucine() -> None:
    """Twenty residues, but I and L are isobaric and the searcher collapses them."""
    assert SEARCH_ALPHABET_SIZE == 19
    assert peptide_space_size(8) == 19**8


def test_reproduces_the_published_cds_prior() -> None:
    assert chance_match_prior(PXG_CDS_RESIDUES, 8) == pytest.approx(PXG_CDS_PRIOR, rel=0.05)


def test_reproduces_the_published_six_frame_prior() -> None:
    assert chance_match_prior(PXG_SIX_FRAME_RESIDUES, 8) == pytest.approx(PXG_SIX_FRAME_PRIOR, rel=0.05)


def test_noncanonical_space_is_far_easier_to_hit_by_chance() -> None:
    """The whole argument: a match means much less outside coding sequence."""
    canonical = chance_match_prior(PXG_CDS_RESIDUES, 8)
    noncanonical = chance_match_prior(PXG_SIX_FRAME_RESIDUES, 8)
    assert noncanonical / canonical == pytest.approx(23, rel=0.1)


def test_prior_falls_as_peptides_lengthen() -> None:
    priors = [chance_match_prior(PXG_CDS_RESIDUES, length) for length in (8, 9, 10, 11)]
    assert priors == sorted(priors, reverse=True)
    assert all(earlier > later for earlier, later in pairwise(priors))


def test_prior_rises_as_the_search_space_grows() -> None:
    """A larger stratum cannot make a random match less likely."""
    small = chance_match_prior(1_000_000, 9)
    large = chance_match_prior(10_000_000, 9)
    assert large > small


def test_a_stratum_shorter_than_the_peptide_yields_zero_not_a_negative() -> None:
    assert kmer_positions(4, 8) == 0
    assert chance_match_prior(4, 8) == 0.0


def test_an_empty_stratum_yields_exactly_zero() -> None:
    assert chance_match_prior(0, 9) == 0.0


def test_prior_is_clamped_to_a_probability() -> None:
    """A stratum larger than the sequence space saturates rather than exceeding one."""
    assert chance_match_prior(10**12, 4) == 1.0


def test_table_orders_by_annotation_priority_then_length() -> None:
    table = chance_match_table(
        (StratumSize("intergenic", 2_000_000_000), StratumSize("CDS", 11_200_000)),
        (9, 8),
    )
    assert list(table["category"]) == ["CDS", "CDS", "intergenic", "intergenic"]
    assert list(table["length"]) == [8, 9, 8, 9]


def test_table_reports_intergenic_as_far_riskier_than_cds() -> None:
    table = chance_match_table(
        (StratumSize("CDS", 11_200_000), StratumSize("intergenic", 2_000_000_000)),
        (9,),
    ).set_index("category")
    assert table.loc["intergenic", "chance_match_prior"] > 100 * table.loc["CDS", "chance_match_prior"]


def test_duplicate_categories_fail_loudly() -> None:
    with pytest.raises(AssertionError, match="sized once"):
        chance_match_table((StratumSize("CDS", 10), StratumSize("CDS", 20)), (8,))


def test_empty_inputs_fail_loudly() -> None:
    with pytest.raises(AssertionError, match="at least one stratum"):
        chance_match_table((), (8,))
    with pytest.raises(AssertionError, match="at least one peptide length"):
        chance_match_table((StratumSize("CDS", 10),), ())


def test_zero_length_peptide_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="at least one residue"):
        peptide_space_size(0)
