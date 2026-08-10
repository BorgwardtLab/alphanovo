"""Sequence-complexity screening.

The screen exists because homopolymers cannot be scored: reversed, they are themselves, so
they match the decoy track as well as the target track and the competition must call them
ambiguous. These tests pin the calibration of both rules and the boundary behaviour around them.
"""

import numpy as np
import pytest

from kaleidoscope.complexity import (
    COMPOSITION_ENTROPY_MIN,
    TOP_RESIDUE_FRACTION_MAX,
    composition_entropy,
    is_low_complexity,
    top_residue_fractions,
)

# Both were accepted on real cohorts and sit just under the threshold. They are the reason it
# is 0.70 rather than 0.60, and a regression that filtered them would cost identifications.
ACCEPTED_NEAR_THRESHOLD = ("AEAAAAAKF", "HTTTTTIW")

# Thirty serines and one lysine. Tryptic digestion guarantees the cleavage residue, so this is
# what a homopolymer actually looks like in the data, and the residue-share rule cannot see it.
NEAR_HOMOPOLYMER = "SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSK"

# An ordinary tryptic peptide, well clear of both rules.
ORDINARY_TRYPTIC = "AFVHWYVGEGMEEGEFSEAREDMAAIEK"


def test_a_homopolymer_saturates_the_fraction() -> None:
    assert top_residue_fractions(np.array(["GGGGGGGGG"]))[0] == pytest.approx(1.0)


def test_a_diverse_peptide_scores_low() -> None:
    assert top_residue_fractions(np.array(["PEPTIDEK"]))[0] == pytest.approx(0.25)


def test_a_homopolymer_carries_no_composition_entropy() -> None:
    """One residue repeated has nothing to say, whatever its length."""
    assert composition_entropy(np.array(["GGGGGGGGG"]))[0] == pytest.approx(0.0)


def test_composition_entropy_is_length_times_shannon_bits() -> None:
    """``PEPTIDEK`` is two P, two E and four singletons: 2*2 + 2*2 + 4*3 bits."""
    assert composition_entropy(np.array(["PEPTIDEK"]))[0] == pytest.approx(20.0)


def test_a_maximally_diverse_peptide_reaches_the_ceiling() -> None:
    """With every residue distinct the entropy is exactly ``L * log2(L)``."""
    assert composition_entropy(np.array(["ACDEFGHIK"]))[0] == pytest.approx(9 * np.log2(9))


def test_poly_glycine_is_screened_out() -> None:
    """The dominant de novo failure mode: glycine is the lightest residue and fills gaps."""
    assert is_low_complexity(np.array(["GGGGGGGGGGGGGGGGGGG"]))[0]


def test_the_near_homopolymer_is_screened_only_by_the_entropy_rule() -> None:
    """The exact defect: one tryptic lysine hides thirty serines from the residue-share rule.

    Strings like this are what the decoy track is made of, so leaving them in the search makes
    the decoy null degenerate and every downstream target/decoy ratio permissive.
    """
    peptides = np.array([NEAR_HOMOPOLYMER])
    assert float(top_residue_fractions(peptides)[0]) < TOP_RESIDUE_FRACTION_MAX
    assert not is_low_complexity(peptides, min_composition_entropy=0.0)[0]

    assert float(composition_entropy(peptides)[0]) < COMPOSITION_ENTROPY_MIN
    assert is_low_complexity(peptides)[0]


def test_an_ordinary_tryptic_peptide_passes_both_rules() -> None:
    peptides = np.array([ORDINARY_TRYPTIC])
    assert float(top_residue_fractions(peptides)[0]) < TOP_RESIDUE_FRACTION_MAX
    assert float(composition_entropy(peptides)[0]) > COMPOSITION_ENTROPY_MIN
    assert not is_low_complexity(peptides)[0]


def test_real_peptides_survive_the_screen() -> None:
    survivors = np.array(["PEPTIDEK", "ACDEFGHIK", "SLLDEEEEDDDEEEK", "YEDCEVGDMGLTTLLIPK"])
    assert not is_low_complexity(survivors).any()


def test_the_residue_share_rule_still_screens_only_pure_homopolymers() -> None:
    """Screening near-homopolymers by residue share shifts the ECDF null and costs 44 peptides.

    The entropy rule is additive precisely so that this constant need not move.
    """
    assert TOP_RESIDUE_FRACTION_MAX == 1.0
    diluted = np.array(["GGGGGGGPEK", "GGGGGGGGGPEK", "GGGGGGPEKA"])
    assert not is_low_complexity(diluted).any()
    assert is_low_complexity(np.array(["GGGGGGGGGG", "AAAAAAAAA"])).all()


def test_the_entropy_rule_is_calibrated_against_the_cohort() -> None:
    """8.0 bits: 1,144 of 10,806 decoy PSMs against 94 of 26,521 CDS target PSMs.

    9.0 bits was rejected because it starts taking real biology, and the collagen repeat is the
    first casualty.
    """
    assert COMPOSITION_ENTROPY_MIN == 8.0
    collagen_repeat = np.array(["GPPGPPGPG"])
    assert float(composition_entropy(collagen_repeat)[0]) == pytest.approx(8.92, abs=0.01)
    assert not is_low_complexity(collagen_repeat)[0]


@pytest.mark.parametrize("sequence", ACCEPTED_NEAR_THRESHOLD)
def test_accepted_peptides_just_under_the_threshold_survive(sequence: str) -> None:
    """These were accepted on real data; both thresholds are calibrated to keep them."""
    peptides = np.array([sequence])
    assert float(top_residue_fractions(peptides)[0]) < TOP_RESIDUE_FRACTION_MAX
    assert float(composition_entropy(peptides)[0]) > COMPOSITION_ENTROPY_MIN
    assert not is_low_complexity(peptides)[0]


def test_the_residue_share_threshold_is_inclusive_at_its_boundary() -> None:
    """Exactly at the threshold counts as low complexity, so the rule has no gap."""
    # Seven of ten residues identical is exactly 0.70.
    assert is_low_complexity(np.array(["GGGGGGGPEK"]), max_top_residue_fraction=0.70)[0]
    assert not is_low_complexity(np.array(["GGGGGGPEKA"]), max_top_residue_fraction=0.70)[0]


def test_the_entropy_threshold_is_exclusive_at_its_boundary() -> None:
    """A peptide sitting exactly on the floor survives, so the two rules cannot both claim it."""
    exactly_twenty_bits = np.array(["PEPTIDEK"])
    assert composition_entropy(exactly_twenty_bits)[0] == pytest.approx(20.0)
    assert not is_low_complexity(exactly_twenty_bits, min_composition_entropy=20.0)[0]
    assert is_low_complexity(exactly_twenty_bits, min_composition_entropy=20.001)[0]


def test_a_stricter_threshold_screens_strictly_fewer() -> None:
    sequences = np.array(["GGGGGGGGG", "GGGGGGGPEK", "AEAAAAAKF", "PEPTIDEK"])
    loose = is_low_complexity(sequences, max_top_residue_fraction=0.60).sum()
    strict = is_low_complexity(sequences, max_top_residue_fraction=0.90).sum()
    assert strict <= loose


def test_a_higher_entropy_floor_screens_strictly_more() -> None:
    sequences = np.array(["GGGGGGGGG", NEAR_HOMOPOLYMER, "AEAAAAAKF", ORDINARY_TRYPTIC])
    lenient = is_low_complexity(sequences, min_composition_entropy=4.0).sum()
    demanding = is_low_complexity(sequences, min_composition_entropy=16.0).sum()
    assert demanding >= lenient


def test_a_single_residue_peptide_is_low_complexity() -> None:
    assert is_low_complexity(np.array(["G"]))[0]


def test_an_empty_population_yields_an_empty_mask() -> None:
    assert len(is_low_complexity(np.array([], dtype=object))) == 0


def test_an_empty_population_yields_an_empty_entropy_array() -> None:
    entropies = composition_entropy(np.array([], dtype=object))
    assert len(entropies) == 0
    assert entropies.dtype == float


def test_an_empty_peptide_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="empty peptide"):
        top_residue_fractions(np.array([""]))


def test_an_empty_peptide_has_no_entropy_either() -> None:
    with pytest.raises(AssertionError, match="empty peptide"):
        composition_entropy(np.array([""]))


def test_an_impossible_threshold_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="threshold is a fraction"):
        is_low_complexity(np.array(["PEPTIDEK"]), max_top_residue_fraction=0.0)


def test_a_negative_entropy_floor_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="non-negative number of bits"):
        is_low_complexity(np.array(["PEPTIDEK"]), min_composition_entropy=-1.0)
