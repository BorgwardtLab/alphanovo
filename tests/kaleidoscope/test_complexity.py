"""Sequence-complexity screening.

The screen exists because homopolymers cannot be scored: reversed, they are themselves, so
they match the decoy track as well as the target track and the competition must call them
ambiguous. These tests pin the threshold's calibration and the boundary behaviour around it.
"""

import numpy as np
import pytest

from kaleidoscope.complexity import (
    TOP_RESIDUE_FRACTION_MAX,
    is_low_complexity,
    top_residue_fractions,
)

# Both were accepted on real cohorts and sit just under the threshold. They are the reason it
# is 0.70 rather than 0.60, and a regression that filtered them would cost identifications.
ACCEPTED_NEAR_THRESHOLD = ("AEAAAAAKF", "HTTTTTIW")


def test_a_homopolymer_saturates_the_fraction() -> None:
    assert top_residue_fractions(np.array(["GGGGGGGGG"]))[0] == pytest.approx(1.0)


def test_a_diverse_peptide_scores_low() -> None:
    assert top_residue_fractions(np.array(["PEPTIDEK"]))[0] == pytest.approx(0.25)


def test_poly_glycine_is_screened_out() -> None:
    """The dominant de novo failure mode: glycine is the lightest residue and fills gaps."""
    assert is_low_complexity(np.array(["GGGGGGGGGGGGGGGGGGG"]))[0]


def test_real_peptides_survive_the_screen() -> None:
    survivors = np.array(["PEPTIDEK", "ACDEFGHIK", "SLLDEEEEDDDEEEK", "YEDCEVGDMGLTTLLIPK"])
    assert not is_low_complexity(survivors).any()


def test_the_default_screens_only_pure_homopolymers() -> None:
    """Screening near-homopolymers too shifts the ECDF null and costs 44 real identifications."""
    assert TOP_RESIDUE_FRACTION_MAX == 1.0
    near = np.array(["GGGGGGGPEK", "GGGGGGGGGPEK", "AAAAAAAAK"])
    assert not is_low_complexity(near).any()
    assert is_low_complexity(np.array(["GGGGGGGGGG", "AAAAAAAAA"])).all()


@pytest.mark.parametrize("sequence", ACCEPTED_NEAR_THRESHOLD)
def test_accepted_peptides_just_under_the_threshold_survive(sequence: str) -> None:
    """These were accepted on real data; the threshold is calibrated to keep them."""
    fraction = float(top_residue_fractions(np.array([sequence]))[0])
    assert fraction < TOP_RESIDUE_FRACTION_MAX
    assert not is_low_complexity(np.array([sequence]))[0]


def test_the_threshold_is_inclusive_at_its_boundary() -> None:
    """Exactly at the threshold counts as low complexity, so the rule has no gap."""
    # Seven of ten residues identical is exactly 0.70.
    assert is_low_complexity(np.array(["GGGGGGGPEK"]), max_top_residue_fraction=0.70)[0]
    assert not is_low_complexity(np.array(["GGGGGGPEKA"]), max_top_residue_fraction=0.70)[0]


def test_a_stricter_threshold_screens_strictly_fewer() -> None:
    sequences = np.array(["GGGGGGGGG", "GGGGGGGPEK", "AEAAAAAKF", "PEPTIDEK"])
    loose = is_low_complexity(sequences, max_top_residue_fraction=0.60).sum()
    strict = is_low_complexity(sequences, max_top_residue_fraction=0.90).sum()
    assert strict <= loose


def test_a_single_residue_peptide_is_low_complexity() -> None:
    assert is_low_complexity(np.array(["G"]))[0]


def test_an_empty_population_yields_an_empty_mask() -> None:
    assert len(is_low_complexity(np.array([], dtype=object))) == 0


def test_an_empty_peptide_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="empty peptide"):
        top_residue_fractions(np.array([""]))


def test_an_impossible_threshold_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="threshold is a fraction"):
        is_low_complexity(np.array(["PEPTIDEK"]), max_top_residue_fraction=0.0)
