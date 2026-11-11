import pytest

from alphanovo.entrapment.accepted_psms import passes_percolator_probability
from alphanovo.entrapment.estimators import (
    classify_entrapment_proteins,
    combined_fdp,
    lower_bound_fdp,
    paired_fdp,
    panel_pairs,
    panel_sides,
)


def test_entrapment_protein_classification_handles_mixed_assignments() -> None:
    assert classify_entrapment_proteins("entrap_1") == (True, False, False)
    assert classify_entrapment_proteins("alphanovo_1") == (False, True, False)
    assert classify_entrapment_proteins("sp|P1|REF;entrap_1") == (True, False, True)


def test_wen_combined_estimator_counts_both_panel_sides() -> None:
    assert combined_fdp(0, 0, 1.0) == 0.0
    assert combined_fdp(99, 1, 1.0) == pytest.approx(2.0)
    assert combined_fdp(90, 10, 0.5) == pytest.approx(30.0)


def test_wen_combined_estimator_requires_positive_ratio() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        combined_fdp(1, 1, 0.0)


def test_wen_lower_bound_and_paired_estimators() -> None:
    assert lower_bound_fdp(90, 10) == pytest.approx(10.0)
    assert paired_fdp(90, 10, 2, 1) == pytest.approx(14.0)


def test_panel_sets_drop_peptides_longer_than_the_searchable_length() -> None:
    receipt = {
        "T_A": ["AAAAAAAAAK", "L" * 31 + "K"],
        "E_A": ["KAAAAAAAAA", "K" + "L" * 31],
        "pairs": [["AAAAAAAAAK", "KAAAAAAAAA"], ["L" * 31 + "K", "K" + "L" * 31]],
    }
    assert panel_sides(receipt, 9, 30) == ({"AAAAAAAAAK"}, {"KAAAAAAAAA"})
    assert panel_pairs(receipt, 9, 30) == [("AAAAAAAAAK", "KAAAAAAAAA")]
    assert len(panel_sides(receipt, 9, None)[0]) == 2


@pytest.mark.parametrize(("probability", "expected"), [("0.989999", False), ("0.99", True), ("0.990001", True)])
def test_reported_percolator_probability_uses_the_inclusive_entrapment_boundary(probability, expected):
    assert passes_percolator_probability(probability) is expected


@pytest.mark.parametrize("probability", ["nan", "inf", "-0.1", "1.1", ""])
def test_invalid_reported_percolator_probability_fails_loudly(probability):
    with pytest.raises(ValueError):
        passes_percolator_probability(probability)
