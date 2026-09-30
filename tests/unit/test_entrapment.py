import pytest

from experiments.entrapment.estimators import (
    classify_entrapment_proteins,
    combined_fdp,
    lower_bound_fdp,
    paired_fdp,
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
