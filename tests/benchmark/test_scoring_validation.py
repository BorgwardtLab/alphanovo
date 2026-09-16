import numpy as np
import pytest

from experiments.benchmark.scoring_validation import annotation_masses, validate_mass_rows


def test_reference_oracle_preserves_carbamyl_and_residue_modification():
    assert annotation_masses("AC", "Carbamyl@Any_N-term;Carbamidomethyl@C", "0;2") == pytest.approx(
        [43.005814, 71.037114, 160.030649], abs=0.0001
    )


def test_reference_oracle_sums_stacked_modifications_without_losing_residue():
    assert annotation_masses("M", "Oxidation@M;Oxidation@M", "1;1") == pytest.approx([163.030314], abs=0.0001)


def test_reference_oracle_preserves_unnamed_internal_methionine_shift():
    assert annotation_masses("AMR", "MassShift:-29.992806@M", "2") == pytest.approx(
        [71.037114, 101.047679, 156.101111], abs=0.0001
    )


@pytest.mark.parametrize("shift", ["nan", "inf", "-inf"])
def test_reference_oracle_rejects_nonfinite_numeric_shifts(shift):
    with pytest.raises(ValueError, match="nonfinite reference modification"):
        annotation_masses("AMR", f"MassShift:{shift}@M", "2")


def test_reference_oracle_does_not_reinterpret_internal_hse_as_numeric():
    with pytest.raises(ValueError, match="nonterminal reference modification"):
        annotation_masses("AMR", "Met->Hse@M^Any_C-term", "2")


@pytest.mark.parametrize("site", ["0", "1"])
def test_reference_oracle_pyro_glu_replaces_first_residue(site):
    assert annotation_masses("QA", "Gln->pyro-Glu@Q^Any_N-term", site) == pytest.approx(
        [111.032028, 71.037114], abs=0.0001
    )


@pytest.mark.parametrize(
    ("mods", "sites"),
    [("Unknown@A", "1"), ("Oxidation@M", "1"), ("Carbamyl@Any_N-term", "9"), ("Oxidation@M", "")],
)
def test_reference_oracle_rejects_unresolvable_or_inconsistent_annotations(mods, sites):
    with pytest.raises(ValueError):
        annotation_masses("AC", mods, sites)


def test_mass_validation_catches_identical_loss_on_all_scoring_paths():
    expected = [[43.0058, 71.0371, 160.0306]]
    with pytest.raises(ValueError, match="reference mass mismatch.*row 0"):
        validate_mass_rows(expected, [[71.0371, 160.0306]])
    with pytest.raises(ValueError, match="reference mass mismatch.*row 0"):
        validate_mass_rows(expected, [[np.nan, 71.0371, 160.0306]])
    assert validate_mass_rows(expected, [[43.006, 71.0371, 160.0306]]) == 1


def test_mass_validation_rejects_missing_rows():
    with pytest.raises(ValueError, match="row count"):
        validate_mass_rows([[71.0371]], [])
