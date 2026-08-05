"""Candidate PSM features: score margin, precursor mass error, and calibration inertness.

The contract these tests defend is that a feature column rides along on the PSM table without
reaching the calibration. Only the score named in
``statistical_control_contract["calibration_score"]`` may move a Q-value.
"""

import numpy as np
import pandas as pd
import pytest
from alphabase.constants.atom import MASS_PROTON

from kaleidoscope.cli import BEAM_RANK_MAX, _score_margins
from kaleidoscope.competition import calibrate_competition_table, statistical_control_contract
from kaleidoscope.precursor import CHARGE_MAX, peptide_neutral_masses, precursor_ppm_abs


def _raw(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    """Build a raw prediction frame from ``(spec_idx, beam_rank, score)`` triples."""
    return pd.DataFrame(rows, columns=["spec_idx", "beam_rank", "score"])


@pytest.fixture
def calibratable() -> pd.DataFrame:
    """A genomic competition populous enough to calibrate."""
    rng = np.random.default_rng(4)
    # The anchor-decoy subtraction is only identifiable with strictly more targets than decoys
    # (`fdr._subtracted_target_ecdf`), so the pool is deliberately target-heavy.
    scores = np.concatenate([rng.uniform(0.8, 1.0, 300), rng.uniform(-0.5, 0.0, 100)])
    states = ["target"] * 300 + ["decoy"] * 100
    return pd.DataFrame(
        {
            "spec_idx": np.arange(400),
            "Sequence": ["PEPTIDEAA"] * 400,
            "Score": scores,
            "competition_state": states,
            "calibration_pool": ["genomic"] * 400,
            "Annotation": ["CDS"] * 400,
            "Decoy": ["T"] * 300 + ["D"] * 100,
        }
    )


def test_margin_is_the_gap_to_the_runner_up() -> None:
    margins = _score_margins(_raw([(1, 0, 0.9), (1, 1, 0.4)])).set_index("spec_idx")
    assert margins.loc[1, "score_delta"] == pytest.approx(0.5)
    assert bool(margins.loc[1, "has_score_delta"]) is True


def test_a_tie_is_a_zero_margin_not_a_missing_one() -> None:
    """A genuine tie between the top two candidates is real evidence, not absent evidence."""
    margins = _score_margins(_raw([(1, 0, 0.7), (1, 1, 0.7)])).set_index("spec_idx")
    assert margins.loc[1, "score_delta"] == pytest.approx(0.0)
    assert bool(margins.loc[1, "has_score_delta"]) is True


def test_a_single_beam_entry_has_no_margin() -> None:
    """No runner-up is a distinct state from a zero gap and must not collapse onto a sentinel."""
    margins = _score_margins(_raw([(1, 0, 0.9)])).set_index("spec_idx")
    assert np.isnan(margins.loc[1, "score_delta"])
    assert bool(margins.loc[1, "has_score_delta"]) is False


def test_predictions_without_beam_ranks_carry_no_margin() -> None:
    raw = pd.DataFrame({"spec_idx": [1, 2], "score": [0.9, 0.8]})
    margins = _score_margins(raw)
    assert margins["score_delta"].isna().all()
    assert not margins["has_score_delta"].any()


def test_ranks_below_the_runner_up_do_not_change_the_margin() -> None:
    """Only rank one sets the margin; a deeper beam must produce an identical answer."""
    shallow = _score_margins(_raw([(1, 0, 0.9), (1, 1, 0.4)]))
    deep = _score_margins(_raw([(1, 0, 0.9), (1, 1, 0.4), *[(1, r, 0.1) for r in range(2, 40)]]))
    assert deep.loc[0, "score_delta"] == pytest.approx(shallow.loc[0, "score_delta"])


def test_absurd_beam_width_fails_loudly() -> None:
    with pytest.raises(ValueError, match="beam width exceeds"):
        _score_margins(_raw([(1, 0, 0.9), (1, BEAM_RANK_MAX + 1, 0.4)]))


def test_zero_mass_error_when_observation_matches_the_sequence() -> None:
    mass = float(peptide_neutral_masses(np.array(["PEPTIDEK"]))[0])
    observed = (mass + 2 * MASS_PROTON) / 2
    ppm = precursor_ppm_abs(np.array(["PEPTIDEK"]), np.array([observed]), np.array([2]))
    assert ppm[0] == pytest.approx(0.0, abs=1e-6)


def test_mass_error_is_absolute_and_scaled_to_ppm() -> None:
    """A deliberate +10 ppm and -10 ppm offset must both read as 10."""
    mass = float(peptide_neutral_masses(np.array(["PEPTIDEK"]))[0])
    high = ((mass * (1 + 10e-6)) + 2 * MASS_PROTON) / 2
    low = ((mass * (1 - 10e-6)) + 2 * MASS_PROTON) / 2
    ppm = precursor_ppm_abs(np.array(["PEPTIDEK"] * 2), np.array([high, low]), np.array([2, 2]))
    assert ppm[0] == pytest.approx(10.0, rel=1e-3)
    assert ppm[1] == pytest.approx(10.0, rel=1e-3)


def test_isoleucine_and_leucine_give_the_same_mass() -> None:
    """Kaleidoscope collapses I to L before searching; that must not perturb the mass error."""
    masses = peptide_neutral_masses(np.array(["PEPTIDEIK", "PEPTIDELK"]))
    assert masses[0] == pytest.approx(masses[1])


@pytest.mark.parametrize("charge", [0, CHARGE_MAX + 1])
def test_impossible_charge_fails_loudly(charge: int) -> None:
    with pytest.raises(ValueError, match="precursor charge outside"):
        precursor_ppm_abs(np.array(["PEPTIDEK"]), np.array([464.7]), np.array([charge]))


def test_missing_observation_yields_nan_not_a_spurious_error() -> None:
    ppm = precursor_ppm_abs(np.array(["PEPTIDEK"]), np.array([np.nan]), np.array([2]))
    assert np.isnan(ppm[0])


def test_neutral_mass_rejects_an_empty_peptide() -> None:
    with pytest.raises(AssertionError, match="empty peptide"):
        peptide_neutral_masses(np.array([""]))


def test_feature_columns_do_not_move_a_single_q_value(calibratable: pd.DataFrame) -> None:
    """The inertness contract: wild feature values must not perturb calibration at all."""
    rng = np.random.default_rng(11)
    with_features = calibratable.assign(
        score_delta=rng.uniform(-100.0, 100.0, len(calibratable)),
        has_score_delta=rng.integers(0, 2, len(calibratable)).astype(bool),
        precursor_charge=rng.integers(1, 5, len(calibratable)),
        precursor_ppm_abs=rng.uniform(0.0, 500.0, len(calibratable)),
    )

    baseline = calibrate_competition_table(calibratable, q_cutoff=0.02)
    featured = calibrate_competition_table(with_features, q_cutoff=0.02)

    assert baseline["calibration_valid"].all()
    pd.testing.assert_series_equal(baseline["Q"], featured["Q"])
    pd.testing.assert_series_equal(baseline["PEP"], featured["PEP"])
    pd.testing.assert_series_equal(baseline["accepted"], featured["accepted"])


def test_contract_still_declares_the_raw_score_as_the_calibration_score() -> None:
    """Until a combined score is promoted, the contract must keep saying so."""
    contract = statistical_control_contract(0.01, score_population_complete=True)
    assert contract["calibration_score"] == "raw AlphaNovo score"
    assert contract["reported_score"] == "raw AlphaNovo score"
