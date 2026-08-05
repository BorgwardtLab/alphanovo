"""Spectral similarity and retention-time features.

These are the two features prediction supplies. Each must be invariant to the things that
should not matter (overall intensity scale, unpredicted peaks) and must withhold rather than
guess when its inputs cannot support an answer.
"""

import numpy as np
import pytest

from kaleidoscope.spectral import (
    RT_CALIBRATION_ANCHORS_MIN,
    calibrate_retention_time,
    match_fragment_intensities,
    retention_time_delta,
    spectral_angle,
)


def test_identical_spectra_score_one() -> None:
    intensities = np.array([1.0, 5.0, 2.0, 9.0])
    assert spectral_angle(intensities, intensities.copy()) == pytest.approx(1.0)


def test_proportional_spectra_score_one() -> None:
    """Absolute intensity scale is an acquisition artefact and must not affect the angle."""
    observed = np.array([1.0, 2.0, 3.0])
    assert spectral_angle(observed, observed * 1000.0) == pytest.approx(1.0)


def test_orthogonal_spectra_score_zero() -> None:
    assert spectral_angle(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)


def test_partial_overlap_lands_between_the_extremes() -> None:
    angle = spectral_angle(np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0]))
    assert 0.0 < angle < 1.0


def test_an_empty_or_silent_spectrum_yields_nan_not_a_score() -> None:
    assert np.isnan(spectral_angle(np.zeros(0), np.zeros(0)))
    assert np.isnan(spectral_angle(np.array([0.0, 0.0]), np.array([1.0, 2.0])))


def test_fragments_match_within_tolerance_and_not_outside_it() -> None:
    predicted_mz = np.array([500.0])
    inside = 500.0 * (1 + 5e-6)
    outside = 500.0 * (1 + 5e-5)
    observed, _ = match_fragment_intensities(np.array([inside]), np.array([7.0]), predicted_mz, np.array([1.0]))
    assert observed[0] == pytest.approx(7.0)
    observed, _ = match_fragment_intensities(np.array([outside]), np.array([7.0]), predicted_mz, np.array([1.0]))
    assert observed[0] == 0.0


def test_an_unmatched_predicted_fragment_contributes_zero_intensity() -> None:
    """A predicted peak the spectrum lacks is evidence against the call and must be kept."""
    observed, predicted = match_fragment_intensities(
        np.array([100.0]), np.array([1.0]), np.array([100.0, 800.0]), np.array([1.0, 1.0])
    )
    assert len(observed) == 2
    assert observed[1] == 0.0
    assert predicted[1] == 1.0


def test_peaks_outside_the_predicted_series_are_ignored() -> None:
    """The model emits only some ion series; unpredicted peaks are not counter-evidence."""
    predicted_mz = np.array([200.0])
    predicted_intensity = np.array([1.0])
    without = spectral_angle(
        *match_fragment_intensities(np.array([200.0]), np.array([1.0]), predicted_mz, predicted_intensity)
    )
    with_extra = spectral_angle(
        *match_fragment_intensities(np.array([200.0, 900.0]), np.array([1.0, 50.0]), predicted_mz, predicted_intensity)
    )
    assert with_extra == pytest.approx(without)


def test_an_empty_prediction_yields_no_pairs() -> None:
    observed, predicted = match_fragment_intensities(np.array([100.0]), np.array([1.0]), np.zeros(0), np.zeros(0))
    assert len(observed) == 0
    assert len(predicted) == 0
    assert np.isnan(spectral_angle(observed, predicted))


def test_a_spectrum_with_no_peaks_matches_nothing() -> None:
    observed, predicted = match_fragment_intensities(
        np.zeros(0), np.zeros(0), np.array([100.0, 200.0]), np.array([1.0, 1.0])
    )
    assert list(observed) == [0.0, 0.0]
    assert np.isnan(spectral_angle(observed, predicted))


def test_calibration_recovers_a_known_linear_gradient() -> None:
    index = np.arange(300.0)
    observed = 3.5 * index + 12.0
    fitted = calibrate_retention_time(index, observed, np.ones(len(index), dtype=bool))
    np.testing.assert_allclose(fitted, observed, atol=1e-6)


def test_calibration_uses_only_the_anchors() -> None:
    """Non-anchor rows may be wrong identifications; they must not drag the fit."""
    index = np.arange(400.0)
    observed = 2.0 * index + 1.0
    corrupted = observed.copy()
    anchors = np.zeros(len(index), dtype=bool)
    anchors[:200] = True
    corrupted[200:] = -1e6
    fitted = calibrate_retention_time(index, corrupted, anchors)
    np.testing.assert_allclose(fitted[:200], observed[:200], atol=1e-6)


def test_too_few_anchors_withholds_the_feature() -> None:
    count = RT_CALIBRATION_ANCHORS_MIN - 1
    index = np.arange(float(count))
    anchors = np.ones(count, dtype=bool)
    assert np.isnan(calibrate_retention_time(index, 2.0 * index, anchors)).all()


def test_non_finite_rows_do_not_count_towards_the_anchor_floor() -> None:
    index = np.arange(200.0)
    observed = 2.0 * index
    observed[RT_CALIBRATION_ANCHORS_MIN - 1 :] = np.nan
    assert np.isnan(calibrate_retention_time(index, observed, np.ones(200, dtype=bool))).all()


def test_delta_is_absolute_and_zero_on_a_perfect_fit() -> None:
    index = np.arange(300.0)
    observed = 1.5 * index + 4.0
    delta = retention_time_delta(index, observed, np.ones(len(index), dtype=bool))
    np.testing.assert_allclose(delta, 0.0, atol=1e-6)


def test_delta_grows_with_a_deliberate_outlier() -> None:
    index = np.arange(300.0)
    observed = 1.5 * index + 4.0
    anchors = np.ones(len(index), dtype=bool)
    anchors[0] = False
    observed[0] += 25.0
    delta = retention_time_delta(index, observed, anchors)
    assert delta[0] == pytest.approx(25.0, rel=1e-3)
    assert delta[1:].max() < 1e-6
