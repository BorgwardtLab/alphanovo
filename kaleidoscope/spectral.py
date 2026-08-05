"""Spectral similarity and retention-time features for competed PSMs.

pXg's two remaining transferable features compare a de novo call against what the spectrum
should look like if the call were right: the angle between observed and predicted fragment
intensities, and the gap between observed and predicted retention time.

Prediction happens out of process. peptdeep pins ``numpy<2`` while this package runs numpy 2
on Python 3.13, so the models run in their own environment and hand back a table of predicted
fragments and indexed retention times. This module owns everything downstream of that: matching
fragments, scoring the angle, and calibrating retention time onto the run's own scale.

The angle is the normalized spectral contrast angle, which is bounded in ``[0, 1]`` with 1 for
identical spectra. It is preferred to a bare cosine because it spreads the high-similarity range
where correct identifications actually sit.
"""

import numpy as np

from kaleidoscope.precursor import PPM_SCALE

# Fragment matching tolerance. Orbitrap MS2 is well inside this; the value is the same order as
# the 20 ppm fragment rule the anchor-bag matcher already applies, so the two agree about what
# counts as the same peak.
FRAGMENT_TOLERANCE_PPM = 20.0

# Retention-time calibration needs enough confident anchors to fit a monotone relation. Below
# this the feature is withheld rather than fitted to noise.
RT_CALIBRATION_ANCHORS_MIN = 100


def match_fragment_intensities(
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    predicted_mz: np.ndarray,
    predicted_intensity: np.ndarray,
    tolerance_ppm: float = FRAGMENT_TOLERANCE_PPM,
) -> tuple[np.ndarray, np.ndarray]:
    """Align one spectrum's observed peaks to predicted fragments by m/z.

    Every predicted fragment contributes a pair, taking the closest observed peak within
    tolerance and zero when none exists. Observed peaks with no predicted counterpart are
    dropped: the angle asks whether the predicted pattern is present, and an unpredicted peak
    is not evidence against a call when the model only emits some ion series.

    Parameters
    ----------
    observed_mz, observed_intensity : numpy.ndarray
        One spectrum's peaks, ascending in m/z.
    predicted_mz, predicted_intensity : numpy.ndarray
        Predicted fragments for the called peptide.
    tolerance_ppm : float, optional
        Matching window in parts per million.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Paired observed and predicted intensities, one entry per predicted fragment.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.spectral import match_fragment_intensities
    >>> obs_i, pred_i = match_fragment_intensities(
    ...     np.array([100.0, 200.0]), np.array([1.0, 2.0]),
    ...     np.array([200.0]), np.array([5.0]),
    ... )
    >>> float(obs_i[0]), float(pred_i[0])
    (2.0, 5.0)
    """
    assert len(observed_mz) == len(observed_intensity), "every observed peak needs an intensity"
    assert len(predicted_mz) == len(predicted_intensity), "every predicted fragment needs an intensity"
    if len(predicted_mz) == 0:
        return np.zeros(0), np.zeros(0)
    matched = np.zeros(len(predicted_mz), dtype=float)
    if len(observed_mz):
        insert = np.searchsorted(observed_mz, predicted_mz)
        for side in (-1, 0):
            index = np.clip(insert + side, 0, len(observed_mz) - 1)
            within = np.abs(observed_mz[index] - predicted_mz) / predicted_mz * PPM_SCALE <= tolerance_ppm
            matched = np.where(within & (observed_intensity[index] > matched), observed_intensity[index], matched)
    assert len(matched) == len(predicted_intensity), "each predicted fragment yields one pair"
    return matched, np.asarray(predicted_intensity, dtype=float)


def spectral_angle(observed_intensity: np.ndarray, predicted_intensity: np.ndarray) -> float:
    """Return the normalized spectral contrast angle between two intensity vectors.

    Parameters
    ----------
    observed_intensity, predicted_intensity : numpy.ndarray
        Paired intensities over the same fragments.

    Returns
    -------
    float
        One for identical patterns, zero for orthogonal ones, NaN when either vector is empty
        or carries no signal.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.spectral import spectral_angle
    >>> float(spectral_angle(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])))
    1.0
    """
    assert len(observed_intensity) == len(predicted_intensity), "intensity vectors must be paired"
    if len(observed_intensity) == 0:
        return float("nan")
    observed = np.sqrt(np.clip(np.asarray(observed_intensity, dtype=float), 0.0, None))
    predicted = np.sqrt(np.clip(np.asarray(predicted_intensity, dtype=float), 0.0, None))
    observed_norm = np.linalg.norm(observed)
    predicted_norm = np.linalg.norm(predicted)
    if observed_norm == 0.0 or predicted_norm == 0.0:
        return float("nan")
    cosine = float(np.clip(observed @ predicted / (observed_norm * predicted_norm), -1.0, 1.0))
    assert -1.0 <= cosine <= 1.0, "a cosine similarity is bounded"
    return 1.0 - 2.0 * float(np.arccos(cosine)) / np.pi


def calibrate_retention_time(
    predicted_index: np.ndarray,
    observed_time: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    """Map indexed retention times onto the run's own time scale.

    Predicted retention time is an index, not minutes, and every run has its own gradient. It
    is calibrated on confidently identified peptides, mirroring how pXg calibrates its own
    predictions on canonical peptides before taking a difference.

    Parameters
    ----------
    predicted_index : numpy.ndarray
        Predicted retention index per PSM.
    observed_time : numpy.ndarray
        Observed retention time per PSM.
    anchors : numpy.ndarray
        Boolean mask selecting the confident PSMs to fit on.

    Returns
    -------
    numpy.ndarray
        Predicted retention time on the observed scale, or all-NaN when there are too few
        anchors to fit rather than a line through noise.

    Example
    -------
    >>> import numpy as np
    >>> from kaleidoscope.spectral import calibrate_retention_time
    >>> index = np.arange(200.0)
    >>> fitted = calibrate_retention_time(index, 2.0 * index + 5.0, np.ones(200, dtype=bool))
    >>> bool(np.allclose(fitted[:3], [5.0, 7.0, 9.0]))
    True
    """
    assert len(predicted_index) == len(observed_time), "every PSM needs both times"
    assert len(predicted_index) == len(anchors), "the anchor mask must cover every PSM"
    usable = anchors & np.isfinite(predicted_index) & np.isfinite(observed_time)
    if int(usable.sum()) < RT_CALIBRATION_ANCHORS_MIN:
        return np.full(len(predicted_index), np.nan)
    slope, intercept = np.polyfit(predicted_index[usable], observed_time[usable], deg=1)
    assert np.isfinite(slope), "a calibration slope must be finite"
    assert np.isfinite(intercept), "a calibration intercept must be finite"
    return slope * np.asarray(predicted_index, dtype=float) + intercept


def retention_time_delta(
    predicted_index: np.ndarray,
    observed_time: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    """Return absolute calibrated retention-time error per PSM.

    Parameters
    ----------
    predicted_index, observed_time, anchors : numpy.ndarray
        As for :func:`calibrate_retention_time`.

    Returns
    -------
    numpy.ndarray
        Absolute difference on the observed time scale, NaN where calibration was withheld.
    """
    calibrated = calibrate_retention_time(predicted_index, observed_time, anchors)
    delta = np.abs(np.asarray(observed_time, dtype=float) - calibrated)
    assert len(delta) == len(observed_time), "every PSM yields one delta"
    return delta
