"""Per-peak engineered features for spectrum encoding.

Implements 8 hand-engineered features per peak adapted from DiaNovo's
``PeakFeatureGeneration``, capturing local signal-to-noise, rank statistics,
and relative intensity information.
"""

import numpy as np

NUM_PEAK_FEATURES = 8


def compute_peak_features(
    mzs: np.ndarray,
    intensities: np.ndarray,
    local_window: float = 50.0,
    mz_max: float = 2500.0,
) -> np.ndarray:
    """Compute 8 engineered features for each peak in a spectrum.

    Parameters
    ----------
    mzs : np.ndarray
        Sorted m/z values of shape (N,).
    intensities : np.ndarray
        Intensity values of shape (N,).
    local_window : float
        Half-width in Da for the local neighbourhood window.
    mz_max : float
        Maximum m/z value used for normalization.

    Returns
    -------
    np.ndarray
        Feature matrix of shape (N, 8), dtype float32.

        ====  ============================  ==================================
        Idx   Name                          Formula
        ====  ============================  ==================================
        0     Normalized m/z                ``exp(-mz / mz_max)``
        1     Global relative intensity     ``I / max(I)``
        2     Local significance            ``tanh((I / local_min - 1) / 2)``
        3     Total rank                    ``searchsorted(sorted_I, I) / N``
        4     Total half-rank               ``searchsorted(sorted_I, I/2) / N``
        5     Local rank                    rank within ±window / local_N
        6     Local half-rank               half-rank within ±window / local_N
        7     Local relative intensity      ``I / local_max``
        ====  ============================  ==================================

    Example
    -------
    >>> import numpy as np
    >>> from alphanovo.dataset.peak_features import compute_peak_features
    >>> mzs = np.array([100.0, 200.0, 300.0])
    >>> intensities = np.array([0.5, 1.0, 0.25])
    >>> features = compute_peak_features(mzs, intensities)
    >>> features.shape
    (3, 8)
    >>> features.dtype
    dtype('float32')
    """
    mzs = np.asarray(mzs, dtype=np.float64)
    intensities = np.asarray(intensities, dtype=np.float64)
    n = len(mzs)

    if n == 0 or intensities.max() == 0.0:
        return np.zeros((n, NUM_PEAK_FEATURES), dtype=np.float32)

    features = np.empty((n, NUM_PEAK_FEATURES), dtype=np.float64)

    i_max = intensities.max()
    sorted_intensities = np.sort(intensities)

    # Feature 0: Normalized m/z
    features[:, 0] = np.exp(-mzs / mz_max)

    # Feature 1: Global relative intensity
    features[:, 1] = intensities / i_max

    # Feature 3: Total rank (fraction of peaks with intensity <= I)
    features[:, 3] = np.searchsorted(sorted_intensities, intensities, side="left") / n

    # Feature 4: Total half-rank (fraction of peaks with intensity <= I/2)
    features[:, 4] = np.searchsorted(sorted_intensities, intensities / 2.0, side="left") / n

    # Local features (2, 5, 6, 7) — computed per peak using the ±window
    sorted_mzs = np.sort(mzs)
    for i in range(n):
        lo = np.searchsorted(sorted_mzs, mzs[i] - local_window, side="left")
        hi = np.searchsorted(sorted_mzs, mzs[i] + local_window, side="right")
        local_intensities = intensities[lo:hi]
        local_n = len(local_intensities)

        local_min = local_intensities.min()
        local_max = local_intensities.max()

        # Feature 2: Local significance
        if local_min > 0.0:
            features[i, 2] = np.tanh((intensities[i] / local_min - 1.0) / 2.0)
        else:
            features[i, 2] = 0.0

        # Feature 5: Local rank
        local_sorted = np.sort(local_intensities)
        features[i, 5] = np.searchsorted(local_sorted, intensities[i], side="left") / local_n

        # Feature 6: Local half-rank
        features[i, 6] = np.searchsorted(local_sorted, intensities[i] / 2.0, side="left") / local_n

        # Feature 7: Local relative intensity
        if local_max > 0.0:
            features[i, 7] = intensities[i] / local_max
        else:
            features[i, 7] = 0.0

    return features.astype(np.float32)
