"""Isotope-pattern-based charge detection and fragment deconvolution.

Ported from the Rust implementation in ``scripts/venable_rust/src/main.rs``.
"""

from dataclasses import dataclass

import numpy as np
from alphabase.constants.atom import MASS_ISOTOPE, MASS_PROTON


@dataclass
class DeconvolutionConfig:
    """Parameters for charge deconvolution and deisotoping.

    Parameters
    ----------
    max_fragment_charge : int
        Maximum fragment charge state to test.
    isotope_tolerance : float
        Da tolerance for matching isotope peaks.
    min_isotope_ratio : float
        Minimum M+1/M0 intensity ratio to accept a charge assignment.
    max_isotope_ratio : float
        Maximum M+1/M0 intensity ratio to accept a charge assignment.
    min_peaks_for_deconv : float
        Intensity percentile below which peaks are skipped.
    """

    max_fragment_charge: int = 3
    isotope_tolerance: float = 0.02
    min_isotope_ratio: float = 0.1
    max_isotope_ratio: float = 2.0
    min_peaks_for_deconv: float = 10.0


def _percentile(data: np.ndarray, p: float) -> float:
    if data.size == 0:
        return 0.0
    idx = round(p / 100.0 * (data.size - 1))
    idx = min(idx, data.size - 1)
    return float(np.partition(data, idx)[idx])


def detect_isotope_charges(
    mz: np.ndarray,
    intensity: np.ndarray,
    config: DeconvolutionConfig,
) -> np.ndarray:
    """Detect fragment charge states from isotope spacing patterns.

    For each peak, tests charge hypotheses z=1..max_fragment_charge by
    looking for an M+1 peak at spacing ``MASS_ISOTOPE / z``.  An M+2
    confirmation adds bonus evidence.  Keeps the charge with the best
    evidence score; defaults to z=1.

    Parameters
    ----------
    mz : np.ndarray
        Fragment m/z values.
    intensity : np.ndarray
        Fragment intensities.
    config : DeconvolutionConfig
        Deconvolution parameters.

    Returns
    -------
    np.ndarray
        Int32 array of detected charges, same length as *mz*.
    """
    n = mz.size
    if n == 0:
        return np.ones(0, dtype=np.int32)

    intensity_threshold = _percentile(intensity, config.min_peaks_for_deconv)

    detected_charges = np.ones(n, dtype=np.int32)
    best_evidence = np.zeros(n, dtype=np.float64)

    sort_idx = np.argsort(mz)
    mz_sorted = mz[sort_idx]
    intensity_sorted = intensity[sort_idx]

    tol = config.isotope_tolerance

    for z in range(1, config.max_fragment_charge + 1):
        isotope_spacing = MASS_ISOTOPE / z

        for i in range(n):
            orig_idx = sort_idx[i]
            if intensity[orig_idx] < intensity_threshold:
                continue

            expected_m1 = mz_sorted[i] + isotope_spacing

            m1_left = np.searchsorted(mz_sorted, expected_m1 - tol, side="left")
            m1_right = np.searchsorted(mz_sorted, expected_m1 + tol, side="right")

            if m1_left >= m1_right:
                continue

            dists = np.abs(mz_sorted[m1_left:m1_right] - expected_m1)
            best_match = m1_left + int(np.argmin(dists))

            m1_int = intensity_sorted[best_match]
            ratio = m1_int / intensity_sorted[i]

            if ratio <= config.min_isotope_ratio or ratio >= config.max_isotope_ratio:
                continue

            evidence = 1.0

            expected_m2 = mz_sorted[i] + 2.0 * isotope_spacing
            m2_left = np.searchsorted(mz_sorted, expected_m2 - tol, side="left")
            m2_right = np.searchsorted(mz_sorted, expected_m2 + tol, side="right")
            if m2_left < m2_right:
                evidence += 0.5

            if evidence > best_evidence[orig_idx]:
                best_evidence[orig_idx] = evidence
                detected_charges[orig_idx] = z

    return detected_charges


def convert_to_z1(mz: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """Convert observed m/z values to z=1 equivalents.

    Parameters
    ----------
    mz : np.ndarray
        Observed fragment m/z values.
    charges : np.ndarray
        Detected charge state per peak.

    Returns
    -------
    np.ndarray
        z=1 equivalent m/z: ``mz * z - (z - 1) * MASS_PROTON``.
    """
    charges_f = charges.astype(np.float64)
    return mz * charges_f - (charges_f - 1.0) * MASS_PROTON


def deconvolve_fragments(
    mz: np.ndarray,
    intensity: np.ndarray,
    config: DeconvolutionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect fragment charges and convert to z=1 equivalents.

    Parameters
    ----------
    mz : np.ndarray
        Fragment m/z values.
    intensity : np.ndarray
        Fragment intensities.
    config : DeconvolutionConfig
        Deconvolution parameters.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(mz_z1, intensity, detected_charges)``
    """
    if mz.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, np.empty(0, dtype=np.int32)

    detected_charges = detect_isotope_charges(mz, intensity, config)
    mz_z1 = convert_to_z1(mz, detected_charges)
    return mz_z1, intensity.copy(), detected_charges


def deisotope_spectrum(
    mz: np.ndarray,
    intensity: np.ndarray,
    config: DeconvolutionConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove isotope peaks (M+1, M+2, M+3), keeping monoisotopic peaks.

    Parameters
    ----------
    mz : np.ndarray
        Fragment m/z values.
    intensity : np.ndarray
        Fragment intensities.
    config : DeconvolutionConfig
        Deconvolution parameters (uses isotope_tolerance and ratio bounds).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, int]
        ``(mz_mono, intensity_mono, n_removed)``
    """
    if mz.size == 0:
        return mz.copy(), intensity.copy(), 0

    sort_idx = np.argsort(mz)
    mz_sorted = mz[sort_idx]
    intensity_sorted = intensity[sort_idx]
    n = mz_sorted.size
    is_isotope = np.zeros(n, dtype=np.bool_)
    tol = config.isotope_tolerance

    for isotope_n in range(1, 4):
        expected_diff = isotope_n * MASS_ISOTOPE

        for i in range(n):
            if is_isotope[i]:
                continue
            for j in range(i + 1, n):
                diff = mz_sorted[j] - mz_sorted[i]
                if diff > expected_diff + tol:
                    break
                if abs(diff - expected_diff) < tol:
                    ratio = intensity_sorted[j] / intensity_sorted[i]
                    if config.min_isotope_ratio < ratio < config.max_isotope_ratio:
                        is_isotope[j] = True

    n_removed = int(is_isotope.sum())
    keep = ~is_isotope
    return mz_sorted[keep], intensity_sorted[keep], n_removed
