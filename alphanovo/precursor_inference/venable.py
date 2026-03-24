"""Venable-style cross-correlation for MS2-only precursor inference.

Ported from the Rust implementation in ``scripts/venable_rust/src/main.rs``.
The algorithm restricts pair-sum search to the precursor isolation window,
performs isotope-based charge deconvolution, and uses noise-thresholded
local-maxima peak finding.

Reference: Venable et al., Anal. Chem. 2006, 78, 1921-1929.
"""

from dataclasses import dataclass, field

import numpy as np
from alphabase.constants.atom import MASS_PROTON

from alphanovo.precursor_inference.charge_deconvolution import (
    DeconvolutionConfig,
    deconvolve_fragments,
    deisotope_spectrum,
)


@dataclass
class VenableConfig:
    """Configuration for the Venable cross-correlation pipeline.

    Parameters
    ----------
    bin_width : float
        Bin width in Da for the sparse pair-sum histogram.
    centroid_window : int
        Number of bins on each side for weighted centroid refinement.
    noise_threshold_factor : float
        Multiplier of median cross-correlation for noise threshold.
    isolation_window : float
        Isolation window half-width in Da.
    ppm_tolerance : float
        PPM tolerance for MS1 matching evaluation.
    max_fragment_charge : int
        Maximum fragment charge to test in isotope-based deconvolution.
    isotope_tolerance : float
        Da tolerance for isotope peak matching.
    min_isotope_ratio : float
        Minimum M+1/M0 intensity ratio for charge assignment.
    max_isotope_ratio : float
        Maximum M+1/M0 intensity ratio for charge assignment.
    min_peaks_for_deconv : float
        Intensity percentile threshold for skipping weak peaks.
    deisotope : bool
        Whether to remove isotope peaks before pair-sum analysis.
    """

    bin_width: float = 0.02
    centroid_window: int = 3
    noise_threshold_factor: float = 2.0
    isolation_window: float = 2.0
    ppm_tolerance: float = 20.0
    max_fragment_charge: int = 3
    isotope_tolerance: float = 0.02
    min_isotope_ratio: float = 0.1
    max_isotope_ratio: float = 2.0
    min_peaks_for_deconv: float = 10.0
    deisotope: bool = False

    def to_deconv_config(self) -> DeconvolutionConfig:
        """Convert to a `DeconvolutionConfig` for charge deconvolution."""
        return DeconvolutionConfig(
            max_fragment_charge=self.max_fragment_charge,
            isotope_tolerance=self.isotope_tolerance,
            min_isotope_ratio=self.min_isotope_ratio,
            max_isotope_ratio=self.max_isotope_ratio,
            min_peaks_for_deconv=self.min_peaks_for_deconv,
        )


@dataclass(frozen=True)
class CCCandidate:
    """A single precursor candidate from cross-correlation.

    Parameters
    ----------
    neutral_mass : float
        Inferred neutral precursor mass in Da.
    score : float
        Raw cross-correlation score.
    confidence : float
        Score divided by the noise floor (signal-to-noise ratio).
    shift_bins : int
        Absolute pair-sum bin position.
    """

    neutral_mass: float
    score: float
    confidence: float
    shift_bins: int = 0


@dataclass
class VenableResult:
    """Full analysis result for one spectrum.

    Parameters
    ----------
    precursor_idx : int
        Index of the precursor in the HDF file.
    precursor_mz : float
        Observed precursor m/z.
    precursor_charge : int
        Observed precursor charge.
    n_peaks_raw : int
        Number of fragment peaks before any processing.
    n_peaks_after_deconv : int
        Number of fragment peaks after charge deconvolution.
    n_peaks_z1_original : int
        Number of peaks originally assigned z=1.
    n_peaks_deconvolved : int
        Number of peaks deconvolved from z>1 to z=1.
    expected_neutral_mass : float
        Expected neutral mass from precursor m/z and charge.
    candidates : list[CCCandidate]
        Ranked list of precursor candidates.
    matches_ms1 : bool
        Whether any candidate matches the expected neutral mass.
    ms1_rank : int
        1-based rank of the matching candidate (0 if no match).
    ppm_error : float or None
        PPM error of the matching candidate.
    is_chimeric : bool
        Whether the spectrum has multiple candidate precursors.
    n_candidates : int
        Total number of candidates found.
    cc_snr : float or None
        Signal-to-noise ratio of the matching candidate.
    """

    precursor_idx: int = -1
    precursor_mz: float = 0.0
    precursor_charge: int = 0
    n_peaks_raw: int = 0
    n_peaks_after_deconv: int = 0
    n_peaks_z1_original: int = 0
    n_peaks_deconvolved: int = 0
    expected_neutral_mass: float = 0.0
    candidates: list[CCCandidate] = field(default_factory=list)
    matches_ms1: bool = False
    ms1_rank: int = 0
    ppm_error: float | None = None
    is_chimeric: bool = False
    n_candidates: int = 0
    cc_snr: float | None = None


def compute_expected_neutral_mass(precursor_mz: float, charge: int) -> float:
    """Compute neutral mass from precursor m/z and charge.

    Parameters
    ----------
    precursor_mz : float
        Observed precursor m/z.
    charge : int
        Precursor charge state.

    Returns
    -------
    float
        Neutral mass ``precursor_mz * charge - charge * MASS_PROTON``.
    """
    return precursor_mz * charge - charge * MASS_PROTON


def compute_ppm_error(observed: float, expected: float) -> float:
    """Compute absolute PPM error between observed and expected masses.

    Parameters
    ----------
    observed : float
        Observed mass.
    expected : float
        Expected mass.

    Returns
    -------
    float
        Absolute PPM error, or ``inf`` if *expected* is zero.
    """
    if expected == 0.0:
        return float("inf")
    return abs(observed - expected) / expected * 1e6


def sum_bins_to_neutral_mass(sum_bins: float, bin_width: float) -> float:
    """Convert a pair-sum bin position to neutral mass.

    Parameters
    ----------
    sum_bins : float
        Refined pair-sum bin position (may be fractional after centroiding).
    bin_width : float
        Bin width in Da.

    Returns
    -------
    float
        Neutral mass using the +0.5 bin-center convention.
    """
    sum_mz = (sum_bins + 0.5) * bin_width
    return sum_mz - 2.0 * MASS_PROTON


def bin_spectrum_sparse(
    mz: np.ndarray,
    intensity: np.ndarray,
    bin_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin a spectrum into sparse (index, weight) pairs with log-intensity.

    Uses float32 intermediate for bin-index computation to match the Rust
    ``(m as f32 / bin_width as f32) as i64`` truncation.

    Parameters
    ----------
    mz : np.ndarray
        Fragment m/z values.
    intensity : np.ndarray
        Fragment intensities.
    bin_width : float
        Bin width in Da.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Sorted unique bin indices (int64) and summed log-intensity weights
        (float64).
    """
    if mz.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    bin_idx = (mz.astype(np.float32) / np.float32(bin_width)).astype(np.int64)
    weights = np.log1p(intensity.astype(np.float64))

    unique_bins = np.unique(bin_idx)
    summed = np.zeros(unique_bins.size, dtype=np.float64)
    order = np.searchsorted(unique_bins, bin_idx)
    np.add.at(summed, order, weights)

    return unique_bins, summed


def compute_pair_sum_histogram(
    bin_indices: np.ndarray,
    bin_weights: np.ndarray,
    sum_min: int,
    sum_max: int,
) -> np.ndarray:
    """Compute histogram of pairwise bin-index sums within [sum_min, sum_max].

    For each pair of occupied bins (i, j), accumulates
    ``weight_i * weight_j`` into the histogram at position ``i + j``.
    Both orderings are counted, which doubles the score for true
    complementary pairs where ``i != j``.

    Parameters
    ----------
    bin_indices : np.ndarray
        Sorted unique bin indices (int64).
    bin_weights : np.ndarray
        Corresponding summed weights (float64).
    sum_min : int
        Lower bound of the pair-sum range.
    sum_max : int
        Upper bound of the pair-sum range.

    Returns
    -------
    np.ndarray
        Dense histogram of length ``sum_max - sum_min + 1``.
    """
    n_sums = sum_max - sum_min + 1
    if n_sums <= 0:
        return np.empty(0, dtype=np.float64)

    if bin_indices.size == 0:
        return np.zeros(n_sums, dtype=np.float64)

    histogram = np.zeros(n_sums, dtype=np.float64)

    for idx in range(bin_indices.size):
        i = int(bin_indices[idx])
        w_i = bin_weights[idx]

        j_min = sum_min - i
        j_max = sum_max - i

        left = np.searchsorted(bin_indices, j_min, side="left")
        right = np.searchsorted(bin_indices, j_max, side="right")

        if left >= right:
            continue

        partner_bins = bin_indices[left:right]
        partner_weights = bin_weights[left:right]
        hist_positions = (i + partner_bins - sum_min).astype(np.intp)
        np.add.at(histogram, hist_positions, w_i * partner_weights)

    return histogram


def _median(data: np.ndarray) -> float:
    if data.size == 0:
        return 0.0
    return float(np.median(data))


def find_correlation_maxima(
    cc: np.ndarray,
    threshold_factor: float,
    min_separation: int = 3,
) -> list[int]:
    """Find local maxima above a noise threshold with prominence filtering.

    Uses strict inequality on both sides, prominence check within
    *min_separation* bins, and greedy non-maximum suppression sorted by
    descending height.

    Parameters
    ----------
    cc : np.ndarray
        Cross-correlation (pair-sum histogram) array.
    threshold_factor : float
        Multiplier of the median for the noise threshold.
    min_separation : int
        Minimum distance in bins between accepted maxima.

    Returns
    -------
    list[int]
        Indices of accepted local maxima, sorted by score descending.
    """
    if cc.size < 3:
        return []

    noise_floor = _median(cc)
    threshold = max(threshold_factor * noise_floor, 1e-10)
    prominence_threshold = 0.01 * threshold

    peaks: list[tuple[int, float]] = []

    for i in range(1, cc.size - 1):
        if not (cc[i] > cc[i - 1] and cc[i] > cc[i + 1] and cc[i] >= threshold):
            continue

        start_left = max(0, i - min_separation)
        left_min = float(cc[start_left:i].min()) if i > start_left else cc[i]

        end_right = min(cc.size, i + 1 + min_separation)
        right_min = float(cc[i + 1 : end_right].min()) if i + 1 < end_right else cc[i]

        prominence = cc[i] - max(left_min, right_min)
        if prominence >= prominence_threshold:
            peaks.append((i, float(cc[i])))

    peaks.sort(key=lambda p: p[1], reverse=True)

    filtered: list[int] = []
    for idx, _ in peaks:
        if any(abs(idx - other) < min_separation for other in filtered):
            continue
        filtered.append(idx)

    return filtered


def refine_with_centroid(cc: np.ndarray, max_idx: int, window: int) -> float:
    """Refine a peak position using a weighted centroid.

    Parameters
    ----------
    cc : np.ndarray
        Cross-correlation array.
    max_idx : int
        Index of the local maximum to refine.
    window : int
        Number of bins on each side to include.

    Returns
    -------
    float
        Refined (fractional) bin position.
    """
    start = max(0, max_idx - window)
    end = min(cc.size, max_idx + window + 1)
    segment = cc[start:end]
    total = segment.sum()
    if total <= 0:
        return float(max_idx)
    indices = np.arange(start, end, dtype=np.float64)
    return float((indices * segment).sum() / total)


def _deconvolve_and_bin(
    mz: np.ndarray,
    intensity: np.ndarray,
    config: VenableConfig,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Deconvolve fragments and bin into sparse representation.

    Returns (bin_indices, bin_weights, n_peaks_after_deconv,
    n_peaks_z1_original, n_peaks_deconvolved).
    """
    mz = mz.astype(np.float64, copy=False)
    intensity = intensity.astype(np.float64, copy=False)

    deconv_cfg = config.to_deconv_config()
    mz_z1, intensity_deconv, detected_charges = deconvolve_fragments(mz, intensity, deconv_cfg)
    n_peaks_z1_original = int((detected_charges == 1).sum())
    n_peaks_deconvolved = int((detected_charges > 1).sum())

    if config.deisotope:
        mz_z1, intensity_deconv, _ = deisotope_spectrum(mz_z1, intensity_deconv, deconv_cfg)

    bin_indices, bin_weights = bin_spectrum_sparse(mz_z1, intensity_deconv, config.bin_width)
    return bin_indices, bin_weights, mz_z1.size, n_peaks_z1_original, n_peaks_deconvolved


def _extract_candidates(
    cc: np.ndarray,
    sum_min: int,
    config: VenableConfig,
) -> list[CCCandidate]:
    """Find maxima in the cross-correlation histogram and build candidates."""
    maxima_indices = find_correlation_maxima(cc, config.noise_threshold_factor, min_separation=3)
    noise_floor = max(_median(cc), 1e-10)

    candidates: list[CCCandidate] = []
    for max_idx in maxima_indices:
        refined = refine_with_centroid(cc, max_idx, config.centroid_window)
        absolute_sum = refined + sum_min
        neutral_mass = sum_bins_to_neutral_mass(absolute_sum, config.bin_width)
        score = float(cc[max_idx])
        candidates.append(
            CCCandidate(
                neutral_mass=neutral_mass,
                score=score,
                confidence=score / noise_floor,
                shift_bins=int(absolute_sum),
            )
        )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def _match_ms1(
    candidates: list[CCCandidate],
    expected_neutral: float,
    ppm_tolerance: float,
) -> tuple[int, float | None, float | None]:
    """Find the first candidate matching the expected neutral mass.

    Returns (ms1_rank, ppm_error, cc_snr).
    """
    for rank, cand in enumerate(candidates, start=1):
        ppm = compute_ppm_error(cand.neutral_mass, expected_neutral)
        if ppm < ppm_tolerance:
            return rank, ppm, cand.confidence
    return 0, None, None


def analyze_spectrum(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: float,
    precursor_charge: int,
    config: VenableConfig | None = None,
) -> VenableResult:
    """Run the full Venable cross-correlation pipeline on one spectrum."""
    if config is None:
        config = VenableConfig()

    n_peaks_raw = mz.size
    expected_neutral = compute_expected_neutral_mass(precursor_mz, precursor_charge)

    base = {
        "precursor_mz": precursor_mz,
        "precursor_charge": precursor_charge,
        "n_peaks_raw": n_peaks_raw,
        "expected_neutral_mass": expected_neutral,
    }

    if n_peaks_raw < 2:
        return VenableResult(**base)

    bin_indices, bin_weights, n_after, n_z1, n_deconv = _deconvolve_and_bin(mz, intensity, config)
    base.update({"n_peaks_after_deconv": n_after, "n_peaks_z1_original": n_z1, "n_peaks_deconvolved": n_deconv})

    if bin_indices.size == 0:
        return VenableResult(**base)

    isolation = config.isolation_window
    neutral_min = (precursor_mz - isolation) * precursor_charge - precursor_charge * MASS_PROTON
    neutral_max = (precursor_mz + isolation) * precursor_charge - precursor_charge * MASS_PROTON
    sum_min = int((neutral_min + 2.0 * MASS_PROTON) / config.bin_width)
    sum_max = int((neutral_max + 2.0 * MASS_PROTON) / config.bin_width)

    if sum_max <= sum_min:
        return VenableResult(**base)

    cc = compute_pair_sum_histogram(bin_indices, bin_weights, sum_min, sum_max)
    if cc.size == 0:
        return VenableResult(**base)

    candidates = _extract_candidates(cc, sum_min, config)
    ms1_rank, best_ppm, cc_snr = _match_ms1(candidates, expected_neutral, config.ppm_tolerance)

    return VenableResult(
        **base,
        candidates=candidates,
        matches_ms1=ms1_rank > 0,
        ms1_rank=ms1_rank,
        ppm_error=best_ppm,
        is_chimeric=len(candidates) >= 2,
        n_candidates=len(candidates),
        cc_snr=cc_snr,
    )


def cross_correlation_candidates(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: float,
    precursor_charge: int,
    config: VenableConfig | None = None,
) -> list[CCCandidate]:
    """Convenience wrapper returning just the candidate list.

    Parameters
    ----------
    mz : np.ndarray
        Fragment m/z values.
    intensity : np.ndarray
        Fragment intensities.
    precursor_mz : float
        Observed precursor m/z.
    precursor_charge : int
        Observed precursor charge.
    config : VenableConfig or None
        Pipeline configuration. Uses defaults if ``None``.

    Returns
    -------
    list[CCCandidate]
        Ranked candidates sorted by score descending.
    """
    result = analyze_spectrum(mz, intensity, precursor_mz, precursor_charge, config)
    return result.candidates
