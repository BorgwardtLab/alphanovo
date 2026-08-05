from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from alphabase.peptide.fragment import UNANNOTATED_TYPE

from alphanovo.utils.io import get_worker_rng

PeakFields = dict[str, np.ndarray]


def _validate_intensity_curve(
    bin_edges: tuple[float, ...],
    keep_probs: tuple[float, ...],
) -> None:
    if len(keep_probs) != len(bin_edges) + 1:
        raise ValueError("intensity_keep_probs must contain one more value than intensity_bin_edges.")
    if any(left >= right for left, right in pairwise(bin_edges)):
        raise ValueError("intensity_bin_edges must be strictly increasing.")
    if any(not 0.0 <= edge <= 1.0 for edge in bin_edges):
        raise ValueError("intensity_bin_edges must be in [0, 1].")
    if any(not 0.0 <= keep_prob <= 1.0 for keep_prob in keep_probs):
        raise ValueError("intensity_keep_probs must be in [0, 1].")


def _normalize_drop_probabilities(drop_weights: np.ndarray, target_keep_rate: float) -> np.ndarray:
    """Scale relative dropout weights to a fixed mean keep rate."""
    target_drop_count = (1.0 - target_keep_rate) * len(drop_weights)
    probabilities = np.zeros_like(drop_weights, dtype=np.float64)
    active = np.ones(len(drop_weights), dtype=bool)

    while active.any() and target_drop_count > 0.0:
        active_weight = drop_weights[active].sum()
        if active_weight <= 0.0:
            raise ValueError("The empirical keep curve cannot reach the configured target keep rate.")

        scale = target_drop_count / active_weight
        newly_saturated = active & (scale * drop_weights >= 1.0)
        if not newly_saturated.any():
            probabilities[active] = scale * drop_weights[active]
            break

        probabilities[newly_saturated] = 1.0
        target_drop_count -= int(newly_saturated.sum())
        active[newly_saturated] = False

    return probabilities


@dataclass(frozen=True, slots=True)
class EmpiricalPeakMaskConfig:
    """Empirical peak-retention curves and normalization target.

    Parameters
    ----------
    bin_edges : tuple of float
        Strictly increasing raw relative-intensity thresholds.
    keep_probs : tuple of float
        All-peak or annotated-ion empirical keep probabilities.
    target_keep_rate : float
        Per-spectrum mean keep rate after normalization.
    noise_keep_probs : tuple of float, optional
        Unannotated-peak empirical keep probabilities.
    """

    bin_edges: tuple[float, ...]
    keep_probs: tuple[float, ...]
    target_keep_rate: float
    noise_keep_probs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        _validate_intensity_curve(self.bin_edges, self.keep_probs)
        if not 0.0 < self.target_keep_rate <= 1.0:
            raise ValueError(f"target_keep_rate must be in (0, 1], got {self.target_keep_rate}")
        if self.noise_keep_probs is not None:
            _validate_intensity_curve(self.bin_edges, self.noise_keep_probs)


@runtime_checkable
class SpectrumTransform(Protocol):
    """Protocol for spectrum augmentation transforms.

    Any callable that takes ``(mzs, intensities, peak_fields)`` arrays and
    returns a transformed ``(mzs, intensities, peak_fields)`` tuple satisfies
    this protocol. Both individual transforms (e.g. :class:`PeakMask`) and
    composed pipelines (:class:`Compose`) implement it.
    """

    def __call__(
        self, mzs: np.ndarray, intensities: np.ndarray, peak_fields: PeakFields
    ) -> tuple[np.ndarray, np.ndarray, PeakFields]: ...


class Compose:
    """Chain multiple transforms into a single callable."""

    def __init__(self, transforms: list[SpectrumTransform]) -> None:
        self.transforms = transforms

    def __call__(
        self, mzs: np.ndarray, intensities: np.ndarray, peak_fields: PeakFields
    ) -> tuple[np.ndarray, np.ndarray, PeakFields]:
        for transform in self.transforms:
            mzs, intensities, peak_fields = transform(mzs, intensities, peak_fields)
        return mzs, intensities, peak_fields


class PeakMask:
    """Randomly drop peaks using uniform or empirical reproducibility policies.

    The intensity-aware policy expects the repository's standard
    square-root-scaled intensities. It squares each peak's intensity relative
    to the base peak to recover the raw relative-intensity scale before binning.
    Empirical policies renormalize per-spectrum dropout weights to
    ``target_keep_rate``. All policies retain at least ``min_peaks`` peaks.

    Parameters
    ----------
    mode : {"uniform", "intensity_aware", "annotation_aware"}
        Peak masking policy.
    prob : float, optional
        Per-peak drop probability for uniform masking.
    min_peaks : int
        Minimum number of peaks that must survive.
    empirical_config : EmpiricalPeakMaskConfig, optional
        Intensity-bin keep curves and the per-spectrum normalization target.
    """

    def __init__(
        self,
        *,
        mode: Literal["uniform", "intensity_aware", "annotation_aware"],
        prob: float | None = None,
        min_peaks: int = 5,
        empirical_config: EmpiricalPeakMaskConfig | None = None,
    ) -> None:
        if mode not in {"uniform", "intensity_aware", "annotation_aware"}:
            raise ValueError(f"Unsupported peak mask mode: {mode}")
        if min_peaks < 1:
            raise ValueError(f"min_peaks must be >= 1, got {min_peaks}")
        if mode == "uniform":
            if prob is None or not 0.0 <= prob <= 1.0:
                raise ValueError(f"prob must be in [0, 1] for uniform masking, got {prob}")
            if empirical_config is not None:
                raise ValueError("Uniform peak masking does not accept empirical keep curves.")
        else:
            if prob is not None:
                raise ValueError("Empirical peak masking does not accept prob.")
            if empirical_config is None:
                raise ValueError("Empirical peak masking requires an empirical configuration.")
            if mode == "intensity_aware" and empirical_config.noise_keep_probs is not None:
                raise ValueError("Intensity-aware peak masking does not accept a noise keep curve.")
            if mode == "annotation_aware" and empirical_config.noise_keep_probs is None:
                raise ValueError("Annotation-aware peak masking requires noise keep probabilities.")

        self.mode = mode
        self.prob = prob
        self.min_peaks = min_peaks
        self.empirical_config = empirical_config

    def _drop_probabilities(
        self,
        intensities: np.ndarray,
        peak_fields: PeakFields | None = None,
    ) -> float | np.ndarray:
        if self.mode == "uniform":
            return float(self.prob)
        if self.empirical_config is None:
            raise RuntimeError("Empirical peak mask configuration was not initialized.")

        base_peak = intensities.max()
        if base_peak > 0.0:
            raw_relative_intensities = np.square(intensities / base_peak)
        else:
            raw_relative_intensities = np.zeros_like(intensities)

        bin_indices = np.searchsorted(self.empirical_config.bin_edges, raw_relative_intensities, side="right")
        empirical_keep = np.asarray(self.empirical_config.keep_probs)[bin_indices]
        if self.mode == "annotation_aware":
            if peak_fields is None or "fragment_types" not in peak_fields:
                raise ValueError("Annotation-aware peak masking requires peak_fields['fragment_types'].")
            fragment_types = np.asarray(peak_fields["fragment_types"])
            if len(fragment_types) != len(intensities):
                raise ValueError("fragment_types must have one value per peak.")
            noise_keep = np.asarray(self.empirical_config.noise_keep_probs)[bin_indices]
            empirical_keep = np.where(fragment_types != UNANNOTATED_TYPE, empirical_keep, noise_keep)

        return _normalize_drop_probabilities(1.0 - empirical_keep, self.empirical_config.target_keep_rate)

    def __call__(
        self, mzs: np.ndarray, intensities: np.ndarray, peak_fields: PeakFields
    ) -> tuple[np.ndarray, np.ndarray, PeakFields]:
        rng = get_worker_rng()
        n = len(mzs)
        if self.mode == "annotation_aware":
            if "fragment_types" not in peak_fields:
                raise ValueError("Annotation-aware peak masking requires peak_fields['fragment_types'].")
            if len(peak_fields["fragment_types"]) != n:
                raise ValueError("fragment_types must have one value per peak.")
        if n <= self.min_peaks:
            return mzs, intensities, peak_fields

        keep = rng.random(n) >= self._drop_probabilities(intensities, peak_fields)
        if keep.sum() < self.min_peaks:
            missing = self.min_peaks - keep.sum()
            candidates = np.where(~keep)[0]
            fill = candidates[np.argpartition(intensities[candidates], -missing)[-missing:]]
            keep[fill] = True

        filtered_fields = {k: v[keep] for k, v in peak_fields.items()}
        return mzs[keep], intensities[keep], filtered_fields


class IntensityNoise:
    """Multiplicative log-normal noise on intensities.

    Simulates intensity variability across runs / instruments.
    Does **not** re-normalize — pair with :class:`L2Normalize` at the end of
    the augmentation pipeline so that normalization accounts for all
    upstream transforms (e.g. :class:`PeakMask`).

    Parameters
    ----------
    sigma : float
        Standard deviation of the underlying normal distribution for the
        log-normal multiplier (underlying normal mean is 0, so the median
        multiplier is 1; the mean multiplier is exp(sigma**2/2) > 1).
    """

    def __init__(self, sigma: float = 0.1) -> None:
        self.sigma = sigma

    def __call__(
        self, mzs: np.ndarray, intensities: np.ndarray, peak_fields: PeakFields
    ) -> tuple[np.ndarray, np.ndarray, PeakFields]:
        rng = get_worker_rng()
        multipliers = rng.lognormal(mean=0.0, sigma=self.sigma, size=intensities.shape)
        noisy = intensities * multipliers
        return mzs, noisy, peak_fields


class L2Normalize:
    """Re-normalize intensities to unit L2 norm.

    Should be placed at the **end** of an augmentation pipeline so that
    the norm accounts for all preceding transforms (peak masking,
    intensity noise, etc.).
    """

    def __call__(
        self, mzs: np.ndarray, intensities: np.ndarray, peak_fields: PeakFields
    ) -> tuple[np.ndarray, np.ndarray, PeakFields]:
        norm = np.linalg.norm(intensities)
        if norm > 0:
            intensities = intensities / norm
        return mzs, intensities, peak_fields


class MzJitter:
    """Additive Gaussian noise proportional to m/z (ppm-scale).

    Simulates instrument mass accuracy error.

    Parameters
    ----------
    sigma_ppm : float
        Standard deviation in parts-per-million.
    """

    def __init__(self, sigma_ppm: float = 10.0) -> None:
        self.sigma_ppm = sigma_ppm

    def __call__(
        self, mzs: np.ndarray, intensities: np.ndarray, peak_fields: PeakFields
    ) -> tuple[np.ndarray, np.ndarray, PeakFields]:
        rng = get_worker_rng()
        sigma_abs = mzs * (self.sigma_ppm * 1e-6)
        noise = rng.normal(loc=0.0, scale=sigma_abs)
        jittered = np.maximum(mzs + noise, np.finfo(np.float32).tiny).astype(np.float32)
        return jittered, intensities, peak_fields
