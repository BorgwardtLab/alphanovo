from typing import Protocol, runtime_checkable

import numpy as np

from alphanovo.dataset.worker_random import get_worker_rng

PeakFields = dict[str, np.ndarray]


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
    """Randomly drop peaks while retaining at least ``min_peaks``."""

    def __init__(self, *, prob: float, min_peaks: int = 5) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        if min_peaks < 1:
            raise ValueError(f"min_peaks must be >= 1, got {min_peaks}")
        self.prob = prob
        self.min_peaks = min_peaks

    def __call__(
        self, mzs: np.ndarray, intensities: np.ndarray, peak_fields: PeakFields
    ) -> tuple[np.ndarray, np.ndarray, PeakFields]:
        n = len(mzs)
        if n <= self.min_peaks:
            return mzs, intensities, peak_fields

        keep = get_worker_rng().random(n) >= self.prob
        if keep.sum() < self.min_peaks:
            missing = self.min_peaks - keep.sum()
            candidates = np.where(~keep)[0]
            fill = candidates[np.argpartition(intensities[candidates], -missing)[-missing:]]
            keep[fill] = True

        filtered_fields = {name: values[keep] for name, values in peak_fields.items()}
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
