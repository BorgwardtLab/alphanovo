from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import spectrum_utils as sus

from alphanovo.utils.io import get_worker_rng


class MassSpecTransform(ABC):
    @abstractmethod
    def __init__(self, *args, **kwargs) -> None:  # TODO: (types) Generic interface requires Any types
        pass

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Any:  # TODO: (types) Generic interface requires Any types
        pass


class Compose(MassSpecTransform):
    def __init__(self, transforms: list[MassSpecTransform]) -> None:
        self.transforms = transforms

    def __call__(self, *args, **kwargs) -> Any:  # TODO: (types) Generic composition requires Any types
        for transform in self.transforms:
            args = transform(*args, **kwargs)
        return args


class MSMSFilterScaler(MassSpecTransform):
    def __init__(
        self, min_mz: float, max_mz: float, remove_precursor_tol: float, min_intensity: float, n_peaks: int
    ) -> None:
        self.min_mz = min_mz
        self.max_mz = max_mz

    def __call__(
        self, mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, precursor_charge: int, **_kwargs
    ) -> tuple[np.ndarray, np.ndarray]:  # TODO: (types) Unused kwargs for interface compatibility
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mz,
            intensity,
        )
        spectrum.set_mz_range(self.min_mz, self.max_mz)
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.remove_precursor_peak(self.remove_precursor_tol, "Da")
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.filter_intensity(self.min_intensity, self.n_peaks)
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.scale_intensity("root", 1)
        intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)
        return spectrum.mz, intensities


class PeakMask(MassSpecTransform):
    """Randomly drop peaks, never below ``min_peaks``.

    Simulates incomplete fragmentation / missing ions.

    Parameters
    ----------
    prob : float
        Per-peak drop probability.
    min_peaks : int
        Minimum number of peaks that must survive.
    """

    def __init__(self, prob: float = 0.1, min_peaks: int = 5) -> None:
        self.prob = prob
        self.min_peaks = min_peaks

    def __call__(self, mzs: np.ndarray, intensities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = get_worker_rng()
        n = len(mzs)
        if n <= self.min_peaks:
            return mzs, intensities

        keep = rng.random(n) >= self.prob
        if keep.sum() < self.min_peaks:
            missing = self.min_peaks - keep.sum()
            candidates = np.where(~keep)[0]
            fill = candidates[np.argpartition(intensities[candidates], -missing)[-missing:]]
            keep[fill] = True

        return mzs[keep], intensities[keep]


class IntensityNoise(MassSpecTransform):
    """Multiplicative log-normal noise on intensities.

    Simulates intensity variability across runs / instruments.
    Does **not** re-normalize — pair with :class:`L2Normalize` at the end of
    the augmentation pipeline so that normalization accounts for all
    upstream transforms (e.g. :class:`PeakMask`).

    Parameters
    ----------
    sigma : float
        Standard deviation of the underlying normal distribution for the
        log-normal multiplier (mean is 0 so the expected multiplier is 1).
    """

    def __init__(self, sigma: float = 0.1) -> None:
        self.sigma = sigma

    def __call__(self, mzs: np.ndarray, intensities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = get_worker_rng()
        multipliers = rng.lognormal(mean=0.0, sigma=self.sigma, size=intensities.shape)
        noisy = intensities * multipliers
        return mzs, noisy


class L2Normalize(MassSpecTransform):
    """Re-normalize intensities to unit L2 norm.

    Should be placed at the **end** of an augmentation pipeline so that
    the norm accounts for all preceding transforms (peak masking,
    intensity noise, etc.).
    """

    def __init__(self) -> None:
        pass

    def __call__(self, mzs: np.ndarray, intensities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        norm = np.linalg.norm(intensities)
        if norm > 0:
            intensities = intensities / norm
        return mzs, intensities


class MzJitter(MassSpecTransform):
    """Additive Gaussian noise proportional to m/z (ppm-scale).

    Simulates instrument mass accuracy error with a correlated global
    calibration drift plus independent per-peak jitter::

        global_ppm   ~ N(0, global_drift_ppm)       # one draw per spectrum
        per_peak_ppm ~ N(0, peak_noise_ppm)        # one draw per peak
        shift_i = mz_i * (global_ppm + per_peak_ppm_i) * 1e-6

    Parameters
    ----------
    peak_noise_ppm : float
        Standard deviation of the independent per-peak noise in
        parts-per-million.
    global_drift_ppm : float
        Standard deviation of the correlated global drift in
        parts-per-million.  Set to 0 to disable the drift component.
    """

    def __init__(self, peak_noise_ppm: float = 10.0, global_drift_ppm: float = 0.0) -> None:
        self.peak_noise_ppm = peak_noise_ppm
        self.global_drift_ppm = global_drift_ppm

    def __call__(self, mzs: np.ndarray, intensities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = get_worker_rng()
        global_ppm = rng.normal(0.0, self.global_drift_ppm) if self.global_drift_ppm > 0.0 else 0.0
        per_peak_ppm = rng.normal(0.0, self.peak_noise_ppm, size=len(mzs))
        noise_abs = mzs * ((global_ppm + per_peak_ppm) * 1e-6)
        jittered = np.maximum(mzs + noise_abs, np.finfo(np.float32).tiny).astype(np.float32)
        return jittered, intensities
