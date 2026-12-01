"""Spectrum augmentation configuration and factory."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from alphanovo.dataset.transforms import (
    Compose,
    IntensityNoise,
    L2Normalize,
    MzJitter,
    PeakMask,
    SpectrumTransform,
)


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    """Uniform spectrum augmentation settings."""

    enabled: bool = False
    peak_mask_prob: float = 0.0
    peak_mask_min_peaks: int = 5
    intensity_noise_sigma: float = 0.0
    mz_jitter_sigma_ppm: float = 0.0
    precursor_mz_noise_sigma_ppm: float = 0.0
    isolation_centre_swap_prob: float = 0.0

    def __post_init__(self) -> None:
        PeakMask(prob=self.peak_mask_prob, min_peaks=self.peak_mask_min_peaks)
        if self.intensity_noise_sigma < 0.0:
            raise ValueError(f"intensity_noise_sigma must be >= 0, got {self.intensity_noise_sigma}")
        if self.mz_jitter_sigma_ppm < 0.0:
            raise ValueError(f"mz_jitter_sigma_ppm must be >= 0, got {self.mz_jitter_sigma_ppm}")
        if self.precursor_mz_noise_sigma_ppm < 0.0:
            raise ValueError(f"precursor_mz_noise_sigma_ppm must be >= 0, got {self.precursor_mz_noise_sigma_ppm}")
        if not 0.0 <= self.isolation_centre_swap_prob <= 1.0:
            raise ValueError(f"isolation_centre_swap_prob must be in [0, 1], got {self.isolation_centre_swap_prob}")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> Self:
        """Build a configuration from a Hydra or plain mapping."""
        return cls(**dict(values))


def build_augmentation(cfg: AugmentationConfig) -> SpectrumTransform | None:
    """Build a spectrum augmentation pipeline from *cfg*.

    Parameters
    ----------
    cfg : AugmentationConfig
        Augmentation configuration.

    Returns
    -------
    SpectrumTransform | None
        A :class:`Compose` pipeline when at least one transform is active,
        or ``None`` when augmentation is disabled.
    """
    if not cfg.enabled:
        return None

    transforms: list[SpectrumTransform] = []

    if cfg.peak_mask_prob > 0.0:
        transforms.append(PeakMask(prob=cfg.peak_mask_prob, min_peaks=cfg.peak_mask_min_peaks))

    if cfg.intensity_noise_sigma > 0.0:
        transforms.append(IntensityNoise(sigma=cfg.intensity_noise_sigma))

    if cfg.mz_jitter_sigma_ppm > 0.0:
        transforms.append(MzJitter(sigma_ppm=cfg.mz_jitter_sigma_ppm))

    if not transforms:
        return None

    transforms.append(L2Normalize())

    return Compose(transforms)
