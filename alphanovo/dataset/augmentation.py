"""Spectrum augmentation configuration and factory.

Defines a flat configuration dataclass that mirrors the Hydra YAML structure
(``config/augmentation/*.yaml``) and a factory function that builds a
:class:`~alphanovo.dataset.transforms.Compose` pipeline from a config.
"""

from dataclasses import dataclass

from alphanovo.dataset.transforms import Compose, IntensityNoise, L2Normalize, MzJitter, PeakMask, SpectrumTransform


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    """Top-level augmentation configuration.

    Parameters
    ----------
    enabled : bool
        Master switch. When ``False``, :func:`build_augmentation` returns
        ``None`` regardless of per-transform settings.
    peak_mask_prob : float
        Per-peak drop probability. Set to 0 to disable.
    peak_mask_min_peaks : int
        Minimum number of peaks that must survive masking.
    intensity_noise_sigma : float
        Standard deviation of the log-normal multiplier. Set to 0 to disable.
    mz_jitter_sigma_ppm : float
        Standard deviation in parts-per-million for m/z jitter. Set to 0 to
        disable.
    precursor_mz_noise_sigma_ppm : float
        Standard deviation in parts-per-million for precursor m/z noise.
        Set to 0 to disable.
    """

    enabled: bool = False
    peak_mask_prob: float = 0.0
    peak_mask_min_peaks: int = 5
    intensity_noise_sigma: float = 0.0
    mz_jitter_sigma_ppm: float = 0.0
    precursor_mz_noise_sigma_ppm: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.peak_mask_prob <= 1.0:
            raise ValueError(f"peak_mask_prob must be in [0, 1], got {self.peak_mask_prob}")
        if self.peak_mask_min_peaks < 1:
            raise ValueError(f"peak_mask_min_peaks must be >= 1, got {self.peak_mask_min_peaks}")
        if self.intensity_noise_sigma < 0.0:
            raise ValueError(f"intensity_noise_sigma must be >= 0, got {self.intensity_noise_sigma}")
        if self.mz_jitter_sigma_ppm < 0.0:
            raise ValueError(f"mz_jitter_sigma_ppm must be >= 0, got {self.mz_jitter_sigma_ppm}")
        if self.precursor_mz_noise_sigma_ppm < 0.0:
            raise ValueError(f"precursor_mz_noise_sigma_ppm must be >= 0, got {self.precursor_mz_noise_sigma_ppm}")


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
