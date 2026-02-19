"""Spectrum augmentation configuration and factory.

Defines nested frozen dataclasses that mirror the Hydra YAML structure
(``config/augmentation/*.yaml``) and a factory function that builds a
:class:`~alphanovo.dataset.transforms.Compose` pipeline from a config.
"""

from dataclasses import dataclass, field

from alphanovo.dataset.transforms import Compose, IntensityNoise, L2Normalize, MassSpecTransform, MzJitter, PeakMask


@dataclass(frozen=True, slots=True)
class PeakMaskConfig:
    """Configuration for :class:`~alphanovo.dataset.transforms.PeakMask`.

    Parameters
    ----------
    prob : float
        Per-peak drop probability. Set to 0 to disable.
    min_peaks : int
        Minimum number of peaks that must survive masking.
    """

    prob: float = 0.0
    min_peaks: int = 5

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"prob must be in [0, 1], got {self.prob}")
        if self.min_peaks < 1:
            raise ValueError(f"min_peaks must be >= 1, got {self.min_peaks}")


@dataclass(frozen=True, slots=True)
class IntensityNoiseConfig:
    """Configuration for :class:`~alphanovo.dataset.transforms.IntensityNoise`.

    Parameters
    ----------
    sigma : float
        Standard deviation of the log-normal multiplier. Set to 0 to disable.
    """

    sigma: float = 0.0

    def __post_init__(self) -> None:
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be >= 0, got {self.sigma}")


@dataclass(frozen=True, slots=True)
class MzJitterConfig:
    """Configuration for :class:`~alphanovo.dataset.transforms.MzJitter`.

    Parameters
    ----------
    peak_noise_ppm : float
        Standard deviation of independent per-peak noise in
        parts-per-million. Set to 0 to disable.
    global_drift_ppm : float
        Standard deviation of the correlated global drift in
        parts-per-million. Set to 0 to disable.
    """

    peak_noise_ppm: float = 0.0
    global_drift_ppm: float = 0.0

    def __post_init__(self) -> None:
        if self.peak_noise_ppm < 0.0:
            raise ValueError(f"peak_noise_ppm must be >= 0, got {self.peak_noise_ppm}")
        if self.global_drift_ppm < 0.0:
            raise ValueError(f"global_drift_ppm must be >= 0, got {self.global_drift_ppm}")


@dataclass(frozen=True, slots=True)
class PrecursorMzNoiseConfig:
    """Configuration for precursor m/z noise applied in ``_build_item``.

    Parameters
    ----------
    sigma_ppm : float
        Standard deviation in parts-per-million. Set to 0 to disable.
    """

    sigma_ppm: float = 0.0

    def __post_init__(self) -> None:
        if self.sigma_ppm < 0.0:
            raise ValueError(f"sigma_ppm must be >= 0, got {self.sigma_ppm}")


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    """Top-level augmentation configuration.

    Parameters
    ----------
    enabled : bool
        Master switch. When ``False``, :func:`build_augmentation` returns
        ``None`` regardless of per-transform settings.
    peak_mask : PeakMaskConfig
        Peak masking configuration.
    intensity_noise : IntensityNoiseConfig
        Intensity noise configuration.
    mz_jitter : MzJitterConfig
        m/z jitter configuration.
    precursor_mz_noise : PrecursorMzNoiseConfig
        Precursor m/z noise configuration.
    """

    enabled: bool = False
    peak_mask: PeakMaskConfig = field(default_factory=PeakMaskConfig)
    intensity_noise: IntensityNoiseConfig = field(default_factory=IntensityNoiseConfig)
    mz_jitter: MzJitterConfig = field(default_factory=MzJitterConfig)
    precursor_mz_noise: PrecursorMzNoiseConfig = field(default_factory=PrecursorMzNoiseConfig)


def build_augmentation(cfg: AugmentationConfig) -> MassSpecTransform | None:
    """Build a spectrum augmentation pipeline from *cfg*.

    Parameters
    ----------
    cfg : AugmentationConfig
        Augmentation configuration.

    Returns
    -------
    MassSpecTransform | None
        A :class:`Compose` pipeline when at least one transform is active,
        or ``None`` when augmentation is disabled.
    """
    if not cfg.enabled:
        return None

    transforms: list[MassSpecTransform] = []

    if cfg.peak_mask.prob > 0.0:
        transforms.append(PeakMask(prob=cfg.peak_mask.prob, min_peaks=cfg.peak_mask.min_peaks))

    if cfg.intensity_noise.sigma > 0.0:
        transforms.append(IntensityNoise(sigma=cfg.intensity_noise.sigma))

    if cfg.mz_jitter.peak_noise_ppm > 0.0 or cfg.mz_jitter.global_drift_ppm > 0.0:
        transforms.append(
            MzJitter(peak_noise_ppm=cfg.mz_jitter.peak_noise_ppm, global_drift_ppm=cfg.mz_jitter.global_drift_ppm)
        )

    if not transforms:
        return None

    transforms.append(L2Normalize())

    return Compose(transforms)
