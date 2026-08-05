"""Spectrum augmentation configuration and factory."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from alphanovo.dataset.transforms import (
    Compose,
    EmpiricalPeakMaskConfig,
    IntensityNoise,
    L2Normalize,
    MzJitter,
    PeakMask,
    SpectrumTransform,
)


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    """Top-level augmentation configuration.

    Parameters
    ----------
    enabled : bool
        Master switch. When ``False``, :func:`build_augmentation` returns
        ``None`` regardless of per-transform settings.
    peak_mask_mode : {"uniform", "intensity_aware", "annotation_aware"}
        Peak masking policy.
    peak_mask_prob : float, optional
        Per-peak drop probability for uniform masking. Set to 0 to disable.
    peak_mask_min_peaks : int
        Minimum number of peaks that must survive masking.
    peak_mask_intensity_bin_edges : tuple of float, optional
        Raw relative-intensity thresholds for intensity-aware masking.
    peak_mask_intensity_keep_probs : tuple of float, optional
        Per-bin all-peak or annotated-ion empirical keep probabilities.
    peak_mask_noise_keep_probs : tuple of float, optional
        Per-bin unannotated-peak keep probabilities for annotation-aware
        masking.
    peak_mask_target_keep_rate : float, optional
        Per-spectrum mean keep rate for empirical masking policies.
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
    peak_mask_mode: Literal["uniform", "intensity_aware", "annotation_aware"] = "uniform"
    peak_mask_prob: float | None = 0.0
    peak_mask_min_peaks: int = 5
    peak_mask_intensity_bin_edges: tuple[float, ...] | None = None
    peak_mask_intensity_keep_probs: tuple[float, ...] | None = None
    peak_mask_noise_keep_probs: tuple[float, ...] | None = None
    peak_mask_target_keep_rate: float | None = None
    intensity_noise_sigma: float = 0.0
    mz_jitter_sigma_ppm: float = 0.0
    precursor_mz_noise_sigma_ppm: float = 0.0
    _peak_mask: PeakMask = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_peak_mask", self._build_peak_mask())
        if self.intensity_noise_sigma < 0.0:
            raise ValueError(f"intensity_noise_sigma must be >= 0, got {self.intensity_noise_sigma}")
        if self.mz_jitter_sigma_ppm < 0.0:
            raise ValueError(f"mz_jitter_sigma_ppm must be >= 0, got {self.mz_jitter_sigma_ppm}")
        if self.precursor_mz_noise_sigma_ppm < 0.0:
            raise ValueError(f"precursor_mz_noise_sigma_ppm must be >= 0, got {self.precursor_mz_noise_sigma_ppm}")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> Self:
        """Build a configuration from a Hydra or plain mapping.

        Parameters
        ----------
        values : Mapping[str, Any]
            Augmentation values. Sequence-valued empirical curves are converted
            to tuples so the frozen configuration remains immutable.

        Returns
        -------
        AugmentationConfig
            Validated augmentation configuration.
        """
        config = dict(values)
        for field_name in (
            "peak_mask_intensity_bin_edges",
            "peak_mask_intensity_keep_probs",
            "peak_mask_noise_keep_probs",
        ):
            if config[field_name] is not None:
                config[field_name] = tuple(config[field_name])
        return cls(**config)

    def _build_peak_mask(self) -> PeakMask:
        curve_fields = (
            self.peak_mask_intensity_bin_edges,
            self.peak_mask_intensity_keep_probs,
            self.peak_mask_target_keep_rate,
        )
        if self.peak_mask_mode == "uniform":
            if any(value is not None for value in (*curve_fields, self.peak_mask_noise_keep_probs)):
                raise ValueError("Uniform peak masking does not accept empirical keep curves.")
            empirical_config = None
        elif any(value is None for value in curve_fields):
            empirical_config = None
        else:
            empirical_config = EmpiricalPeakMaskConfig(
                bin_edges=self.peak_mask_intensity_bin_edges,
                keep_probs=self.peak_mask_intensity_keep_probs,
                noise_keep_probs=self.peak_mask_noise_keep_probs,
                target_keep_rate=self.peak_mask_target_keep_rate,
            )

        return PeakMask(
            mode=self.peak_mask_mode,
            prob=self.peak_mask_prob,
            min_peaks=self.peak_mask_min_peaks,
            empirical_config=empirical_config,
        )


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

    uniform_mask_enabled = (
        cfg.peak_mask_mode == "uniform" and cfg.peak_mask_prob is not None and cfg.peak_mask_prob > 0.0
    )
    if uniform_mask_enabled or cfg.peak_mask_mode in {"intensity_aware", "annotation_aware"}:
        transforms.append(cfg._peak_mask)

    if cfg.intensity_noise_sigma > 0.0:
        transforms.append(IntensityNoise(sigma=cfg.intensity_noise_sigma))

    if cfg.mz_jitter_sigma_ppm > 0.0:
        transforms.append(MzJitter(sigma_ppm=cfg.mz_jitter_sigma_ppm))

    if not transforms:
        return None

    transforms.append(L2Normalize())

    return Compose(transforms)
