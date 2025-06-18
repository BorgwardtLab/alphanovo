from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import spectrum_utils as sus


class MassSpecTransform(ABC):
    @abstractmethod
    def __init__(self, *args: Any, **kwargs: Any) -> None:  # TODO: (types) Generic interface requires Any types
        pass

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # TODO: (types) Generic interface requires Any types
        pass


class Compose(MassSpecTransform):
    def __init__(self, transforms: list[MassSpecTransform]) -> None:
        self.transforms = transforms

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # TODO: (types) Generic composition requires Any types
        for transform in self.transforms:
            args = transform(*args, **kwargs)
        return args


class MSMSFilterScaler(MassSpecTransform):
    def __init__(self, min_mz: float, max_mz: float, remove_precursor_tol: float, min_intensity: float, n_peaks: int) -> None:
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.remove_precursor_tol = remove_precursor_tol
        self.min_intensity = min_intensity
        self.n_peaks = n_peaks

    def __call__(
        self, mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, precursor_charge: int, **_kwargs: Any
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
