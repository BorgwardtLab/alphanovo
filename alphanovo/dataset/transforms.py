from abc import ABC, abstractmethod
from typing import List
import numpy as np
import spectrum_utils as sus


class MassSpecTransform(ABC):
    def __init__(self, *args, **kwargs):
        pass

    @abstractmethod
    def __call__(self, *args, **kwargs):
        pass


class Compose(MassSpecTransform):
    def __init__(self, transforms: List[MassSpecTransform]):
        self.transforms = transforms

    def __call__(self, *args, **kwargs):
        for transform in self.transforms:
            args = transform(*args, **kwargs)


class MSMSFilterScaler(MassSpecTransform):
    def __init__(self, min_mz: float, max_mz: float, remove_precursor_tol: float, min_intensity: float, n_peaks: int):
        self.min_mz = min_mz
        self.max_mz = max_mz

    def __call__(self, mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, precursor_charge: int, **kwargs):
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
