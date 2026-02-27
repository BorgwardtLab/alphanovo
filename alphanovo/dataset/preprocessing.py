"""Spectrum preprocessing configuration shared across dataset backends."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Configuration for spectrum preprocessing.

    Parameters
    ----------
    n_peaks : int, default=150
        Number of top-intensity peaks to retain.
    min_mz : float, default=140.0
        Minimum m/z kept after filtering.
    max_mz : float, default=2500.0
        Maximum m/z kept after filtering.
    min_intensity : float, default=0.01
        Relative intensity threshold in [0, 1].
    remove_precursor_tol : float, default=2.0
        Precursor peak removal tolerance in Da.
    """

    n_peaks: int = 150
    min_mz: float = 140.0
    max_mz: float = 2500.0
    min_intensity: float = 0.01
    remove_precursor_tol: float = 2.0

    def __post_init__(self) -> None:
        if self.n_peaks <= 0:
            raise ValueError(f"n_peaks must be > 0, got {self.n_peaks}")
        if self.min_mz < 0:
            raise ValueError(f"min_mz must be >= 0, got {self.min_mz}")
        if self.max_mz <= self.min_mz:
            raise ValueError(f"max_mz must be greater than min_mz, got min_mz={self.min_mz}, max_mz={self.max_mz}")
        if not 0 <= self.min_intensity <= 1:
            raise ValueError(f"min_intensity must be in [0, 1], got {self.min_intensity}")
        if self.remove_precursor_tol < 0:
            raise ValueError(f"remove_precursor_tol must be >= 0, got {self.remove_precursor_tol}")
