"""Minimal HDF IO for precursor inference benchmarking."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class PrecursorSpectrum:
    """Container for one precursor spectrum and its metadata."""

    precursor_idx: int
    precursor_mz: float
    charge: int
    fragment_mz: np.ndarray
    fragment_intensity: np.ndarray
    isolation_window: tuple[float, float]


def _require_group(parent: h5py.Group, name: str) -> h5py.Group:
    if name not in parent:
        raise KeyError(f"Missing group '{name}' in '{parent.name}'")
    return parent[name]


def _require_dataset(group: h5py.Group, name: str) -> h5py.Dataset:
    if name not in group:
        raise KeyError(f"Missing dataset '{name}' in group '{group.name}'")
    return group[name]


def iter_precursor_spectra(
    hdf_path: str | Path,
    isolation_half_width: float = 2.0,
) -> Iterator[PrecursorSpectrum]:
    """Iterate spectra from an AlphaPept/AlphaNovo HDF library.

    Parameters
    ----------
    hdf_path : str or Path
        Path to HDF file.
    isolation_half_width : float
        Half width of the isolation window in Th.

    Yields
    ------
    PrecursorSpectrum
        Precursor spectrum view containing fragment m/z and intensity arrays.
    """
    hdf_path = Path(hdf_path)
    with h5py.File(hdf_path, "r") as h5file:
        if "library" not in h5file:
            raise KeyError("Missing 'library' group in HDF file")
        lib = h5file["library"]
        precursor_df = _require_group(lib, "precursor_df")
        fragment_df = _require_group(lib, "fragment_df")

        prec_mz = _require_dataset(precursor_df, "precursor_mz")[:]
        prec_charge = _require_dataset(precursor_df, "charge")[:]
        frag_start = _require_dataset(precursor_df, "flat_frag_start_idx")[:]
        frag_stop = _require_dataset(precursor_df, "flat_frag_stop_idx")[:]

        frag_mz = _require_dataset(fragment_df, "mz")[:]
        frag_intensity = _require_dataset(fragment_df, "intensity")[:]

        n_precursors = len(prec_mz)
        for idx in range(n_precursors):
            start = int(frag_start[idx])
            stop = int(frag_stop[idx])
            mz_slice = frag_mz[start:stop]
            intensity_slice = frag_intensity[start:stop]
            precursor_mz = float(prec_mz[idx])
            isolation_window = (
                precursor_mz - isolation_half_width,
                precursor_mz + isolation_half_width,
            )
            yield PrecursorSpectrum(
                precursor_idx=int(idx),
                precursor_mz=precursor_mz,
                charge=int(prec_charge[idx]),
                fragment_mz=mz_slice,
                fragment_intensity=intensity_slice,
                isolation_window=isolation_window,
            )
