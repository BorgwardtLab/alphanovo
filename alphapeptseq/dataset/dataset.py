import logging
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")


class SpectraDataset(Dataset):
    """
    A PyTorch Dataset for handling spectral data from mass spectrometry experiments.

    This dataset loads and merges spectral library files, providing access to precursor
    and fragment data for peptide spectra.

    Parameters
    ----------
    root_dir : str
        Path to the directory containing spectral library files.
    columns : list[str], optional
        List of column names to include in the dataset. If None, default columns are used.
    transform : Callable, optional
        A function/transform to apply to the data (not currently used).

    Attributes
    ----------
    root_dir : str
        Path to the directory containing spectral library files.
    speclib_flat : SpecLibFlat
        Merged spectral library data.
    columns : list[str]
        List of column names included in the dataset.

    """

    def __init__(
        self,
        root_dir: str,
        columns: list[str] | None = None,
        transform: Callable | None = None,
    ):
        self.root_dir = root_dir
        self.speclib_flat = self._load_and_merge(root_dir)
        self.columns = columns or [
            "charge",
            "precursor_mz",
            "rt",
            # "nce",
            # "ms_level",
            "mods",
            "mod_sites",
            "sequence",
            "nAA",
        ]
        self._validate_columns()

    def _validate_columns(self):
        """
        Validate that all specified columns exist in the precursor data.

        Raises
        ------
        ValueError
            If any specified column is not found in the precursor data.
        """
        missing_columns = set(self.columns) - set(
            self.speclib_flat.precursor_df.columns
        )
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    def _load_and_merge(self, root_dir: str) -> SpecLibFlat:
        """
        Load and merge all spectral library files in the given directory.

        Parameters
        ----------
        root_dir : str
            Path to the directory containing spectral library files.

        Returns
        -------
        SpecLibFlat
            Merged spectral library data.
        """
        precursor_df_list = []
        fragment_df_list = []
        for path in Path(root_dir).rglob("*"):
            if path.is_file() and path.suffix.lower()[1:] == "hdf":
                logging.debug(f"Found a spectral library file: {path}")
                slf = SpecLibFlat()
                slf.load_hdf(path)
                slf.precursor_df.sort_values(
                    "flat_frag_start_idx", ascending=True, inplace=True
                )
                precursor_df_list.append(slf.precursor_df)
                fragment_df_list.append(slf.fragment_df)
        precursor_df, fragment_df = self.merge_processed_data(
            precursor_df_list, fragment_df_list
        )
        slf = SpecLibFlat()
        slf.precursor_df = precursor_df
        slf._fragment_df = fragment_df
        return slf

    @staticmethod
    def merge_processed_data(
        precursor_df_list: list, fragment_df_list: list
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Merge the processed data from all raw files.

        Parameters
        ----------
        merged_df_list : list
            List of merged DataFrames from each raw file.
        fragment_df_list : list
            List of fragment DataFrames from each raw file.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Final merged DataFrame and fragment DataFrame.
        """

        if len(precursor_df_list) == 0:
            logging.error("No merged data found.")
            sys.exit(1)

        merged_df = pd.concat(precursor_df_list).reset_index(drop=True)
        fragment_df = pd.concat(fragment_df_list).reset_index(drop=True)
        spectra_lengths = np.array([i.shape[0] for i in fragment_df_list])

        ends = np.cumsum(spectra_lengths)
        starts = ends - spectra_lengths
        ends_real = []
        for prec_df, i in zip(precursor_df_list, starts):
            prec_df_len = prec_df.shape[0]
            a = np.empty(prec_df_len)
            a.fill(i)
            ends_real.append(a)
        ends = np.concatenate(ends_real)

        merged_df["flat_frag_stop_idx"] = merged_df["flat_frag_stop_idx"] + ends
        merged_df["flat_frag_start_idx"] = merged_df["flat_frag_start_idx"] + ends
        merged_df["flat_frag_stop_idx"] = merged_df["flat_frag_stop_idx"].astype(int)
        merged_df["flat_frag_start_idx"] = merged_df["flat_frag_start_idx"].astype(int)

        return merged_df, fragment_df

    def __len__(self):
        return len(self.speclib_flat.precursor_df)

    def __getitem__(
        self,
        idx: int | list[int] | torch.Tensor,
    ) -> dict[str, np.ndarray]:
        """
        Get item(s) from the dataset.

        Parameters
        ----------
        idx : int or list of int or torch.Tensor
            Index or indices of the item(s) to retrieve.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the requested data.
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()

        if isinstance(idx, int):
            return self._get_single_item(idx)

        return self.get_batch(idx)

    def _get_single_item(self, idx: int) -> dict[str, np.ndarray]:
        """
        Get a single item from the dataset.

        Parameters
        ----------
        idx : int
            Index of the item to retrieve.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the data for the requested item.
        """
        precursor = self.speclib_flat.precursor_df.iloc[idx]

        start = precursor["flat_frag_start_idx"]
        stop = precursor["flat_frag_stop_idx"]

        mzs, intensities = self._get_spectrum_data(start, stop)

        result = {col: precursor[col] for col in self.columns}
        result["mzs"] = mzs
        result["intensities"] = intensities

        return result

    def _get_spectrum_data(
        self, start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract mz and intensity values for a single spectrum.

        Parameters
        ----------
        start : int
            Start index of the spectrum in the fragment data.
        stop : int
            Stop index of the spectrum in the fragment data.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Arrays of m/z values and intensities for the spectrum.
        """
        spectrum = self.speclib_flat.fragment_df.iloc[start:stop]
        return spectrum["mz"].values, spectrum["intensity"].values

    def get_batch(self, indices: list[int]) -> dict[str, np.ndarray]:
        """
        Efficiently process a batch of indices.

        Parameters
        ----------
        indices : list of int
            List of indices to retrieve.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the data for the requested batch.
        """
        precursors = self.speclib_flat.precursor_df.iloc[indices]

        starts = precursors["flat_frag_start_idx"].values
        stops = precursors["flat_frag_stop_idx"].values

        mzs = []
        intensities = []

        for i, (start, stop) in enumerate(zip(starts, stops)):
            spectrum = self.speclib_flat.fragment_df.iloc[start:stop]
            mzs.append(spectrum["mz"].values)
            intensities.append(spectrum["intensity"].values)

        result = {col: precursors[col].values for col in self.columns}
        result["mzs"] = mzs
        result["intensities"] = intensities

        return result
