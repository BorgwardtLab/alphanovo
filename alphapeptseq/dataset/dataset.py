import logging
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import spectrum_utils.spectrum as sus
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from torch.utils.data import Dataset
import h5py


warnings.filterwarnings("ignore")


class OOMSpectraDataset(Dataset):
    """
    An abstract class for handling spectral data from mass spectrometry experiments.
    to implement a concrete subclass, you need to implement the following methods:
    - _create_index : create an index for the dataset to be used for accessing the data
                      this method will be called in the __init__ method by passing the file handlers for all the files
    _ __len__ : return the number of samples in the dataset 
    _ get_single_item : return a single item from the dataset given an int index
    _ get_batch (optional) : return a batch of items from the dataset given a list of indices
                            if not implemented, the default implementation will be used which
                            calls get_single_item for each index in the list

    """
    def __init__(
        self,
        root_dir: str,
        columns: list[str] | None = None,
        transform: Callable | None = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: int | None = None,
    ):
        self._root_dir = root_dir
        files_path = [f for f in Path(root_dir).rglob("*.hdf")]
        self._file_handlers = [h5py.File(f, 'r') for f in files_path]
        self._create_index(self._file_handlers)

        self._columns = columns or [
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
        self._n_peaks = n_peaks
        self._min_mz = min_mz
        self._max_mz = max_mz
        self._min_intensity = min_intensity
        self._remove_precursor_tol = remove_precursor_tol

    def _get_spectrum_data(
        self, file_handler: h5py.File, start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract mz and intensity values for a single spectrum.

        Parameters
        ----------
        file_handler : h5py.File
            The file handler for the spectral library file.
        start : int
            Start index of the spectrum in the fragment data.
        stop : int
            Stop index of the spectrum in the fragment data.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Arrays of m/z values and intensities for the spectrum.
        """
        mz = file_handler['library']['fragment_df']['mz'][start:stop]
        intensity = file_handler['library']['fragment_df']['intensity'][start:stop]
        return mz, intensity
    def _preprocess_spectrum(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        precursor_charge: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Preprocess the spectrum by removing noise peaks and scaling the peak intensities.

        Parameters
        ----------
        mzs : np.ndarray
            Array of m/z values.
        intensities : np.ndarray
            Array of intensity values.
        precursor_mz : float
            The precursor m/z value.
        precursor_charge : int
            The precursor charge state.

        Returns
        -------
        np.ndarray
            An array containing the preprocessed m/z and intensity values.
        """
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mzs,
            intensities,
        )
        spectrum.set_mz_range(self._min_mz, self._max_mz)
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.remove_precursor_peak(self._remove_precursor_tol, "Da")
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.filter_intensity(self._min_intensity, self._n_peaks)
        if len(spectrum.mz) == 0:
            raise ValueError
        spectrum.scale_intensity("root", 1)
        intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)
        return spectrum.mz, intensities
    
    def _validate_columns(self, available_columns: list[str]):
        """
        Validate that all specified columns exist in the precursor data.

        Parameters
        ----------
        available_columns : list[str]
            List of columns available in the precursor data.

        Raises
        ------
        ValueError
            If any specified column is not found in the precursor data.
        """
        missing_columns = set(self._columns) - set(
            available_columns
        )
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in one of the precursor files.")
        
    def _get_batch(self, indices: list[int]) -> dict[str, np.ndarray]:
        """
        Get a batch of items from the dataset.

        Parameters
        ----------
        indices : list of int
            Indices of the items to retrieve.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the data for the requested batch.
        """


        precursors = []
        mzs = []
        intensities = []

        for idx in indices:
            result = self._get_single_item(idx)
            precursors.append(result)
            mzs.append(result["mzs"])
            intensities.append(result["intensities"])

        result = {col: np.array([p[col] for p in precursors]) for col in self._columns}
        result["mzs"] = mzs
        result["intensities"] = intensities

        return result
    
    def __getitem__( self, idx: int | list[int] | torch.Tensor) -> dict[str, np.ndarray]:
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

        return self._get_batch(idx)
    
    def __len__(self):
        raise NotImplementedError
    
    def _create_index(self, file_handlers: list[h5py.File]):
        """
        Create an index for the dataset to be used for accessing the data. 
        will be called in the __init__ method by passing the file handlers for all the files

        Parameters
        ----------
        file_handlers : list[h5py.File]
            List of file handlers for all the files in the dataset.
        """
        raise NotImplementedError
    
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
        raise NotImplementedError
    



class UniformSpectraDataset(OOMSpectraDataset):
    """
    A PyTorch Dataset for handling spectral data from mass spectrometry experiments. 
    This dataset class is designed for handling out-of-memory data by loading the data from the disk on the fly, and uses uniform sampling.
    """

    def __init__(
        self,
        root_dir: str,
        columns: list[str] | None = None,
        transform: Callable | None = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: int | None = None,
    ):
        super().__init__(
            root_dir,
            columns,
            transform,
            n_peaks,
            min_mz,
            max_mz,
            min_intensity,
            remove_precursor_tol,
            random_state,
        )

        # validate the columns for each file
        for handler in self._file_handlers:
            self._validate_columns([key for key in handler['library']['precursor_df'].keys()])


    def _create_index(self, file_handlers: list[h5py.File]):
        self._file_sizes = [handler['library']['precursor_df']['flat_frag_start_idx'].shape[0] for handler in file_handlers]
        self._end_indices = np.cumsum(self._file_sizes)

    
    
    def __len__(self):
        return self._end_indices[-1]
    
    def _get_single_item(self, idx: int) -> dict[str, np.ndarray]:
        """
        Load a single item from the dataset.

        Parameters
        ----------
        idx : int
            Index of the item to retrieve.

        Returns:
        dict[str, np.ndarray]
            Dictionary containing the data for the requested item contains:
            - mzs : np.ndarray
                Array of m/z values.
            - intensities : np.ndarray
                Array of intensity values.
            - all columns sepcified in self._columns
        """
        # get the file index from the precursor index
        file_idx = np.argmax(idx < self._end_indices)
        file_handler = self._file_handlers[file_idx]
        # correct the index to be the index in the file
        idx = idx - (self._end_indices[file_idx - 1] if file_idx > 0 else 0)
        
        starts = file_handler['library']['precursor_df']['flat_frag_start_idx'][idx]
        stops = file_handler['library']['precursor_df']['flat_frag_stop_idx'][idx]
        precursor_mzs = file_handler['library']['precursor_df']['precursor_mz'][idx]
        precursor_charges = file_handler['library']['precursor_df']['charge'][idx]
        
        mzs, intensities = self._get_spectrum_data(file_handler, starts, stops)
        mzs, intensities = self._preprocess_spectrum(
            mzs, intensities, precursor_mzs, precursor_charges
        )
        result = {}
        for col in self._columns:
            value = file_handler['library']['precursor_df'][col][idx]
            result[col] = value.decode() if isinstance(value, bytes) else value

        result["mzs"] = mzs
        result["intensities"] = intensities

        return result
    


 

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
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: int | None = None,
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
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol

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

    def _preprocess_spectrum(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        precursor_charge: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Preprocess the spectrum by removing noise peaks and scaling the peak intensities.

        Parameters
        ----------
        mzs : np.ndarray
            Array of m/z values.
        intensities : np.ndarray
            Array of intensity values.
        precursor_mz : float
            The precursor m/z value.
        precursor_charge : int
            The precursor charge state.

        Returns
        -------
        np.ndarray
            An array containing the preprocessed m/z and intensity values.
        """
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mzs,
            intensities,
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
        precursor_mz = precursor["precursor_mz"]
        precursor_charge = precursor["charge"]

        mzs, intensities = self._get_spectrum_data(start, stop)
        mzs, intensities = self._preprocess_spectrum(
            mzs, intensities, precursor_mz, precursor_charge
        )

        result = {col: precursor[col] for col in self.columns}
        result["mzs"] = mzs
        result["intensities"] = intensities

        return result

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
        precursor_mzs = precursors["precursor_mz"].values
        precursor_charges = precursors["charge"].values

        mzs = []
        intensities = []

        for start, stop, precursor_mz, precursor_charge in zip(
            starts, stops, precursor_mzs, precursor_charges
        ):
            mz, intensity = self._get_spectrum_data(start, stop)
            mz, intensity = self._preprocess_spectrum(
                mz, intensities, precursor_mz, precursor_charge
            )

            mzs.append(mz)
            intensities.append(intensity)

        result = {col: precursors[col].values for col in self.columns}
        result["mzs"] = mzs
        result["intensities"] = intensities

        return result
