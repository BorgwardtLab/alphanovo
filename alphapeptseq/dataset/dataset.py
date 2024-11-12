import itertools
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import spectrum_utils.spectrum as sus
import torch
import vaex
from alphabase.peptide.fragment import remove_unused_fragments
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from torch.distributed import get_world_size, is_initialized, get_rank
from torch.utils.data import Dataset, IterableDataset, get_worker_info
from tqdm import tqdm

from alphapeptseq.utils.data import batched

warnings.filterwarnings("ignore")


class OOMSpectraDataset(Dataset, ABC):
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
        self._file_handlers = [h5py.File(f, "r") for f in files_path]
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
            "flat_frag_start_idx",
            "flat_frag_stop_idx",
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
        mz = file_handler["library"]["fragment_df"]["mz"][start:stop]
        intensity = file_handler["library"]["fragment_df"]["intensity"][start:stop]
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
        missing_columns = set(self._columns) - set(available_columns)
        if missing_columns:
            raise ValueError(
                f"Columns {missing_columns} not found in one of the precursor files."
            )

    def __getitem__(self, idx: int | list[int] | torch.Tensor) -> dict[str, np.ndarray]:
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

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def _create_index(self, file_handlers: list[h5py.File]):
        """
        Create an index for the dataset to be used for accessing the data.
        will be called in the __init__ method by passing the file handlers for all the files

        Parameters
        ----------
        file_handlers : list[h5py.File]
            List of file handlers for all the files in the dataset.
        """
        pass

    @abstractmethod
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
        pass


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
            self._validate_columns(
                [key for key in handler["library"]["precursor_df"].keys()]
            )

    def _create_index(self, file_handlers: list[h5py.File]):
        self._file_sizes = [
            handler["library"]["precursor_df"]["flat_frag_start_idx"].shape[0]
            for handler in file_handlers
        ]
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
        result = {}
        for col in self._columns:
            value = file_handler["library"]["precursor_df"][col][idx]
            result[col] = value.decode() if isinstance(value, bytes) else value

        starts = result["flat_frag_start_idx"]
        stops = result["flat_frag_stop_idx"]
        precursor_mzs = result["precursor_mz"]
        precursor_charges = result["charge"]
        mzs, intensities = self._get_spectrum_data(file_handler, starts, stops)
        mzs, intensities = self._preprocess_spectrum(
            mzs, intensities, precursor_mzs, precursor_charges
        )
        result["mzs"] = mzs
        result["intensities"] = intensities

        return result


class LibLoader:
    """
    A class to load a list of speclib librarires from disk and combine them into one library.
    It allows for filtering unused columns or low quality precursors from each library before combining them into one library
    to limit the memory usage.

    Parameters
    ----------
    root_dir : str
        Path to the directory containing spectral library files.
    precursor_columns : list[str], optional
        List of column names to include in the precursor data. If None, default columns are used.
    fragment_columns : list[str], optional
        List of column names to include in the fragment data. If None, default columns are used.

    """

    def __init__(
        self,
        root_dir: str,
        precursor_columns: list[str] | None = None,
        fragment_columns: list[str] | None = None,
    ):
        self._root_dir = root_dir
        self._files = [f for f in Path(root_dir).rglob("*.hdf")]
        self._precursor_columns = precursor_columns or [
            "charge",
            # "precursor_mz_observed",
            "rt",
            "flat_frag_start_idx",
            "flat_frag_stop_idx",
            # "nce",
            # "ms_level",
            "mods",
            "mod_sites",
            "sequence",
            "nAA",
        ]
        if "flat_frag_start_idx" not in self._precursor_columns:
            self._precursor_columns.extend(["flat_frag_start_idx"])
        if "flat_frag_stop_idx" not in self._precursor_columns:
            self._precursor_columns.extend(["flat_frag_stop_idx"])

        self._fragment_columns = fragment_columns or ["mz", "intensity"]

        self._accumlated_precursors, self._accumlated_fragments = self._load_speclibs(
            self._files
        )

        self.library = SpecLibFlat()
        self.library.precursor_df = self._accumlated_precursors
        self.library._fragment_df = self._accumlated_fragments

    def get_library(self) -> SpecLibFlat:
        """
        Get the combined spectral library.

        Returns
        -------
        SpecLibFlat
            The combined spectral library

        """
        return self.library

    def _select_precursors(self, precursor_df: pd.DataFrame) -> pd.DataFrame:
        """
        Select precursors to include in the combined library.

        Parameters
        ----------
        precursor_df : pd.DataFrame
            The precursor data to filter.

        Returns
        -------
        pd.DataFrame
            The filtered precursor data.
        """
        # Apply any filtering required on the precursor level
        # E.g filtering based on PIF/Sequence Coverage, activation...
        # By default return all
        return precursor_df

    def _calculate_total_rows(self, paths: list[str]) -> tuple[int, int]:
        total_precursor_rows = 0
        total_fragment_rows = 0
        for path in paths:
            with h5py.File(path, "r") as f:
                total_precursor_rows += f["library"]["precursor_df"]["charge"].shape[0]
                total_fragment_rows += f["library"]["fragment_df"]["mz"].shape[0]
        return total_precursor_rows, total_fragment_rows

    def _preallocate_arrays(
        self, total_precursor_rows: int, total_fragment_rows: int
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        precursor_data = {}
        fragment_data = {}
        for col in self._precursor_columns:
            if col in ["sequence", "mods", "mod_sites", "raw_name"]:
                precursor_data[col] = np.zeros(total_precursor_rows, dtype=object)
            elif col == "use_for_ms2":
                precursor_data[col] = np.ones(total_precursor_rows, dtype=bool)
            elif col in ["flat_frag_start_idx", "flat_frag_stop_idx"]:
                precursor_data[col] = np.zeros(total_precursor_rows, dtype=int)
            else:
                precursor_data[col] = np.zeros(total_precursor_rows, dtype=np.float64)
        for col in self._fragment_columns:
            fragment_data[col] = np.zeros(total_fragment_rows, dtype=np.float32)
        return precursor_data, fragment_data

    def _load_precursors(
        self,
        file_handler: h5py.File,
        precursor_idx: int,
        fragment_idx: int,
        precursor_data: dict,
    ) -> tuple[int, int]:
        """
        Load precursor data from a file into pre-allocated arrays.

        Parameters
        ----------
        file_handler : h5py.File
            The HDF5 file handler
        precursor_idx : int
            Current index in the precursor arrays
        fragment_idx : int
            Current index in the fragment arrays
        precursor_data : dict
            Pre-allocated arrays for precursor data, updated in place

        Returns
        -------
        int
            Updated precursor_idx
        """
        precursor_df_current = file_handler["library"]["precursor_df"]
        n_precursors = precursor_df_current["charge"].shape[0]

        # Copy precursor data
        for col in self._precursor_columns:
            if col in ["sequence", "mods", "mod_sites", "raw_name"]:
                data = np.vectorize(lambda x: x.decode("utf-8"))(
                    precursor_df_current[col][:]
                )
            elif col == "use_for_ms2":
                if col in precursor_df_current.keys():
                    data = precursor_df_current[col][:]
                else:
                    data = np.ones(n_precursors, dtype=bool)
            elif col in ["flat_frag_start_idx", "flat_frag_stop_idx"]:
                data = precursor_df_current[col][:].astype(int)
            else:
                data = precursor_df_current[col][:]
            precursor_data[col][precursor_idx : precursor_idx + n_precursors] = data

        # Update fragment indices
        precursor_data["flat_frag_start_idx"][
            precursor_idx : precursor_idx + n_precursors
        ] += fragment_idx
        precursor_data["flat_frag_stop_idx"][
            precursor_idx : precursor_idx + n_precursors
        ] += fragment_idx

        return precursor_idx + n_precursors

    def _load_fragments(
        self, file_handler: h5py.File, fragment_idx: int, fragment_data: dict
    ) -> int:
        """
        Load fragment data from a file into pre-allocated arrays.

        Parameters
        ----------
        file_handler : h5py.File
            The HDF5 file handler
        fragment_idx : int
            Current index in the fragment arrays
        fragment_data : dict
            Pre-allocated arrays for fragment data, updated in place

        Returns
        -------
        int
            Updated fragment_idx
        """
        fragment_df_current = file_handler["library"]["fragment_df"]
        n_fragments = fragment_df_current["mz"].shape[0]

        # Copy fragment data
        for col in self._fragment_columns:
            fragment_data[col][fragment_idx : fragment_idx + n_fragments] = (
                fragment_df_current[col][:]
            )

        return fragment_idx + n_fragments

    def _load_speclibs(self, paths: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load and combine spectral libraries from a list of files using efficient pre-allocation.

        Parameters
        ----------
        paths : list[str]
            List of paths to the spectral library files.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            The combined precursor and fragment data.
        """
        # First pass: calculate total sizes
        total_precursor_rows, total_fragment_rows = self._calculate_total_rows(paths)

        # Pre-allocate arrays
        precursor_data, fragment_data = self._preallocate_arrays(
            total_precursor_rows, total_fragment_rows
        )

        # Second pass: fill arrays
        precursor_idx = 0
        fragment_idx = 0
        for path in tqdm(paths, desc="Loading spectral libraries"):
            with h5py.File(path, "r") as f:
                precursor_idx = self._load_precursors(
                    f, precursor_idx, fragment_idx, precursor_data
                )
                fragment_idx = self._load_fragments(f, fragment_idx, fragment_data)

        return pd.DataFrame(precursor_data), pd.DataFrame(fragment_data)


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
        lib_loader = LibLoader(root_dir, precursor_columns=self.columns)
        self.speclib_flat = lib_loader.get_library()
        self._validate_columns()
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol
        logger.trace(f"SpectraDataset initialized with {len(self)} items")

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
            logger.trace(f"Getting single item with index: {idx}")
            return self._get_single_item(idx)
        logger.trace(f"Getting batch with indices: {idx}")
        result = self.get_batch(idx)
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


class SpectraIterableDataset(IterableDataset):
    """
    A class to load and combine multiple spectral libraries from disk.

    This dataset is designed for memory-efficient loading of large spectral libraries,
    with support for distributed training and multi-worker data loading. It provides
    functionality for filtering and preprocessing spectra on-the-fly.

    Parameters
    ----------
    root_dir : str
        Path to the directory containing spectral library files.
    precursor_columns : list[str], optional
        List of column names to include in the precursor data.
        If None, default columns are used.
    fragment_columns : list[str], optional
        List of column names to include in the fragment data.
        If None, defaults to ["mz", "intensity"].
    n_peaks : int, default=150
        Maximum number of peaks to keep per spectrum.
    min_mz : float, default=140.0
        Minimum m/z value to keep.
    max_mz : float, default=2500.0
        Maximum m/z value to keep.
    min_intensity : float, default=0.01
        Minimum relative intensity threshold.
    remove_precursor_tol : float, default=2.0
        Mass tolerance in Da for precursor peak removal.
    random_state : np.random._generator.Generator | None
        Random seed for shuffling operations.
    num_files_in_batch : int, default=10
        Number of files to process in each batch.

    Attributes
    ----------
    precursor_columns : list[str]
        Active precursor columns being loaded.
    _fragment_columns : list[str]
        Active fragment columns being loaded.

    Notes
    -----
    The dataset supports both single-process and distributed training scenarios.
    In distributed mode, the data is automatically sharded across workers.
    """

    def __init__(
        self,
        root_dir: str,
        precursor_columns: list[str] | None = None,
        fragment_columns: list[str] | None = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: np.random._generator.Generator | None = None,
        num_files_in_batch: int = 10,
    ):
        super().__init__()
        self._root_dir = root_dir
        self._files = sorted([f for f in Path(root_dir).rglob("*.hdf")])
        self.precursor_columns = precursor_columns or [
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
        if "flat_frag_start_idx" not in self.precursor_columns:
            self.precursor_columns.extend(["flat_frag_start_idx"])
        if "flat_frag_stop_idx" not in self.precursor_columns:
            self.precursor_columns.extend(["flat_frag_stop_idx"])

        self._fragment_columns = fragment_columns or ["mz", "intensity"]
        self.n_peaks = n_peaks
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.min_intensity = min_intensity
        self.remove_precursor_tol = remove_precursor_tol
        self.num_files_in_batch = num_files_in_batch
        self._epoch = 0

    def set_epoch(self, epoch: int):
        """Called by training loop at start of each epoch"""
        self._epoch = epoch

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        overall_workers, overall_worker_id = self.get_worker_info_and_rank()
        epoch_seed = self._epoch
        epoch_rng = np.random.RandomState(epoch_seed)
        file_list = epoch_rng.choice(self._files, len(self._files), replace=False)
        for file_batch in batched(file_list, self.num_files_in_batch):
            precursor_df, fragment_df = self._load_speclibs(file_batch)
            precursor_df = self._select_precursors(precursor_df)
            precursor_df, fragment_df = remove_unused_fragments(
                precursor_df,
                [fragment_df],
                frag_start_col="flat_frag_start_idx",
                frag_stop_col="flat_frag_stop_idx",
            )

            speclib = SpecLibFlat()
            speclib.precursor_df = precursor_df
            speclib._fragment_df = fragment_df[0]
            self._validate_columns(speclib)
            shuffled_idx = np.arange(precursor_df.shape[0])
            epoch_rng.shuffle(shuffled_idx)
            if overall_workers == 1:
                for idx in shuffled_idx:
                    item = self._get_single_item(speclib, idx)
                    if item is not None:
                        yield item
            else:
                for idx in itertools.islice(
                    shuffled_idx, overall_worker_id, None, overall_workers
                ):
                    item = self._get_single_item(speclib, idx)
                    if item is not None:
                        yield item

    def _validate_columns(self, speclib: SpecLibFlat):
        """
        Validate that all specified columns exist in the precursor data.

        Raises
        ------
        ValueError
            If any specified column is not found in the precursor data.
        """
        missing_columns = set(self.precursor_columns) - set(
            speclib.precursor_df.columns
        )
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    def _select_precursors(self, precursor_df: pd.DataFrame) -> pd.DataFrame:
        """
        Select precursors to include in the combined library.

        Parameters
        ----------
        precursor_df : pd.DataFrame
            The precursor data to filter.

        Returns
        -------
        pd.DataFrame
            The filtered precursor data.
        """
        # Apply any filtering required on the precursor level
        # E.g filtering based on PIF/Sequence Coverage, activation...
        # By default return all
        return precursor_df

    @staticmethod
    def _calculate_total_rows(paths: list[str]) -> tuple[int, int]:
        total_precursor_rows = 0
        total_fragment_rows = 0
        for path in paths:
            with h5py.File(path, "r") as f:
                total_precursor_rows += f["library"]["precursor_df"]["charge"].shape[0]
                total_fragment_rows += f["library"]["fragment_df"]["mz"].shape[0]
        return total_precursor_rows, total_fragment_rows

    @staticmethod
    def get_worker_info_and_rank():
        # Specific to dataloader multithreading
        worker_info = get_worker_info()
        if worker_info is not None:
            num_workers, worker_id = worker_info.num_workers, worker_info.id
        else:
            num_workers, worker_id = 1, 0

        # Specific to distributed training
        if is_initialized():
            world_size, rank_id = get_world_size(), get_rank()
        else:
            world_size, rank_id = 1, 0

        overall_workers = num_workers * world_size
        overall_worker_id = rank_id * num_workers + worker_id
        return overall_workers, overall_worker_id

    def __len__(self) -> int:
        total_precursor_rows, _total_fragment_rows = self._calculate_total_rows(
            self._files
        )
        if is_initialized():
            world_size = get_world_size()
        else:
            world_size = 1
        return total_precursor_rows // world_size

    def _preallocate_arrays(
        self, total_precursor_rows: int, total_fragment_rows: int
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        precursor_data = {}
        fragment_data = {}
        for col in self.precursor_columns:
            if col in ["sequence", "mods", "mod_sites", "raw_name"]:
                precursor_data[col] = np.zeros(total_precursor_rows, dtype=object)
            elif col == "use_for_ms2":
                precursor_data[col] = np.ones(total_precursor_rows, dtype=bool)
            elif col in ["flat_frag_start_idx", "flat_frag_stop_idx"]:
                precursor_data[col] = np.zeros(total_precursor_rows, dtype=int)
            else:
                precursor_data[col] = np.zeros(total_precursor_rows, dtype=np.float64)
        for col in self._fragment_columns:
            fragment_data[col] = np.zeros(total_fragment_rows, dtype=np.float32)
        return precursor_data, fragment_data

    def _load_precursors(
        self,
        file_handler: h5py.File,
        precursor_idx: int,
        fragment_idx: int,
        precursor_data: dict,
    ) -> tuple[int, int]:
        """
        Load precursor data from a file into pre-allocated arrays.

        Parameters
        ----------
        file_handler : h5py.File
            The HDF5 file handler
        precursor_idx : int
            Current index in the precursor arrays
        fragment_idx : int
            Current index in the fragment arrays
        precursor_data : dict
            Pre-allocated arrays for precursor data, updated in place

        Returns
        -------
        int
            Updated precursor_idx
        """
        precursor_df_current = file_handler["library"]["precursor_df"]
        n_precursors = precursor_df_current["charge"].shape[0]

        # Copy precursor data
        for col in self.precursor_columns:
            if col in ["sequence", "mods", "mod_sites", "raw_name"]:
                data = np.vectorize(lambda x: x.decode("utf-8"))(
                    precursor_df_current[col][:]
                )
            elif col == "use_for_ms2":
                if col in precursor_df_current.keys():
                    data = precursor_df_current[col][:]
                else:
                    data = np.ones(n_precursors, dtype=bool)
            elif col in ["flat_frag_start_idx", "flat_frag_stop_idx"]:
                data = precursor_df_current[col][:].astype(int)
            else:
                data = precursor_df_current[col][:]
            precursor_data[col][precursor_idx : precursor_idx + n_precursors] = data

        # Update fragment indices
        precursor_data["flat_frag_start_idx"][
            precursor_idx : precursor_idx + n_precursors
        ] += fragment_idx
        precursor_data["flat_frag_stop_idx"][
            precursor_idx : precursor_idx + n_precursors
        ] += fragment_idx

        return precursor_idx + n_precursors

    def _load_fragments(
        self, file_handler: h5py.File, fragment_idx: int, fragment_data: dict
    ) -> int:
        """
        Load fragment data from a file into pre-allocated arrays.

        Parameters
        ----------
        file_handler : h5py.File
            The HDF5 file handler
        fragment_idx : int
            Current index in the fragment arrays
        fragment_data : dict
            Pre-allocated arrays for fragment data, updated in place

        Returns
        -------
        int
            Updated fragment_idx
        """
        fragment_df_current = file_handler["library"]["fragment_df"]
        n_fragments = fragment_df_current["mz"].shape[0]

        # Copy fragment data
        for col in self._fragment_columns:
            fragment_data[col][fragment_idx : fragment_idx + n_fragments] = (
                fragment_df_current[col][:]
            )

        return fragment_idx + n_fragments

    def _load_speclibs(self, paths: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load and combine spectral libraries from a list of files using efficient pre-allocation.

        Parameters
        ----------
        paths : list[str]
            List of paths to the spectral library files.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            The combined precursor and fragment data.
        """
        # First pass: calculate total sizes
        total_precursor_rows, total_fragment_rows = self._calculate_total_rows(paths)

        # Pre-allocate arrays
        precursor_data, fragment_data = self._preallocate_arrays(
            total_precursor_rows, total_fragment_rows
        )

        # Second pass: fill arrays
        precursor_idx = 0
        fragment_idx = 0
        for path in paths:
            with h5py.File(path, "r") as f:
                precursor_idx = self._load_precursors(
                    f, precursor_idx, fragment_idx, precursor_data
                )
                fragment_idx = self._load_fragments(f, fragment_idx, fragment_data)

        return pd.DataFrame(precursor_data), pd.DataFrame(fragment_data)

    def _get_spectrum_data(
        self, speclib_flat: SpecLibFlat, start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract mz and intensity values for a single spectrum.

        Parameters
        ----------
        speclib_flat : SpecLibFlat
            The spectral library containing the fragment data
        start : int
            Start index of the spectrum in the fragment data.
        stop : int
            Stop index of the spectrum in the fragment data.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Arrays of m/z values and intensities for the spectrum.
        """
        mz_array = speclib_flat.fragment_df["mz"].values[start:stop]
        intensity_array = speclib_flat.fragment_df["intensity"].values[start:stop]
        return mz_array, intensity_array

    def _preprocess_spectrum(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        precursor_charge: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        spectrum = sus.MsmsSpectrum(
            "",
            precursor_mz,
            precursor_charge,
            mzs,
            intensities,
        )
        spectrum.set_mz_range(self.min_mz, self.max_mz)
        if len(spectrum.mz) == 0:
            raise ValueError("No peaks remain after setting m/z range.")
        spectrum.remove_precursor_peak(self.remove_precursor_tol, "Da")
        if len(spectrum.mz) == 0:
            raise ValueError("No peaks remain after removing precursor peak.")
        spectrum.filter_intensity(self.min_intensity, self.n_peaks)
        if len(spectrum.mz) == 0:
            raise ValueError("No peaks remain after intensity filtering.")
        spectrum.scale_intensity("root", 1)
        intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)
        return spectrum.mz, intensities

    def _get_single_item(self, speclib: SpecLibFlat, idx: int) -> dict[str, np.ndarray]:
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
        precursor = speclib.precursor_df.iloc[idx]
        start = precursor["flat_frag_start_idx"]
        stop = precursor["flat_frag_stop_idx"]
        precursor_mz = precursor["precursor_mz"]
        precursor_charge = precursor["charge"]

        mzs, intensities = self._get_spectrum_data(speclib, start, stop)
        mzs, intensities = self._preprocess_spectrum(
            mzs, intensities, precursor_mz, precursor_charge
        )

        result = {col: precursor[col] for col in self.precursor_columns}
        result["mzs"] = mzs
        result["intensities"] = intensities

        return result


class VaexSpectraDataset(Dataset):
    """
    A PyTorch Dataset for handling spectral data from mass spectrometry experiments.
    This dataset class is designed for handling out-of-memory data by loading the data
    from the disk on the fly, and uses uniform sampling.

    TODO:
    - add transform
    - add spectra dataclass support
    - add validation
    """

    def __init__(
        self,
        root_dir: str,
        columns: Optional[List[str]] = None,
        transform: Optional[Callable] = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: Optional[int] = None,
    ):
        """
        Initializes the dataset by loading the precursor and fragment data using h5py,
        creating Vaex DataFrames from arrays, and setting up indices for efficient data retrieval.

        Parameters
        ----------
        root_dir : str
            Directory containing the HDF5 files.
        columns : Optional[List[str]], default=None
            Columns from the precursor data to include.
        transform : Optional[Callable], default=None
            A function/transform to apply to the data.
        n_peaks : int, default=150
            Number of peaks to retain in the processed spectra.
        min_mz : float, default=140.0
            Minimum m/z value to consider.
        max_mz : float, default=2500.0
            Maximum m/z value to consider.
        min_intensity : float, default=0.01
            Minimum intensity threshold for filtering peaks.
        remove_precursor_tol : float, default=2.0
            Tolerance for removing precursor peaks.
        random_state : Optional[int], default=None
            Random seed for reproducibility.
        """
        super().__init__()
        self._root_dir = root_dir
        self._file_paths = {
            "precursor": [
                str(p) for p in sorted(Path(root_dir).rglob("*_precursor_df.hdf5"))
            ],
            "fragment": [
                str(p) for p in sorted(Path(root_dir).rglob("*_fragment_df.hdf5"))
            ],
        }
        self._columns = columns or [
            "charge",
            "precursor_mz",
            "rt",
            "mods",
            "mod_sites",
            "sequence",
            "nAA",
            "flat_frag_start_idx",
            "flat_frag_stop_idx",
        ]
        self.transform = transform
        self._n_peaks = n_peaks
        self._min_mz = min_mz
        self._max_mz = max_mz
        self._min_intensity = min_intensity
        self._remove_precursor_tol = remove_precursor_tol
        self.random_state = random_state

        self._precursor_df = None
        self._fragment_df = None

        self._load_data_and_create_index()

    def _load_data_and_create_index(self):
        self._precursor_df = vaex.open_many(self._file_paths["precursor"])
        self._fragment_df = vaex.open_many(self._file_paths["fragment"])
        # Hash filenames to integers
        nunique_hashes = self._precursor_df.hashed_filename.nunique(progress=True)

        assert nunique_hashes == len(
            self._file_paths["precursor"]
        ), "Hashed filenames are not unique"

    def __len__(self) -> int:
        """
        Returns the total number of spectra across all files.

        Returns
        -------
        int
            Total number of spectra in the dataset.
        """
        return len(self._precursor_df)

    def _get_spectrum_data(
        self, fragment_df: vaex.DataFrame, start: int, stop: int, filename: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Filter fragment_df by filename first
        fragment_slice = fragment_df[fragment_df.hashed_filename == filename][start:stop]
        return fragment_slice["mz"].values, fragment_slice["intensity"].values

    def _preprocess_spectrum(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        precursor_charge: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocesses the spectrum by applying filters and scaling.

        Parameters
        ----------
        mzs : np.ndarray
            Array of m/z values.
        intensities : np.ndarray
            Array of intensity values.
        precursor_mz : float
            Precursor m/z value.
        precursor_charge : int
            Charge state of the precursor ion.

        Returns
        -------
        mzs : np.ndarray
            Processed m/z values.
        intensities : np.ndarray
            Processed intensity values.

        Raises
        ------
        ValueError
            If the spectrum has no peaks after preprocessing.
        """
        spectrum = sus.MsmsSpectrum(
            identifier="",
            precursor_mz=precursor_mz,
            precursor_charge=precursor_charge,
            mz=mzs,
            intensity=intensities,
        )

        # Apply filters and scaling
        spectrum.set_mz_range(self._min_mz, self._max_mz)
        if len(spectrum.mz) == 0:
            raise ValueError("No peaks in m/z range")

        spectrum.remove_precursor_peak(self._remove_precursor_tol, "Da")
        if len(spectrum.mz) == 0:
            raise ValueError("No peaks after precursor removal")

        spectrum.filter_intensity(self._min_intensity, self._n_peaks)
        if len(spectrum.mz) == 0:
            raise ValueError("No peaks after intensity filtering")

        spectrum.scale_intensity("root")
        intensities = spectrum.intensity / np.linalg.norm(spectrum.intensity)

        return spectrum.mz, intensities

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        prec_cols = self._precursor_df.get_column_names()
        precursor_df_col2idx = {col: prec_cols.index(col) for col in prec_cols}
        start = self._precursor_df[idx][precursor_df_col2idx["flat_frag_start_idx"]]
        stop = self._precursor_df[idx][precursor_df_col2idx["flat_frag_stop_idx"]]
        hashed_filename = self._precursor_df[idx][precursor_df_col2idx["hashed_filename"]]
        precursor_mz = self._precursor_df[idx][precursor_df_col2idx["precursor_mz"]]
        precursor_charge = self._precursor_df[idx][precursor_df_col2idx["charge"]]
        mzs, intensities = self._get_spectrum_data(
            self._fragment_df, start, stop, hashed_filename
        )

        try:
            # TODO: move to transform
            mzs, intensities = self._preprocess_spectrum(
                mzs, intensities, precursor_mz, precursor_charge
            )
        except ValueError as e:
            logger.error(f"Error preprocessing spectrum {idx}: {e}")
            raise e
        result = {
            "charge": precursor_charge,
            "precursor_mz": precursor_mz,
            "rt": self._precursor_df[idx][precursor_df_col2idx["rt"]],
            "mods": self._precursor_df[idx][precursor_df_col2idx["mods"]],
            "mod_sites": self._precursor_df[idx][precursor_df_col2idx["mod_sites"]],
            "sequence": self._precursor_df[idx][precursor_df_col2idx["sequence"]],
            "nAA": self._precursor_df[idx][precursor_df_col2idx["nAA"]],
            "mzs": mzs,
            "intensities": intensities,
        }
        return result
