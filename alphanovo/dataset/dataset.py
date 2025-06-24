from __future__ import annotations

import itertools
import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from alphabase.peptide.fragment import remove_unused_fragments
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from torch.distributed import get_rank, get_world_size, is_initialized  # type: ignore[attr-defined]
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.spectra_utils import (
    calculate_total_rows as _calc_total_rows_util,
)
from alphanovo.dataset.spectra_utils import (
    get_spectrum_data as _get_spectrum_data_util,
)
from alphanovo.dataset.spectra_utils import (
    load_speclibs as _load_speclibs_util,
)
from alphanovo.dataset.spectra_utils import (
    preprocess_spectrum as _preprocess_spectrum_util,
)
from alphanovo.utils.data import batched

warnings.filterwarnings("ignore")


# Shared, immutable column configuration
_COLUMN_CONFIG = ColumnConfig()


class BaseSpectraDataset(Dataset):
    """Common behaviour for all spectra dataset variants."""

    def _preprocess_spectrum(  # noqa: PLR0913
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        precursor_charge: int,
        *,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        n_peaks: int = 150,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Delegate to shared util - available to every subclass."""
        return _preprocess_spectrum_util(
            mzs,
            intensities,
            precursor_mz,
            precursor_charge,
            min_mz=min_mz,
            max_mz=max_mz,
            min_intensity=min_intensity,
            remove_precursor_tol=remove_precursor_tol,
            n_peaks=n_peaks,
        )

    def _validate_columns(self, available_columns: list[str]) -> None:
        missing_columns = set(self._precursor_columns) - set(available_columns)
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    def _get_single_item(
        self,
        speclib: SpecLibFlat,
        idx: int,
        columns: list[str],
    ) -> dict[str, np.ndarray]:
        """Return a single spectrum/precursor entry extracted from *speclib*.

        This consolidates the logic previously duplicated across
        `SpectraDataset` and `SpectraIterableDataset`.
        """

        precursor = speclib.precursor_df.iloc[idx]

        start = precursor["flat_frag_start_idx"]
        stop = precursor["flat_frag_stop_idx"]
        precursor_mz = precursor["precursor_mz"]
        precursor_charge = precursor["charge"]

        mzs, intensities = _get_spectrum_data_util(speclib.fragment_df, start, stop)

        if not getattr(self, "_is_preprocessed", False):
            mzs, intensities = self._preprocess_spectrum(
                mzs,
                intensities,
                precursor_mz,
                precursor_charge,
                min_mz=self._min_mz,
                max_mz=self._max_mz,
                min_intensity=self._min_intensity,
                remove_precursor_tol=self._remove_precursor_tol,
                n_peaks=self._n_peaks,
            )

        item = {col: precursor[col] for col in columns}
        item["mzs"] = mzs
        item["intensities"] = intensities
        return item


class IterableAdapter:
    """Mixin that provides epoch-setting & worker-sharding for iterable datasets."""

    def __init__(self) -> None:
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Called by the training loop at the start of every epoch."""
        self._epoch = epoch

    @staticmethod
    def get_worker_info_and_rank() -> tuple[int, int]:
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


class OOMSpectraDataset(BaseSpectraDataset, ABC):
    """
    An abstract class for handling spectral data from mass spectrometry experiments.
    to implement a concrete subclass, you need to implement the following methods:
    - _create_index : create an index for the dataset to be used for accessing the data
                      this method will be called in the __init__ method by passing the file handlers for all the files
    _ __len__ : return the number of samples in the dataset
    _ get_single_item : return a single item from the dataset given an int index
    _ get_batch (optional) : return a batch of items from the dataset given a list of indices
                            if not implemented, the default implementation will be used which
                            calls get_single_item for each index in the list.

    """

    def __init__(  # noqa: PLR0913 # Too many arguments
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
        limit_loaded_files: int | None = None,
        *,
        is_preprocessed: bool = False,
    ) -> None:
        self._root_dir = root_dir
        files_path = list(Path(root_dir).rglob("*.hdf"))
        if limit_loaded_files is not None:
            files_path = files_path[:limit_loaded_files]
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
        self._is_preprocessed = is_preprocessed

    def _validate_columns(self, available_columns: list[str]) -> None:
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
            raise ValueError(f"Columns {missing_columns} not found in one of the precursor files.")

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
            idx = idx.tolist()  # type: ignore[attr-defined]

        if isinstance(idx, int):
            return self._get_single_item(idx)

        return self._get_batch(idx)

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def _create_index(self, file_handlers: list[h5py.File]) -> Any:  # TODO: (types) clarify return type
        """
        Create an index for the dataset to be used for accessing the data.
        will be called in the __init__ method by passing the file handlers for all the files.

        Parameters
        ----------
        file_handlers : list[h5py.File]
            List of file handlers for all the files in the dataset.
        """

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


class UniformSpectraDataset(OOMSpectraDataset):
    """
    A PyTorch Dataset for handling spectral data from mass spectrometry experiments.
    This dataset class is designed for handling out-of-memory data by loading the data from the disk on the fly, and uses uniform sampling.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        root_dir: str,
        limit_loaded_files: int | None = None,
        columns: list[str] | None = None,
        transform: Callable | None = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: np.random.Generator | None = None,
        *,
        is_preprocessed: bool = False,
    ) -> None:
        super().__init__(
            root_dir=root_dir,
            limit_loaded_files=limit_loaded_files,
            columns=columns,
            transform=transform,
            n_peaks=n_peaks,
            min_mz=min_mz,
            max_mz=max_mz,
            min_intensity=min_intensity,
            remove_precursor_tol=remove_precursor_tol,
            random_state=random_state,
            is_preprocessed=is_preprocessed,
        )
        # validate the columns for each file
        for handler in self._file_handlers:
            self._validate_columns(list(handler["library"]["precursor_df"].keys()))

    def _create_index(self, file_handlers: list[h5py.File]) -> None:
        self._file_sizes = [
            handler["library"]["precursor_df"]["flat_frag_start_idx"].shape[0] for handler in file_handlers
        ]
        self._end_indices = np.cumsum(self._file_sizes)

    def __len__(self) -> int:
        return self._end_indices[-1]

    def _get_single_item(self, idx: int) -> dict[str, np.ndarray]:
        """
        Load a single item from the dataset.

        Parameters
        ----------
        idx : int
            Index of the item to retrieve.

        Returns
        -------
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
        precursor_mz = result["precursor_mz"]
        precursor_charge = result["charge"]
        if self._is_preprocessed:
            mzs, intensities = _get_spectrum_data_util(file_handler, starts, stops)
        else:
            mzs, intensities = _get_spectrum_data_util(file_handler, starts, stops)
            mzs, intensities = self._preprocess_spectrum(
                mzs,
                intensities,
                precursor_mz,
                precursor_charge,
                min_mz=self._min_mz,
                max_mz=self._max_mz,
                min_intensity=self._min_intensity,
                remove_precursor_tol=self._remove_precursor_tol,
                n_peaks=self._n_peaks,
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
    root : str or List[str]
        Path to the directory containing spectral library files. Can also be a single or list of files.
    precursor_columns : list[str], optional
        List of column names to include in the precursor data. If None, default columns are used.
    fragment_columns : list[str], optional
        List of column names to include in the fragment data. If None, default columns are used.

    """

    def __init__(  # noqa: C901, PLR0912  # too complex, Too many branches
        self,
        root: str | list[str],
        limit_loaded_files: int | None = None,
        precursor_columns: list[str] | None = None,
        fragment_columns: list[str] | None = None,
        min_sequence_coverage: float = 0.0,
    ) -> None:
        self._root_dir = root

        if isinstance(root, (str, Path)):
            if os.path.isdir(root):
                self._files = [str(f.resolve().absolute()) for f in Path(root).glob("*.hdf")]
            elif os.path.isfile(root):
                if Path(root).suffix.lower() not in [".hdf", ".h5"]:
                    raise ValueError(f"Root file {root} is not a valid HDF file (.hdf or .h5)")
                self._files = [str(Path(root).resolve().absolute())]
            else:
                raise ValueError(f"Root path {root} does not exist or is not a valid file/directory")
        elif isinstance(root, list):
            self._files = []
            for file_path_str in root:
                if not isinstance(file_path_str, str):
                    logger.warning(f"Item '{file_path_str}' in root list is not a string. Skipping.")
                    continue
                p = Path(file_path_str)
                if p.is_file() and p.suffix.lower() in [".hdf", ".h5"]:
                    self._files.append(str(p.resolve().absolute()))
                else:
                    logger.warning(
                        f"Provided file path '{file_path_str}' in list is not a valid HDF file or does not exist. Skipping."
                    )
            if not self._files and root:
                logger.warning("No valid HDF files found in the provided list for LibLoader.")
        else:
            raise TypeError(f"Expected root to be a string path or a list of string paths, got {type(root)}")

        self._files = sorted(self._files)

        if limit_loaded_files is not None:
            self._files = self._files[:limit_loaded_files]
            logger.info(f"Limited loading to {len(self._files)} files.")

        self._precursor_columns = _COLUMN_CONFIG.build_precursor_columns(
            precursor_columns,
            include_sequence_coverage=min_sequence_coverage > 0,
        )
        self._fragment_columns = _COLUMN_CONFIG.build_fragment_columns(fragment_columns)
        self._min_sequence_coverage = min_sequence_coverage

        self._accumlated_precursors, self._accumlated_fragments = _load_speclibs_util(
            self._files,
            self._precursor_columns,
            self._fragment_columns,
            min_sequence_coverage=self._min_sequence_coverage,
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


class SpectraDataset(BaseSpectraDataset):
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

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        root_dir: str,
        limit_loaded_files: int | None = None,
        columns: list[str] | None = None,
        transform: Callable | None = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: int | None = None,
        *,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
    ) -> None:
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
            "sequence_coverage",
        ]
        lib_loader = LibLoader(
            root_dir,
            limit_loaded_files=limit_loaded_files,
            precursor_columns=self.columns,
            min_sequence_coverage=min_sequence_coverage,
        )
        self.speclib_flat = lib_loader.get_library()
        self._validate_columns()
        self._n_peaks = n_peaks
        self._min_mz = min_mz
        self._max_mz = max_mz
        self._min_intensity = min_intensity
        self._remove_precursor_tol = remove_precursor_tol
        logger.trace(f"SpectraDataset initialized with {len(self)} items")
        self._is_preprocessed = is_preprocessed

    def _validate_columns(self) -> None:
        """
        Validate that all specified columns exist in the precursor data.

        Raises
        ------
        ValueError
            If any specified column is not found in the precursor data.
        """
        missing_columns = set(self.columns) - set(self.speclib_flat.precursor_df.columns)
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    def __len__(self) -> int:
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
            idx = idx.tolist()  # type: ignore[attr-defined]

        if isinstance(idx, (int, np.int_)):
            return super()._get_single_item(self.speclib_flat, idx, self.columns)

        return self.get_batch(idx)


class SpectraIterableDataset(IterableAdapter, BaseSpectraDataset, IterableDataset):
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
    min_sequence_coverage : float, default=0.0
        Minimum sequence coverage threshold for including a precursor.

    Attributes
    ----------
    _precursor_columns : list[str]
        Active precursor columns being loaded.
    _fragment_columns : list[str]
        Active fragment columns being loaded.

    Notes
    -----
    The dataset supports both single-process and distributed training scenarios.
    In distributed mode, the data is automatically sharded across workers.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        root_dir: str,
        limit_loaded_files: int | None = None,
        precursor_columns: list[str] | None = None,
        fragment_columns: list[str] | None = None,
        n_peaks: int = 150,
        min_mz: float = 140.0,
        max_mz: float = 2500.0,
        min_intensity: float = 0.01,
        remove_precursor_tol: float = 2.0,
        random_state: np.random.Generator | None = None,
        num_files_in_batch: int = 10,
        *,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
    ) -> None:
        super().__init__()
        self._root_dir = root_dir
        self._files = sorted(Path(root_dir).rglob("*.hdf"))
        if limit_loaded_files is not None:
            self._files = self._files[:limit_loaded_files]
        # Build precursor / fragment columns via shared config helper
        self._precursor_columns = _COLUMN_CONFIG.build_precursor_columns(
            precursor_columns,
            include_sequence_coverage=min_sequence_coverage > 0,
        )
        self._fragment_columns = _COLUMN_CONFIG.build_fragment_columns(fragment_columns)
        self._n_peaks = n_peaks
        self._min_mz = min_mz
        self._max_mz = max_mz
        self._min_intensity = min_intensity
        self._remove_precursor_tol = remove_precursor_tol
        self._num_files_in_batch = num_files_in_batch
        self._epoch = 0
        self._is_preprocessed = is_preprocessed
        self._min_sequence_coverage = min_sequence_coverage

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        overall_workers, overall_worker_id = self.get_worker_info_and_rank()
        epoch_seed = self._epoch
        epoch_rng = np.random.RandomState(epoch_seed)
        file_list = epoch_rng.choice(self._files, len(self._files), replace=False)
        for file_batch in batched(file_list, self._num_files_in_batch):
            precursor_df, fragment_df = _load_speclibs_util(
                file_batch,
                self._precursor_columns,
                self._fragment_columns,
                min_sequence_coverage=self._min_sequence_coverage,
            )
            precursor_df = self._select_precursors(precursor_df)
            precursor_df, fragment_df = remove_unused_fragments(
                precursor_df,
                (fragment_df,),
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
                    item = super()._get_single_item(speclib, idx, self._precursor_columns)
                    if item is not None:
                        yield item
            else:
                for idx in itertools.islice(shuffled_idx, overall_worker_id, None, overall_workers):
                    item = super()._get_single_item(speclib, idx, self._precursor_columns)
                    if item is not None:
                        yield item

    def _validate_columns(self, speclib: SpecLibFlat) -> None:
        """
        Validate that all specified columns exist in the precursor data.

        Raises
        ------
        ValueError
            If any specified column is not found in the precursor data.
        """
        missing_columns = set(self._precursor_columns) - set(speclib.precursor_df.columns)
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

    def __len__(self) -> int:
        total_precursor_rows, _total_fragment_rows = _calc_total_rows_util(self._files)
        world_size = get_world_size() if is_initialized() else 1
        return total_precursor_rows // world_size
