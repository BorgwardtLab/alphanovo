import itertools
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
from torch.distributed import (
    get_rank,  # type: ignore[attr-defined]
    get_world_size,  # type: ignore[attr-defined]
    is_initialized,  # type: ignore[attr-defined]
)
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.spectra_utils import (
    calculate_total_rows,
    get_spectrum_data,
    load_speclibs,
    preprocess_spectrum,
    resolve_hdf_paths,
)
from alphanovo.utils.data import batched

warnings.filterwarnings("ignore")


_COLUMN_CONFIG = ColumnConfig()


class BaseSpectraDataset(Dataset):
    """Common behaviour for all spectra dataset variants."""

    def _init_contexts(
        self, context_map: dict[str, torch.Tensor] | None, files: list[str]
    ) -> None:
        self.contexts: list[torch.Tensor] = []
        self.file_idx_to_context_idx: dict[int, int] = {}
        self.file_path_to_context_idx: dict[str, int] = {}

        if context_map is None:
            return

        # Helper to add context to registry
        def get_ctx_idx(ctx_tensor: torch.Tensor) -> int:
            for i, c in enumerate(self.contexts):
                if torch.equal(c, ctx_tensor):
                    return i
            self.contexts.append(ctx_tensor)
            return len(self.contexts) - 1

        # Build a stem lookup for fallback
        stem_map = {Path(k).stem: v for k, v in context_map.items()}

        for i, f in enumerate(files):
            fname = Path(f).name
            fpath = str(Path(f))
            fstem = Path(f).stem

            # Try full path, then filename, then stem
            ctx = context_map.get(fpath) or context_map.get(fname) or stem_map.get(fstem)

            if ctx is not None:
                idx = get_ctx_idx(ctx)
                self.file_idx_to_context_idx[i] = idx
                self.file_path_to_context_idx[fpath] = idx
                self.file_path_to_context_idx[fname] = idx

        if self.contexts:
            logger.info(f"Loaded {len(self.contexts)} unique context vectors for {len(files)} files.")

    def _validate_columns(self, available_columns: list[str]) -> None:
        # context_idx is a virtual column, not in HDF5
        # We need to filter it out from self._columns before comparing with available_columns
        # But self._columns might not have context_idx if it wasn't added yet.

        # Safe removal:
        required = [col for col in self._columns if col != "context_idx"]
        missing_columns = set(required) - set(available_columns)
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

        mzs, intensities = get_spectrum_data(speclib.fragment_df, start, stop)

        if not getattr(self, "_is_preprocessed", False):
            mzs, intensities = preprocess_spectrum(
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
        self._files = resolve_hdf_paths(root_dir, limit=limit_loaded_files)
        self._file_handlers = [h5py.File(f, "r") for f in self._files]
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
        context_map: dict[str, torch.Tensor] | None = None,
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
        self._init_contexts(context_map, self._files)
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
        spec_idx = result.get("spec_idx", idx)
        if self._is_preprocessed:
            mzs, intensities = get_spectrum_data(file_handler, starts, stops)
        else:
            mzs, intensities = get_spectrum_data(file_handler, starts, stops)
            mzs, intensities = preprocess_spectrum(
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
        result["spec_idx"] = spec_idx

        if hasattr(self, "file_idx_to_context_idx"):
            ctx_idx = self.file_idx_to_context_idx.get(file_idx)
            if ctx_idx is not None:
                result["context_idx"] = ctx_idx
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

    def __init__(
        self,
        root: str | list[str],
        limit_loaded_files: int | None = None,
        precursor_columns: list[str] | None = None,
        fragment_columns: list[str] | None = None,
        min_sequence_coverage: float = 0.0,
        file_context_map: dict[str, int] | None = None,
    ) -> None:
        self._files = resolve_hdf_paths(root, limit=limit_loaded_files)

        self._columns = _COLUMN_CONFIG.build_precursor_columns(
            precursor_columns,
            include_sequence_coverage=min_sequence_coverage > 0,
        )
        self._fragment_columns = _COLUMN_CONFIG.build_fragment_columns(fragment_columns)
        self._min_sequence_coverage = min_sequence_coverage

        if file_context_map and "context_idx" not in self._columns:
            self._columns.append("context_idx")

        self._accumulated_precursors, self._accumulated_fragments = load_speclibs(
            self._files,
            self._columns,
            self._fragment_columns,
            min_sequence_coverage=self._min_sequence_coverage,
            file_context_map=file_context_map,
        )

        if file_context_map and "context_idx" in self._accumulated_precursors:
             self._columns.append("context_idx")
             # Remove duplicate columns if any
             self._columns = list(dict.fromkeys(self._columns))

        spec_col = self._accumulated_precursors["spec_idx"]
        if (spec_col == 0).all():  # if the data is missing
            self._accumulated_precursors["spec_idx"] = np.arange(len(self._accumulated_precursors), dtype=int)

        self.library = SpecLibFlat()
        self.library._precursor_df = self._accumulated_precursors
        self.library._fragment_df = self._accumulated_fragments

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
        context_map: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.root_dir = root_dir
        files = resolve_hdf_paths(root_dir, limit=limit_loaded_files)
        self._init_contexts(context_map, files)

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
            "sequence_coverage",
            "spec_idx",
        ]

        # Add context_idx to columns if context map is provided.
        # For SpectraDataset, LibLoader will inject this column into the dataframe
        # so we should include it in self._columns so it gets extracted.
        if context_map and "context_idx" not in self._columns:
            self._columns.append("context_idx")

        self._init_contexts(context_map, files)

        file_context_map = self.file_path_to_context_idx if context_map else None

        lib_loader = LibLoader(
            files,
            limit_loaded_files=None,
            precursor_columns=self._columns,
            min_sequence_coverage=min_sequence_coverage,
            file_context_map=file_context_map,
        )
        self.speclib_flat = lib_loader.get_library()
        self._validate_columns(self.speclib_flat.precursor_df.columns)
        self._n_peaks = n_peaks
        self._min_mz = min_mz
        self._max_mz = max_mz
        self._min_intensity = min_intensity
        self._remove_precursor_tol = remove_precursor_tol
        logger.trace(f"SpectraDataset initialized with {len(self)} items")
        self._is_preprocessed = is_preprocessed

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
            return super()._get_single_item(self.speclib_flat, idx, self._columns)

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
    _columns : list[str]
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
        context_map: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self._files = resolve_hdf_paths(root_dir, limit=limit_loaded_files)
        self._init_contexts(context_map, self._files)

        # Build precursor / fragment columns via shared config helper
        self._columns = _COLUMN_CONFIG.build_precursor_columns(
            precursor_columns,
            include_sequence_coverage=min_sequence_coverage > 0,
        )
        if context_map and "context_idx" not in self._columns:
            self._columns.append("context_idx")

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

        file_context_map = getattr(self, "file_path_to_context_idx", None)

        for file_batch in batched(file_list, self._num_files_in_batch):
            precursor_df, fragment_df = load_speclibs(
                file_batch,
                self._columns,
                self._fragment_columns,
                min_sequence_coverage=self._min_sequence_coverage,
                file_context_map=file_context_map,
            )
            precursor_df = self._select_precursors(precursor_df)
            precursor_df, fragment_df = remove_unused_fragments(
                precursor_df,
                (fragment_df,),
                frag_start_col="flat_frag_start_idx",
                frag_stop_col="flat_frag_stop_idx",
            )

            speclib = SpecLibFlat()
            speclib._precursor_df = precursor_df
            speclib._fragment_df = fragment_df[0]
            # Validate that the requested precursor columns are present in the current shard
            self._validate_columns(speclib.precursor_df.columns)
            shuffled_idx = np.arange(precursor_df.shape[0])
            epoch_rng.shuffle(shuffled_idx)
            if overall_workers == 1:
                for idx in shuffled_idx:
                    item = super()._get_single_item(speclib, idx, self._columns)
                    if item is not None:
                        yield item
            else:
                for idx in itertools.islice(shuffled_idx, overall_worker_id, None, overall_workers):
                    item = super()._get_single_item(speclib, idx, self._columns)
                    if item is not None:
                        yield item

    def _select_precursors(self, precursor_df: pd.DataFrame) -> pd.DataFrame:
        """Override point for precursor-level filtering logic.

        Subclasses can implement custom filtration (e.g. PIF, activation).
        The default implementation returns *precursor_df* unchanged.
        """
        return precursor_df

    def __len__(self) -> int:
        total_precursor_rows, _total_fragment_rows = calculate_total_rows(self._files)
        world_size = get_world_size() if is_initialized() else 1
        return total_precursor_rows // world_size
