import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from torch.utils.data import Dataset

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.spectra_utils import (
    get_spectrum_data,
    load_speclibs,
    preprocess_spectrum,
    resolve_hdf_paths,
)

warnings.filterwarnings("ignore")


class BaseSpectraDataset(Dataset):
    """Common behaviour for all spectra dataset variants."""

    _context_lookup: ContextLookup | None = None

    def _validate_columns(self, available_columns: list[str]) -> None:
        missing_columns = set(self._columns) - set(available_columns)
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    def _lookup_context(self, item: dict[str, Any]) -> np.ndarray | None:
        """Look up context vector for an item using metadata columns.

        Parameters
        ----------
        item : dict
            Item dictionary containing metadata columns.

        Returns
        -------
        np.ndarray | None
            Context vector or None if no context lookup is configured.
            Returns zeros if context key is not found (rare, ~3% of data).
        """
        if self._context_lookup is None:
            return None

        project = item.get("metadata_project_name", "")
        partition = item.get("metadata_partition_name", "")
        raw_name = item.get("metadata_raw_name", "")

        context = self._context_lookup.get_context(project, partition, raw_name)
        if context is None:
            # TODO: add data
            logger.warning(f"Context not found for: {project}/{partition}/{raw_name}")
            return np.zeros(self._context_lookup.context_dim, dtype=np.float32)
        return context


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
    context_path : str | None, optional
        Path to JSON file containing instrument context vectors. If provided,
        context vectors will be looked up and included in each item.
    context_dim : int, optional
        Dimension of the context vectors stored in the JSON file.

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
        context_path: str | None = None,
        context_dim: int = 16,
        *,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
    ) -> None:
        self.root_dir = root_dir

        # Initialize context lookup if path provided
        self._context_lookup = ContextLookup(context_path, context_dim=context_dim) if context_path else None

        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
        )

        files = resolve_hdf_paths(root_dir, limit=limit_loaded_files)
        fragment_columns = ColumnConfig.build_fragment_columns()
        accumulated_precursors, accumulated_fragments = load_speclibs(
            files,
            self._columns,
            fragment_columns,
            min_sequence_coverage=min_sequence_coverage,
        )
        spec_col = accumulated_precursors["spec_idx"]
        if (spec_col == 0).all():
            accumulated_precursors["spec_idx"] = np.arange(len(accumulated_precursors), dtype=int)
        self.speclib_flat = SpecLibFlat()
        self.speclib_flat._precursor_df = accumulated_precursors
        self.speclib_flat._fragment_df = accumulated_fragments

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

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        """
        Get a single item from the dataset.

        Parameters
        ----------
        idx : int
            Index of the item to retrieve.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the requested data.
        """
        precursor = self.speclib_flat.precursor_df.iloc[idx]

        start = precursor["flat_frag_start_idx"]
        stop = precursor["flat_frag_stop_idx"]

        mzs, intensities = get_spectrum_data(self.speclib_flat.fragment_df, start, stop)

        if not self._is_preprocessed:
            mzs, intensities = preprocess_spectrum(
                mzs,
                intensities,
                precursor["precursor_mz"],
                precursor["charge"],
                min_mz=self._min_mz,
                max_mz=self._max_mz,
                min_intensity=self._min_intensity,
                remove_precursor_tol=self._remove_precursor_tol,
                n_peaks=self._n_peaks,
            )

        item = {col: v.decode() if isinstance(v := precursor[col], bytes) else v for col in self._columns}
        item["mzs"] = mzs
        item["intensities"] = intensities
        item["context"] = self._lookup_context(item)

        return item
