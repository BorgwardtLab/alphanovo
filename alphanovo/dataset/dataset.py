from typing import TYPE_CHECKING, Any

import numpy as np
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from torch.utils.data import Dataset

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.peak_features import compute_peak_features
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.spectra_utils import get_spectrum_data, load_speclibs, preprocess_spectrum, resolve_hdf_paths
from alphanovo.dataset.transforms import SpectrumTransform
from alphanovo.utils.io import get_worker_rng

if TYPE_CHECKING:
    from alphanovo.tokenizers import Alphabet


def decoder_position_count(alphabet: "Alphabet", sequence: str, mods: str, mod_sites: str) -> int:
    """Number of decoder positions a peptide consumes.

    Mirrors the collate/decoder bookkeeping exactly: the ``BatchConverter`` wraps the
    encoded peptide in ``<cls>``/``<eos>`` (``+2``) and the decoder prepends one precursor
    token (``+1``). A peptide encoding to ``E`` tokens therefore occupies ``E + 3`` slots in
    the decoder's positional embedding, which provides ``max_length + 2`` slots.

    Parameters
    ----------
    alphabet : Alphabet
        Tokenizer used to encode the peptide (terminal modifications add tokens, so the
        encoded length is not always the residue count).
    sequence : str
        Bare amino-acid sequence.
    mods : str
        Modification string in alphabase format.
    mod_sites : str
        Modification site string in alphabase format.

    Returns
    -------
    int
        The number of decoder positions the peptide occupies.
    """
    return len(alphabet.encode(sequence, mods, mod_sites)) + 3


class BaseSpectraDataset(Dataset):
    """Common behaviour for all spectra dataset variants."""

    def __init__(self) -> None:
        super().__init__()
        self._context_lookup: ContextLookup | None = None
        self._augmentation: SpectrumTransform | None = None
        self._precursor_mz_noise_ppm: float = 0.0

    def _validate_columns(self, available_columns: list[str]) -> None:
        missing_columns = set(self._columns) - set(available_columns)
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    @staticmethod
    def _normalize_value(value: Any) -> Any:
        """Normalize string-like scalar values."""
        if isinstance(value, np.bytes_):
            return value.tobytes().decode()
        if isinstance(value, bytes):
            return value.decode()
        if isinstance(value, np.str_):
            return str(value)
        return value

    def _build_item(self, row: Any, mzs: np.ndarray, intensities: np.ndarray) -> dict[str, Any]:
        """Build one dataset item."""
        if self._augmentation is not None:
            mzs, intensities = self._augmentation(mzs, intensities)

        item = {col: self._normalize_value(row[col]) for col in self._columns}
        item["mzs"] = mzs
        item["intensities"] = intensities

        if self._precursor_mz_noise_ppm > 0.0:
            rng = get_worker_rng()
            precursor_mz = float(item["precursor_mz"])
            sigma_abs = precursor_mz * (self._precursor_mz_noise_ppm * 1e-6)
            noisy = precursor_mz + rng.normal(loc=0.0, scale=sigma_abs)
            item["precursor_mz"] = np.float32(max(noisy, np.finfo(np.float32).tiny))

        item["peak_features"] = compute_peak_features(mzs, intensities)
        item["context"] = self._lookup_context(item)
        return item

    def _preprocess_if_needed(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        charge: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply spectrum preprocessing when needed."""
        if self._is_preprocessed:
            return mzs, intensities
        return preprocess_spectrum(
            mzs,
            intensities,
            precursor_mz,
            charge,
            preprocessing=self._preprocessing,
        )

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


class InMemoryDataset(BaseSpectraDataset):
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
    preprocessing : PreprocessingConfig, optional
        Shared preprocessing parameters used before collation.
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
        preprocessing: PreprocessingConfig = PreprocessingConfig(),
        context_path: str | None = None,
        context_dim: int = 16,
        *,
        is_preprocessed: bool = False,
        min_sequence_coverage: float = 0.0,
        augmentation: SpectrumTransform | None = None,
        precursor_mz_noise_ppm: float = 0.0,
        alphabet: "Alphabet | None" = None,
        max_length: int | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = root_dir
        self._augmentation = augmentation
        self._precursor_mz_noise_ppm = precursor_mz_noise_ppm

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
        if alphabet is not None and max_length is not None:
            self._filter_by_max_length(alphabet, max_length)
        self._preprocessing = preprocessing
        logger.trace(f"InMemoryDataset initialized with {len(self)} items")
        self._is_preprocessed = is_preprocessed

    def _filter_by_max_length(self, alphabet: "Alphabet", max_length: int) -> None:
        """Drop peptides that do not fit the decoder's positional embedding.

        Peptides consuming more than ``max_length + 2`` decoder positions (see
        :func:`decoder_position_count`) would index past the positional embedding and crash
        the model, so they are removed from the in-memory precursor table.
        """
        df = self.speclib_flat.precursor_df
        budget = max_length + 2
        keep = df.apply(
            lambda r: (
                decoder_position_count(
                    alphabet,
                    self._normalize_value(r["sequence"]),
                    self._normalize_value(r["mods"]),
                    self._normalize_value(r["mod_sites"]),
                )
                <= budget
            ),
            axis=1,
        )
        dropped = int((~keep).sum())
        if dropped:
            logger.info(
                f"Filtered {dropped}/{len(df)} peptides exceeding max_length={max_length} "
                f"(more than {budget} decoder positions)."
            )
            self.speclib_flat._precursor_df = df[keep].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.speclib_flat.precursor_df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Get a single item from the dataset.

        Parameters
        ----------
        idx : int
            Index of the item to retrieve.

        Returns
        -------
        dict[str, Any]
            Dictionary containing the requested data.
        """
        precursor = self.speclib_flat.precursor_df.iloc[idx]

        start = precursor["flat_frag_start_idx"]
        stop = precursor["flat_frag_stop_idx"]

        mzs, intensities = get_spectrum_data(self.speclib_flat.fragment_df, start, stop)
        mzs, intensities = self._preprocess_if_needed(
            mzs,
            intensities,
            precursor["precursor_mz"],
            precursor["charge"],
        )

        return self._build_item(precursor, mzs, intensities)
