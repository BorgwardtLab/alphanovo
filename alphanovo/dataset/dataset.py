from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from alphabase.constants.atom import MASS_PROTON
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from torch.utils.data import Dataset

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.context_lookup import ContextLookup
from alphanovo.dataset.peak_features import compute_peak_features
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.spectra_utils import (
    apply_peak_selection,
    available_precursor_columns,
    load_speclibs,
    resolve_hdf_paths,
    select_peak_indices,
)
from alphanovo.dataset.transforms import SpectrumTransform, get_worker_rng
from alphanovo.errors import IsolationWindowMissing
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.converters.labels import LABEL_COLUMNS
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_completeness


def decoder_position_count(alphabet: Alphabet, sequence: str, mods: str, mod_sites: str) -> int:
    """Return decoder positions needed by one annotated peptide.

    The encoded peptide contributes ``E`` tokens, ``BatchConverter`` adds
    ``<cls>`` and ``<eos>``, and the decoder prepends one precursor position.
    A peptide fits a model with ``max_length`` when ``E + 3 <= max_length + 2``
    (equivalently, the collated target has at most ``max_length + 1`` tokens).
    """
    return alphabet.encoded_length(sequence, mods, mod_sites) + 3


class BaseSpectraDataset(Dataset):
    """Common behaviour for all spectra dataset variants."""

    def __init__(self) -> None:
        super().__init__()
        self._context_lookup: ContextLookup | None = None
        self._augmentation: SpectrumTransform | None = None
        self._precursor_mz_noise_ppm: float = 0.0
        self._enable_peak_features: bool = False

    def _validate_columns(self, available_columns: list[str]) -> None:
        missing_columns = set(self._columns) - set(available_columns)
        if missing_columns:
            raise ValueError(f"Columns {missing_columns} not found in precursor data")

    def _append_isolation_window_columns(self, available: set[str], *, where: str) -> None:
        """Append iso-window columns when requested, raising if the source has none or a partial subset.

        Only the column-schema contract is enforced here; per-spectrum window
        completeness is validated later at collate time.
        """
        if not self._load_isolation_windows:
            return
        if not validate_isolation_window_completeness(available, where=where, strict=True):
            raise IsolationWindowMissing(
                f"Isolation-window loading was requested but {where} has none of "
                f"{list(ISOLATION_WINDOW_COLUMNS)}. Provide isolation windows or use precursor_match_mode='ppm'."
            )
        self._columns = list(dict.fromkeys([*self._columns, *ISOLATION_WINDOW_COLUMNS]))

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

    def _build_item(
        self,
        row: Any,
        mzs: np.ndarray,
        intensities: np.ndarray,
        peak_fields: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Build one dataset item."""
        if peak_fields is None:
            peak_fields = {}

        if self._augmentation is not None:
            mzs, intensities, peak_fields = self._augmentation(mzs, intensities, peak_fields)

        item = {col: self._normalize_value(row[col]) for col in self._columns}
        item["mzs"] = mzs
        item["intensities"] = intensities
        item.update(peak_fields)
        model_precursor_mz = np.float32(item[ColumnConfig.precursor_mz_observed_col])
        item["model_precursor_mz"] = model_precursor_mz

        if self._precursor_mz_noise_ppm > 0.0:
            rng = get_worker_rng()
            precursor_mz = float(item["model_precursor_mz"])
            sigma_abs = precursor_mz * (self._precursor_mz_noise_ppm * 1e-6)
            noisy = precursor_mz + rng.normal(loc=0.0, scale=sigma_abs)
            item["model_precursor_mz"] = np.float32(max(noisy, np.finfo(np.float32).tiny))

        if self._enable_peak_features:
            item["peak_features"] = compute_peak_features(mzs, intensities)
        item["context"] = self._lookup_context(item)
        return item

    def _reported_precursor_mz(self, row: pd.Series | dict[str, Any]) -> float:
        """Read the acquisition-reported precursor before peak filtering or training noise."""
        mz = row[ColumnConfig.precursor_mz_observed_col]
        if mz is None or not np.isfinite(mz) or mz <= 0:
            source = row.get("source_file", self.root_dir)
            raise ValueError(
                f"{source}, spectrum {row['spec_idx']}: expected a finite positive precursor m/z, got {mz}."
            )
        return float(mz)

    def _preprocess_if_needed(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        charge: int,
        peak_fields: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Apply spectrum preprocessing when needed."""
        if peak_fields is None:
            peak_fields = {}
        if self._is_preprocessed:
            return mzs, intensities, peak_fields
        idx = select_peak_indices(mzs, intensities, precursor_mz, charge, self._preprocessing)
        return apply_peak_selection(mzs, intensities, idx, peak_fields)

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
            logger.warning(f"Context not found for: {project}/{partition}/{raw_name}")
            return np.zeros(self._context_lookup.context_dim, dtype=np.float32)
        return context


class InMemoryDataset(BaseSpectraDataset):
    """
    A PyTorch Dataset for handling spectral data from mass spectrometry experiments.

    This dataset loads and merges spectral library files, providing access to precursor
    and fragment data for peptide spectra. A spectrum is identified by
    ``(source_file, spec_idx)``: ``spec_idx`` is the index the converter stored, which
    repeats across files, and ``source_file`` is read from the file or, when a file lacks the
    column, set to its name. Items emit their row position as ``spec_idx`` so that
    predictions over several files stay distinguishable; ``spectrum_identity`` maps the
    positions back.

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
    skip_unavailable_charge : bool
        Skip spectra with missing or zero charge while preserving stored spectrum
        identities, fragment offsets and retention-time normalization.
    include_labels : bool
        Load peptide annotations and apply label-based filters. Disable for
        prediction so supplied labels cannot restrict the input spectra.

    Attributes
    ----------
    root_dir : str
        Path to the directory containing spectral library files.
    speclib_flat : SpecLibFlat
        Merged spectral library data.
    _columns : list[str]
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
        enable_peak_features: bool = False,
        load_isolation_windows: bool = False,
        alphabet: Alphabet | None = None,
        max_length: int | None = None,
        skip_unavailable_charge: bool = False,
        include_labels: bool = True,
    ) -> None:
        super().__init__()
        if not include_labels:
            min_sequence_coverage = 0.0
        self.root_dir = root_dir
        self._augmentation = augmentation
        self._precursor_mz_noise_ppm = precursor_mz_noise_ppm
        self._enable_peak_features = enable_peak_features
        self._load_isolation_windows = load_isolation_windows

        self._context_lookup = ContextLookup(context_path, context_dim=context_dim) if context_path else None

        files = resolve_hdf_paths(root_dir, limit=limit_loaded_files)
        if not files:
            raise FileNotFoundError(
                f"No HDF speclibs at {root_dir}; read an Arrow shard directory with data.dataset_type=streaming, "
                "and at inference also inference.sort_by_precursor_mass=false."
            )
        schemas = {path: available_precursor_columns(path) for path in files}
        for path, schema in schemas.items():
            ColumnConfig.require_precursor_mz_observed(schema, source=path)
        self._columns = ColumnConfig.build_precursor_columns(
            columns,
            include_sequence_coverage=min_sequence_coverage > 0,
            include_context_metadata=context_path is not None,
        )
        if not include_labels:
            self._columns = [column for column in self._columns if column not in LABEL_COLUMNS]

        self._append_isolation_window_columns(schemas[files[0]], where=files[0])
        self._columns = list(dict.fromkeys([*self._columns, ColumnConfig.precursor_mz_observed_col, "source_file"]))
        fragment_columns = ColumnConfig.build_fragment_columns()
        accumulated_precursors, accumulated_fragments = load_speclibs(
            files,
            self._columns,
            fragment_columns,
            min_sequence_coverage=min_sequence_coverage,
        )
        self.speclib_flat = SpecLibFlat()
        self._validate_columns(accumulated_precursors.columns)
        self._set_precursors(accumulated_precursors)
        self.speclib_flat._fragment_df = accumulated_fragments
        self._fragment_mzs = accumulated_fragments["mz"].to_numpy()
        self._fragment_intensities = accumulated_fragments["intensity"].to_numpy()

        if skip_unavailable_charge:
            self._filter_unavailable_charge()
        if include_labels and alphabet is not None and max_length is not None:
            self._filter_by_max_length(alphabet, max_length)
        self._preprocessing = preprocessing
        logger.trace(f"InMemoryDataset initialized with {len(self)} items")
        self._is_preprocessed = is_preprocessed

    def _set_precursors(self, precursors: pd.DataFrame) -> None:
        self.speclib_flat._precursor_df = precursors
        self._precursor_columns = {column: precursors[column].to_numpy() for column in self._columns}

    def _filter_unavailable_charge(self) -> None:
        precursors = self.speclib_flat.precursor_df
        charge_unavailable = precursors["charge"].isna() | precursors["charge"].eq(0)
        spectrum_count_skipped = int(charge_unavailable.sum())
        if spectrum_count_skipped:
            logger.warning(
                "Skipped {}/{} spectra with missing or zero precursor charge from {}.",
                spectrum_count_skipped,
                len(precursors),
                self.root_dir,
            )
            self._set_precursors(precursors.loc[~charge_unavailable].reset_index(drop=True))

    def _filter_by_max_length(self, alphabet: Alphabet, max_length: int) -> None:
        """Drop peptides that exceed the decoder/collator position budget."""
        df = self.speclib_flat.precursor_df
        budget = max_length + 2
        positions = [
            decoder_position_count(
                alphabet,
                self._normalize_value(sequence),
                self._normalize_value(mods),
                self._normalize_value(mod_sites),
            )
            for sequence, mods, mod_sites in zip(df["sequence"], df["mods"], df["mod_sites"], strict=True)
        ]
        keep = np.asarray(positions) <= budget
        dropped = int((~keep).sum())
        if dropped:
            logger.info(
                f"Filtered {dropped}/{len(df)} peptides exceeding max_length={max_length} "
                f"(more than {budget} decoder positions)."
            )
            self._set_precursors(df[keep].reset_index(drop=True))

    def __len__(self) -> int:
        return len(self.speclib_flat.precursor_df)

    def prediction_order(self, group_size: int) -> np.ndarray:
        """Order spectra by the neutral precursor mass fed to the model, then by peak count within groups.

        The spectra in increasing mass are split into consecutive groups of ``group_size``, and each group is
        ordered by its number of stored peaks. A batch taken in this order holds spectra of similar mass, whose
        peptides end at similar decoding steps, and of similar peak count, so that it carries little padding.

        Parameters
        ----------
        group_size : int
            Spectra per group of similar mass.

        Returns
        -------
        np.ndarray
            Original row positions, with ties kept in input order.
        """
        # The collator converts the float32 model m/z to float64 before charge conversion.
        mz = self._precursor_columns[ColumnConfig.precursor_mz_observed_col].astype(np.float32).astype(np.float64)
        neutral_mass = (mz - MASS_PROTON) * self._precursor_columns["charge"]
        by_mass = np.argsort(neutral_mass.astype(np.float32), kind="stable")
        peaks = self._precursor_columns["flat_frag_stop_idx"] - self._precursor_columns["flat_frag_start_idx"]
        # lexsort is stable and sorts by the last key first: the group, then the peak count within it.
        return by_mass[np.lexsort((peaks[by_mass], np.arange(len(by_mass)) // group_size))]

    def spectrum_identity(self, rows: np.ndarray) -> pd.DataFrame:
        """Return ``source_file`` and the stored ``spec_idx`` of dataset rows.

        Parameters
        ----------
        rows : np.ndarray
            Row positions, as items emit them in ``spec_idx``.

        Returns
        -------
        pd.DataFrame
            ``source_file`` and ``spec_idx`` per row, in the order of ``rows``.

        Raises
        ------
        ValueError
            If ``(source_file, spec_idx)`` repeats among the loaded spectra, because a
            prediction could then not be attributed to one spectrum.
        """
        return self._spectrum_identities.iloc[rows].reset_index(drop=True)

    @cached_property
    def _spectrum_identities(self) -> pd.DataFrame:
        """Identity of every loaded spectrum, checked for repeats on first use only.

        Training needs no identity, so files that repeat ``spec_idx`` still load.
        """
        identity = self.speclib_flat.precursor_df[["source_file", "spec_idx"]]
        duplicated = identity.duplicated()
        if duplicated.any():
            examples = identity[duplicated].head(3).to_dict("records")
            raise ValueError(
                f"{int(duplicated.sum())} spectra repeat their (source_file, spec_idx) identity, e.g. {examples}."
            )
        return identity

    def __getitem__(self, index: int) -> dict[str, Any]:
        """
        Get a single item from the dataset.

        Parameters
        ----------
        index : int
            Index of the item to retrieve.

        Returns
        -------
        dict[str, Any]
            Dictionary containing the requested data, with ``spec_idx`` set to ``index``.
        """
        precursor = {column: values[index] for column, values in self._precursor_columns.items()}
        start = precursor["flat_frag_start_idx"]
        stop = precursor["flat_frag_stop_idx"]
        mzs, intensities, peak_fields = self._preprocess_if_needed(
            self._fragment_mzs[start:stop],
            self._fragment_intensities[start:stop],
            self._reported_precursor_mz(precursor),
            precursor["charge"],
        )

        item = self._build_item(precursor, mzs, intensities, peak_fields)
        item["spec_idx"] = index
        return item
