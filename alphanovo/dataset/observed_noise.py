"""Transplant observed noise from donor spectra onto labeled target backbones.

A synthetic PSM keeps its target's annotated peaks and rebuilds the noise around them. Noise comes
from up to three sources: the target's own unlabeled peaks, kept at a configurable rate; other
spectra of the same modified peptide; spectra of a different peptide.

Same peptide donors are matched on charge, activation, NCE and precursor m/z, excluding the target
itself. Different peptide donors come through four fallbacks: same raw file, any raw file in the
project, same project with looser NCE, then any project. Charge, activation and precursor m/z hold
throughout. Every fallback widens the RT window first.

The pool is then cleaned. Peaks too close to a labeled m/z are dropped, since they would mark a
real fragment position as unannotated. Near duplicates are merged. The pool is downsampled to a
lognormal-scaled multiple of the target's unlabeled count. That keeps density realistic and varies
it between copies. Intensities are rescaled to the target's original noise sum, so donors supply
only the shape.

Labeled peaks are untouched here; ``build_peptdeep_backbone_parallel.py`` replaces them. This
module is driven by ``build_observed_noise_dataset.py``; see ``docs/dataset_pipeline.md``.
"""

import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pyarrow as pa
from alphabase.peptide.fragment import UNANNOTATED_TYPE
from pyarrow import ipc

FRAGMENT_FIELD_COLUMNS = ("fragment_types", "fragment_charges", "fragment_numbers")
DONOR_PEAK_COLUMNS = ("mzs", "intensities", *FRAGMENT_FIELD_COLUMNS)
NOISE_SOURCE_SELF = 0
NOISE_SOURCE_SAME_PEPTIDE = 1
NOISE_SOURCE_CONTEXT = 2
NOISE_SOURCE_NAMES = {
    NOISE_SOURCE_SELF: "self",
    NOISE_SOURCE_SAME_PEPTIDE: "same_peptide",
    NOISE_SOURCE_CONTEXT: "context",
}
NOISE_AUDIT_COLUMNS = (
    "observed_noise_match_level",
    "observed_noise_donor_raw_name",
    "observed_noise_donor_spec_idx",
    "observed_noise_donor_mod_seq_hash",
    "observed_noise_rt_norm_delta",
    "observed_noise_nce_delta",
    "observed_noise_precursor_mz_delta",
    "observed_noise_copy",
    "observed_noise_same_peptide_match_level",
    "observed_noise_same_peptide_donor_raw_name",
    "observed_noise_same_peptide_donor_spec_idx",
    "observed_noise_same_peptide_donor_mod_seq_hash",
    "observed_noise_same_peptide_match_levels",
    "observed_noise_same_peptide_donor_count",
    "observed_noise_context_match_levels",
    "observed_noise_context_donor_count",
    "observed_noise_original_unlabeled_count",
    "observed_noise_desired_unlabeled_count",
    "observed_noise_final_unlabeled_count",
    "observed_noise_count_scale",
    "observed_noise_shortfall",
    "observed_noise_self_kept_count",
    "observed_noise_same_peptide_kept_count",
    "observed_noise_context_kept_count",
    "observed_noise_context_attempts",
)


@dataclass(frozen=True)
class ObservedNoiseMatchConfig:
    """Configuration for observed-noise donor matching.

    Parameters
    ----------
    rt_windows : tuple[float, ...]
        Retention-time windows in normalized RT units, tried in order.
    nce_tolerance : float
        Absolute NCE tolerance for close-NCE fallback stages.
    precursor_mz_tolerance : float
        Absolute precursor m/z tolerance for donor spectra.
    conflict_tolerance_da : float
        Donor-noise peaks closer than this to target labeled peaks are removed.
    self_unlabeled_keep_prob : float
        Bernoulli keep probability for the target PSM's own unlabeled peaks.
    same_peptide_unlabeled_keep_prob : float
        Bernoulli keep probability for same-peptide donor unlabeled peaks.
    context_unlabeled_keep_prob : float
        Bernoulli keep probability for context donor unlabeled peaks.
    unlabeled_count_scale_sigma : float
        Sigma for clipped log-normal count scaling centered at one.
    unlabeled_count_scale_min : float
        Lower clip for unlabeled count scaling.
    unlabeled_count_scale_max : float
        Upper clip for unlabeled count scaling.
    min_unlabeled_peaks : int
        Minimum desired unlabeled peak count when the target has unlabeled peaks.
    max_unlabeled_peaks : int
        Maximum desired unlabeled peak count.
    noise_dedup_tolerance_da : float
        Tolerance for merging near-duplicate noise peaks across sources.
    noise_sampling_temperature : float
        Temperature exponent for intensity-weighted downsampling.
    max_same_peptide_donor_attempts : int
        Maximum same-peptide donor candidates to try per synthetic copy.
    max_context_donor_attempts : int
        Maximum context donor candidates to try per synthetic copy.
    """

    rt_windows: tuple[float, ...] = (0.01, 0.025, 0.05)
    nce_tolerance: float = 2.0
    precursor_mz_tolerance: float = 100.0
    conflict_tolerance_da: float = 0.05
    self_unlabeled_keep_prob: float = 0.0
    same_peptide_unlabeled_keep_prob: float = 1.0
    context_unlabeled_keep_prob: float = 1.0
    unlabeled_count_scale_sigma: float = 0.25
    unlabeled_count_scale_min: float = 0.6
    unlabeled_count_scale_max: float = 1.6
    min_unlabeled_peaks: int = 10
    max_unlabeled_peaks: int = 600
    noise_dedup_tolerance_da: float = 0.05
    noise_sampling_temperature: float = 0.5
    max_same_peptide_donor_attempts: int = 8
    max_context_donor_attempts: int = 32

    def __post_init__(self) -> None:  # noqa: C901, PLR0912
        if not self.rt_windows:
            raise ValueError("rt_windows must contain at least one value.")
        if any(window <= 0.0 for window in self.rt_windows):
            raise ValueError(f"rt_windows must be positive, got {self.rt_windows}.")
        if self.nce_tolerance < 0.0:
            raise ValueError(f"nce_tolerance must be >= 0, got {self.nce_tolerance}.")
        if self.precursor_mz_tolerance < 0.0:
            raise ValueError(f"precursor_mz_tolerance must be >= 0, got {self.precursor_mz_tolerance}.")
        if self.conflict_tolerance_da < 0.0:
            raise ValueError(f"conflict_tolerance_da must be >= 0, got {self.conflict_tolerance_da}.")
        for name, value in (
            ("self_unlabeled_keep_prob", self.self_unlabeled_keep_prob),
            ("same_peptide_unlabeled_keep_prob", self.same_peptide_unlabeled_keep_prob),
            ("context_unlabeled_keep_prob", self.context_unlabeled_keep_prob),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}.")
        if self.unlabeled_count_scale_sigma < 0.0:
            raise ValueError(f"unlabeled_count_scale_sigma must be >= 0, got {self.unlabeled_count_scale_sigma}.")
        if self.unlabeled_count_scale_min <= 0.0:
            raise ValueError(f"unlabeled_count_scale_min must be > 0, got {self.unlabeled_count_scale_min}.")
        if self.unlabeled_count_scale_max < self.unlabeled_count_scale_min:
            raise ValueError(
                "unlabeled_count_scale_max must be >= unlabeled_count_scale_min, "
                f"got {self.unlabeled_count_scale_max} and {self.unlabeled_count_scale_min}."
            )
        if self.min_unlabeled_peaks < 0:
            raise ValueError(f"min_unlabeled_peaks must be >= 0, got {self.min_unlabeled_peaks}.")
        if self.max_unlabeled_peaks < self.min_unlabeled_peaks:
            raise ValueError(
                "max_unlabeled_peaks must be >= min_unlabeled_peaks, "
                f"got {self.max_unlabeled_peaks} and {self.min_unlabeled_peaks}."
            )
        if self.noise_dedup_tolerance_da < 0.0:
            raise ValueError(f"noise_dedup_tolerance_da must be >= 0, got {self.noise_dedup_tolerance_da}.")
        if self.noise_sampling_temperature < 0.0:
            raise ValueError(f"noise_sampling_temperature must be >= 0, got {self.noise_sampling_temperature}.")
        if self.max_same_peptide_donor_attempts < 0:
            raise ValueError(
                f"max_same_peptide_donor_attempts must be >= 0, got {self.max_same_peptide_donor_attempts}."
            )
        if self.max_context_donor_attempts < 1:
            raise ValueError(f"max_context_donor_attempts must be >= 1, got {self.max_context_donor_attempts}.")


@dataclass(frozen=True)
class SpectrumMetadata:
    """Metadata used for donor matching."""

    mod_seq_hash: int
    charge: int
    nce: float
    nce_bin: int
    rt_norm: float
    precursor_mz: float
    activation_code: int
    project_code: int
    raw_code: int
    spec_idx: int


@dataclass(frozen=True)
class DonorMatch:
    """Selected donor row and matching diagnostics."""

    index_position: int
    match_level: str
    rt_norm_delta: float
    nce_delta: float
    precursor_mz_delta: float


@dataclass(frozen=True)
class AugmentedSpectrum:
    """Composed spectrum arrays plus donor diagnostics."""

    mzs: np.ndarray
    intensities: np.ndarray
    fragment_types: np.ndarray
    fragment_charges: np.ndarray
    fragment_numbers: np.ndarray
    source_counts: dict[str, int]
    original_unlabeled_count: int
    desired_unlabeled_count: int
    count_scale: float


@dataclass(frozen=True)
class NoisePool:
    """Unlabeled peak candidates with source labels."""

    mzs: np.ndarray
    intensities: np.ndarray
    sources: np.ndarray

    @property
    def size(self) -> int:
        """Return the number of noise peaks."""
        return int(self.mzs.size)


@dataclass(frozen=True)
class _CandidateGroup:
    positions: np.ndarray
    rt_norms: np.ndarray


@dataclass(frozen=True)
class _MatchStage:
    name: str
    group_name: str
    key: tuple[int, ...]
    close_nce: bool


class _StringInterner:
    def __init__(self) -> None:
        self._values: list[str] = []
        self._codes: dict[str, int] = {}

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(self._values)

    def code(self, value: Any) -> int:
        text = "" if value is None else str(value)
        code = self._codes.get(text)
        if code is not None:
            return code
        code = len(self._values)
        self._codes[text] = code
        self._values.append(text)
        return code


class ArrowShardCache:
    """Small LRU cache for Arrow IPC shard tables."""

    def __init__(self, shard_paths: list[Path], *, max_tables: int = 4) -> None:
        if max_tables < 1:
            raise ValueError(f"max_tables must be >= 1, got {max_tables}.")
        self._shard_paths = shard_paths
        self._max_tables = max_tables
        self._tables: OrderedDict[int, pa.Table] = OrderedDict()
        self._lock = threading.Lock()

    def get_row(self, shard_id: int, row_offset: int) -> dict[str, Any]:
        """Return a row dictionary from a cached shard table."""
        table = self._get_table(shard_id)
        if row_offset < 0 or row_offset >= table.num_rows:
            raise IndexError(f"row_offset={row_offset} outside shard with {table.num_rows} rows")
        return {name: table.column(name)[row_offset].as_py() for name in table.schema.names}

    def _get_table(self, shard_id: int) -> pa.Table:
        with self._lock:
            table = self._tables.get(shard_id)
            if table is not None:
                self._tables.move_to_end(shard_id)
                return table
            with self._shard_paths[shard_id].open("rb") as handle:
                table = ipc.open_stream(handle).read_all().select(DONOR_PEAK_COLUMNS)
            self._tables[shard_id] = table
            if len(self._tables) > self._max_tables:
                self._tables.popitem(last=False)
            return table


class ObservedNoiseIndex:
    """Metadata index for selecting donor noise spectra."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        shard_paths: list[Path],
        shard_ids: np.ndarray,
        row_offsets: np.ndarray,
        mod_seq_hashes: np.ndarray,
        charges: np.ndarray,
        nces: np.ndarray,
        nce_bins: np.ndarray,
        rt_norms: np.ndarray,
        precursor_mzs: np.ndarray,
        activation_codes: np.ndarray,
        project_codes: np.ndarray,
        raw_codes: np.ndarray,
        spec_indices: np.ndarray,
        activation_values: tuple[str, ...],
        project_values: tuple[str, ...],
        raw_values: tuple[str, ...],
    ) -> None:
        self.shard_paths = shard_paths
        self.shard_ids = shard_ids
        self.row_offsets = row_offsets
        self.mod_seq_hashes = mod_seq_hashes
        self.charges = charges
        self.nces = nces
        self.nce_bins = nce_bins
        self.rt_norms = rt_norms
        self.precursor_mzs = precursor_mzs
        self.activation_codes = activation_codes
        self.project_codes = project_codes
        self.raw_codes = raw_codes
        self.spec_indices = spec_indices
        self.activation_values = activation_values
        self.project_values = project_values
        self.raw_values = raw_values
        self._activation_code_by_value = {value: idx for idx, value in enumerate(activation_values)}
        self._project_code_by_value = {value: idx for idx, value in enumerate(project_values)}
        self._raw_code_by_value = {value: idx for idx, value in enumerate(raw_values)}
        self._groups = self._build_groups()
        self._same_peptide_groups = self._build_same_peptide_groups()

    @classmethod
    def from_arrow_split(
        cls,
        split_dir: Path,
        *,
        max_rows: int | None = None,
        row_filter: Callable[[pa.Table], np.ndarray] | None = None,
    ) -> Self:
        """Build an index from a materialized Arrow split.

        Parameters
        ----------
        split_dir : Path
            Directory containing ``data-*-of-*.arrow`` shards.
        max_rows : int | None
            Optional cap for development and tests.
        row_filter : Callable[[pa.Table], np.ndarray] | None
            Optional table-level boolean mask function. When set, only matching
            rows are indexed, while row offsets still refer to original shard
            positions.

        Returns
        -------
        ObservedNoiseIndex
            Metadata index suitable for donor matching.
        """
        shard_paths = sorted(split_dir.glob("data-*-of-*.arrow"))
        if not shard_paths:
            raise FileNotFoundError(f"No Arrow shards found in {split_dir}")

        activation_interner = _StringInterner()
        project_interner = _StringInterner()
        raw_interner = _StringInterner()
        chunks: dict[str, list[np.ndarray]] = defaultdict(list)
        rows_read = 0

        for shard_id, path in enumerate(shard_paths):
            with path.open("rb") as handle:
                table = ipc.open_stream(handle).read_all()
            row_offsets = np.arange(table.num_rows, dtype=np.uint32)
            if row_filter is not None:
                mask = _validate_row_filter_mask(row_filter(table), table.num_rows)
                row_offsets = row_offsets[mask]
                table = table.filter(pa.array(mask))
            rows_to_take = table.num_rows
            if max_rows is not None:
                rows_to_take = min(rows_to_take, max(max_rows - rows_read, 0))
            if rows_to_take == 0:
                break
            table = table.slice(0, rows_to_take)
            row_offsets = row_offsets[:rows_to_take]

            mod_seq_hashes = _numeric_column(table, "mod_seq_hash", np.uint64)
            nces = _numeric_column(table, "nce", np.float32)
            chunks["shard_ids"].append(np.full(rows_to_take, shard_id, dtype=np.uint32))
            chunks["row_offsets"].append(row_offsets)
            chunks["mod_seq_hashes"].append(mod_seq_hashes)
            chunks["charges"].append(_numeric_column(table, "charge", np.int16))
            chunks["nces"].append(nces)
            chunks["nce_bins"].append(_nce_bins(nces))
            chunks["rt_norms"].append(_numeric_column(table, "rt_norm", np.float32))
            chunks["precursor_mzs"].append(_numeric_column(table, "precursor_mz_observed", np.float32))
            chunks["activation_codes"].append(_string_codes(table, "activation", activation_interner))
            chunks["project_codes"].append(_string_codes(table, "metadata_project_name", project_interner))
            chunks["raw_codes"].append(_string_codes(table, "raw_name", raw_interner))
            chunks["spec_indices"].append(_numeric_column(table, "spec_idx", np.int64))
            rows_read += rows_to_take
            if max_rows is not None and rows_read >= max_rows:
                break

        return cls(
            shard_paths=shard_paths,
            shard_ids=np.concatenate(chunks["shard_ids"]),
            row_offsets=np.concatenate(chunks["row_offsets"]),
            mod_seq_hashes=np.concatenate(chunks["mod_seq_hashes"]),
            charges=np.concatenate(chunks["charges"]),
            nces=np.concatenate(chunks["nces"]),
            nce_bins=np.concatenate(chunks["nce_bins"]),
            rt_norms=np.concatenate(chunks["rt_norms"]),
            precursor_mzs=np.concatenate(chunks["precursor_mzs"]),
            activation_codes=np.concatenate(chunks["activation_codes"]),
            project_codes=np.concatenate(chunks["project_codes"]),
            raw_codes=np.concatenate(chunks["raw_codes"]),
            spec_indices=np.concatenate(chunks["spec_indices"]),
            activation_values=activation_interner.values,
            project_values=project_interner.values,
            raw_values=raw_interner.values,
        )

    def metadata_from_row(self, row: dict[str, Any]) -> SpectrumMetadata:
        """Build matching metadata for a target row."""
        nce = float(row["nce"])
        return SpectrumMetadata(
            mod_seq_hash=int(row["mod_seq_hash"]),
            charge=int(row["charge"]),
            nce=nce,
            nce_bin=_nce_bin(nce),
            rt_norm=float(row["rt_norm"]),
            precursor_mz=float(row["precursor_mz_observed"]),
            activation_code=self._code_for_value("activation", row["activation"]),
            project_code=self._code_for_value("project", row["metadata_project_name"]),
            raw_code=self._code_for_value("raw", row["raw_name"]),
            spec_idx=int(row["spec_idx"]),
        )

    def select_donor(
        self,
        target: SpectrumMetadata,
        rng: np.random.Generator,
        config: ObservedNoiseMatchConfig,
        *,
        excluded_positions: set[int] | None = None,
    ) -> DonorMatch | None:
        """Select one donor matching the configured fallback ladder."""
        excluded_positions = excluded_positions or set()
        stages = self._match_stages(target)
        for stage in stages:
            group = self._groups[stage.group_name].get(stage.key)
            if group is None:
                continue
            for rt_window in config.rt_windows:
                candidate_positions = _positions_within_rt(group, target.rt_norm, rt_window)
                candidate_positions = self._filter_positions(
                    candidate_positions,
                    target,
                    config,
                    close_nce=stage.close_nce,
                    excluded_positions=excluded_positions,
                )
                if candidate_positions.size == 0:
                    continue
                position = int(rng.choice(candidate_positions))
                return DonorMatch(
                    index_position=position,
                    match_level=f"{stage.name}:rt<={rt_window:g}",
                    rt_norm_delta=abs(float(self.rt_norms[position]) - target.rt_norm),
                    nce_delta=abs(float(self.nces[position]) - target.nce),
                    precursor_mz_delta=abs(float(self.precursor_mzs[position]) - target.precursor_mz),
                )
        return None

    def select_same_peptide_donor(
        self,
        target: SpectrumMetadata,
        rng: np.random.Generator,
        config: ObservedNoiseMatchConfig,
        *,
        excluded_positions: set[int] | None = None,
    ) -> DonorMatch | None:
        """Select an acquisition-matched donor for the same modified peptide."""
        excluded_positions = excluded_positions or set()
        positions = self._same_peptide_groups.get(int(target.mod_seq_hash))
        if positions is None:
            return None

        mask = ~((self.raw_codes[positions] == target.raw_code) & (self.spec_indices[positions] == target.spec_idx))
        mask &= self.charges[positions] == target.charge
        mask &= self.activation_codes[positions] == target.activation_code
        mask &= np.abs(self.nces[positions] - target.nce) <= config.nce_tolerance
        mask &= np.abs(self.precursor_mzs[positions] - target.precursor_mz) <= config.precursor_mz_tolerance
        if excluded_positions:
            excluded = np.fromiter(excluded_positions, dtype=np.int64)
            mask &= ~np.isin(positions, excluded)
        candidates = positions[mask]
        if candidates.size == 0:
            return None

        for rt_window in config.rt_windows:
            rt_candidates = candidates[np.abs(self.rt_norms[candidates] - target.rt_norm) <= rt_window]
            if rt_candidates.size == 0:
                continue
            position = int(rng.choice(rt_candidates))
            return DonorMatch(
                index_position=position,
                match_level=f"same_peptide_matched:rt<={rt_window:g}",
                rt_norm_delta=abs(float(self.rt_norms[position]) - target.rt_norm),
                nce_delta=abs(float(self.nces[position]) - target.nce),
                precursor_mz_delta=abs(float(self.precursor_mzs[position]) - target.precursor_mz),
            )
        return None

    def _build_groups(self) -> dict[str, dict[tuple[int, ...], _CandidateGroup]]:
        raw_exact = self._group_by(zip(self.raw_codes, self.charges, self.nce_bins, self.activation_codes, strict=True))
        project_exact = self._group_by(
            zip(self.project_codes, self.charges, self.nce_bins, self.activation_codes, strict=True)
        )
        project_charge_activation = self._group_by(
            zip(self.project_codes, self.charges, self.activation_codes, strict=True)
        )
        activation_charge = self._group_by(zip(self.activation_codes, self.charges, strict=True))
        return {
            "raw_exact": raw_exact,
            "project_exact": project_exact,
            "project_charge_activation": project_charge_activation,
            "activation_charge": activation_charge,
        }

    def _build_same_peptide_groups(self) -> dict[int, np.ndarray]:
        buckets: dict[int, list[int]] = defaultdict(list)
        for position, mod_seq_hash in enumerate(self.mod_seq_hashes):
            buckets[int(mod_seq_hash)].append(position)
        return {key: np.asarray(positions, dtype=np.int64) for key, positions in buckets.items()}

    def _group_by(self, keys: Any) -> dict[tuple[int, ...], _CandidateGroup]:
        buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for position, key in enumerate(keys):
            buckets[tuple(int(value) for value in key)].append(position)

        groups: dict[tuple[int, ...], _CandidateGroup] = {}
        for key, positions in buckets.items():
            position_array = np.asarray(positions, dtype=np.int64)
            order = np.argsort(self.rt_norms[position_array])
            sorted_positions = position_array[order]
            groups[key] = _CandidateGroup(
                positions=sorted_positions,
                rt_norms=self.rt_norms[sorted_positions],
            )
        return groups

    @staticmethod
    def _match_stages(target: SpectrumMetadata) -> tuple[_MatchStage, ...]:
        return (
            _MatchStage(
                "same_raw_exact_nce",
                "raw_exact",
                (target.raw_code, target.charge, target.nce_bin, target.activation_code),
                close_nce=False,
            ),
            _MatchStage(
                "same_project_exact_nce",
                "project_exact",
                (target.project_code, target.charge, target.nce_bin, target.activation_code),
                close_nce=False,
            ),
            _MatchStage(
                "same_project_close_nce",
                "project_charge_activation",
                (target.project_code, target.charge, target.activation_code),
                close_nce=True,
            ),
            _MatchStage(
                "same_activation_close_nce",
                "activation_charge",
                (target.activation_code, target.charge),
                close_nce=True,
            ),
        )

    def _filter_positions(
        self,
        positions: np.ndarray,
        target: SpectrumMetadata,
        config: ObservedNoiseMatchConfig,
        *,
        close_nce: bool,
        excluded_positions: set[int],
    ) -> np.ndarray:
        if positions.size == 0:
            return positions

        mask = self.mod_seq_hashes[positions] != np.uint64(target.mod_seq_hash)
        mask &= ~((self.raw_codes[positions] == target.raw_code) & (self.spec_indices[positions] == target.spec_idx))
        if close_nce:
            mask &= np.abs(self.nces[positions] - target.nce) <= config.nce_tolerance
        else:
            mask &= self.nce_bins[positions] == target.nce_bin
        mask &= np.abs(self.precursor_mzs[positions] - target.precursor_mz) <= config.precursor_mz_tolerance

        if excluded_positions:
            excluded = np.fromiter(excluded_positions, dtype=np.int64)
            mask &= ~np.isin(positions, excluded)

        return positions[mask]

    def _code_for_value(self, name: str, value: Any) -> int:
        code_by_value = {
            "activation": self._activation_code_by_value,
            "project": self._project_code_by_value,
            "raw": self._raw_code_by_value,
        }[name]
        text = "" if value is None else str(value)
        try:
            return code_by_value[text]
        except KeyError as exc:
            raise ValueError(f"Target row has unseen {name} value: {text!r}") from exc


def peak_arrays_from_row(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Extract spectrum and fragment-label arrays from a row dictionary."""
    mzs = np.asarray(row["mzs"], dtype=np.float32)
    intensities = np.asarray(row["intensities"], dtype=np.float32)
    fields = {name: np.asarray(row[name], dtype=np.uint8) for name in FRAGMENT_FIELD_COLUMNS}
    return mzs, intensities, fields


def labeled_peak_mask(fields: dict[str, np.ndarray]) -> np.ndarray:
    """Return a boolean mask for peaks with complete fragment labels."""
    return (
        (fields["fragment_types"] != UNANNOTATED_TYPE)
        & (fields["fragment_charges"] != UNANNOTATED_TYPE)
        & (fields["fragment_numbers"] != UNANNOTATED_TYPE)
    )


def sample_desired_unlabeled_count(
    original_unlabeled_count: int,
    rng: np.random.Generator,
    config: ObservedNoiseMatchConfig,
) -> tuple[int, float]:
    """Sample a clipped-lognormal target count for unlabeled peaks."""
    if original_unlabeled_count <= 0:
        return 0, 1.0
    if config.unlabeled_count_scale_sigma == 0.0:
        scale = 1.0
    else:
        scale = float(np.exp(rng.normal(loc=0.0, scale=config.unlabeled_count_scale_sigma)))
    scale = float(np.clip(scale, config.unlabeled_count_scale_min, config.unlabeled_count_scale_max))
    desired = round(original_unlabeled_count * scale)
    desired = min(max(desired, config.min_unlabeled_peaks), config.max_unlabeled_peaks)
    return desired, scale


def extract_unlabeled_noise_pool(  # noqa: PLR0913
    row: dict[str, Any],
    *,
    source: int,
    keep_prob: float,
    rng: np.random.Generator,
    backbone_mzs: np.ndarray,
    config: ObservedNoiseMatchConfig,
) -> NoisePool:
    """Extract, dropout, and backbone-conflict-filter unlabeled peaks from a row."""
    if keep_prob == 0.0:
        return empty_noise_pool()

    mzs, intensities, fields = peak_arrays_from_row(row)
    unlabeled = ~labeled_peak_mask(fields)
    if not unlabeled.any():
        return empty_noise_pool()

    pool_mzs = mzs[unlabeled]
    pool_intensities = intensities[unlabeled]
    if keep_prob < 1.0:
        keep = rng.random(pool_mzs.size) < keep_prob
        pool_mzs = pool_mzs[keep]
        pool_intensities = pool_intensities[keep]
    if pool_mzs.size == 0:
        return empty_noise_pool()

    keep = outside_conflict_window(pool_mzs, backbone_mzs, config.conflict_tolerance_da)
    pool_mzs = pool_mzs[keep]
    pool_intensities = pool_intensities[keep]
    if pool_mzs.size == 0:
        return empty_noise_pool()

    return NoisePool(
        mzs=pool_mzs.astype(np.float32, copy=False),
        intensities=pool_intensities.astype(np.float32, copy=False),
        sources=np.full(pool_mzs.shape, source, dtype=np.uint8),
    )


def empty_noise_pool() -> NoisePool:
    """Return an empty noise pool."""
    return NoisePool(
        mzs=np.empty(0, dtype=np.float32),
        intensities=np.empty(0, dtype=np.float32),
        sources=np.empty(0, dtype=np.uint8),
    )


def merge_noise_pools(pools: list[NoisePool], *, dedup_tolerance_da: float) -> NoisePool:
    """Merge pools and deduplicate near-identical m/z values."""
    nonempty = [pool for pool in pools if pool.size > 0]
    if not nonempty:
        return empty_noise_pool()

    merged = NoisePool(
        mzs=np.concatenate([pool.mzs for pool in nonempty]).astype(np.float32, copy=False),
        intensities=np.concatenate([pool.intensities for pool in nonempty]).astype(np.float32, copy=False),
        sources=np.concatenate([pool.sources for pool in nonempty]).astype(np.uint8, copy=False),
    )
    return deduplicate_noise_pool(merged, tolerance_da=dedup_tolerance_da)


def deduplicate_noise_pool(pool: NoisePool, *, tolerance_da: float) -> NoisePool:
    """Deduplicate a noise pool by m/z, keeping the highest-intensity peak."""
    if pool.size <= 1 or tolerance_da == 0.0:
        return pool

    order = np.argsort(pool.mzs)
    mzs = pool.mzs[order]
    intensities = pool.intensities[order]
    sources = pool.sources[order]

    keep_indices: list[int] = []
    start = 0
    while start < mzs.size:
        stop = start + 1
        while stop < mzs.size and mzs[stop] - mzs[stop - 1] <= tolerance_da:
            stop += 1
        local = start + int(np.argmax(intensities[start:stop]))
        keep_indices.append(local)
        start = stop

    keep = np.asarray(keep_indices, dtype=np.int64)
    return NoisePool(
        mzs=mzs[keep].astype(np.float32, copy=False),
        intensities=intensities[keep].astype(np.float32, copy=False),
        sources=sources[keep].astype(np.uint8, copy=False),
    )


def sample_noise_pool(
    pool: NoisePool,
    desired_count: int,
    rng: np.random.Generator,
    *,
    temperature: float,
) -> NoisePool:
    """Sample a noise pool down to a desired count."""
    if desired_count < 0:
        raise ValueError(f"desired_count must be >= 0, got {desired_count}.")
    if pool.size <= desired_count:
        return pool
    if desired_count == 0:
        return empty_noise_pool()

    weights = np.ones(pool.size, dtype=np.float64)
    if temperature > 0.0:
        weights = np.maximum(pool.intensities.astype(np.float64), 0.0) ** temperature
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            weights = np.ones(pool.size, dtype=np.float64)
            weights /= float(weights.size)
        else:
            weights /= weight_sum
    else:
        weights /= float(weights.size)

    selected = rng.choice(pool.size, size=desired_count, replace=False, p=weights)
    return NoisePool(
        mzs=pool.mzs[selected].astype(np.float32, copy=False),
        intensities=pool.intensities[selected].astype(np.float32, copy=False),
        sources=pool.sources[selected].astype(np.uint8, copy=False),
    )


def compose_spectrum_with_noise_pool(
    target_row: dict[str, Any],
    noise_pool: NoisePool,
    *,
    original_unlabeled_count: int,
    desired_unlabeled_count: int,
    count_scale: float,
) -> AugmentedSpectrum | None:
    """Compose target backbone peaks with a final unlabeled noise pool."""
    target_mzs, target_intensities, target_fields = peak_arrays_from_row(target_row)
    target_labeled = labeled_peak_mask(target_fields)
    if not target_labeled.any():
        return None

    backbone_mzs = target_mzs[target_labeled]
    backbone_intensities = target_intensities[target_labeled]
    target_noise_sum = float(target_intensities[~target_labeled].sum(dtype=np.float64))
    noise_intensities = noise_pool.intensities

    if noise_pool.size > 0:
        noise_sum = float(noise_intensities.sum(dtype=np.float64))
        if target_noise_sum <= 0.0 or noise_sum <= 0.0:
            return None
        noise_intensities = (noise_intensities * (target_noise_sum / noise_sum)).astype(np.float32, copy=False)

    fragment_types = np.concatenate(
        [
            target_fields["fragment_types"][target_labeled],
            np.full(noise_pool.mzs.shape, UNANNOTATED_TYPE, dtype=np.uint8),
        ]
    )
    fragment_charges = np.concatenate(
        [
            target_fields["fragment_charges"][target_labeled],
            np.full(noise_pool.mzs.shape, UNANNOTATED_TYPE, dtype=np.uint8),
        ]
    )
    fragment_numbers = np.concatenate(
        [
            target_fields["fragment_numbers"][target_labeled],
            np.full(noise_pool.mzs.shape, UNANNOTATED_TYPE, dtype=np.uint8),
        ]
    )
    mzs = np.concatenate([backbone_mzs, noise_pool.mzs]).astype(np.float32, copy=False)
    intensities = np.concatenate([backbone_intensities, noise_intensities]).astype(np.float32, copy=False)
    order = np.argsort(mzs)

    return AugmentedSpectrum(
        mzs=mzs[order],
        intensities=intensities[order],
        fragment_types=fragment_types[order],
        fragment_charges=fragment_charges[order],
        fragment_numbers=fragment_numbers[order],
        source_counts=noise_source_counts(noise_pool),
        original_unlabeled_count=original_unlabeled_count,
        desired_unlabeled_count=desired_unlabeled_count,
        count_scale=count_scale,
    )


def noise_source_counts(pool: NoisePool) -> dict[str, int]:
    """Count final noise peaks by source."""
    return {name: int(np.sum(pool.sources == source)) for source, name in NOISE_SOURCE_NAMES.items()}


def add_noise_audit_fields(schema: pa.Schema) -> pa.Schema:
    """Append observed-noise audit columns to an Arrow schema."""
    existing = set(schema.names)
    fields = list(schema)
    audit_types = {
        "observed_noise_match_level": pa.string(),
        "observed_noise_donor_raw_name": pa.string(),
        "observed_noise_donor_spec_idx": pa.int64(),
        "observed_noise_donor_mod_seq_hash": pa.uint64(),
        "observed_noise_rt_norm_delta": pa.float32(),
        "observed_noise_nce_delta": pa.float32(),
        "observed_noise_precursor_mz_delta": pa.float32(),
        "observed_noise_copy": pa.int64(),
        "observed_noise_same_peptide_match_level": pa.string(),
        "observed_noise_same_peptide_donor_raw_name": pa.string(),
        "observed_noise_same_peptide_donor_spec_idx": pa.int64(),
        "observed_noise_same_peptide_donor_mod_seq_hash": pa.uint64(),
        "observed_noise_same_peptide_match_levels": pa.string(),
        "observed_noise_same_peptide_donor_count": pa.int64(),
        "observed_noise_context_match_levels": pa.string(),
        "observed_noise_context_donor_count": pa.int64(),
        "observed_noise_original_unlabeled_count": pa.int64(),
        "observed_noise_desired_unlabeled_count": pa.int64(),
        "observed_noise_final_unlabeled_count": pa.int64(),
        "observed_noise_count_scale": pa.float32(),
        "observed_noise_shortfall": pa.int64(),
        "observed_noise_self_kept_count": pa.int64(),
        "observed_noise_same_peptide_kept_count": pa.int64(),
        "observed_noise_context_kept_count": pa.int64(),
        "observed_noise_context_attempts": pa.int64(),
    }
    fields.extend(pa.field(name, audit_types[name]) for name in NOISE_AUDIT_COLUMNS if name not in existing)
    return pa.schema(fields)


def row_from_table(table: pa.Table, row_idx: int) -> dict[str, Any]:
    """Return one Arrow table row as a Python dictionary."""
    return {name: table.column(name)[row_idx].as_py() for name in table.schema.names}


def augmented_row(
    target_row: dict[str, Any],
    augmented: AugmentedSpectrum,
    audit_values: dict[str, Any],
) -> dict[str, Any]:
    """Return a row dictionary with replaced spectrum arrays and audit fields."""
    row = dict(target_row)
    row["mzs"] = augmented.mzs.tolist()
    row["intensities"] = augmented.intensities.tolist()
    row["fragment_types"] = augmented.fragment_types.tolist()
    row["fragment_charges"] = augmented.fragment_charges.tolist()
    row["fragment_numbers"] = augmented.fragment_numbers.tolist()
    row.update(audit_values)
    return row


def table_from_rows(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    """Build an Arrow table with a fixed schema from row dictionaries."""
    buffers = {field.name: [row[field.name] for row in rows] for field in schema}
    arrays = [pa.array(buffers[field.name], type=field.type) for field in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def write_arrow_stream(path: Path, table: pa.Table) -> None:
    """Write a table as an Arrow IPC stream."""
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _positions_within_rt(group: _CandidateGroup, rt_norm: float, rt_window: float) -> np.ndarray:
    lo = int(np.searchsorted(group.rt_norms, rt_norm - rt_window, side="left"))
    hi = int(np.searchsorted(group.rt_norms, rt_norm + rt_window, side="right"))
    return group.positions[lo:hi]


def outside_conflict_window(noise_mzs: np.ndarray, backbone_mzs: np.ndarray, tolerance_da: float) -> np.ndarray:
    if tolerance_da == 0.0 or noise_mzs.size == 0 or backbone_mzs.size == 0:
        return np.ones(noise_mzs.shape, dtype=bool)

    sorted_backbone = np.sort(backbone_mzs)
    insertion = np.searchsorted(sorted_backbone, noise_mzs)
    left_delta = np.full(noise_mzs.shape, np.inf, dtype=np.float32)
    right_delta = np.full(noise_mzs.shape, np.inf, dtype=np.float32)

    has_left = insertion > 0
    left_delta[has_left] = np.abs(noise_mzs[has_left] - sorted_backbone[insertion[has_left] - 1])

    has_right = insertion < sorted_backbone.size
    right_delta[has_right] = np.abs(noise_mzs[has_right] - sorted_backbone[insertion[has_right]])

    return np.minimum(left_delta, right_delta) > tolerance_da


def _numeric_column(table: pa.Table, name: str, dtype: np.dtype) -> np.ndarray:
    if name not in table.schema.names:
        raise ValueError(f"Arrow table is missing required column: {name}")
    return table.column(name).to_numpy(zero_copy_only=False).astype(dtype, copy=False)


def _validate_row_filter_mask(mask: np.ndarray, num_rows: int) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.shape != (num_rows,):
        raise ValueError(f"row_filter must return shape ({num_rows},), got {mask.shape}.")
    if mask.dtype != np.bool_:
        raise ValueError(f"row_filter must return a boolean mask, got dtype={mask.dtype}.")
    return mask


def _string_codes(table: pa.Table, name: str, interner: _StringInterner) -> np.ndarray:
    if name not in table.schema.names:
        raise ValueError(f"Arrow table is missing required column: {name}")
    return np.asarray([interner.code(value) for value in table.column(name).to_pylist()], dtype=np.int32)


def _nce_bins(nces: np.ndarray) -> np.ndarray:
    return np.asarray([_nce_bin(float(nce)) for nce in nces], dtype=np.int16)


def _nce_bin(nce: float) -> int:
    if not np.isfinite(nce) or nce <= 0.0:
        return -1
    return round(nce * 10.0)
