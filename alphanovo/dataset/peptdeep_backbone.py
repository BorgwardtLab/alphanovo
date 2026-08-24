"""PeptDeep backbone replacement utilities for observed-noise spectra."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from alphabase.peptide.fragment import (
    FRAGMENT_TYPES,
    SERIES_MAPPING,
    UNANNOTATED_TYPE,
    get_charged_frag_types,
    parse_charged_frag_type,
)

from alphanovo.dataset.fragments import (
    FRAGMENT_FIELD_COLUMNS,
    labeled_peak_mask,
    outside_conflict_window,
    peak_arrays_from_row,
)

# Kontext predicts this AlphaBase-supported subset at charges 1 and 2.
PEPTDEEP_FRAGMENT_TYPES = tuple(
    get_charged_frag_types(
        ["a", "b", "c", "x", "y", "z", "b_H2O", "b_NH3", "c_lossH", "y_H2O", "y_NH3", "z_addH"],
        max_frag_charge=2,
    )
)
_PARSED_FRAGMENT_TYPES = tuple(parse_charged_frag_type(name) for name in PEPTDEEP_FRAGMENT_TYPES)
_PEPTDEEP_FRAGMENT_CODES = np.asarray(
    [FRAGMENT_TYPES[name].series_id for name, _ in _PARSED_FRAGMENT_TYPES],
    dtype=np.uint8,
)
_PEPTDEEP_FRAGMENT_CHARGES = np.asarray([charge for _, charge in _PARSED_FRAGMENT_TYPES], dtype=np.uint8)
_PEPTDEEP_FRAGMENT_DIRECTIONS = np.asarray(
    [FRAGMENT_TYPES[name].direction_id for name, _ in _PARSED_FRAGMENT_TYPES],
    dtype=np.int8,
)
# Kontext resolves modifications by name against alphabase's SMILES dictionary, which registers
# only one spelling of each of these. TMT6plex and TMT10plex are the same Unimod entry (id 737,
# H(20)C(8)13C(4)N(1)15N(1)O(2), 229.162932 Da) under two kit names, and GlyGly is GG, so the
# renamed pairs are chemically identical. Only the spellings Kontext actually accepts are listed:
# TMT10plex@S/T/Y are unsupported too, so aliasing those would change nothing.
KONTEXT_MODIFICATION_ALIASES = {
    "GlyGly@K": "GG@K",
    "TMT6plex@Any_N-term": "TMT10plex@Any_N-term",
    "TMT6plex@K": "TMT10plex@K",
}
_PEPTDEEP_AUDIT_TYPES = {
    "peptdeep_backbone_status": pa.string(),
    "peptdeep_backbone_predicted_count": pa.int64(),
    "peptdeep_backbone_kept_count": pa.int64(),
    "peptdeep_backbone_dropped_count": pa.int64(),
    "peptdeep_backbone_original_labeled_count": pa.int64(),
    "peptdeep_backbone_original_backbone_count": pa.int64(),
    "peptdeep_backbone_preserved_other_count": pa.int64(),
    "peptdeep_backbone_noise_conflict_removed_count": pa.int64(),
    "peptdeep_backbone_scale": pa.float32(),
    "peptdeep_backbone_dropout_table": pa.string(),
}
INTENSITY_BIN_EDGES = (-1e-12, 1e-6, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.000001)
INTENSITY_BIN_LABELS = (
    "<=1e-6",
    "1e-6-0.005",
    "0.005-0.01",
    "0.01-0.02",
    "0.02-0.05",
    "0.05-0.1",
    "0.1-0.2",
    "0.2-0.5",
    ">0.5",
)


@dataclass(frozen=True)
class PeptDeepBackboneConfig:
    """Configuration for PeptDeep backbone replacement.

    Parameters
    ----------
    conflict_tolerance_da : float
        Unlabeled noise peaks within this m/z distance of a predicted backbone
        peak are removed.
    min_predicted_intensity : float
        Minimum normalized PeptDeep intensity eligible for sampling.
    count_sampling_temperature : float
        Intensity exponent used when downsampling kept backbone peaks.
    max_backbone_scale : float
        Maximum allowed PeptDeep intensity scale. Use ``np.inf`` to disable.
    """

    conflict_tolerance_da: float = 0.05
    min_predicted_intensity: float = 0.0
    count_sampling_temperature: float = 1.0
    max_backbone_scale: float = np.inf

    def __post_init__(self) -> None:
        if self.conflict_tolerance_da < 0.0:
            raise ValueError(f"conflict_tolerance_da must be >= 0, got {self.conflict_tolerance_da}.")
        if self.min_predicted_intensity < 0.0:
            raise ValueError(f"min_predicted_intensity must be >= 0, got {self.min_predicted_intensity}.")
        if self.count_sampling_temperature < 0.0:
            raise ValueError(f"count_sampling_temperature must be >= 0, got {self.count_sampling_temperature}.")
        if self.max_backbone_scale <= 0.0:
            raise ValueError(f"max_backbone_scale must be > 0, got {self.max_backbone_scale}.")


@dataclass(frozen=True)
class BackboneDropoutTable:
    """Empirical keep probabilities for PeptDeep predicted ions."""

    keep_probs: dict[tuple[str, str], float]
    source: str
    bin_edges: tuple[float, ...] = INTENSITY_BIN_EDGES
    bin_labels: tuple[str, ...] = INTENSITY_BIN_LABELS
    _keep_prob_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.bin_edges) != len(self.bin_labels) + 1:
            raise ValueError("bin_edges must contain exactly one more value than bin_labels.")
        keep_prob_matrix = np.full((len(PEPTDEEP_FRAGMENT_TYPES), len(self.bin_labels)), np.nan, dtype=np.float32)
        frag_type_to_index = {frag_type: idx for idx, frag_type in enumerate(PEPTDEEP_FRAGMENT_TYPES)}
        bin_label_to_index = {label: idx for idx, label in enumerate(self.bin_labels)}
        for key, value in self.keep_probs.items():
            frag_type, label = key
            if frag_type not in PEPTDEEP_FRAGMENT_TYPES:
                raise ValueError(f"Unsupported PeptDeep fragment type in dropout table: {frag_type}.")
            if label not in self.bin_labels:
                raise ValueError(f"Unsupported intensity bin in dropout table: {label}.")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Keep probability must be in [0, 1], got {value} for {key}.")
            keep_prob_matrix[frag_type_to_index[frag_type], bin_label_to_index[label]] = float(value)
        object.__setattr__(self, "_keep_prob_matrix", keep_prob_matrix)

    def keep_probabilities_by_indices(self, frag_indices: np.ndarray, intensities: np.ndarray) -> np.ndarray:
        """Return keep probabilities for PeptDeep fragment column indices."""
        fragment_indices = np.asarray(frag_indices, dtype=np.int64)
        bin_indices = self.bin_indices_for(intensities)
        probs = self._keep_prob_matrix[fragment_indices, bin_indices]
        if not np.all(np.isfinite(probs)):
            first = int(np.flatnonzero(~np.isfinite(probs))[0])
            frag_type = PEPTDEEP_FRAGMENT_TYPES[int(fragment_indices[first])]
            label = self.bin_labels[int(bin_indices[first])]
            raise KeyError(f"Dropout table is missing keep probability for {frag_type} in bin {label}.")
        return probs

    def bin_indices_for(self, intensities: np.ndarray) -> np.ndarray:
        """Return configured intensity bin indices for an array."""
        values = np.asarray(intensities, dtype=np.float32)
        if not np.all(np.isfinite(values)):
            raise ValueError("Predicted intensities must be finite.")
        clipped = np.clip(values, self.bin_edges[0], self.bin_edges[-1])
        indices = np.searchsorted(np.asarray(self.bin_edges), clipped, side="right") - 1
        return np.clip(indices, 0, len(self.bin_labels) - 1).astype(np.int64, copy=False)


def load_backbone_dropout_table(path: Path) -> BackboneDropoutTable:
    """Load a PeptDeep backbone dropout table from CSV.

    Parameters
    ----------
    path : Path
        CSV containing `frag_type`, `predicted_bin`, and either
        `recommended_keep_prob` or `keep_prob`.

    Returns
    -------
    BackboneDropoutTable
        Loaded dropout table.
    """
    table = pd.read_csv(path)
    required = {"frag_type", "predicted_bin"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Dropout table is missing required columns: {sorted(missing)}.")
    prob_col = "recommended_keep_prob" if "recommended_keep_prob" in table.columns else "keep_prob"
    if prob_col not in table.columns:
        raise ValueError("Dropout table must contain `recommended_keep_prob` or `keep_prob`.")

    keep_probs = {
        (str(fragment_type), str(predicted_bin)): float(probability)
        for fragment_type, predicted_bin, probability in table[["frag_type", "predicted_bin", prob_col]].itertuples(
            index=False, name=None
        )
    }
    return BackboneDropoutTable(keep_probs=keep_probs, source=str(path))


def rng_for_synthetic_copy(seed: int, spec_idx: int, observed_noise_copy: int) -> np.random.Generator:
    """Return a deterministic RNG for one synthetic row."""
    sequence = np.random.SeedSequence([int(seed), int(spec_idx), int(observed_noise_copy)])
    return np.random.default_rng(sequence)


def normalize_kontext_mods(mods: str) -> str:
    """Rename modifications that Kontext knows under a different label.

    Kontext's SMILES dictionary registers ``TMT10plex`` and ``GG`` but not the equivalent
    ``TMT6plex`` and ``GlyGly`` spellings the search results use. The renamed pairs are the same
    Unimod entry, so this only affects which rows Kontext accepts for prediction. It is applied
    to the prediction input alone; the labels stored in the dataset are untouched.

    Parameters
    ----------
    mods : str
        Semicolon-separated alphabase modification names.

    Returns
    -------
    str
        The same list with Kontext-compatible names.

    Example
    -------
    >>> from alphanovo.dataset.peptdeep_backbone import normalize_kontext_mods
    >>> normalize_kontext_mods("TMT6plex@K;Oxidation@M")
    'TMT10plex@K;Oxidation@M'
    >>> normalize_kontext_mods("")
    ''
    """
    if not mods:
        return mods
    return ";".join(KONTEXT_MODIFICATION_ALIASES.get(name, name) for name in mods.split(";"))


def replace_backbone_with_peptdeep(  # noqa: PLR0913  # single-pass backbone replacement, kept inline for clarity
    row: dict[str, Any],
    intensity_matrix: np.ndarray,
    mz_matrix: np.ndarray,
    dropout_table: BackboneDropoutTable,
    rng: np.random.Generator,
    config: PeptDeepBackboneConfig,
) -> dict[str, Any]:
    """Return a row with its labeled backbone replaced by PeptDeep peaks.

    Labeled a/b/c/x/y/z peaks are replaced. Labels outside those six series
    are preserved alongside noise and the new PeptDeep backbone.
    """
    mzs, intensities, fields = peak_arrays_from_row(row)
    labeled = labeled_peak_mask(fields)
    backbone_labeled = labeled & np.isin(fields["fragment_types"], tuple(SERIES_MAPPING.values()))
    other_labeled = labeled & ~backbone_labeled
    original_labeled_count = int(np.sum(labeled))
    original_backbone_count = int(np.sum(backbone_labeled))
    preserved_other_count = int(np.sum(other_labeled))
    if original_backbone_count == 0:
        return row_with_peptdeep_audit(
            row,
            _audit_values(
                "no_labeled_backbone",
                original_labeled_count,
                original_backbone_count=original_backbone_count,
                preserved_other_count=preserved_other_count,
            ),
        )

    original_backbone_sum = float(intensities[backbone_labeled].sum(dtype=np.float64))
    if original_backbone_sum <= 0.0:
        return row_with_peptdeep_audit(
            row,
            _audit_values(
                "nonpositive_original_backbone",
                original_labeled_count,
                original_backbone_count=original_backbone_count,
                preserved_other_count=preserved_other_count,
            ),
        )

    candidates = _predicted_backbone_arrays(
        intensity_matrix,
        mz_matrix,
        nAA=int(row["nAA"]),
        min_predicted_intensity=config.min_predicted_intensity,
    )
    predicted_count = int(candidates["mzs"].size)
    if predicted_count == 0:
        return row_with_peptdeep_audit(
            row,
            _audit_values(
                "no_predicted_backbone",
                original_labeled_count,
                original_backbone_count=original_backbone_count,
                preserved_other_count=preserved_other_count,
            ),
        )

    keep_probs = dropout_table.keep_probabilities_by_indices(
        candidates["peptdeep_fragment_indices"],
        candidates["intensities"],
    )
    keep_mask = rng.random(predicted_count) < keep_probs
    kept = {name: values[keep_mask] for name, values in candidates.items()}
    kept_count = int(kept["mzs"].size)
    if kept_count == 0:
        return row_with_peptdeep_audit(
            row,
            _audit_values(
                "no_kept_backbone",
                original_labeled_count,
                original_backbone_count=original_backbone_count,
                preserved_other_count=preserved_other_count,
                predicted_count=predicted_count,
                dropout_table=dropout_table.source,
            ),
        )

    if kept_count > original_backbone_count:
        kept = _sample_backbone_arrays(
            kept,
            original_backbone_count,
            rng,
            temperature=config.count_sampling_temperature,
        )
        kept_count = int(kept["mzs"].size)

    scale = original_backbone_sum / float(kept["intensities"].sum(dtype=np.float64))
    if scale > config.max_backbone_scale:
        return row_with_peptdeep_audit(
            row,
            _audit_values(
                "scale_exceeds_max",
                original_labeled_count,
                original_backbone_count=original_backbone_count,
                preserved_other_count=preserved_other_count,
                predicted_count=predicted_count,
                kept_count=kept_count,
                scale=scale,
                dropout_table=dropout_table.source,
            ),
        )

    backbone_mzs = kept["mzs"].astype(np.float32, copy=False)
    backbone_intensities = (kept["intensities"] * scale).astype(np.float32, copy=False)

    other_mzs = mzs[other_labeled]
    other_intensities = intensities[other_labeled]

    noise_mzs = mzs[~labeled]
    noise_intensities = intensities[~labeled]
    keep_noise = outside_conflict_window(noise_mzs, backbone_mzs, config.conflict_tolerance_da)
    noise_removed = int(noise_mzs.size - np.sum(keep_noise))
    noise_mzs = noise_mzs[keep_noise]
    noise_intensities = noise_intensities[keep_noise]

    new_mzs = np.concatenate([backbone_mzs, other_mzs, noise_mzs]).astype(np.float32, copy=False)
    new_intensities = np.concatenate([backbone_intensities, other_intensities, noise_intensities]).astype(
        np.float32, copy=False
    )
    unannotated = np.full(noise_mzs.shape, UNANNOTATED_TYPE, dtype=np.uint8)
    new_fields = {
        name: np.concatenate([kept[name], fields[name][other_labeled], unannotated]) for name in FRAGMENT_FIELD_COLUMNS
    }
    order = np.argsort(new_mzs)
    out = dict(row)
    out["mzs"] = new_mzs[order].tolist()
    out["intensities"] = new_intensities[order].tolist()
    out.update({name: values[order].tolist() for name, values in new_fields.items()})
    return row_with_peptdeep_audit(
        out,
        _audit_values(
            "replaced",
            original_labeled_count,
            original_backbone_count=original_backbone_count,
            preserved_other_count=preserved_other_count,
            predicted_count=predicted_count,
            kept_count=kept_count,
            noise_conflict_removed_count=noise_removed,
            scale=scale,
            dropout_table=dropout_table.source,
        ),
    )


def row_with_peptdeep_audit(row: dict[str, Any], audit_values: dict[str, Any]) -> dict[str, Any]:
    """Return a row dictionary with PeptDeep audit fields populated."""
    out = dict(row)
    out.update(audit_values)
    return out


def audit_unchanged_peptdeep_row(row: dict[str, Any], status: str) -> dict[str, Any]:
    """Return an unchanged row with its PeptDeep audit fields populated."""
    _, _, fields = peak_arrays_from_row(row)
    labeled = labeled_peak_mask(fields)
    backbone_labeled = labeled & np.isin(fields["fragment_types"], tuple(SERIES_MAPPING.values()))
    return row_with_peptdeep_audit(
        row,
        _audit_values(
            status,
            int(np.sum(labeled)),
            original_backbone_count=int(np.sum(backbone_labeled)),
            preserved_other_count=int(np.sum(labeled & ~backbone_labeled)),
        ),
    )


def _fragment_counts(table: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    arrays = [table.column(name).combine_chunks() for name in FRAGMENT_FIELD_COLUMNS]
    offsets = arrays[0].offsets.to_numpy(zero_copy_only=False)
    fields = {
        name: array.flatten().to_numpy(zero_copy_only=False)
        for name, array in zip(FRAGMENT_FIELD_COLUMNS, arrays, strict=True)
    }
    labeled = labeled_peak_mask(fields)
    backbone = labeled & np.isin(fields["fragment_types"], tuple(SERIES_MAPPING.values()))
    nonempty = np.diff(offsets) > 0
    starts = offsets[:-1][nonempty]
    labeled_counts = np.zeros(table.num_rows, dtype=np.int64)
    backbone_counts = np.zeros(table.num_rows, dtype=np.int64)
    labeled_counts[nonempty] = np.add.reduceat(labeled, starts)
    backbone_counts[nonempty] = np.add.reduceat(backbone, starts)
    return labeled_counts, backbone_counts


def add_unchanged_peptdeep_audit_columns(table: pa.Table, statuses: list[str]) -> pa.Table:
    """Append PeptDeep audit columns to unchanged Arrow rows."""
    labeled_counts, backbone_counts = _fragment_counts(table)
    n = table.num_rows
    zeros = pa.array(np.zeros(n, dtype=np.int64))
    audit_arrays = {
        "peptdeep_backbone_status": pa.array(statuses, type=pa.string()),
        "peptdeep_backbone_predicted_count": zeros,
        "peptdeep_backbone_kept_count": zeros,
        "peptdeep_backbone_dropped_count": zeros,
        "peptdeep_backbone_original_labeled_count": pa.array(labeled_counts),
        "peptdeep_backbone_original_backbone_count": pa.array(backbone_counts),
        "peptdeep_backbone_preserved_other_count": pa.array(labeled_counts - backbone_counts),
        "peptdeep_backbone_noise_conflict_removed_count": zeros,
        "peptdeep_backbone_scale": pa.array(np.full(n, np.nan, dtype=np.float32)),
        "peptdeep_backbone_dropout_table": pa.array([""] * n, type=pa.string()),
    }
    for name in _PEPTDEEP_AUDIT_TYPES:
        table = table.append_column(name, audit_arrays[name])
    return table


def add_peptdeep_backbone_audit_fields(schema: pa.Schema) -> pa.Schema:
    """Append PeptDeep backbone audit columns to an Arrow schema."""
    existing = set(schema.names)
    fields = list(schema)
    fields.extend(
        pa.field(name, data_type) for name, data_type in _PEPTDEEP_AUDIT_TYPES.items() if name not in existing
    )
    return pa.schema(fields)


def _predicted_backbone_arrays(
    intensity_matrix: np.ndarray,
    mz_matrix: np.ndarray,
    *,
    nAA: int,  # noqa: N803  # nAA mirrors the peptdeep schema field name
    min_predicted_intensity: float,
) -> dict[str, np.ndarray]:
    intensities = np.asarray(intensity_matrix, dtype=np.float32)
    mzs = np.asarray(mz_matrix, dtype=np.float32)
    expected_shape = (int(nAA) - 1, len(PEPTDEEP_FRAGMENT_TYPES))
    if intensities.shape != expected_shape:
        raise ValueError(f"intensity_matrix must have shape {expected_shape}, got {intensities.shape}.")
    if mzs.shape != expected_shape:
        raise ValueError(f"mz_matrix must have shape {expected_shape}, got {mzs.shape}.")

    valid = (intensities > min_predicted_intensity) & np.isfinite(intensities) & np.isfinite(mzs)
    row_indices, col_indices = np.nonzero(valid)
    fragment_numbers = np.where(
        _PEPTDEEP_FRAGMENT_DIRECTIONS[col_indices] == 1,
        row_indices + 1,
        int(nAA) - row_indices - 1,
    )
    return {
        "mzs": mzs[row_indices, col_indices].astype(np.float32, copy=False),
        "intensities": intensities[row_indices, col_indices].astype(np.float32, copy=False),
        "fragment_types": _PEPTDEEP_FRAGMENT_CODES[col_indices],
        "fragment_charges": _PEPTDEEP_FRAGMENT_CHARGES[col_indices],
        "fragment_numbers": fragment_numbers.astype(np.uint8, copy=False),
        "peptdeep_fragment_indices": col_indices.astype(np.int64, copy=False),
    }


def _sample_backbone_arrays(
    peaks: dict[str, np.ndarray],
    desired_count: int,
    rng: np.random.Generator,
    *,
    temperature: float,
) -> dict[str, np.ndarray]:
    weights = peaks["intensities"].astype(np.float64, copy=False)
    weights = weights**temperature if temperature > 0.0 else np.ones_like(weights)
    selected = rng.choice(weights.size, size=desired_count, replace=False, p=weights / weights.sum())
    return {name: values[selected] for name, values in peaks.items()}


def _audit_values(  # noqa: PLR0913  # audit record has one arg per emitted column
    status: str,
    original_labeled_count: int,
    *,
    original_backbone_count: int = 0,
    preserved_other_count: int = 0,
    predicted_count: int = 0,
    kept_count: int = 0,
    noise_conflict_removed_count: int = 0,
    scale: float = np.nan,
    dropout_table: str = "",
) -> dict[str, Any]:
    return {
        "peptdeep_backbone_status": status,
        "peptdeep_backbone_predicted_count": int(predicted_count),
        "peptdeep_backbone_kept_count": int(kept_count),
        "peptdeep_backbone_dropped_count": int(predicted_count - kept_count),
        "peptdeep_backbone_original_labeled_count": int(original_labeled_count),
        "peptdeep_backbone_original_backbone_count": int(original_backbone_count),
        "peptdeep_backbone_preserved_other_count": int(preserved_other_count),
        "peptdeep_backbone_noise_conflict_removed_count": int(noise_conflict_removed_count),
        "peptdeep_backbone_scale": float(scale),
        "peptdeep_backbone_dropout_table": dropout_table,
    }
