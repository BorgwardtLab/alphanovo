"""Collation utilities for batching spectra data."""

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.fragments import FRAGMENT_PAD_VALUE, validate_fragment_annotation_fields
from alphanovo.dataset.types import BatchDict
from alphanovo.errors import IsolationWindowMetadataError, NoIsolationWindowError
from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.utils.isolation_windows import ISOLATION_WINDOW_COLUMNS


def _validate_isolation_window_tensor(windows: torch.Tensor) -> None:
    """Validate per-spectrum isolation-window rows.

    Isolation windows are loaded only in window mode, so every row must be a complete,
    finite, non-negative-offset window. A missing or partial (NaN) row fails loudly with
    ``NoIsolationWindowError`` rather than being fabricated; inf values or negative offsets
    raise ``IsolationWindowMetadataError``.
    """
    missing = torch.isnan(windows).any(dim=1)
    if missing.any():
        raise NoIsolationWindowError(
            f"{int(missing.sum())} of {len(windows)} spectra have a missing or partial isolation "
            "window. window-mode precursor scoring requires a complete per-spectrum window; provide "
            "isolation windows or use precursor_match_mode='ppm'."
        )
    if torch.isinf(windows).any():
        raise IsolationWindowMetadataError("isolation_windows must not contain infinite values.")
    if (windows[:, 1:] < 0).any():
        raise IsolationWindowMetadataError("isolation window offsets must be non-negative.")


def _validate_spectra(spectra: torch.Tensor, intensities: torch.Tensor) -> None:
    """Validate fragment spectra values.

    Zero-padding is finite and non-negative, so it never trips these checks; only real peak
    values can. Validating here keeps NaN/Inf out of the encoder and loss.
    """
    if torch.isnan(spectra).any() or torch.isinf(spectra).any():
        raise ValueError("Spectra contain NaN or Inf values")
    if (intensities < 0).any():
        raise ValueError("Spectra intensities must be non-negative")


def _validate_precursors(model_precursor_mz: torch.Tensor, charge: torch.Tensor) -> None:
    """Validate precursor m/z and charge as load-time data invariants."""
    if torch.isnan(model_precursor_mz).any() or torch.isinf(model_precursor_mz).any():
        raise ValueError("Precursor mz contains NaN or Inf values")
    if (model_precursor_mz <= 0).any():
        raise ValueError("Precursor mz must be positive")
    if (charge <= 0).any():
        raise ValueError(f"Precursor charge must be positive, got values: {charge[charge <= 0].tolist()}")


def _validate_rt_norm(rt_norm: torch.Tensor) -> None:
    """Validate normalized retention time (``rt = rt / rt_max`` is bounded to ``[0, 1]``)."""
    if torch.isnan(rt_norm).any() or torch.isinf(rt_norm).any():
        raise ValueError("rt_norm contains NaN or Inf values")
    if ((rt_norm < 0) | (rt_norm > 1)).any():
        raise ValueError("rt_norm must be in [0, 1]")


def _validate_context(context: torch.Tensor) -> None:
    """Validate instrument context vectors."""
    if torch.isnan(context).any() or torch.isinf(context).any():
        raise ValueError("context contains NaN or Inf values")


@dataclass(frozen=True, slots=True)
class _CollectedSpectra:
    """First-pass per-item collection prior to padding and tensorization.

    Attributes
    ----------
    precursor_fields : dict[str, list[Any]]
        Heterogeneous per-item precursor columns keyed by field name. Values are
        raw row data (strings, ints, floats) collected before tensorization.
    mzs : list[torch.Tensor]
        Per-item fragment m/z tensors, unpadded.
    intensities : list[torch.Tensor]
        Per-item fragment intensity tensors, unpadded.
    peak_features : list[torch.Tensor] | None
        Per-item engineered peak-feature tensors, unpadded. ``None`` when the
        batch does not carry engineered peak features.
    contexts : list[np.ndarray] | None
        Per-item instrument context vectors. ``None`` when context is not
        included in the batch.
    """

    precursor_fields: dict[str, list[Any]]
    mzs: list[torch.Tensor]
    intensities: list[torch.Tensor]
    peak_features: list[torch.Tensor] | None
    contexts: list[np.ndarray] | None


class Collator:
    """Collate function as a class for batching spectra data.

    This class handles variable-length data by padding sequences and
    organizing the batch into a dictionary of tensors.

    Parameters
    ----------
    alphabet : Alphabet
        Alphabet to use for tokenization.
    include_rt : bool
        Whether to include normalized retention time in precursors tensor.
    include_context : bool
        Whether to include instrument context vectors in the batch.
    max_length : int | None
        Maximum decoder target length. When set, gates target-length
        validation, raising when target tokens exceed ``max_length + 1``.
    """

    def __init__(
        self,
        alphabet: Alphabet,
        *,
        include_rt: bool = False,
        include_context: bool = False,
        max_length: int | None = None,
    ) -> None:
        self.alphabet = alphabet
        self.include_rt = include_rt
        self.include_context = include_context
        self.max_length = max_length
        self.batch_converter = BatchConverter(alphabet)

    @staticmethod
    def _build_isolation_windows(batch: list[dict[str, Any]]) -> torch.Tensor | None:
        """Stack per-item isolation windows into a ``(batch, 3)`` tensor, or ``None`` if absent.

        Missing per-item values become ``NaN`` rows; validation is delegated to
        ``_validate_isolation_window_tensor``.
        """
        if not any(col in batch[0] for col in ISOLATION_WINDOW_COLUMNS):
            return None

        for item in batch:
            missing_columns = set(ISOLATION_WINDOW_COLUMNS) - set(item)
            if missing_columns:
                raise IsolationWindowMetadataError(
                    f"Missing isolation window columns in batch item: {sorted(missing_columns)}"
                )

        windows = torch.tensor(
            [
                [float("nan") if item[col] is None else float(item[col]) for col in ISOLATION_WINDOW_COLUMNS]
                for item in batch
            ],
            dtype=torch.float32,
        )
        _validate_isolation_window_tensor(windows)
        return windows

    def __call__(self, batch: list[dict[str, Any]]) -> BatchDict:
        """Collate a batch of spectra items into tensors.

        Parameters
        ----------
        batch : list[dict[str, Any]]
            List of dictionaries, each containing data for a single spectrum.
            Keys include:
            - 'charge': Peptide charge state
            - 'precursor_mz': Precursor mass-to-charge ratio
            - 'rt_norm': Normalized retention time (optional)
            - 'mods': Peptide modifications
            - 'mod_sites': Modification sites
            - 'sequence': Peptide sequence
            - 'nAA': Number of amino acids
            - 'mzs': Mass-to-charge ratios of fragment ions
            - 'intensities': Intensities of fragment ions
            - 'context': Instrument context vector (optional, if include_context)

        Returns
        -------
        BatchDict
            Dictionary with batched tensors.
        """
        spectra, peak_fields, isolation_windows = self._collect_per_item(batch)
        precursor_fields = self._tensorize_precursor_fields(spectra.precursor_fields)
        return self._build_result(spectra, precursor_fields, peak_fields, isolation_windows)

    def _collect_per_item(
        self, batch: list[dict[str, Any]]
    ) -> tuple[_CollectedSpectra, dict[str, list[torch.Tensor]], torch.Tensor | None]:
        """First pass: split each item into spectra lists and peak-field lists."""
        isolation_windows = self._build_isolation_windows(batch)
        peak_field_names = {"fragment_types", "fragment_charges", "fragment_numbers"}
        excluded = {"mzs", "intensities", "context", "peak_features", *ISOLATION_WINDOW_COLUMNS} | peak_field_names

        precursor_fields: dict[str, list[Any]] = {k: [] for k in batch[0] if k not in excluded}
        mzs: list[torch.Tensor] = []
        intensities: list[torch.Tensor] = []
        peak_features: list[torch.Tensor] | None = [] if "peak_features" in batch[0] else None
        contexts: list[np.ndarray] | None = [] if self.include_context else None
        peak_field_lists: dict[str, list[torch.Tensor]] = {name: [] for name in peak_field_names if name in batch[0]}

        for item in batch:
            for key, values in precursor_fields.items():
                values.append(item[key])
            mzs.append(torch.tensor(item["mzs"], dtype=torch.float32))
            intensities.append(torch.tensor(item["intensities"], dtype=torch.float32))
            if peak_features is not None:
                peak_features.append(torch.tensor(item["peak_features"], dtype=torch.float32))
            if contexts is not None:
                contexts.append(item["context"])
            for name, lst in peak_field_lists.items():
                lst.append(torch.tensor(item[name], dtype=torch.long))

        spectra = _CollectedSpectra(
            precursor_fields=precursor_fields,
            mzs=mzs,
            intensities=intensities,
            peak_features=peak_features,
            contexts=contexts,
        )
        return spectra, peak_field_lists, isolation_windows

    @staticmethod
    def _tensorize_precursor_fields(
        precursor_fields: dict[str, list[Any]],
    ) -> dict[str, torch.Tensor | list[str]]:
        """Convert non-string precursor fields to tensors with NumPy-inferred dtypes.

        String-valued fields (sequence, modifications) pass through unchanged;
        every other field is stacked into a tensor with a NumPy-inferred dtype.
        """
        tensorized: dict[str, torch.Tensor | list[str]] = {}
        for key, values in precursor_fields.items():
            if isinstance(values[0], str):
                tensorized[key] = values
            else:
                tensorized[key] = torch.from_numpy(np.asarray(values))
        return tensorized

    def _build_result(
        self,
        spectra: _CollectedSpectra,
        precursor_fields: dict[str, Any],
        peak_field_lists: dict[str, list[torch.Tensor]],
        isolation_windows: torch.Tensor | None,
    ) -> BatchDict:
        """Assemble the final batch dict from collected data."""
        mzs_padded = pad_sequence(spectra.mzs, batch_first=True)
        intensities_padded = pad_sequence(spectra.intensities, batch_first=True)
        mzs_intensities = torch.stack([mzs_padded, intensities_padded], dim=-1)
        _validate_spectra(mzs_intensities, intensities_padded)

        model_precursor_mz = precursor_fields["model_precursor_mz"].double()
        charge = precursor_fields["charge"]
        _validate_precursors(model_precursor_mz, charge)

        neutral_mass = (model_precursor_mz - MASS_PROTON) * charge
        precursor_features = [
            neutral_mass.float(),
            charge.float(),
            model_precursor_mz.float(),
        ]
        if self.include_rt:
            rt_norm = precursor_fields["rt_norm"].float()
            _validate_rt_norm(rt_norm)
            precursor_features.append(rt_norm)

        precursors = torch.stack(precursor_features, dim=-1)
        _sequences, tokenized_sequence = self.batch_converter.process_batch(precursor_fields)
        self._validate_target_length(tokenized_sequence)

        result: dict[str, Any] = {
            "spectra": mzs_intensities,
            "precursors": precursors,
            "gt_tokens": tokenized_sequence,
            "spec_idx": precursor_fields["spec_idx"].long(),
        }
        if spectra.peak_features is not None:
            result["peak_features"] = pad_sequence(spectra.peak_features, batch_first=True)

        for name, lst in peak_field_lists.items():
            result[name] = pad_sequence(lst, batch_first=True, padding_value=FRAGMENT_PAD_VALUE)

        if "fragment_types" in result:
            validate_fragment_annotation_fields(
                result["fragment_types"],
                result["fragment_charges"],
                result["fragment_numbers"],
            )

        if isolation_windows is not None:
            result["isolation_windows"] = isolation_windows

        if spectra.contexts is not None:
            context = torch.from_numpy(np.stack(spectra.contexts))
            _validate_context(context)
            result["context"] = context

        return cast("BatchDict", result)

    def _validate_target_length(self, tokenized_sequence: torch.Tensor) -> None:
        """Fail loudly when unfiltered targets exceed the decoder budget."""
        if self.max_length is None or tokenized_sequence.shape[1] <= self.max_length + 1:
            return
        raise ValueError(
            "Batch contains peptide targets exceeding max_length="
            f"{self.max_length}: got {tokenized_sequence.shape[1]} target tokens, "
            f"expected at most {self.max_length + 1}. Filter over-length peptides before collation."
        )
