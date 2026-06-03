"""Collation utilities for batching spectra data."""

from typing import Any, cast

import numpy as np
import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.fragments import FRAGMENT_PAD_VALUE, validate_fragment_annotation_fields
from alphanovo.dataset.types import BatchDict
from alphanovo.tokenizers import Alphabet, BatchConverter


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
        spectra, peak_fields = self._collect_per_item(batch)
        precursor_fields = self._tensorize_precursor_fields(spectra["precursor_fields"])
        result = self._build_result(spectra, precursor_fields, peak_fields, batch)
        return cast("BatchDict", result)

    def _collect_per_item(self, batch: list[dict[str, Any]]) -> tuple[dict[str, list], dict[str, list[torch.Tensor]]]:
        """First pass: split each item into spectra lists and peak-field lists."""
        peak_field_names = {"fragment_types", "fragment_charges", "fragment_numbers"}
        excluded = {"mzs", "intensities", "context", "peak_features"} | peak_field_names

        precursor_fields: dict[str, list] = {k: [] for k in batch[0] if k not in excluded}
        mzs: list[torch.Tensor] = []
        intensities: list[torch.Tensor] = []
        peak_features: list[torch.Tensor] = []
        has_peak_features = "peak_features" in batch[0]
        peak_field_lists: dict[str, list[torch.Tensor]] = {name: [] for name in peak_field_names if name in batch[0]}

        for item in batch:
            for key, values in precursor_fields.items():
                values.append(item[key])
            mzs.append(torch.tensor(item["mzs"], dtype=torch.float32))
            intensities.append(torch.tensor(item["intensities"], dtype=torch.float32))
            if has_peak_features:
                peak_features.append(torch.tensor(item["peak_features"], dtype=torch.float32))
            for name, lst in peak_field_lists.items():
                lst.append(torch.tensor(item[name], dtype=torch.long))

        spectra = {
            "precursor_fields": precursor_fields,
            "mzs": mzs,
            "intensities": intensities,
            "peak_features": peak_features,
            "has_peak_features": has_peak_features,
        }
        return spectra, peak_field_lists

    @staticmethod
    def _tensorize_precursor_fields(precursor_fields: dict[str, list]) -> dict[str, Any]:
        """Convert collected precursor lists to tensors with stable numeric dtypes."""
        for key, values in list(precursor_fields.items()):
            if isinstance(values[0], str):
                continue
            precursor_fields[key] = torch.from_numpy(np.asarray(values))
        return precursor_fields

    def _build_result(
        self,
        spectra: dict[str, Any],
        precursor_fields: dict[str, Any],
        peak_field_lists: dict[str, list[torch.Tensor]],
        batch: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Assemble the final batch dict from collected data."""
        mzs_padded = pad_sequence(spectra["mzs"], batch_first=True)
        intensities_padded = pad_sequence(spectra["intensities"], batch_first=True)
        mzs_intensities = torch.stack([mzs_padded, intensities_padded], dim=-1)

        model_precursor_mz = precursor_fields["model_precursor_mz"]
        neutral_mass = (model_precursor_mz - MASS_PROTON) * precursor_fields["charge"]
        precursor_features = [
            neutral_mass.float(),
            precursor_fields["charge"].float(),
            model_precursor_mz.float(),
        ]
        if self.include_rt:
            precursor_features.append(precursor_fields["rt_norm"].float())

        precursors = torch.stack(precursor_features, dim=-1)
        _sequences, tokenized_sequence = self.batch_converter.process_batch(precursor_fields)
        self._validate_target_length(tokenized_sequence)

        result: dict[str, Any] = {
            "spectra": mzs_intensities,
            "precursors": precursors,
            "gt_tokens": tokenized_sequence,
            "spec_idx": precursor_fields["spec_idx"].long(),
        }
        if spectra["has_peak_features"]:
            result["peak_features"] = pad_sequence(spectra["peak_features"], batch_first=True)

        for name, lst in peak_field_lists.items():
            result[name] = pad_sequence(lst, batch_first=True, padding_value=FRAGMENT_PAD_VALUE)

        if "fragment_types" in result:
            validate_fragment_annotation_fields(
                result["fragment_types"],
                result["fragment_charges"],
                result["fragment_numbers"],
            )

        if self.include_context:
            result["context"] = torch.from_numpy(np.stack([item["context"] for item in batch]))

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
