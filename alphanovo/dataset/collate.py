"""Collation utilities for batching spectra data."""

from typing import Any, cast

import numpy as np
import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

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
        excluded_keys = {"mzs", "intensities", "context", "peak_features"}
        precursor_fields: dict[str, list] = {k: [] for k in batch[0] if k not in excluded_keys}
        mzs = []
        intensities = []
        has_peak_features = "peak_features" in batch[0]
        peak_features_list: list[torch.Tensor] = []

        for item in batch:
            for key, values in precursor_fields.items():
                values.append(item[key])
            mzs.append(torch.tensor(item["mzs"], dtype=torch.float32))
            intensities.append(torch.tensor(item["intensities"], dtype=torch.float32))
            if has_peak_features:
                peak_features_list.append(torch.tensor(item["peak_features"], dtype=torch.float32))

        for key, values in list(precursor_fields.items()):
            if isinstance(values[0], (int, float)):
                precursor_fields[key] = torch.tensor(values)
            elif isinstance(values[0], str):
                continue
            else:
                precursor_fields[key] = torch.tensor(values)

        mzs_padded = pad_sequence(mzs, batch_first=True)
        intensities_padded = pad_sequence(intensities, batch_first=True)

        mzs_intensities = torch.stack([mzs_padded, intensities_padded], dim=-1)

        neutral_mass = (precursor_fields["precursor_mz"] - MASS_PROTON) * precursor_fields["charge"]

        precursor_features = [
            neutral_mass.float(),
            precursor_fields["charge"].float(),
            precursor_fields["precursor_mz"].float(),
        ]
        if self.include_rt:
            precursor_features.append(precursor_fields["rt_norm"].float())

        precursors = torch.stack(precursor_features, dim=-1)
        _sequences, tokenized_sequence = self.batch_converter.process_batch(precursor_fields)
        self._validate_target_length(tokenized_sequence)

        result = {
            "spectra": mzs_intensities,
            "precursors": precursors,
            "gt_tokens": tokenized_sequence,
            "spec_idx": torch.tensor(precursor_fields["spec_idx"], dtype=torch.long),
        }

        if has_peak_features:
            result["peak_features"] = pad_sequence(peak_features_list, batch_first=True)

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
