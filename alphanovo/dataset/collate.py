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
    ) -> None:
        self.alphabet = alphabet
        self.include_rt = include_rt
        self.include_context = include_context
        self.batch_converter = BatchConverter(alphabet, truncation_seq_length=100)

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
        fixed_data: dict[str, list] = {k: [] for k in batch[0] if k not in ["mzs", "intensities", "context"]}
        mzs = []
        intensities = []

        for item in batch:
            for k in fixed_data:  # noqa: PLC0206
                fixed_data[k].append(item[k])
            mzs.append(torch.tensor(item["mzs"], dtype=torch.float32))
            intensities.append(torch.tensor(item["intensities"], dtype=torch.float32))

        for k in fixed_data:  # noqa: PLC0206
            if isinstance(fixed_data[k][0], (int, float)):
                fixed_data[k] = torch.tensor(fixed_data[k])
            elif isinstance(fixed_data[k][0], str):
                pass
            else:
                fixed_data[k] = torch.tensor(fixed_data[k])

        # Pad variable-length data
        mzs_padded = pad_sequence(mzs, batch_first=True)
        intensities_padded = pad_sequence(intensities, batch_first=True)

        mzs_intensities = torch.stack([mzs_padded, intensities_padded], dim=-1)

        neutral_mass = (fixed_data["precursor_mz"] - MASS_PROTON) * fixed_data["charge"]

        # Build precursors tensor with optional RT
        precursor_features = [
            neutral_mass.float(),
            fixed_data["charge"].float(),
            fixed_data["precursor_mz"].float(),
        ]

        if self.include_rt:
            precursor_features.append(fixed_data["rt_norm"].float())

        precursors = torch.stack(precursor_features, dim=-1)
        _sequences, tokenized_sequence = self.batch_converter.process_batch(fixed_data)

        result = {
            "spectra": mzs_intensities,
            "precursors": precursors,
            "gt_tokens": tokenized_sequence,
            "spec_idx": torch.tensor(fixed_data["spec_idx"], dtype=torch.long),
        }

        # Stack context tensors if present (lookup happens in dataset)
        if self.include_context:
            result["context"] = torch.from_numpy(np.stack([item["context"] for item in batch]))

        return cast("BatchDict", result)


def custom_collate(batch: list[dict[str, Any]], alphabet: Alphabet, *, include_rt: bool = False) -> BatchDict:
    """Custom collate function for batching data in a PyTorch DataLoader.

    This function handles variable-length data by padding sequences and
    organizing the batch into a dictionary of tensors.

    .. deprecated::
        Use :class:`Collator` instead. This function is kept for backward compatibility.

    Parameters
    ----------
    batch : list
        List of dictionaries, each containing data for a single peptide spectrum.
    alphabet : Alphabet
        Alphabet to use for tokenization.
    include_rt : bool, optional
        Whether to include normalized retention time in precursors tensor.
        Default is False.

    Returns
    -------
    dict
        Dictionary with the keys from the BatchDict type.
    """
    collator = Collator(alphabet, include_rt=include_rt, include_context=False)
    return collator(batch)
