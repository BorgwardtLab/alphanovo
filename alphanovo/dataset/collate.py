from __future__ import annotations

from typing import Any, cast

import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.batch_types import BatchDict
from alphanovo.tokenizers import Alphabet, BatchConverter


def custom_collate(batch: list[dict[str, Any]], alphabet: Alphabet) -> BatchDict:
    """
    Custom collate function for batching data in a PyTorch DataLoader.

    This function handles variable-length data by padding sequences and
    organizing the batch into a dictionary of tensors.

    Parameters
    ----------
    batch : list
        List of dictionaries, each containing data for a single peptide spectrum.
        Keys include:
        - 'charge': Peptide charge state (tensor of integers)
        - 'precursor_mz': Precursor mass-to-charge ratio (tensor of floats)
        - 'rt': Retention time (tensor of floats)
        - 'mods': Peptide modifications (list of strings)
        - 'mod_sites': Modification sites (list of strings)
        - 'sequence': Peptide sequence (list of strings)
        - 'nAA': Number of amino acids in the peptide (tensor of integers)
        - 'mzs': Mass-to-charge ratios of fragment ions (tensor of floats)
        - 'intensities': Intensities of fragment ions (tensor of floats)

    reverse : bool
        Whether to reverse the peptide sequence.

    Returns
    -------
    dict
        Dictionary with at least the following keys:

        - ``spectra`` (torch.Tensor): padded spectra, shape (batch, n_peaks, 2)
        - ``precursors`` (torch.Tensor): precursor neutral mass / charge / m/z, shape (batch, 3)
        - ``seq_tokens`` (torch.Tensor): tokenised peptide sequences, shape (batch, L)
        - ``spec_idx`` (torch.Tensor): spectrum indices, shape (batch,)
    """
    fixed_data = {k: [] for k in batch[0] if k not in ["mzs", "intensities"]}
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

    precursors = torch.stack(
        [
            neutral_mass.float(),
            fixed_data["charge"].float(),
            fixed_data["precursor_mz"].float(),
        ],
        dim=-1,
    )
    batch_converter = BatchConverter(alphabet, truncation_seq_length=100)
    _sequences, tokenized_sequence = batch_converter.process_batch(fixed_data)

    return cast(
        "BatchDict",
        {
            "spectra": mzs_intensities,
            "precursors": precursors,
            "seq_tokens": tokenized_sequence,
            "spec_idx": torch.tensor(fixed_data["spec_idx"], dtype=torch.long),
        },
    )
