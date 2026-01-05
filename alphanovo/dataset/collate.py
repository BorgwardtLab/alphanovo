from typing import Any, cast

import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.types import BatchDict
from alphanovo.tokenizers import Alphabet, BatchConverter


def custom_collate(batch: list[dict[str, Any]], alphabet: Alphabet, *, include_rt: bool = False) -> BatchDict:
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
        - 'rt_norm': Normalized retention time (tensor of floats, optional)
        - 'mods': Peptide modifications (list of strings)
        - 'mod_sites': Modification sites (list of strings)
        - 'sequence': Peptide sequence (list of strings)
        - 'nAA': Number of amino acids in the peptide (tensor of integers)
        - 'mzs': Mass-to-charge ratios of fragment ions (tensor of floats)
        - 'intensities': Intensities of fragment ions (tensor of floats)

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

    # Build precursors tensor with optional RT
    precursor_features = [
        neutral_mass.float(),
        fixed_data["charge"].float(),
        fixed_data["precursor_mz"].float(),
    ]

    if include_rt:
        # Use rt_norm if available, otherwise fall back to rt and normalize
        if "rt_norm" in fixed_data:
            rt_values = fixed_data["rt_norm"].float()
        elif "rt" in fixed_data:
            rt_values = fixed_data["rt"].float()
            # Normalize to [0, 1] range within batch
            rt_max = rt_values.max()
            rt_values = rt_values / rt_max if rt_max > 0 else rt_values * 0 + 1.0
        else:
            # No RT data available - use zeros
            rt_values = torch.zeros_like(neutral_mass)
        precursor_features.append(rt_values)

    precursors = torch.stack(precursor_features, dim=-1)
    batch_converter = BatchConverter(alphabet, truncation_seq_length=100)
    _sequences, tokenized_sequence = batch_converter.process_batch(fixed_data)

    return cast(
        "BatchDict",
        {
            "spectra": mzs_intensities,
            "precursors": precursors,
            "gt_tokens": tokenized_sequence,
            "spec_idx": torch.tensor(fixed_data["spec_idx"], dtype=torch.long),
        },
    )
