from typing import Any, cast

import torch
from alphabase.constants.atom import MASS_PROTON
from torch.nn.utils.rnn import pad_sequence

from alphanovo.dataset.types import BatchDict
from alphanovo.tokenizers import Alphabet, BatchConverter


class CustomCollate:
    """
    Custom collate class for batching data in a PyTorch DataLoader.

    This class handles variable-length data by padding sequences and organizing
    the batch into a dictionary of tensors. It processes batches of peptide
    spectrum data, including mass-to-charge ratios, intensities, precursor
    information, and sequences.

    Attributes
    ----------
    alphabet : Alphabet
        Alphabet to use for tokenization of peptide sequences.

    Notes
    -----
    The input batch should be a list of dictionaries, each containing data for
    a single peptide spectrum. Expected keys include:
    - 'charge': Peptide charge state (tensor of integers)
    - 'precursor_mz': Precursor mass-to-charge ratio (tensor of floats)
    - 'rt': Retention time (tensor of floats)
    - 'mods': Peptide modifications (list of strings)
    - 'mod_sites': Modification sites (list of strings)
    - 'sequence': Peptide sequence (list of strings)
    - 'nAA': Number of amino acids in the peptide (tensor of integers)
    - 'mzs': Mass-to-charge ratios of fragment ions (tensor of floats)
    - 'intensities': Intensities of fragment ions (tensor of floats)
    """

    def __init__(self, alphabet: Alphabet, contexts: list[torch.Tensor] | None = None) -> None:
        self.alphabet = alphabet
        self.contexts = contexts

    def __call__(self, batch: list[dict[str, Any]]) -> BatchDict:
        fixed_data = {k: [] for k in batch[0] if k not in ["mzs", "intensities"]}
        mzs = []
        intensities = []

        for item in batch:
            for k, v in fixed_data.items():
                v.append(item[k])
            mzs.append(torch.tensor(item["mzs"], dtype=torch.float32))
            intensities.append(torch.tensor(item["intensities"], dtype=torch.float32))

        for k, v in fixed_data.items():
            if isinstance(v[0], (int, float)):
                fixed_data[k] = torch.tensor(v)
            elif isinstance(v[0], str):
                pass
            else:
                fixed_data[k] = torch.tensor(v)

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
        batch_converter = BatchConverter(self.alphabet, truncation_seq_length=100)
        _sequences, tokenized_sequence = batch_converter.process_batch(fixed_data)

        # Context processing
        context_features = torch.empty(0)
        context_indices = torch.empty(0)

        if self.contexts is not None and "context_idx" in fixed_data:
            ctx_indices_tensor = fixed_data["context_idx"].long()
            unique_indices, inverse_indices = torch.unique(ctx_indices_tensor, return_inverse=True)
            selected_contexts = [self.contexts[i] for i in unique_indices.tolist()]
            context_features = torch.stack(selected_contexts)
            context_indices = inverse_indices

        return cast(
            "BatchDict",
            {
                "spectra": mzs_intensities,
                "precursors": precursors,
                "gt_tokens": tokenized_sequence,
                "spec_idx": torch.tensor(fixed_data["spec_idx"], dtype=torch.long),
                "context_features": context_features,
                "context_indices": context_indices,
            },
        )
