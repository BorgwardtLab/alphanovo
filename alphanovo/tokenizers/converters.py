from typing import NotRequired, TypedDict

import torch

from alphanovo.tokenizers.tokenizers import Alphabet


class PeptideBatch(TypedDict):
    """Peptide labels and optional spectrum identifiers for batch encoding."""

    sequence: list[str]
    mods: list[str]
    mod_sites: list[str]
    source_file: NotRequired[list[str]]
    spec_idx: NotRequired[torch.Tensor]


class BatchConverter:
    """
    A class for converting batches of peptide sequences to token indices.

    This class provides methods for encoding peptide sequences, including
    special tokens and handling modifications.

    Parameters
    ----------
    alphabet : Alphabet
        An instance of the Alphabet class for tokenization.
    truncation_seq_length : int, optional
        Maximum sequence length. Sequences longer than this will be truncated.

    Attributes
    ----------
    alphabet : Alphabet
        The Alphabet instance used for tokenization.
    truncation_seq_length : int or None
        Maximum sequence length for truncation.
    """

    def __init__(
        self,
        alphabet: "Alphabet",
        *,
        truncation_seq_length: int | None = None,
    ) -> None:
        self.alphabet = alphabet
        self.truncation_seq_length = truncation_seq_length

    def __call__(self, batch: PeptideBatch) -> tuple[list[str], torch.Tensor]:
        """
        Convert a batch of sequences to token indices.

        Parameters
        ----------
        batch : PeptideBatch
            Dictionary containing 'sequence', 'mods', and 'mod_sites' keys.
            Encoding errors include the batch position and any supplied
            'source_file' and 'spec_idx'. InMemoryDataset supplies the row index
            in the loaded dataset as 'spec_idx'.

        Returns
        -------
        tuple
            A tuple containing the original sequences and a tensor of token indices.
        """
        sequences = batch["sequence"]
        mods = batch["mods"]
        mod_sites = batch["mod_sites"]

        batch_size = len(sequences)
        seq_encoded_list = []
        for batch_idx, (seq, mod, pos) in enumerate(zip(sequences, mods, mod_sites, strict=False)):
            try:
                seq_encoded_list.append(self.alphabet.encode(seq, mod, pos))
            except ValueError as error:
                error.add_note(_encoding_error_note(batch, batch_idx))
                raise
        seq_encoded_list = [[self.alphabet.cls_idx, *seq, self.alphabet.eos_idx] for seq in seq_encoded_list]

        if self.truncation_seq_length:
            seq_encoded_list = [seq[: self.truncation_seq_length] for seq in seq_encoded_list]

        max_len = max(len(seq) for seq in seq_encoded_list)
        tokens = torch.full((batch_size, max_len), self.alphabet.padding_idx, dtype=torch.long)

        for i, seq in enumerate(seq_encoded_list):
            tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return sequences, tokens

    def process_batch(self, batch: PeptideBatch) -> tuple[list[str], torch.Tensor]:
        """
        Process a batch of peptide data, applying modifications and converting to token indices.

        Parameters
        ----------
        batch : PeptideBatch
            Peptide labels and optional spectrum identifiers, as in :meth:`__call__`.

        Returns
        -------
        tuple
            A tuple containing the original sequences and a tensor of token indices.
        """
        return self(batch)


def _encoding_error_note(batch: PeptideBatch, batch_idx: int) -> str:
    """Identify the peptide that failed to encode using the supplied batch metadata."""
    context = [f"batch_idx={batch_idx}"]
    if "source_file" in batch:
        context.append(f"source_file={batch['source_file'][batch_idx]!r}")

    if "spec_idx" in batch:
        context.append(
            f"spec_idx={int(batch['spec_idx'][batch_idx])} (row index in the loaded dataset for InMemoryDataset)"
        )

    return f"Peptide encoding failed for {', '.join(context)}"
