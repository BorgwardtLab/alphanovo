"""Test utility functions for encoding peptides."""

import torch

from alphanovo.tokenizers import Alphabet


def encode_peptides(alphabet: Alphabet, peptides: list[str]) -> torch.Tensor:
    """Batch of encoded peptides with padding.

    This is a regular function that can be called directly or imported in test files.

    Parameters
    ----------
    alphabet : Alphabet
        The alphabet instance for tokenization.
    peptides : list[str]
        List of peptide sequences to encode.

    Returns
    -------
    torch.Tensor
        Tensor of shape (batch_size, seq_len) containing encoded peptides
        with CLS token, EOS token, and padding.
    """
    encoded = []
    token_lengths = []

    for peptide in peptides:
        tokens = [] if not peptide else alphabet.encode(peptide, mods="", positions="")
        encoded.append(tokens)
        token_lengths.append(len(tokens))

    max_len = max(token_lengths) if token_lengths else 0
    if max_len == 0:
        max_len = 1

    padded_sequences = []
    for tokens in encoded:
        padded = tokens + [alphabet.tok_to_idx["<pad>"]] * (max_len - len(tokens))
        padded_sequences.append(padded)

    final_sequences = []
    for seq in padded_sequences:
        seq_with_cls = [alphabet.cls_idx, *seq]

        pad_start = next(
            (i for i, x in enumerate(seq_with_cls) if x == alphabet.padding_idx),
            len(seq_with_cls),
        )
        seq_with_cls.insert(pad_start, alphabet.eos_idx)
        final_sequences.append(seq_with_cls)

    return torch.tensor(final_sequences)
