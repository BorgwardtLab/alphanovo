import torch

from alphanovo.tokenizers.direction import DecodeDirection, order_token_ids, validate_decode_direction
from alphanovo.tokenizers.tokenizers import Alphabet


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
    decode_direction : DecodeDirection, optional
        Biological token order used to construct checkpoint targets.

    Attributes
    ----------
    alphabet : Alphabet
        The Alphabet instance used for tokenization.
    truncation_seq_length : int or None
        Maximum sequence length for truncation.
    decode_direction : DecodeDirection
        Biological token order used by the checkpoint.
    """

    def __init__(
        self,
        alphabet: "Alphabet",
        *,
        truncation_seq_length: int | None = None,
        decode_direction: DecodeDirection = "n_to_c",
    ) -> None:
        self.alphabet = alphabet
        self.truncation_seq_length = truncation_seq_length
        self.decode_direction = validate_decode_direction(decode_direction)

    def __call__(self, batch: dict[str, list[str]]) -> tuple[list[str], torch.Tensor]:
        """
        Convert a batch of sequences to token indices.

        Parameters
        ----------
        batch : Dict[str, List[str]]
            Dictionary containing 'sequence', 'mods', and 'mod_sites' keys.

        Returns
        -------
        tuple
            A tuple containing the original sequences and a tensor of token indices.
        """
        sequences = batch["sequence"]
        mods = batch["mods"]
        mod_sites = batch["mod_sites"]

        batch_size = len(sequences)
        seq_encoded_list = [
            self.alphabet.encode(seq, mod, pos) for seq, mod, pos in zip(sequences, mods, mod_sites, strict=False)
        ]
        seq_encoded_list = [order_token_ids(seq, self.decode_direction) for seq in seq_encoded_list]

        seq_encoded_list = [[self.alphabet.cls_idx, *seq, self.alphabet.eos_idx] for seq in seq_encoded_list]

        if self.truncation_seq_length:
            seq_encoded_list = [seq[: self.truncation_seq_length] for seq in seq_encoded_list]

        max_len = max(len(seq) for seq in seq_encoded_list)
        tokens = torch.full((batch_size, max_len), self.alphabet.padding_idx, dtype=torch.long)

        for i, seq in enumerate(seq_encoded_list):
            tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return sequences, tokens

    def process_batch(self, batch: dict[str, list[str]]) -> tuple[list[str], torch.Tensor]:
        """
        Process a batch of peptide data, applying modifications and converting to token indices.

        Parameters
        ----------
        batch : Dict[str, List[str]]
            Dictionary containing 'sequence', 'mods', and 'mod_sites' keys.

        Returns
        -------
        tuple
            A tuple containing the original sequences and a tensor of token indices.
        """
        return self(batch)
