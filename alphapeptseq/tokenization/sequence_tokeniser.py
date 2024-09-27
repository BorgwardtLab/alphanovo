import re

import torch
from alphabase.constants.aa import aa_formula

amino_acids = aa_formula[aa_formula["smiles"].notna()].index.tolist()
modifications = [
    "Carbamidomethyl",
    "Oxidation",
    "GlyGly",
    "Deamidated",
    "Gln->pyro-Glu",
    "Glu->pyro-Glu",
    "Phospho",
    "Acetyl",
    "Pyridylethyl",
    "Methylthio",
    "Dicarbamidomethyl",
    "Met->Hse",
]

tokens = amino_acids.copy()
tokens.extend(modifications)
tokens.extend(["<pad>", "<unk>", "<cls>", "<sep>", "<eos>", "<mask>"])


class Alphabet:
    """
    A class for tokenizing and encoding peptide sequences.

    This class provides methods for converting peptide sequences to token
    indices and vice versa, handling both amino acids and modifications.

    Attributes
    ----------
    tokens : list
        List of all possible tokens (amino acids, modifications, and special tokens).
    tok_to_idx : dict
        Mapping of tokens to their corresponding indices.
    padding_idx : int
        Index of the padding token.
    cls_idx : int
        Index of the classification token.
    eos_idx : int
        Index of the end-of-sequence token.
    mask_idx : int
        Index of the mask token.
    unk_idx : int
        Index of the unknown token.
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.tok_to_idx = {tok: i for i, tok in enumerate(tokens)}
        self.padding_idx = self.tok_to_idx["<pad>"]
        self.cls_idx = self.tok_to_idx["<cls>"]
        self.eos_idx = self.tok_to_idx["<eos>"]
        self.mask_idx = self.tok_to_idx["<mask>"]
        self.unk_idx = self.tok_to_idx["<unk>"]

    def tokenize(self, sequence):
        """
        Tokenize a peptide sequence.

        Parameters
        ----------
        sequence : str
            The peptide sequence to tokenize.

        Returns
        -------
        list
            A list of tokens (amino acids and modifications).
        """
        pattern = r"([A-Z])(?:\[([^\]]+)\])?"
        return [
            token
            for match in re.finditer(pattern, sequence)
            for token in match.groups()
            if token
        ]

    def encode(self, sequence):
        """
        Encode a peptide sequence to token indices.

        Parameters
        ----------
        sequence : str
            The peptide sequence to encode.

        Returns
        -------
        list
            A list of token indices.
        """
        return [
            self.tok_to_idx.get(tok, self.unk_idx) for tok in self.tokenize(sequence)
        ]

    def decode(self, indices):
        """
        Decode token indices back to a peptide sequence.

        Parameters
        ----------
        indices : list
            A list of token indices.

        Returns
        -------
        str
            The decoded peptide sequence.
        """
        tokens = [self.tokens[i] for i in indices if i < len(self.tokens)]
        sequence = ""
        i = 0
        while i < len(tokens):
            if tokens[i] in amino_acids:
                if i + 1 < len(tokens) and tokens[i + 1] in modifications:
                    sequence += f"{tokens[i]}[{tokens[i+1]}]"
                    i += 2
                else:
                    sequence += tokens[i]
                    i += 1
            else:
                sequence += tokens[i]
                i += 1
        return sequence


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

    def __init__(self, alphabet, truncation_seq_length: int = None):
        self.alphabet = alphabet
        self.truncation_seq_length = truncation_seq_length

    def __call__(self, sequences: list[str]):
        """
        Convert a batch of sequences to token indices.

        Parameters
        ----------
        sequences : list of str
            List of peptide sequences to convert.

        Returns
        -------
        tuple
            A tuple containing the original sequences and a tensor of token indices.
        """
        batch_size = len(sequences)
        seq_encoded_list = [self.alphabet.encode(seq_str) for seq_str in sequences]

        seq_encoded_list = [
            [self.alphabet.cls_idx] + seq + [self.alphabet.eos_idx]
            for seq in seq_encoded_list
        ]

        if self.truncation_seq_length:
            seq_encoded_list = [
                seq[: self.truncation_seq_length] for seq in seq_encoded_list
            ]

        max_len = max(len(seq) for seq in seq_encoded_list)
        tokens = torch.full(
            (batch_size, max_len), self.alphabet.padding_idx, dtype=torch.long
        )

        for i, seq in enumerate(seq_encoded_list):
            tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        return sequences, tokens

    @staticmethod
    def apply_modifications(sequence: str, mods: str, positions: str) -> str:
        """
        Apply modifications to a peptide sequence.

        Parameters
        ----------
        sequence : str
            The original peptide sequence.
        mods : str
            String of modifications separated by semicolons, separated by ; in case of multiple modifications.
        positions : str
            String of positions for the modifications, separated by ; in case of multiple modifications.

        Returns
        -------
        str
            The modified peptide sequence.
        """
        if not mods:
            return sequence
        seq_list = list(sequence) + [""]
        for mod, position in zip(mods.split(";"), positions.split(";")):
            ptm, aa = mod.split("@")
            seq_list[int(position)] = f"{aa}[{ptm}]"
        return "".join(seq_list)

    def process_batch(self, batch: dict):
        """
        Process a batch of peptide data, applying modifications and converting to token indices.

        Parameters
        ----------
        batch : dict
            Dictionary containing 'sequence', 'mods', and 'mod_sites' keys.

        Returns
        -------
        tuple
            A tuple containing the modified sequences and a tensor of token indices.
        """
        modified_seq = [
            self.apply_modifications(seq, mods, positions)
            for seq, mods, positions in zip(
                batch["sequence"], batch["mods"], batch["mod_sites"]
            )
        ]
        return self(modified_seq)
