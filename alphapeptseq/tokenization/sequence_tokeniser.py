from typing import List

import torch
from alphabase.constants.aa import AA_ASCII_MASS, AA_DF, aa_formula
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_DF

amino_acids = aa_formula[aa_formula["smiles"].notna()].index.tolist()
mod_df = MOD_DF
allowed = {
    "Acetyl@Any_N-term",
    "Acetyl@K",
    "Acetyl@Protein_N-term",
    "Carbamidomethyl@C",
    "Deamidated@N",
    "Deamidated@Q",
    "GG@K",
    "GG@Protein_N-term",
    "Gln->pyro-Glu@Q^Any_N-term",
    "Glu->pyro-Glu@E^Any_N-term",
    "Oxidation@M",
    "Phospho@S",
    "Phospho@T",
    "Amidated@Any_C-term",
}

mod_df = mod_df[mod_df["mod_name"].isin(allowed)]
modifications = {
    f"[{name}]": mass for name, mass in zip(mod_df["mod_name"], mod_df["mass"])
}

tokens = ["<pad>", "<unk>", "<cls>", "<sep>", "<eos>", "<mask>"]
tokens.extend(amino_acids)
tokens.extend(modifications.keys())

aa_df = AA_DF[
    AA_DF["aa"].isin(
        [
            "A",
            "C",
            "D",
            "E",
            "F",
            "G",
            "H",
            "I",
            "J",
            "K",
            "L",
            "M",
            "N",
            "O",
            "P",
            "Q",
            "R",
            "S",
            "T",
            "U",
            "V",
            "W",
            "Y",
        ]
    )
]
aa_comps = {
    f"{name}": formula for name, formula in zip(aa_df["aa"], aa_df["formula"])
}
aa_comps.update(
    {
        f"[{name}]": formula
        for name, formula in zip(mod_df["mod_name"], mod_df["composition"])
    }
)


def update_masses_dict(masses_dict, modifications):
    """
    Update the masses dictionary with the masses of the modifications.
    """
    for mod, mass in modifications.items():
        _mod_name, location = mod[1:-1].split("@")
        if location in amino_acids or "^" in location:
            # For AA modifications or special cases like 'Q^Any_N-term'
            base_aa = location.split("^")[0] if "^" in location else location
            masses_dict[mod] = masses_dict[base_aa] + mass
        else:
            # For terminal modifications
            masses_dict[mod] = mass
    return masses_dict


masses_dict = {aa: AA_ASCII_MASS[ord(aa)] for aa in amino_acids}
masses_dict = update_masses_dict(masses_dict, modifications)


class Alphabet:
    """
    A class for tokenizing and encoding peptide sequences.
    """

    def __init__(self, tokens, reverse: bool = False):
        self.tokens = tokens
        self.tok_to_idx = {tok: i for i, tok in enumerate(tokens)}
        self.idx_to_tok = {i: tok for i, tok in enumerate(tokens)}
        self.padding_idx = self.tok_to_idx["<pad>"]
        self.cls_idx = self.tok_to_idx["<cls>"]
        self.eos_idx = self.tok_to_idx["<eos>"]
        self.mask_idx = self.tok_to_idx["<mask>"]
        self.unk_idx = self.tok_to_idx["<unk>"]
        self.reverse = reverse
        self.masses = masses_dict
        num_tokens = len(self.idx_to_tok)
        self.token_masses = torch.zeros(num_tokens, dtype=torch.float32)
        for idx, aa in self.idx_to_tok.items():
            self.token_masses[idx] = self.masses.get(aa, 100)

    def apply_modifications(
        self, sequence: str, mods: str, positions: str
    ) -> list:
        """
        Apply modifications to a peptide sequence.

        Parameters
        ----------
        sequence : str
            The original peptide sequence.
        mods : str
            String of modifications separated by semicolons.
        positions : str
            String of positions for the modifications, separated by semicolons.

        Returns
        -------
        list
            The modified peptide sequence with modifications in square brackets.
        """
        if not mods:
            return list(sequence)
        seq_list = list(sequence)
        for mod, position in zip(mods.split(";"), positions.split(";")):
            index = int(position)
            if index < 0:
                seq_list.append(f"[{mod}]")
            elif index == 0:
                seq_list = [f"[{mod}]"] + seq_list
            else:
                index -= 1
            seq_list[index] = f"[{mod}]"
        if self.reverse:
            seq_list = seq_list[::-1]
        return seq_list

    def tokenize(self, sequence: str, mods: str, positions: str):
        """
        Tokenize a peptide sequence with modifications.

        Parameters
        ----------
        sequence : str
            The peptide sequence to tokenize.
        mods : str
            String of modifications separated by semicolons.
        positions : str
            String of positions for the modifications, separated by semicolons.

        Returns
        -------
        list
            A list of tokens (amino acids and modifications).
        """
        modified_sequence = self.apply_modifications(sequence, mods, positions)
        return modified_sequence

    def encode(self, sequence: str, mods: str, positions: str):
        """
        Encode a peptide sequence with modifications to token indices.

        Parameters
        ----------
        sequence : str
            The peptide sequence to encode.
        mods : str
            String of modifications separated by semicolons.
        positions : str
            String of positions for the modifications, separated by semicolons.

        Returns
        -------
        list
            A list of token indices.
        """
        return [
            self.tok_to_idx.get(tok, self.unk_idx)
            for tok in self.tokenize(sequence, mods, positions)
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
        return "".join(
            [self.tokens[i] for i in indices if i < len(self.tokens)]
        )

    def calc_mass(
        self, sequence: str, mods: str, positions: str, charge: int = None
    ) -> float:
        """
        Calculate the mass of a peptide sequence with modifications.

        Parameters
        ----------
        sequence : str
            The peptide sequence.
        mods : str
            String of modifications separated by semicolons.
        positions : str
            String of positions for the modifications, separated by semicolons.
        charge : int, optional
            The charge used to compute m/z. Otherwise the neutral peptide mass

        Returns
        -------
        float
            The computed mass or m/z.
        """
        tokens = self.tokenize(sequence, mods, positions)
        calc_mass = (
            sum(
                [
                    self.masses.get(aa, 100)
                    for aa in tokens
                    if aa in self.tok_to_idx
                ]
            )
            + MASS_H2O
        )
        if charge is not None:
            calc_mass = (calc_mass + charge * MASS_PROTON) / charge

        return calc_mass

    def calc_mass_batch_from_tokens(
        self, token_sequences: torch.Tensor, charges: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate masses for a batch of token sequences.

        Parameters
        ----------
        token_sequences : torch.Tensor
            A 2D tensor of token IDs. Shape: (batch_size, max_seq_length)
        charges : torch.Tensor
            A 1D tensor of charge states. Shape: (batch_size,)

        Returns
        -------
        torch.Tensor
            A 1D tensor of calculated masses (m/z values). Shape: (batch_size,)
        """
        device = token_sequences.device
        valid_tokens_mask = (
            (token_sequences != self.padding_idx)
            & (token_sequences != self.cls_idx)
            & (token_sequences != self.eos_idx)
        )

        # Get masses for each token
        token_masses = self.token_masses.to(device)[token_sequences]

        # Zero out masses for invalid tokens
        token_masses = token_masses * valid_tokens_mask.float()
        sequence_masses = token_masses.sum(dim=1)
        sequence_masses += MASS_H2O
        mz_values = (sequence_masses + charges * MASS_PROTON) / charges

        return mz_values

    @property
    def vocab_size(self):
        return len(self.tokens)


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

    def __call__(self, batch: dict[str, List[str]]):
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
            self.alphabet.encode(seq, mod, pos)
            for seq, mod, pos in zip(sequences, mods, mod_sites)
        ]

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

    def process_batch(self, batch: dict[str, List[str]]):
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
