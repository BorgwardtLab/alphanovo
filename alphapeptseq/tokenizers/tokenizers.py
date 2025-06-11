"""tokenizers.py

This module contains the Alphabet class, which is used to tokenize and encode
peptide sequences.
"""

from typing import Dict, List

import torch
from alphabase.constants.atom import MASS_H2O, MASS_PROTON

from alphapeptseq.constants import (
    MASS_EQUIVALENCES,
    MASSES,
    SMILES_EQUIVALENCES,
    TOKENS,
)


class Alphabet:
    """
    A class for tokenizing and encoding peptide sequences.
    """

    def __init__(
        self,
        tokens: List[str] = TOKENS,
        smiles_equivalences: Dict[str, str] = SMILES_EQUIVALENCES,
        mass_equivalences: Dict[str, str] = MASS_EQUIVALENCES,
        masses: Dict[str, float] = MASSES,
        reverse: bool = False,
    ):
        self.tokens = tokens
        self.tok_to_idx = self._create_tok_to_idx(tokens, smiles_equivalences)
        self.padding_idx = self.tok_to_idx["<pad>"]
        self.cls_idx = self.tok_to_idx["<cls>"]
        self.eos_idx = self.tok_to_idx["<eos>"]
        self.mask_idx = self.tok_to_idx["<mask>"]
        self.unk_idx = self.tok_to_idx["<unk>"]

        self.special_indices = {
            self.padding_idx,
            self.cls_idx,
            self.eos_idx,
            self.mask_idx,
            self.unk_idx,
        }

        self.mass_equivalences = mass_equivalences
        self.mass_equivalences_idx = {
            self.tok_to_idx[orig]: self.tok_to_idx[equiv]
            for orig, equiv in mass_equivalences.items()
        }
        self.smiles_equivalences = smiles_equivalences
        self.reverse = reverse
        self.masses = masses
        self.idx_to_mass = self._create_idx_to_mass(masses)
        self.idx_to_tok = self._create_idx_to_tok(self.tok_to_idx)
        self.idx_to_single_char = self._create_idx_to_single_char(
            self.idx_to_tok
        )
        self.token_masses = torch.zeros(self.vocab_size, dtype=torch.float32)
        for idx, aa in self.idx_to_tok.items():
            self.token_masses[idx] = self.masses.get(aa, 100)

    def _create_tok_to_idx(self, tokens, smiles_equivalences):
        """
        Create a mapping from tokens to indices, handling token equivalences.
        This returns a contiguously mapping from tokens to indices.

        Args:
            tokens: List of tokens to be indexed.
            equivalences: Dictionary mapping equivalent tokens to their target tokens.

        Returns:
            Dictionary mapping from tokens to their indices.

        Raises:
            ValueError: If a target token is not found in the tokens list.
        """
        tok_to_idx = {}
        next_idx = 0

        # First pass: assign indices to all non-equivalent tokens
        for tok in tokens:
            if tok not in smiles_equivalences:
                tok_to_idx[tok] = next_idx
                next_idx += 1

        # Second pass: handle equivalences while maintaining contiguous indices
        for equiv_tok, target_tok in smiles_equivalences.items():
            if target_tok not in tok_to_idx:
                raise ValueError(
                    f"Target token {target_tok} not found in tokens"
                )
            tok_to_idx[equiv_tok] = tok_to_idx[target_tok]

        return tok_to_idx

    def _create_idx_to_tok(self, tok_to_idx):
        """
        Create a mapping from indices to tokens.

        Args:
            tok_to_idx: Dictionary mapping tokens to indices.

        Returns:
            Dictionary mapping indices to tokens.
        """
        idx_to_tok = {}
        for tok, i in tok_to_idx.items():
            if i not in idx_to_tok:
                idx_to_tok[i] = tok
        return idx_to_tok

    def _create_idx_to_mass(self, masses):
        idx_to_mass = {}
        for tok, i in self.tok_to_idx.items():
            if tok in masses.keys():
                idx_to_mass[i] = masses[tok]
            else:
                idx_to_mass[i] = 0.0
        return idx_to_mass

    def _create_idx_to_single_char(self, idx_to_tok):
        """
        Create a mapping from indices to single characters, using ASCII
        characters for longer tokens.
        Raises an error if there are any character collisions.

        Args:
            idx_to_tok: Dictionary mapping indices to tokens

        Returns:
            Dictionary mapping indices to single characters

        Raises:
            ValueError: If there are any character collisions or if we run out
                of available characters
        """
        idx_to_single_char = {}
        used_chars = set()
        available_chars = [
            chr(i)
            for i in range(33, 127)
            if chr(i).isalnum()
            and not chr(i).isupper()
            or chr(i) in "!@#$%^&*()_+-=[]{}|;:,.<>/?"
        ]
        char_idx = 0

        for i, tok in idx_to_tok.items():
            if len(tok) == 1:
                if tok in used_chars:
                    raise ValueError(
                        f"Character collision detected: '{tok}' is already in use"
                    )
                idx_to_single_char[i] = tok
                used_chars.add(tok)
            else:
                # For longer tokens, assign next available character
                while char_idx < len(available_chars):
                    next_char = available_chars[char_idx]
                    char_idx += 1
                    if next_char not in used_chars:
                        idx_to_single_char[i] = next_char
                        used_chars.add(next_char)
                        break
                else:
                    # If we've exhausted all available characters
                    raise ValueError(
                        f"Ran out of available characters. Need more characters to represent token: {tok}"
                    )

        return idx_to_single_char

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

    def decode(
        self,
        indices: torch.Tensor | list[int],
        to_mass_equivalent: bool = False,
        remove_special_tokens: bool = False,
        to_single_char: bool = False,
    ):
        """
        Decode token indices back to a peptide sequence.

        Args:
            indices: A list of token indices or a torch.Tensor.
            to_mass_equivalent: Whether to convert tokens to their mass-equivalent
                representatives. Defaults to False.
            remove_special_tokens: Whether to remove special tokens from the decoded
                sequence. Defaults to False.
            to_single_char: Whether to convert tokens to their single character
                equivalents. Defaults to False.

        Returns:
            The decoded peptide sequence as a string.
        """
        if remove_special_tokens:
            indices = self._remove_special_tokens(indices)
        if to_mass_equivalent:
            indices = self._decode_to_mass_equivalent(indices)

        def _decode(indices):
            if to_single_char:
                return "".join(
                    [self.idx_to_single_char[i.item()] for i in indices]
                )
            else:
                return "".join([self.idx_to_tok[i.item()] for i in indices])

        if isinstance(indices, list) or indices.dim() == 2:
            return [_decode(seq) for seq in indices]
        else:
            return _decode(indices)

    def remove_special_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Remove special tokens (CLS, PAD, EOS) from a tensor of token indices.

        Args:
            indices: A tensor of token indices.

        Returns:
            A tensor with special tokens removed.
        """
        return self._remove_special_tokens(indices)

    def _decode_to_mass_equivalent(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Given a tensor of token indices, replace the tokens with their mass equivalent indices.
        Works with both 1D and 2D tensors.

        Args:
            indices: torch.Tensor of token indices, can be either 1D (sequence_length,)
                    or 2D (batch_size, sequence_length)

        Returns:
            torch.Tensor: The tensor with mass-equivalent token indices, same shape as input
        """
        for original_idx, equivalent_idx in self.mass_equivalences_idx.items():
            mask = indices == original_idx
            indices[mask] = equivalent_idx

        return indices

    def _remove_special_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Remove special tokens (CLS, PAD, EOS) from a tensor of token indices.

        Parameters
        ----------
        tokens : torch.Tensor
            A tensor of token indices.

        Returns
        -------
        torch.Tensor
            The tensor with special tokens removed.
        """
        if tokens.dim() == 2:
            mask = (
                (tokens != self.cls_idx)
                & (tokens != self.padding_idx)
                & (tokens != self.eos_idx)
            )
            filtered_tokens = []
            for i, seq in enumerate(tokens):
                seq_mask = mask[i]

                if self.eos_idx in seq:
                    eos_positions = (seq == self.eos_idx).nonzero(
                        as_tuple=True
                    )[0]
                    if len(eos_positions) > 0:
                        first_eos_pos = eos_positions[0]
                        before_eos_mask = (
                            torch.arange(len(seq), device=seq.device)
                            < first_eos_pos
                        )
                        seq_mask = seq_mask & before_eos_mask

                filtered_tokens.append(seq[seq_mask])

            return filtered_tokens
        else:
            mask = (
                (tokens != self.cls_idx)
                & (tokens != self.padding_idx)
                & (tokens != self.eos_idx)
            )

            if self.eos_idx in tokens:
                eos_positions = (tokens == self.eos_idx).nonzero(as_tuple=True)[
                    0
                ]
                if len(eos_positions) > 0:
                    first_eos_pos = eos_positions[0]
                    before_eos_mask = (
                        torch.arange(len(tokens), device=tokens.device)
                        < first_eos_pos
                    )
                    mask = mask & before_eos_mask

            filtered_tokens = tokens[mask]
            return filtered_tokens

    def pad_to_length(
        self, tokens: torch.Tensor | list[torch.Tensor], length: int
    ) -> torch.Tensor | list[torch.Tensor]:
        """
        Pad a tensor of token indices to a specified length.

        Args:
            tokens (torch.Tensor): Input tensor of token indices. Can be 1D (sequence_length,)
                                 or 2D (batch_size, sequence_length)
            length (int): Target length to pad to

        Returns:
            torch.Tensor: Padded tensor with shape (length,) for 1D input
                         or (batch_size, length) for 2D input
        """
        if isinstance(tokens, torch.Tensor):
            if tokens.dim() == 1:
                if tokens.size(0) >= length:
                    return tokens[:length]
            else:
                padding = torch.full(
                    (length - tokens.size(0),),
                    self.padding_idx,
                    dtype=tokens.dtype,
                    device=tokens.device,
                )
                return torch.cat([tokens, padding])
        else:
            result = []
            for tensor in tokens:
                if tensor.size(0) >= length:
                    result.append(tensor[:length])
                else:
                    padding = torch.full(
                        (length - tensor.size(0),),
                        self.padding_idx,
                        dtype=tensor.dtype,
                        device=tensor.device,
                    )
                    result.append(torch.cat([tensor, padding]))
            return result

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

    def get_sequence_mass(self, sequence: str, charge: int | None) -> float:
        """Get the mass of a residue sequence.
        TODO: refactor with calc_mass_batch_from_tokens and calc_mass

        Args:
            sequence (str):
                The residue sequence whose mass to calculate.
                All residues must be in the residue set or
                this will raise a `KeyError`.
            charge (int | None, optional):
                Charge of the sequence to calculate the mass.

        Returns:
            float: The mass of the residue in Daltons.
                   If a charge is specified, returns m/z.
        """
        mass = (
            sum([self.masses.get(residue, 100) for residue in sequence])
            + MASS_H2O
        )
        if charge:
            mass = (mass / charge) + MASS_PROTON
        return float(mass)

    @property
    def vocab_size(self):
        return len(self.tokens)
