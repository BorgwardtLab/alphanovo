"""tokenizers.py.

This module contains the Alphabet class, which is used to tokenize and encode
peptide sequences.
"""

from typing import cast

import torch
from alphabase.constants.atom import MASS_H2O, MASS_PROTON

from alphanovo.constants import MASS_EQUIVALENCES, MASSES, SMILES_EQUIVALENCES, TOKENS


class Alphabet:
    """A class for tokenizing and encoding peptide sequences."""

    def __init__(
        self,
        tokens: list[str] = TOKENS,
        smiles_equivalences: dict[str, str] = SMILES_EQUIVALENCES,
        mass_equivalences: dict[str, str] = MASS_EQUIVALENCES,
        masses: dict[str, float] = MASSES,
        *,
        reverse: bool = False,
    ) -> None:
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

        # Vanilla (non-modified) amino acid indices
        # These are tokens that are not special tokens and don't contain "@" (modifications)
        self.vanilla_aa_indices = torch.tensor(
            [
                idx
                for tok, idx in self.tok_to_idx.items()
                if idx not in self.special_indices and "@" not in tok and len(tok) == 1
            ],
            dtype=torch.long,
        )

        self.mass_equivalences = mass_equivalences
        self.mass_equivalences_idx = {
            self.tok_to_idx[orig]: self.tok_to_idx[equiv] for orig, equiv in mass_equivalences.items()
        }
        self.smiles_equivalences = smiles_equivalences
        self.reverse = reverse
        self.masses = masses
        self.idx_to_mass = self._create_idx_to_mass(masses)
        self.idx_to_tok = self._create_idx_to_tok(self.tok_to_idx)
        self.idx_to_single_char = self._create_idx_to_single_char(self.idx_to_tok)
        self.mod_to_unmod_idx = self._create_mod_to_unmod_idx(self.tok_to_idx, self.smiles_equivalences)
        self.modification_indices = torch.tensor(
            [idx for tok, idx in self.tok_to_idx.items() if "@" in tok and tok not in self.smiles_equivalences]
        )
        self.unmapped_modification_indices = {
            idx for idx in self.modification_indices.tolist() if idx not in self.mod_to_unmod_idx
        }
        self.token_masses = torch.zeros(self.vocab_size, dtype=torch.float32)
        for idx, aa in self.idx_to_tok.items():
            self.token_masses[idx] = self.masses.get(aa, 100)
        self.aa_neg_mass = [aa for aa, mass in self.masses.items() if mass < 0]
        self.n_term = torch.tensor(
            [self.tok_to_idx[aa] for aa in self.masses if "@Any_N-term" in aa],
            dtype=torch.long,
        )

    @staticmethod
    def _create_tok_to_idx(tokens: list[str], smiles_equivalences: dict[str, str]) -> dict[str, int]:
        """
        Create a mapping from tokens to indices, handling token equivalences.
        This returns a contiguously mapping from tokens to indices.

        Args:
            tokens: List of tokens to be indexed.
            equivalences: Dictionary mapping equivalent tokens to their target tokens.

        Returns
        -------
            Dictionary mapping from tokens to their indices.

        Raises
        ------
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
                raise ValueError(f"Target token {target_tok} not found in tokens")
            tok_to_idx[equiv_tok] = tok_to_idx[target_tok]

        return tok_to_idx

    @staticmethod
    def _create_idx_to_tok(tok_to_idx: dict[str, int]) -> dict[int, str]:
        """
        Create a mapping from indices to tokens.

        Args:
            tok_to_idx: Dictionary mapping tokens to indices.

        Returns
        -------
            Dictionary mapping indices to tokens.
        """
        idx_to_tok = {}
        for tok, i in tok_to_idx.items():
            if i not in idx_to_tok:
                idx_to_tok[i] = tok
        return idx_to_tok

    @staticmethod
    def _create_mod_to_unmod_idx(tok_to_idx: dict[str, int], smiles_equivalences: dict[str, str]) -> dict[int, int]:
        """
        Create a mapping from modified tokens to their unmodified counterparts.
        """
        mod_to_unmod_idx = {}
        for token, mod_idx in tok_to_idx.items():
            if token in smiles_equivalences:
                continue
            if "@" in token:
                parts = token.split("@")
                unmod_token = parts[-1].strip("]")
                if len(unmod_token) == 1 and mod_idx not in smiles_equivalences:
                    unmod_idx = tok_to_idx[unmod_token]
                    mod_to_unmod_idx[mod_idx] = unmod_idx
        return mod_to_unmod_idx

    def _create_idx_to_mass(self, masses: dict[str, float]) -> dict[int, float]:
        idx_to_mass = {}
        for tok, i in self.tok_to_idx.items():
            idx_to_mass[i] = masses.get(tok, 0.0)
        return idx_to_mass

    def _create_idx_to_single_char(self, idx_to_tok: dict[int, str]) -> dict[int, str]:
        """
        Create a mapping from indices to single characters, using ASCII
        characters for longer tokens.
        Raises an error if there are any character collisions.

        Args:
            idx_to_tok: Dictionary mapping indices to tokens

        Returns
        -------
            Dictionary mapping indices to single characters

        Raises
        ------
            ValueError: If there are any character collisions or if we run out
                of available characters
        """
        idx_to_single_char = {}
        used_chars = set()
        available_chars = [
            chr(i)
            for i in range(33, 127)
            if (chr(i).isalnum() and not chr(i).isupper()) or chr(i) in "!@#$%^&*()_+-=[]{}|;:,.<>/?"
        ]
        char_idx = 0

        for i, tok in idx_to_tok.items():
            if len(tok) == 1:
                if tok in used_chars:
                    raise ValueError(f"Character collision detected: '{tok}' is already in use")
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
                    raise ValueError(f"Ran out of available characters. Need more characters to represent token: {tok}")

        return idx_to_single_char

    def apply_modifications(self, sequence: str, mods: str, positions: str) -> list:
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
        for mod, position in zip(mods.split(";"), positions.split(";"), strict=False):
            index = int(position)
            if index < 0:
                seq_list.append(f"[{mod}]")
            elif index == 0:
                seq_list = [f"[{mod}]", *seq_list]
            else:
                index -= 1
            seq_list[index] = f"[{mod}]"
        if self.reverse:
            seq_list = seq_list[::-1]
        return seq_list

    def tokenize(self, sequence: str, mods: str, positions: str) -> list[str]:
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
        return self.apply_modifications(sequence, mods, positions)

    def encode(self, sequence: str, mods: str, positions: str) -> list[int]:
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
        return [self.tok_to_idx.get(tok, self.unk_idx) for tok in self.tokenize(sequence, mods, positions)]

    def decode(
        self,
        indices: torch.Tensor,
        *,
        to_mass_equivalent: bool = False,
        remove_special_tokens: bool = False,
        to_single_char: bool = False,
        remove_modifications: bool = False,
    ) -> str | list[str]:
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
            remove_modifications: Whether to remove modifications from the decoded
                sequence. Defaults to False.

        Returns
        -------
            The decoded peptide sequence as a string.
        """
        if remove_special_tokens:
            indices = self._remove_special_tokens(indices)
        if to_mass_equivalent:
            indices = self._decode_to_mass_equivalent(indices)
        if remove_modifications:
            indices = self._remove_modified_residues(indices)

        def _decode(indices: torch.Tensor) -> str:
            if to_single_char:
                return "".join([self.idx_to_single_char[i.item()] for i in indices])
            return "".join([self.idx_to_tok[i.item()] for i in indices])

        if isinstance(indices, list) or indices.dim() == 2:
            return [_decode(seq) for seq in indices]  # type: ignore[invalid-argument-type] TODO (types): seq can be int when indices is list[int], but _decode expects Tensor
        return _decode(indices)  # type: ignore[invalid-argument-type] # TODO: stick to one method signature, e.g. by adding ,{"missing_columns": []}

    def remove_special_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Remove special tokens (CLS, PAD, EOS) from a tensor of token indices.

        Args:
            indices: A tensor of token indices.

        Returns
        -------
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

        Returns
        -------
            torch.Tensor: The tensor with mass-equivalent token indices, same shape as input
        """
        for original_idx, equivalent_idx in self.mass_equivalences_idx.items():
            mask = indices == original_idx
            indices[mask] = equivalent_idx

        return indices

    def _remove_special_tokens(self, tokens: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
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
            mask = (tokens != self.cls_idx) & (tokens != self.padding_idx) & (tokens != self.eos_idx)
            filtered_tokens = []
            for i, seq in enumerate(tokens):
                seq_mask = mask[i]

                if self.eos_idx in seq:
                    eos_positions = (seq == self.eos_idx).nonzero(as_tuple=True)[0]
                    if len(eos_positions) > 0:
                        first_eos_pos = eos_positions[0]
                        before_eos_mask = torch.arange(len(seq), device=seq.device) < first_eos_pos
                        seq_mask = seq_mask & before_eos_mask

                filtered_tokens.append(seq[seq_mask])
            return filtered_tokens
        mask = (tokens != self.cls_idx) & (tokens != self.padding_idx) & (tokens != self.eos_idx)

        if self.eos_idx in tokens:
            eos_positions = (tokens == self.eos_idx).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                first_eos_pos = eos_positions[0]
                before_eos_mask = torch.arange(len(tokens), device=tokens.device) < first_eos_pos
                mask = mask & before_eos_mask

        return tokens[mask]

    def _remove_modified_residues(self, indices: torch.Tensor) -> torch.Tensor:
        """
        This function does two things:
        1. it swaps modified residues for their unmodified counterparts
        2. it removes any modification token that does not have a corresponding unmodified residue
        """
        stripped_indices = indices.clone()
        for mod_idx, unmod_idx in self.mod_to_unmod_idx.items():
            stripped_indices[stripped_indices == mod_idx] = unmod_idx

        mask = torch.ones_like(stripped_indices, dtype=torch.bool)
        for idx in self.unmapped_modification_indices:
            mask = mask & (stripped_indices != idx)

        return stripped_indices[mask]

    def pad_to_length(self, tokens: torch.Tensor | list[torch.Tensor], length: int) -> torch.Tensor:
        """
        Pad or truncate token sequences to a specified length.

        This function ensures that all token sequences have the same length by either:
        - Padding shorter sequences with padding tokens (<pad>)
        - Truncating longer sequences to the specified length

        Parameters
        ----------
        tokens : torch.Tensor | list[torch.Tensor]
            Input token sequences. Can be:
            - 1D tensor: single sequence of shape (sequence_length,)
            - 2D tensor: batch of sequences of shape (batch_size, sequence_length)
            - 3D tensor: beam search results of shape (batch_size, num_beams, sequence_length)
            - list[torch.Tensor]: list of 1D tensors of varying lengths
        length : int
            Target length for all sequences. Sequences longer than this will be
            truncated, shorter sequences will be padded.

        Returns
        -------
        torch.Tensor
            Padded/truncated sequences. Shape depends on input:
            - 1D input: (length,)
            - 2D input: (batch_size, length)
            - 3D input: (batch_size, num_beams, length)
            - list input: (batch_size, length)

        Raises
        ------
        ValueError
            If input tensor has more than 3 dimensions.

        Examples
        --------
        >>> alphabet = Alphabet()
        >>> # Single sequence
        >>> seq = torch.tensor([1, 2, 3])
        >>> padded = alphabet.pad_to_length(seq, 5)
        >>> print(padded)  # tensor([1, 2, 3, 0, 0])  # assuming 0 is padding_idx

        >>> # Batch of sequences
        >>> batch = torch.tensor([[1, 2, 0], [3, 4, 5]])
        >>> padded = alphabet.pad_to_length(batch, 4)
        >>> print(padded)  # tensor([[1, 2, 0, 0], [3, 4, 5, 0]])

        >>> # Beam search results (batch_size=2, num_beams=3, seq_len=4)
        >>> beams = torch.randint(0, 10, (2, 3, 4))
        >>> padded = alphabet.pad_to_length(beams, 6)
        >>> print(padded.shape)  # torch.Size([2, 3, 6])
        """
        if isinstance(tokens, torch.Tensor):
            tensor: torch.Tensor = tokens  # Explicitly narrow type for type checker
            if tensor.dim() == 1:
                current_length = tensor.size(0)
                result = (
                    tensor[:length]
                    if length <= current_length
                    else torch.cat(
                        [
                            tensor,
                            torch.full(
                                (length - current_length,), self.padding_idx, dtype=tensor.dtype, device=tensor.device
                            ),
                        ],
                        dim=0,
                    )
                )
            elif tensor.dim() == 2:
                B, current_length = tensor.size()  # noqa: N806
                result = (
                    tensor[:, :length]
                    if length <= current_length
                    else torch.cat(
                        [
                            tensor,
                            torch.full(
                                (B, length - current_length), self.padding_idx, dtype=tensor.dtype, device=tensor.device
                            ),
                        ],
                        dim=1,
                    )
                )
            elif tensor.dim() == 3:
                B, N, current_length = tensor.size()  # noqa: N806
                result = (
                    tensor[:, :, :length]
                    if length <= current_length
                    else torch.cat(
                        [
                            tensor,
                            torch.full(
                                (B, N, length - current_length),
                                self.padding_idx,
                                dtype=tensor.dtype,
                                device=tensor.device,
                            ),
                        ],
                        dim=2,
                    )
                )
            else:
                raise ValueError(f"tokens must be 1D, 2D, or 3D, got {tensor.dim()}D")
            return result
        # list[Tensor] path: pad each, then stack
        padded = []
        for t in tokens:
            if t.size(0) >= length:
                padded.append(t[:length])
            else:
                pad = torch.full((length - t.size(0),), self.padding_idx, dtype=t.dtype, device=t.device)
                padded.append(torch.cat([t, pad], dim=0))
        return torch.stack(padded, dim=0)

    def calc_mass_batch_from_tokens(self, token_sequences: torch.Tensor, charges: torch.Tensor) -> torch.Tensor:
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

        token_masses = self.token_masses.to(device)[token_sequences]

        token_masses = token_masses * valid_tokens_mask.float()
        sequence_masses = token_masses.sum(dim=1)
        sequence_masses += MASS_H2O
        return (sequence_masses + charges * MASS_PROTON) / charges

    def get_sequence_mass(self, token_sequence: torch.Tensor | list[int], charge: int) -> float:
        """Calculate the m/z of **one** tokenised peptide sequence.

        Parameters
        ----------
        token_sequence : torch.Tensor | list[int]
            A 1-dimensional tensor **or** Python list containing token IDs that
            represent the peptide.
        charge : int
            The precursor charge.

        Returns
        -------
        float
            The calculated m/z of the peptide.
        """
        if isinstance(token_sequence, list):
            token_sequence = torch.tensor(token_sequence, dtype=torch.long)
        device = token_sequence.device

        valid_mask = cast(
            "torch.Tensor",
            (token_sequence != self.padding_idx) & (token_sequence != self.cls_idx) & (token_sequence != self.eos_idx),
        )

        per_token_mass = self.token_masses.to(device)[token_sequence] * valid_mask.float()

        sequence_mass = per_token_mass.sum() + MASS_H2O

        if charge is not None and charge != 0:
            sequence_mass = (sequence_mass + charge * MASS_PROTON) / charge

        return float(sequence_mass)

    @property
    def vocab_size(self) -> int:
        """
        This is the size of the vocabulary accounting for smiles equivalences.
        """
        return len(self.idx_to_tok)
