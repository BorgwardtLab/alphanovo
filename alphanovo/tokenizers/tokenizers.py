"""tokenizers.py.

This module contains the Alphabet class and tokenization-related utilities.
It transforms biochemical constants into a token-based representation suitable
for neural network models.
"""

from typing import ClassVar, cast

import torch
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES


class Alphabet:
    """A class for tokenizing and encoding peptide sequences."""

    SPECIAL_TOKENS: ClassVar[tuple[str, ...]] = ("<pad>", "<unk>", "<cls>", "<sep>", "<eos>", "<mask>")

    def __init__(
        self,
        amino_acids: list[str] | None = None,
        modifications: dict[str, float] | None = None,
        smiles_equivalences: dict[str, str] | None = None,
    ) -> None:
        # Use defaults from constants module if not provided
        if amino_acids is None:
            amino_acids = AMINO_ACIDS
        if modifications is None:
            modifications = MODIFICATIONS
        if smiles_equivalences is None:
            smiles_equivalences = SMILES_EQUIVALENCES

        # Generate tokens, masses, and mass_equivalences using static methods
        tokens = self._generate_tokens(amino_acids, modifications)
        masses = self._generate_masses(amino_acids, modifications)
        mass_equivalences = self._generate_mass_equivalences(masses)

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
        # Two gathers keep stripping cost independent of the 109-entry modification table; scanning
        # the token tensor once per modification measured as the largest speclib-export cost
        # (9.1 s of 160 s over 15,000 calls). Unmapped modification tokens all contain "@", so no
        # mapped value can collide with a dropped one and the keep mask is defined by original indices.
        self._stripped_token_lookup = torch.arange(self.vocab_size, dtype=torch.long)
        for mod_idx, unmod_idx in self.mod_to_unmod_idx.items():
            self._stripped_token_lookup[mod_idx] = unmod_idx
        self._stripped_token_keep = torch.ones(self.vocab_size, dtype=torch.bool)
        for idx in self.unmapped_modification_indices:
            self._stripped_token_keep[idx] = False
        self._stripped_lookup_by_device: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
        self.token_masses = torch.zeros(self.vocab_size, dtype=torch.float32)
        for idx, aa in self.idx_to_tok.items():
            self.token_masses[idx] = self.masses.get(aa, 100)
        self.aa_neg_mass = [aa for aa, mass in self.masses.items() if mass < 0]
        self.possible_n_term_mod_tokens = torch.tensor(
            [self.tok_to_idx[aa] for aa in self.masses if "@Any_N-term" in aa],
            dtype=torch.long,
        )

    @staticmethod
    def _generate_tokens(amino_acids: list[str], modifications: dict[str, float]) -> list[str]:
        """Generate the complete list of tokens for tokenization.

        This includes special tokens (for padding, masking, etc.), amino acids,
        and post-translational modifications.

        Parameters
        ----------
        amino_acids : list[str]
            List of amino acid single-letter codes.
        modifications : dict[str, float]
            Dictionary of modifications.

        Returns
        -------
        list[str]
            Complete list of tokens including special tokens, amino acids, and modifications.
        """
        tokens = list(Alphabet.SPECIAL_TOKENS)
        tokens.extend(amino_acids)
        tokens.extend(modifications.keys())
        return tokens

    @staticmethod
    def _update_masses_dict(
        masses_dict: dict[str, float], modifications: dict[str, float], amino_acids: list[str]
    ) -> dict[str, float]:
        """Update masses dictionary with modification masses.

        Parameters
        ----------
        masses_dict : dict[str, float]
            Dictionary mapping amino acids to their masses.
        modifications : dict[str, float]
            Dictionary mapping modifications to their mass deltas.
        amino_acids : list[str]
            List of amino acid tokens.

        Returns
        -------
        dict[str, float]
            Updated masses dictionary with modification masses.

        Raises
        ------
        ValueError
            If amino_acids is empty or if a modification references an unknown amino acid.
        """
        if not amino_acids:
            raise ValueError("amino_acids is empty or not properly initialized")

        parsed_locations = [(mod, mass, mod[1:-1].split("@", 1)[1]) for mod, mass in modifications.items()]

        residue_mods = []
        terminal_mods = []
        for mod, mass, location in parsed_locations:
            base_aa = location.split("^", 1)[0]
            if base_aa in amino_acids:
                residue_mods.append((mod, mass, base_aa))
            else:
                terminal_mods.append((mod, mass))

        for mod, mass, base_aa in residue_mods:
            if base_aa not in masses_dict:
                raise ValueError(f"Modification {mod} references unknown amino acid {base_aa}")
            masses_dict[mod] = mass + masses_dict[base_aa]

        masses_dict |= {mod: float(mass) for mod, mass in terminal_mods}

        return masses_dict

    @staticmethod
    def _round_masses(masses_dict: dict[str, float]) -> dict[str, float]:
        """Round masses to 4 decimal places for consistency.

        Parameters
        ----------
        masses_dict : dict[str, float]
            Dictionary of token masses.

        Returns
        -------
        dict[str, float]
            Dictionary with rounded masses.
        """
        for mod, mass in masses_dict.items():
            masses_dict[mod] = round(mass, 4)
        return masses_dict

    @staticmethod
    def _generate_masses(amino_acids: list[str], modifications: dict[str, float]) -> dict[str, float]:
        """Generate complete dictionary of token masses.

        This includes amino acid masses, modification masses, and special tokens
        (which have mass 0).

        Parameters
        ----------
        amino_acids : list[str]
            List of amino acid tokens.
        modifications : dict[str, float]
            Dictionary of modifications and their mass deltas.

        Returns
        -------
        dict[str, float]
            Complete dictionary mapping all tokens to their masses.
        """
        masses_dict = {aa: AA_ASCII_MASS[ord(aa)] for aa in amino_acids}
        masses_dict = Alphabet._update_masses_dict(masses_dict, modifications, amino_acids)
        # Add special tokens with mass 0
        for token in Alphabet.SPECIAL_TOKENS:
            masses_dict[token] = 0.0
        return Alphabet._round_masses(masses_dict)

    @staticmethod
    def _generate_mass_equivalences(masses: dict[str, float]) -> dict[str, str]:
        """Generate dictionary of mass-equivalent tokens.

        This identifies tokens that have the same mass (after rounding to 4 decimal
        places) and maps them to a representative token. This is used during decoding
        to handle mass-based equivalences.

        Note: Masses are already rounded to 4 decimal places by `_round_masses` before
        being passed to this function, so exact equality comparison is sufficient.

        Parameters
        ----------
        masses : dict[str, float]
            Dictionary mapping tokens to their masses (already rounded to 4 decimal places).

        Returns
        -------
        dict[str, str]
            Dictionary mapping tokens to their mass-equivalent representatives.
        """
        mass_equivalences = {}

        mass_groups = {}
        for token, mass in masses.items():
            # Skip special tokens
            if token.startswith("<") and token.endswith(">"):
                continue

            # Since masses are already rounded to 4 decimal places, exact equality is sufficient
            if mass in mass_groups:
                mass_groups[mass].append(token)
            else:
                mass_groups[mass] = [token]

        for group_tokens in mass_groups.values():
            if len(group_tokens) > 1:
                representative = group_tokens[0]
                for token in group_tokens[1:]:
                    mass_equivalences[token] = representative

        return mass_equivalences

    @staticmethod
    def _create_tok_to_idx(tokens: list[str], smiles_equivalences: dict[str, str]) -> dict[str, int]:
        """
        Create a mapping from tokens to indices, handling token equivalences.
        This returns a contiguously mapping from tokens to indices.

        Args:
            tokens: List of tokens to be indexed.
            smiles_equivalences: Dictionary mapping equivalent tokens to their target tokens.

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
                location = token.rsplit("@", 1)[-1].strip("]")
                unmod_token = location.split("^", 1)[0]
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
        private_use_idx = 0xE000

        for i, tok in idx_to_tok.items():
            if len(tok) == 1:
                if tok in used_chars:
                    raise ValueError(f"Character collision detected: '{tok}' is already in use")
                idx_to_single_char[i] = tok
                used_chars.add(tok)
            else:
                while True:
                    if char_idx < len(available_chars):
                        next_char = available_chars[char_idx]
                        char_idx += 1
                    elif private_use_idx <= 0xF8FF:
                        next_char = chr(private_use_idx)
                        private_use_idx += 1
                    else:
                        raise ValueError(
                            f"Ran out of available characters. Need more characters to represent token: {tok}"
                        )
                    if next_char not in used_chars:
                        idx_to_single_char[i] = next_char
                        used_chars.add(next_char)
                        break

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

        residues: list[dict[str, str]] = [{"base": aa, "token": aa} for aa in sequence]
        n_term_mods: list[str] = []
        c_term_mods: list[str] = []

        for mod, position in zip(mods.split(";"), positions.split(";"), strict=False):
            index = int(position)
            mod_token = f"[{mod}]"

            if index < 0:
                c_term_mods.append(mod_token)
                continue

            if index == 0:
                n_term_mods.append(mod_token)
                continue

            residue_idx = index - 1
            residues[residue_idx]["token"] = mod_token

        ordered_tokens = [entry["token"] for entry in residues]
        return [*n_term_mods, *ordered_tokens, *c_term_mods]

    def encoded_length(self, sequence: str, mods: str, positions: str) -> int:
        """Token count of :meth:`encode` without building the token list.

        Mirrors :meth:`apply_modifications`: each residue contributes one token,
        in-sequence modifications (``position >= 1``) replace a residue token, and
        only terminal modifications (``position == 0`` for N-term, ``position < 0``
        for C-term) add a token. The ``mods``/``positions`` pairing follows
        :meth:`apply_modifications` exactly, including ``zip`` truncation to the
        shorter of the two when their lengths disagree.

        Parameters
        ----------
        sequence : str
            The peptide sequence.
        mods : str
            String of modifications separated by semicolons.
        positions : str
            String of modification positions separated by semicolons.

        Returns
        -------
        int
            ``len(self.encode(sequence, mods, positions))``.

        Example
        -------
        >>> from alphanovo.tokenizers import Alphabet
        >>> a = Alphabet()
        >>> a.encoded_length("PEPTIDE", "Acetyl@Any_N-term", "0")
        8
        >>> a.encoded_length("PEPTIDE", "Acetyl@Any_N-term", "0") == len(
        ...     a.encode("PEPTIDE", "Acetyl@Any_N-term", "0")
        ... )
        True
        """
        if not mods:
            return len(sequence)
        terminal_mod_count = 0
        for _mod, position in zip(mods.split(";"), positions.split(";"), strict=False):
            index = int(position)
            if index <= 0:
                terminal_mod_count += 1
            elif index > len(sequence):
                raise IndexError("Modification position is outside the peptide sequence.")
        return len(sequence) + terminal_mod_count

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
            The decoded peptide sequence as a string, or a list of strings when
            `indices` is a list or a 2D tensor.
        """
        if remove_special_tokens:
            indices = cast("torch.Tensor", self.remove_special_tokens(indices))
        if to_mass_equivalent:
            indices = self._decode_to_mass_equivalent(indices)
        if remove_modifications:
            indices = self._remove_modified_residues(indices)

        def _decode(indices: torch.Tensor) -> str:
            if to_single_char:
                return "".join([self.idx_to_single_char[i.item()] for i in indices])
            return "".join([self.idx_to_tok[i.item()] for i in indices])

        if isinstance(indices, list) or indices.dim() == 2:
            return [
                _decode(seq) for seq in indices
            ]  # TODO (types): seq can be int when indices is list[int], but _decode expects Tensor
        return _decode(indices)  # TODO: stick to one method signature, e.g. by adding ,{"missing_columns": []}

    def tokens_to_prediction_annotations(
        self,
        indices: torch.Tensor | list[int],
    ) -> tuple[str, str, str, str]:
        """Decode one prediction and derive its Alphabase annotations.

        Parameters
        ----------
        indices : torch.Tensor or list[int]
            One tokenized peptide, potentially containing modifications.

        Returns
        -------
        tuple[str, str, str, str]
            Modified sequence, bare sequence, modification names, and modification sites.
        """
        tokens = torch.tensor(indices, dtype=torch.long) if not torch.is_tensor(indices) else indices.detach()
        stripped = self.remove_special_tokens(tokens)
        if isinstance(stripped, list):
            if not stripped:
                return "", "", "", ""
            stripped = torch.cat(stripped)

        modified_tokens: list[str] = []
        bare_tokens: list[str] = []
        mods: list[str] = []
        mod_sites: list[str] = []
        position = 0
        for index in stripped.tolist():
            token_index = int(index)
            token_str = self.idx_to_tok[token_index]
            modified_tokens.append(token_str)
            if bool(self._stripped_token_keep[token_index]):
                bare_index = int(self._stripped_token_lookup[token_index])
                bare_tokens.append(self.idx_to_tok[bare_index])
            if "@" not in token_str:
                position += 1
                continue
            mod_name = token_str.strip("[]")
            location = mod_name.rsplit("@", 1)[-1]
            residue_location = location.split("^", 1)[0]
            if len(residue_location) == 1:
                position += 1
                mods.append(mod_name)
                mod_sites.append(str(position))
            elif "N-term" in mod_name:
                mods.append(mod_name)
                mod_sites.append("0")
            elif "C-term" in mod_name:
                mods.append(mod_name)
                mod_sites.append("-1")
            else:
                position += 1
                mods.append(mod_name)
                mod_sites.append(str(position))

        return "".join(modified_tokens), "".join(bare_tokens), ";".join(mods), ";".join(mod_sites)

    def tokens_to_mod_annotations(self, indices: torch.Tensor | list[int]) -> tuple[str, str, str]:
        """Derive the bare sequence, modification names, and modification sites.

        Parameters
        ----------
        indices : torch.Tensor or list[int]
            One tokenized peptide, potentially containing modifications.

        Returns
        -------
        tuple[str, str, str]
            Bare sequence, semicolon-delimited modification names, and modification sites.
        """
        _, sequence, mods, mod_sites = self.tokens_to_prediction_annotations(indices)
        return sequence, mods, mod_sites

    def trim_after_eos(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Replace positions following the first ``<eos>`` token with ``<pad>`` tokens.

        Parameters
        ----------
        tokens : torch.Tensor
            Token tensor of shape ``(seq_len,)``, ``(batch, seq_len)``, or
            ``(batch, beams, seq_len)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Trimmed tokens (with post-EOS positions set to padding) and a boolean
            mask indicating valid positions (up to and including the first EOS).
        """
        if tokens.dim() == 1:
            trimmed, mask = self.trim_after_eos(tokens.unsqueeze(0))
            return trimmed.squeeze(0), mask.squeeze(0)
        if tokens.dim() == 3:
            batch, beams, seq_len = tokens.shape
            reshaped = tokens.view(-1, seq_len)
            trimmed, mask = self.trim_after_eos(reshaped)
            return trimmed.view(batch, beams, seq_len), mask.view(batch, beams, seq_len)
        if tokens.dim() != 2:
            raise ValueError(f"Expected tensor with 1, 2, or 3 dims, got {tokens.dim()}D")

        batch_size, seq_len = tokens.shape
        if seq_len == 0:
            empty_mask = torch.zeros_like(tokens, dtype=torch.bool)
            return tokens.clone(), empty_mask

        eos_mask = tokens == self.eos_idx
        has_eos = eos_mask.any(dim=1)
        first_eos_idx = torch.where(
            has_eos,
            eos_mask.float().argmax(dim=1).to(dtype=torch.long),
            torch.full((batch_size,), seq_len - 1, device=tokens.device, dtype=torch.long),
        )

        positions = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(batch_size, -1)
        valid_mask = positions <= first_eos_idx.unsqueeze(1)

        trimmed_tokens = tokens.clone()
        trimmed_tokens = trimmed_tokens.masked_fill(~valid_mask, self.padding_idx)
        return trimmed_tokens, valid_mask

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

    def remove_special_tokens(self, tokens: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """
        Remove special tokens (CLS, PAD, EOS) from token indices.

        Parameters
        ----------
        tokens : torch.Tensor
            Token tensor of shape ``(seq_len,)`` or ``(batch, seq_len)``.

        Returns
        -------
        torch.Tensor | list[torch.Tensor]
            The filtered tensor for 1D inputs, or a list of tensors (one per row)
            for 2D inputs.
        """
        if tokens.dim() == 2:
            trimmed, mask = self.trim_after_eos(tokens)
            filtered = []
            for seq, seq_mask in zip(trimmed, mask, strict=False):
                keep = seq_mask & (seq != self.cls_idx) & (seq != self.padding_idx) & (seq != self.eos_idx)
                filtered.append(seq[keep])
            return filtered

        if tokens.dim() != 1:
            raise ValueError(f"Expected 1D or 2D tensor, got {tokens.dim()}D")

        trimmed, mask = self.trim_after_eos(tokens.unsqueeze(0))
        seq = trimmed.squeeze(0)
        seq_mask = mask.squeeze(0)
        keep = seq_mask & (seq != self.cls_idx) & (seq != self.padding_idx) & (seq != self.eos_idx)
        return seq[keep]

    def _remove_modified_residues(self, indices: torch.Tensor) -> torch.Tensor:
        """
        This function does two things:
        1. it swaps modified residues for their unmodified counterparts
        2. it removes any modification token that does not have a corresponding unmodified residue

        Both are table lookups over the token vocabulary, precomputed in ``__init__``.
        """
        lookup = self._stripped_lookup_by_device.get(indices.device)
        if lookup is None:
            lookup = (
                self._stripped_token_lookup.to(indices.device),
                self._stripped_token_keep.to(indices.device),
            )
            self._stripped_lookup_by_device[indices.device] = lookup
        stripped_token, keep_token = lookup
        return stripped_token[indices][keep_token[indices]]

    def pad_to_length(
        self,
        tokens: torch.Tensor | list[torch.Tensor],
        length: int,
        *,
        dim: int = -1,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Pad or truncate token sequences to a specified length.

        This function ensures that all token sequences have the same length by either:
        - Padding shorter sequences with the padding token
        - Truncating longer sequences to the specified length

        Parameters
        ----------
        tokens : torch.Tensor | list[torch.Tensor]
            Input token sequences. Can be:
            - 1D tensor: single sequence of shape (sequence_length,)
            - 2D tensor: batch of sequences of shape (batch_size, sequence_length)
            - 3D tensor: beam search results of shape (batch_size, num_beams, sequence_length)
            - list[torch.Tensor]: list of tensors (typically 1D) of varying lengths
        length : int
            Target length for all sequences. Sequences longer than this will be
            truncated, shorter sequences will be padded.
        dim : int, default = -1
            Dimension along which padding/truncation is applied.
        return_mask : bool, default = False
            Whether to also return a boolean mask indicating padded positions.

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            Padded/truncated sequences, optionally with a padding mask of the same shape
            (True where padding was added).

        Examples
        --------
        >>> alphabet = Alphabet()
        >>> seq = torch.tensor([1, 2, 3])
        >>> padded = alphabet.pad_to_length(seq, 5)
        >>> padded.shape
        torch.Size([5])
        """

        def _pad_tensor(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ndim = tensor.dim()
            axis = dim if dim >= 0 else ndim + dim
            if axis < 0 or axis >= ndim:
                raise ValueError(f"dim={dim} is out of bounds for tensor with {ndim} dimensions")

            current_length = tensor.size(axis)
            if current_length == length:
                mask = torch.zeros_like(tensor, dtype=torch.bool)
                return tensor, mask

            if length < current_length:
                slices = [slice(None)] * ndim
                slices[axis] = slice(0, length)
                trimmed = tensor[tuple(slices)]
                mask = torch.zeros_like(trimmed, dtype=torch.bool)
                return trimmed, mask

            pad_shape = list(tensor.shape)
            pad_shape[axis] = length - current_length
            pad = torch.full(pad_shape, self.padding_idx, dtype=tensor.dtype, device=tensor.device)

            mask = torch.zeros_like(tensor, dtype=torch.bool)
            pad_mask = torch.ones(pad_shape, dtype=torch.bool, device=tensor.device)

            padded_tensor = torch.cat([tensor, pad], dim=axis)
            padded_mask = torch.cat([mask, pad_mask], dim=axis)
            return padded_tensor, padded_mask

        if isinstance(tokens, list):
            padded_tensors: list[torch.Tensor] = []
            padded_masks: list[torch.Tensor] = []
            for tensor in tokens:
                padded, mask = _pad_tensor(tensor)
                padded_tensors.append(padded)
                padded_masks.append(mask)
            stacked = torch.stack(padded_tensors, dim=0)
            stacked_mask = torch.stack(padded_masks, dim=0)
            return (stacked, stacked_mask) if return_mask else stacked

        if isinstance(tokens, torch.Tensor):
            padded, mask = _pad_tensor(tokens)
            return (padded, mask) if return_mask else padded

        raise TypeError("tokens must be a Tensor or list of Tensors")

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

        valid_mask = (
            (token_sequence != self.padding_idx) & (token_sequence != self.cls_idx) & (token_sequence != self.eos_idx)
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
