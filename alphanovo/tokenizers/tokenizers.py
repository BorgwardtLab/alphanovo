"""tokenizers.py.

This module contains the Alphabet class and tokenization-related utilities.
It transforms biochemical constants into a token-based representation suitable
for neural network models.
"""

import json
import math
from itertools import takewhile
from pathlib import Path
from typing import ClassVar, Self, cast

import torch
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES
from alphanovo.peptides.annotations import Modification, _modification_from_alphabase, peptide_annotations
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError


class Alphabet:
    """A class for tokenizing and encoding peptide sequences."""

    SPECIAL_TOKENS: ClassVar[tuple[str, ...]] = ("<pad>", "<unk>", "<cls>", "<sep>", "<eos>", "<mask>")
    MASS_EQUIVALENCE_TOLERANCE_DA: ClassVar[float] = 1e-6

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

        self.amino_acids = list(amino_acids)
        self.modifications = dict(modifications)

        # Generate tokens, masses, and mass_equivalences using static methods
        parsed_modifications = {
            token: _modification_from_alphabase(token.strip("[]"), delta) for token, delta in modifications.items()
        }
        tokens = self._generate_tokens(amino_acids, modifications)
        masses = self._generate_masses(amino_acids, parsed_modifications)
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
        self.smiles_equivalences = dict(smiles_equivalences)
        self.masses = masses
        self.idx_to_mass = self._create_idx_to_mass(masses)
        self.idx_to_tok = self._create_idx_to_tok(self.tok_to_idx)
        self.idx_to_single_char = self._create_idx_to_single_char(self.idx_to_tok)
        self.modification_sites = {
            idx: parsed_modifications[token] for idx, token in self.idx_to_tok.items() if token in parsed_modifications
        }
        self.mod_to_unmod_idx = {
            idx: self.tok_to_idx[modification.residue]
            for idx, modification in self.modification_sites.items()
            if modification.residue is not None
        }
        self.modification_indices = torch.tensor(list(self.modification_sites))
        self.unmapped_modification_indices = {
            idx for idx in self.modification_indices.tolist() if idx not in self.mod_to_unmod_idx
        }
        self.token_masses = torch.zeros(self.vocab_size, dtype=torch.float32)
        for idx, aa in self.idx_to_tok.items():
            self.token_masses[idx] = self.masses.get(aa, 100)
        self.aa_neg_mass = [aa for aa, mass in self.masses.items() if mass < 0]
        self.possible_n_term_mod_tokens = torch.tensor(
            [
                idx
                for idx, modification in self.modification_sites.items()
                if modification.residue is None and modification.position == 0
            ],
            dtype=torch.long,
        )
        self.possible_c_term_mod_tokens = torch.tensor(
            [
                idx
                for idx, modification in self.modification_sites.items()
                if modification.residue is None and modification.position == -1
            ],
            dtype=torch.long,
        )

    def save(self, path: Path) -> None:
        """Save alphabet definitions, token ordering and full-precision masses.

        Parameters
        ----------
        path : pathlib.Path
            Destination JSON file for this alphabet.
        """
        alphabet_data = {
            "amino_acids": self.amino_acids,
            "modifications": self.modifications,
            "smiles_equivalences": self.smiles_equivalences,
            "tokens": self.tokens,
            "masses": self.masses,
            "idx_to_mass": self.idx_to_mass,
        }
        path.write_text(json.dumps(alphabet_data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load recorded token IDs and masses and rebuild their lookup tables.

        Parameters
        ----------
        path : pathlib.Path
            JSON file written by :meth:`save`.

        Returns
        -------
        Alphabet
            Alphabet using the recorded masses, independently of the current
            amino-acid mass catalogue.

        Raises
        ------
        ValueError
            If the recorded token order disagrees with the saved definitions.
        """
        alphabet_data = json.loads(path.read_text(encoding="utf-8"))
        alphabet = cls(
            amino_acids=alphabet_data["amino_acids"],
            modifications=alphabet_data["modifications"],
            smiles_equivalences=alphabet_data["smiles_equivalences"],
        )
        if alphabet.tokens != alphabet_data["tokens"]:
            raise ValueError(f"{path}: recorded token order does not match alphabet definitions")
        alphabet.masses = {token: float(mass) for token, mass in alphabet_data["masses"].items()}
        alphabet.idx_to_mass = {int(index): float(mass) for index, mass in alphabet_data["idx_to_mass"].items()}
        alphabet.token_masses = torch.tensor(
            [alphabet.idx_to_mass[index] for index in range(alphabet.vocab_size)], dtype=torch.float32
        )
        alphabet.mass_equivalences = alphabet._generate_mass_equivalences(alphabet.masses)
        alphabet.mass_equivalences_idx = {
            alphabet.tok_to_idx[token]: alphabet.tok_to_idx[equivalent]
            for token, equivalent in alphabet.mass_equivalences.items()
        }
        alphabet.aa_neg_mass = [token for token, mass in alphabet.masses.items() if mass < 0]
        return alphabet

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
    def _generate_masses(amino_acids: list[str], modifications: dict[str, Modification]) -> dict[str, float]:
        """Generate token masses from amino-acid constants and modification deltas.

        Includes amino acids, modifications, and zero-mass special tokens.

        Parameters
        ----------
        amino_acids : list[str]
            List of amino acid tokens.
        modifications : dict[str, Modification]
            Parsed modification tokens with their mass deltas and placements.

        Returns
        -------
        dict[str, float]
            Complete dictionary mapping all tokens to their masses.

        Raises
        ------
        ValueError
            If amino_acids is empty or a modification references an unknown amino acid.
        """
        if not amino_acids:
            raise ValueError("amino_acids is empty or not properly initialized")

        masses_dict = {aa: AA_ASCII_MASS[ord(aa)] for aa in amino_acids}
        # Residue tokens precede standalone modifications when choosing mass-equivalent representatives.
        for token, modification in modifications.items():
            if modification.residue is None:
                continue
            if modification.residue not in masses_dict:
                raise ValueError(f"Modification {token} references unknown amino acid {modification.residue}")
            masses_dict[token] = modification.mass_shift + masses_dict[modification.residue]
        masses_dict.update(
            {
                token: float(modification.mass_shift)
                for token, modification in modifications.items()
                if modification.residue is None
            }
        )
        # Add special tokens with mass 0
        for token in Alphabet.SPECIAL_TOKENS:
            masses_dict[token] = 0.0
        return masses_dict

    @staticmethod
    def _generate_mass_equivalences(masses: dict[str, float]) -> dict[str, str]:
        """Map mass-equivalent tokens to a shared representative.

        Masses within ``MASS_EQUIVALENCE_TOLERANCE_DA`` count as equal. The same
        composition reached through different sums, such as D and deamidated N,
        differs by floating-point rounding far below this tolerance, while
        distinct residues and modifications differ by far more. Every token is
        compared with group representatives only, so nearby masses cannot chain.

        Parameters
        ----------
        masses : dict[str, float]
            Token masses before conversion to the model's float32 tensor.

        Returns
        -------
        dict[str, str]
            Dictionary mapping tokens to their mass-equivalent representatives.
        """
        representatives: list[str] = []
        mass_equivalences = {}
        for token, mass in masses.items():
            if token.startswith("<") and token.endswith(">"):
                continue
            representative = next(
                (
                    candidate
                    for candidate in representatives
                    if math.isclose(masses[candidate], mass, rel_tol=0, abs_tol=Alphabet.MASS_EQUIVALENCE_TOLERANCE_DA)
                ),
                None,
            )
            if representative is None:
                representatives.append(token)
            else:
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
        residues: list[dict[str, str]] = [{"base": aa, "token": aa} for aa in sequence]
        n_term_mods: list[str] = []
        c_term_mods: list[str] = []
        modified_sites: set[int] = set()

        for mod, index in peptide_annotations(sequence, mods, positions):
            mod_token = f"[{mod}]"

            if index < 0:
                c_term_mods.append(mod_token)
                continue

            if index == 0:
                n_term_mods.append(mod_token)
                continue

            residue_idx = index - 1
            if index in modified_sites:
                raise UnsupportedPeptideEncodingError(
                    f"Multiple residue annotations at site {index} cannot be encoded: "
                    f"sequence={sequence!r}, mods={mods!r}, sites={positions!r}"
                )
            modified_sites.add(index)
            residues[residue_idx]["token"] = mod_token

        ordered_tokens = [entry["token"] for entry in residues]
        return [*n_term_mods, *ordered_tokens, *c_term_mods]

    def encoded_length(self, sequence: str, mods: str, positions: str) -> int:
        """Token count of :meth:`encode` without building the token list.

        Each residue contributes one token and independent terminal annotations
        add a token. Repeated residue sites still count as one position here so
        training length filtering does not hide an unsupported encoding.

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
        return len(sequence) + sum(site <= 0 for _, site in peptide_annotations(sequence, mods, positions))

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
        tokens = self.tokenize(sequence, mods, positions)
        unsupported = [tok for tok in tokens if tok not in self.tok_to_idx]
        if unsupported:
            raise UnsupportedPeptideEncodingError(
                f"Peptide contains tokens outside the fixed vocabulary: {unsupported}"
            )
        return [self.tok_to_idx[tok] for tok in tokens]

    def decode(
        self,
        indices: torch.Tensor | list[int] | list[list[int]] | list[torch.Tensor],
        *,
        to_mass_equivalent: bool = False,
        remove_special_tokens: bool = False,
        remove_modifications: bool = False,
        to_single_char: bool = False,
    ) -> str | list[str]:
        """
        Decode token indices back to a peptide sequence.

        Parameters
        ----------
        indices : torch.Tensor or list
            One sequence or a batch of token sequences. Tensor values are copied
            to Python once; the input is never modified.
        to_mass_equivalent : bool, optional
            Map tokens to their mass-equivalent representatives.
        remove_special_tokens : bool, optional
            Stop at the first EOS and drop CLS and padding tokens.
        remove_modifications : bool, optional
            Replace modified residues with their unmodified residues and drop
            standalone modification tokens.
        to_single_char : bool, optional
            Use the single-character token alphabet.

        Returns
        -------
        str or list[str]
            The decoded peptide sequence as a string, or a list of strings when
            `indices` contains a batch. An empty list is an empty sequence.
        """
        if isinstance(indices, torch.Tensor) and indices.ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D tensor, got {indices.ndim}D")
        is_batch = isinstance(indices, torch.Tensor) and indices.ndim == 2
        tokens = indices.tolist() if isinstance(indices, torch.Tensor) else list(indices)
        if is_batch or (tokens and not isinstance(tokens[0], int)):
            return [
                cast(
                    "str",
                    self.decode(
                        row,
                        to_mass_equivalent=to_mass_equivalent,
                        remove_special_tokens=remove_special_tokens,
                        remove_modifications=remove_modifications,
                        to_single_char=to_single_char,
                    ),
                )
                for row in tokens
            ]
        if remove_special_tokens:
            tokens = self._strip_special_tokens(tokens)
        if to_mass_equivalent:
            tokens = [self.mass_equivalences_idx.get(idx, idx) for idx in tokens]
        if remove_modifications:
            tokens = [self.mod_to_unmod_idx.get(idx, idx) for idx in tokens]
            tokens = [idx for idx in tokens if idx not in self.unmapped_modification_indices]
        vocabulary = self.idx_to_single_char if to_single_char else self.idx_to_tok
        return "".join(vocabulary[idx] for idx in tokens)

    def _strip_special_tokens(self, indices: list[int]) -> list[int]:
        return [
            idx
            for idx in takewhile(lambda idx: idx != self.eos_idx, indices)
            if idx not in (self.cls_idx, self.padding_idx)
        ]

    def tokens_to_mod_annotations(self, indices: torch.Tensor | list[int]) -> tuple[str, str, str]:
        """
        Convert a sequence of token indices into (sequence, mods, mod_sites).

        Parameters
        ----------
        indices
            Token indices representing a peptide, potentially containing special tokens
            and modification tokens following the Alphabase convention.

        Returns
        -------
        tuple[str, str, str]
            A tuple with the unmodified amino acid sequence, the semicolon-delimited
            modification names, and the corresponding modification sites.
        """
        tokens = self._strip_special_tokens(indices.tolist() if torch.is_tensor(indices) else indices)

        position = 0
        mods: list[str] = []
        mod_sites: list[str] = []

        for idx in tokens:
            modification = self.modification_sites.get(idx)
            if modification is None:
                position += 1
                continue
            if modification.residue is None and modification.position in (0, -1):
                site = modification.position
            else:
                position += 1
                site = position
            mods.append(modification.name)
            mod_sites.append(str(site))

        return cast("str", self.decode(tokens, remove_modifications=True)), ";".join(mods), ";".join(mod_sites)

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
        if tokens.dim() not in (1, 2):
            raise ValueError(f"Expected 1D or 2D tensor, got {tokens.dim()}D")
        trimmed, _ = self.trim_after_eos(tokens)
        keep = (trimmed != self.cls_idx) & (trimmed != self.padding_idx) & (trimmed != self.eos_idx)
        if tokens.dim() == 1:
            return trimmed[keep]
        return [seq[mask] for seq, mask in zip(trimmed, keep, strict=True)]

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
            A 1D tensor of positive charge states. Shape: (batch_size,)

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
        charges = torch.tensor([charge], device=token_sequence.device)
        return float(self.calc_mass_batch_from_tokens(token_sequence.unsqueeze(0), charges)[0])

    @property
    def vocab_size(self) -> int:
        """
        This is the size of the vocabulary accounting for smiles equivalences.
        """
        return len(self.idx_to_tok)
