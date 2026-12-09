"""tokenizers.py.

This module contains the Alphabet class and tokenization-related utilities.
It transforms biochemical constants into a token-based representation suitable
for neural network models.
"""

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, TypedDict, cast

import numpy as np
import torch
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES
from alphanovo.peptides.annotations import Modification, _modification_from_alphabase, peptide_annotations
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError

ALPHABET_CHECKPOINT_KEY = "alphanovo_alphabet"


class AlphabetState(TypedDict):
    """Vocabulary definition stored in a checkpoint.

    ``tokens`` lists one token per index. The other three entries are the
    :class:`Alphabet` constructor arguments.
    """

    tokens: list[str]
    amino_acids: dict[str, float]
    modifications: dict[str, float]
    smiles_equivalences: dict[str, str]


class Alphabet:
    """Tokenize and encode peptide sequences over a fixed vocabulary.

    The order of the amino acids and modifications sets the token indices.
    Without arguments the vocabulary is the one listed in
    ``alphanovo.constants`` with masses read from alphabase. A trained model
    stores its vocabulary in the checkpoint (:meth:`checkpoint_state`) and is
    loaded with exactly that vocabulary (:meth:`from_checkpoint`).

    Parameters
    ----------
    amino_acids : dict[str, float], optional
        Residue mass in Da for each one-letter amino acid.
    modifications : dict[str, float], optional
        Mass shift in Da for each bracketed alphabase modification name.
    smiles_equivalences : dict[str, str], optional
        Modification tokens that share the index of a chemically identical
        token.
    """

    SPECIAL_TOKENS: ClassVar[tuple[str, ...]] = ("<pad>", "<cls>", "<eos>", "<mask>")
    MASS_EQUIVALENCE_TOLERANCE_DA: ClassVar[float] = 1e-6

    def __init__(
        self,
        amino_acids: dict[str, float] | None = None,
        modifications: dict[str, float] | None = None,
        smiles_equivalences: dict[str, str] | None = None,
    ) -> None:
        if amino_acids is None:
            amino_acids = {aa: float(AA_ASCII_MASS[ord(aa)]) for aa in AMINO_ACIDS}
        if modifications is None:
            modifications = MODIFICATIONS
        if smiles_equivalences is None:
            smiles_equivalences = SMILES_EQUIVALENCES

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

        self.special_indices = {
            self.padding_idx,
            self.cls_idx,
            self.eos_idx,
            self.mask_idx,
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
        self.amino_acids = dict(amino_acids)
        self.modifications = dict(modifications)
        self.smiles_equivalences = dict(smiles_equivalences)
        self.masses = masses
        self.idx_to_mass = self._create_idx_to_mass(masses)
        self.idx_to_tok = self._create_idx_to_tok(self.tok_to_idx)
        self.idx_to_single_char = self._create_idx_to_single_char(self.idx_to_tok)
        self.modification_sites = {
            idx: parsed_modifications[token] for idx, token in self.idx_to_tok.items() if token in parsed_modifications
        }
        self.mod_to_unmod_idx = self._create_mod_to_unmod_idx(self.tok_to_idx, self.modification_sites)
        self.modification_indices = torch.tensor(list(self.modification_sites))
        self.unmapped_modification_indices = {
            idx for idx in self.modification_indices.tolist() if idx not in self.mod_to_unmod_idx
        }
        self.token_masses = torch.tensor([self.idx_to_mass[idx] for idx in range(self.vocab_size)], dtype=torch.float32)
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

    def checkpoint_state(self) -> AlphabetState:
        """Return the vocabulary definition that a checkpoint stores.

        Returns
        -------
        AlphabetState
            One token per index and the constructor arguments that rebuild
            this alphabet.

        Example
        -------
        >>> from alphanovo.tokenizers import Alphabet
        >>> alphabet = Alphabet()
        >>> state = alphabet.checkpoint_state()
        >>> state["tokens"][:5]
        ['<pad>', '<cls>', '<eos>', '<mask>', 'A']
        >>> Alphabet.from_checkpoint({"alphanovo_alphabet": state}).checkpoint_state() == state
        True
        """
        return {
            "tokens": [self.idx_to_tok[idx] for idx in range(self.vocab_size)],
            "amino_acids": dict(self.amino_acids),
            "modifications": dict(self.modifications),
            "smiles_equivalences": dict(self.smiles_equivalences),
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: dict[str, Any], checkpoint_path: str | Path | None = None) -> "Alphabet":
        """Build the alphabet a checkpoint was trained with.

        Parameters
        ----------
        checkpoint : dict[str, Any]
            Loaded Lightning checkpoint.
        checkpoint_path : str | Path, optional
            Checkpoint location named in error messages.

        Returns
        -------
        Alphabet
            Alphabet with the token indices and masses stored in the checkpoint.

        Raises
        ------
        ValueError
            If the checkpoint vocabulary is missing or malformed, or if the
            rebuilt token indices differ from the stored indices.
        """
        checkpoint_source = f" {str(checkpoint_path)!r}" if checkpoint_path is not None else ""
        if ALPHABET_CHECKPOINT_KEY not in checkpoint:
            raise ValueError(
                f"Checkpoint{checkpoint_source} stores no vocabulary under {ALPHABET_CHECKPOINT_KEY!r}. "
                "It was written before checkpoints stored their vocabulary and can only be run from the "
                "code revision that trained it."
            )
        state = checkpoint[ALPHABET_CHECKPOINT_KEY]
        match state:
            case {
                "tokens": list() as stored_tokens,
                "amino_acids": dict() as amino_acids,
                "modifications": dict() as modifications,
                "smiles_equivalences": dict() as smiles_equivalences,
            } if isinstance(state, dict):
                alphabet = cls(amino_acids, modifications, smiles_equivalences)
            case _:
                raise ValueError(
                    f"Checkpoint{checkpoint_source} has malformed vocabulary under {ALPHABET_CHECKPOINT_KEY!r}. "
                    "Expected a dict with 'tokens' as a list and 'amino_acids', 'modifications', and "
                    "'smiles_equivalences' as dicts."
                )

        tokens = [alphabet.idx_to_tok[idx] for idx in range(alphabet.vocab_size)]
        if tokens != stored_tokens:
            raise ValueError(
                f"Checkpoint{checkpoint_source} assigns token indices differently from this code: "
                f"stored {stored_tokens}, rebuilt {tokens}."
            )
        return alphabet

    @staticmethod
    def _generate_tokens(amino_acids: dict[str, float], modifications: dict[str, float]) -> list[str]:
        """Generate the complete list of tokens for tokenization.

        This includes special tokens (for padding, masking, etc.), amino acids,
        and post-translational modifications.

        Parameters
        ----------
        amino_acids : dict[str, float]
            Residue mass for each amino acid single-letter code.
        modifications : dict[str, float]
            Dictionary of modifications.

        Returns
        -------
        list[str]
            Complete list of tokens including special tokens, amino acids, and modifications.
        """
        tokens = list(Alphabet.SPECIAL_TOKENS)
        tokens.extend(amino_acids)
        tokens.extend(modifications)
        return tokens

    @staticmethod
    def _update_masses_dict(
        masses_dict: dict[str, float], modifications: dict[str, Modification], amino_acids: dict[str, float]
    ) -> dict[str, float]:
        """Update masses dictionary with modification masses.

        Parameters
        ----------
        masses_dict : dict[str, float]
            Dictionary mapping amino acids to their masses.
        modifications : dict[str, Modification]
            Parsed modification tokens with their mass deltas and placements.
        amino_acids : dict[str, float]
            Residue mass for each amino acid token.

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
        return masses_dict

    @staticmethod
    def _generate_masses(amino_acids: dict[str, float], modifications: dict[str, Modification]) -> dict[str, float]:
        """Generate token masses from amino-acid masses and modification deltas.

        Includes amino acids, modifications, and zero-mass special tokens.
        The model tensor ``token_masses`` is separately converted to float32,
        which can round these values.

        Parameters
        ----------
        amino_acids : dict[str, float]
            Residue mass for each amino acid token.
        modifications : dict[str, Modification]
            Parsed modification tokens with their mass deltas and placements.

        Returns
        -------
        dict[str, float]
            Complete dictionary mapping all tokens to their masses.
        """
        masses_dict = dict(amino_acids)
        masses_dict = Alphabet._update_masses_dict(masses_dict, modifications, amino_acids)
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
        distinct residues and modifications differ by far more. Tokens join the
        first matching group representative, so nearby masses cannot chain.

        Parameters
        ----------
        masses : dict[str, float]
            Token masses before conversion to the model's float32 tensor.

        Returns
        -------
        dict[str, str]
            Dictionary mapping tokens to their mass-equivalent representatives.
        """
        tokens = [token for token in masses if not (token.startswith("<") and token.endswith(">"))]
        masses_da = np.array([masses[token] for token in tokens], dtype=np.float64)
        mass_matches = np.isclose(
            masses_da[:, None], masses_da[None, :], rtol=0, atol=Alphabet.MASS_EQUIVALENCE_TOLERANCE_DA
        )
        representatives = np.arange(len(tokens))
        unassigned = np.ones(len(tokens), dtype=bool)
        for token_idx in range(len(tokens)):
            if not unassigned[token_idx]:
                continue
            matches = mass_matches[token_idx] & unassigned
            representatives[matches] = token_idx
            unassigned[matches] = False
        return {
            token: tokens[representatives[token_idx]]
            for token_idx, token in enumerate(tokens)
            if representatives[token_idx] != token_idx
        }

    @staticmethod
    def _create_tok_to_idx(tokens: list[str], smiles_equivalences: dict[str, str]) -> dict[str, int]:
        """Assign contiguous token indices, sharing indices for equivalent tokens.

        Parameters
        ----------
        tokens : list[str]
            Tokens in vocabulary order.
        smiles_equivalences : dict[str, str]
            Equivalent tokens mapped to their representative tokens.

        Returns
        -------
        dict[str, int]
            Token-to-index mapping.

        Raises
        ------
        ValueError
            If an equivalence refers to an unassigned representative.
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
        """Map each index to the first token assigned to it.

        Parameters
        ----------
        tok_to_idx : dict[str, int]
            Token-to-index mapping in vocabulary order.

        Returns
        -------
        dict[int, str]
            One representative token per index.
        """
        idx_to_tok = {}
        for tok, i in tok_to_idx.items():
            if i not in idx_to_tok:
                idx_to_tok[i] = tok
        return idx_to_tok

    @staticmethod
    def _create_mod_to_unmod_idx(
        tok_to_idx: dict[str, int], modification_sites: dict[int, Modification]
    ) -> dict[int, int]:
        """
        Create a mapping from modified tokens to their unmodified counterparts.
        """
        return {
            idx: tok_to_idx[modification.residue]
            for idx, modification in modification_sites.items()
            if modification.residue is not None
        }

    def _create_idx_to_mass(self, masses: dict[str, float]) -> dict[int, float]:
        idx_to_mass = {}
        for tok, i in self.tok_to_idx.items():
            idx_to_mass[i] = masses[tok]
        return idx_to_mass

    def _create_idx_to_single_char(self, idx_to_tok: dict[int, str]) -> dict[int, str]:
        """Assign a unique character to each token index.

        Keep single-character tokens unchanged. Use available ASCII characters
        for longer tokens, then Unicode private-use characters.

        Parameters
        ----------
        idx_to_tok : dict[int, str]
            Token for each vocabulary index.

        Returns
        -------
        dict[int, str]
            Unique character for each index.

        Raises
        ------
        ValueError
            If characters collide or the available characters are exhausted.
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
        if not mods and not positions:
            return list(sequence)
        residues: list[dict[str, str]] = [{"base": aa, "token": aa} for aa in sequence]
        n_term_mods: list[str] = []
        c_term_mods: list[str] = []
        modified_sites: set[int] = set()

        for mod, index in peptide_annotations(sequence, mods, positions, validate_terminal=False):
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
        Stored residue sites take precedence over catalogue terminal specificity.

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
        if not mods and not positions:
            return len(sequence)
        return len(sequence) + sum(
            site <= 0 for _, site in peptide_annotations(sequence, mods, positions, validate_terminal=False)
        )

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
        if self.eos_idx in indices:
            indices = indices[: indices.index(self.eos_idx)]
        skipped = (self.cls_idx, self.padding_idx)
        return [idx for idx in indices if idx not in skipped]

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
        return self.decode_peptidoform(indices)[1:]

    def decode_peptidoform(self, indices: torch.Tensor | list[int]) -> tuple[str, str, str, str]:
        """Decode the CSV peptide and AlphaBase chemistry from the same token sequence.

        Parameters
        ----------
        indices : torch.Tensor or list of int
            Predicted peptide tokens, optionally framed by CLS, EOS and padding.

        Returns
        -------
        tuple of str
            Modified peptide, unmodified sequence, modification names and sites.
        """
        tokens = self._strip_special_tokens(indices.tolist() if torch.is_tensor(indices) else indices)
        modified = "".join(self.idx_to_tok[idx] for idx in tokens)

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

        sequence = cast("str", self.decode(tokens, remove_modifications=True)) if mods else modified
        return modified, sequence, ";".join(mods), ";".join(mod_sites)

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
        if tokens.ndim not in (1, 2, 3):
            raise ValueError(f"Expected tensor with 1, 2, or 3 dims, got {tokens.dim()}D")
        eos_mask = tokens == self.eos_idx
        valid_mask = eos_mask.cumsum(dim=-1, dtype=torch.int32).eq(eos_mask)
        return tokens.masked_fill(~valid_mask, self.padding_idx), valid_mask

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
        """Pad or truncate token sequences to a specified length.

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
        >>> import torch
        >>> from alphanovo.tokenizers import Alphabet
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
        """Calculate precursor m/z for a batch of token sequences.

        Parameters
        ----------
        token_sequences : torch.Tensor
            Token IDs of shape ``(batch_size, sequence_length)``. Tokens after
            the first EOS are ignored; sequences without EOS use all tokens.
        charges : torch.Tensor
            A 1D tensor of positive charge states. Shape: (batch_size,)

        Returns
        -------
        torch.Tensor
            Precursor m/z values of shape ``(batch_size,)``, including water and
            charge contributions, computed on the token device using float32
            token masses.
        """
        assert token_sequences.ndim == 2, "precursor masses require a batch of token sequences"
        assert charges.shape == token_sequences.shape[:1], "each peptide requires one precursor charge"
        sequence_masses = self._neutral_sequence_masses(token_sequences)
        return (sequence_masses + charges * MASS_PROTON) / charges

    def _neutral_sequence_masses(self, token_sequences: torch.Tensor) -> torch.Tensor:
        """Calculate neutral peptide masses without changing token precision."""
        token_sequences, _ = self.trim_after_eos(token_sequences)
        device = token_sequences.device
        token_masses = self.token_masses.to(device)[token_sequences]
        sequence_masses = token_masses.sum(dim=1)
        sequence_masses += MASS_H2O
        return sequence_masses

    def get_residue_masses(self, token_sequences: torch.Tensor | list[torch.Tensor]) -> list[list[float]]:
        """Return residue masses with terminal shifts folded into adjacent residues.

        Parameters
        ----------
        token_sequences : torch.Tensor | list[torch.Tensor]
            Peptide token IDs in N-to-C order, as a rectangular 2D tensor or a
            list of 1D tensors. Tokens after the first EOS are ignored; sequences
            without EOS use all supplied tokens. Pass a batch of one for a
            single peptide.

        Returns
        -------
        list[list[float]]
            Precise residue masses without water or charge contributions.
            Mask and misplaced terminal tokens retain NaN positions. Empty
            or framing-only emissions return empty lists; terminal-only
            emissions return one NaN.
        """
        if isinstance(token_sequences, torch.Tensor):
            assert token_sequences.ndim == 2, "residue masses require a batch of token sequences"
            tokens_trimmed, _ = self.trim_after_eos(token_sequences)
            return [self._fold_residue_masses(tokens) for tokens in tokens_trimmed.tolist()]
        masses = []
        for tokens in token_sequences:
            assert tokens.ndim == 1, "ragged batches require one tensor per peptide"
            tokens_trimmed, _ = self.trim_after_eos(tokens)
            masses.append(self._fold_residue_masses(tokens_trimmed.tolist()))
        return masses

    def _fold_residue_masses(self, tokens: Sequence[int]) -> list[float]:
        """Convert peptide token IDs to residue masses.

        Generic N- and C-terminal modification deltas fold into the first and
        last residue. Residue-specific terminal tokens already include their
        residue mass and must occupy their declared terminus.

        Parameters
        ----------
        tokens : collections.abc.Sequence[int]
            Peptide token IDs in N-to-C order.

        Returns
        -------
        list[float]
            Residue masses without water or charge contributions. Misplaced
            terminal tokens retain NaN masses. A terminal-only
            sequence returns a single NaN; empty or framing-only input returns
            an empty list. Token identities and annotations are preserved.

        Notes
        -----
        Input has already been trimmed after EOS. PAD, CLS, and EOS tokens
        are filtered; emitted MASK tokens retain NaN masses. Nonempty NaN masses
        let metrics retain invalid emitted predictions in denominators.
        """
        framing = {self.padding_idx, self.cls_idx, self.eos_idx}
        row = [token for token in tokens if token not in framing]
        if not row:
            return []
        start, end = 0, len(row)
        while start < end:
            site = self.modification_sites.get(row[start])
            if site is None or site.residue is not None or site.position != 0:
                break
            start += 1
        while end > start:
            site = self.modification_sites.get(row[end - 1])
            if site is None or site.residue is not None or site.position != -1:
                break
            end -= 1
        if start == end:
            return [float("nan")]
        masses = []
        for index, token in enumerate(row[start:end], start=start):
            site = self.modification_sites.get(token)
            unresolved = (
                token == self.mask_idx
                or (site is not None and site.residue is None and site.position in {0, -1})
                or (site is not None and site.residue is not None and site.position == 1 and index != start)
                or (site is not None and site.residue is not None and site.position == -1 and index != end - 1)
            )
            masses.append(float("nan") if unresolved else self.idx_to_mass[token])
        masses[0] += sum(self.idx_to_mass[token] for token in row[:start])
        masses[-1] += sum(self.idx_to_mass[token] for token in row[end:])
        return masses

    def get_sequence_mass(self, token_sequence: torch.Tensor | list[int], charge: int) -> float:
        """Calculate the m/z of **one** tokenised peptide sequence.

        Parameters
        ----------
        token_sequence : torch.Tensor | list[int]
            A 1-dimensional tensor **or** Python list containing token IDs that
            represent the peptide. Tokens after the first EOS are ignored;
            sequences without EOS use all supplied tokens.
        charge : int
            The positive precursor charge.

        Returns
        -------
        float
            The calculated m/z of the peptide.
        """
        if isinstance(token_sequence, list):
            token_sequence = torch.tensor(token_sequence, dtype=torch.long)
        charges = token_sequence.new_full((1,), charge)
        return float(self.calc_mass_batch_from_tokens(token_sequence.unsqueeze(0), charges)[0])

    @property
    def vocab_size(self) -> int:
        """
        This is the size of the vocabulary accounting for smiles equivalences.
        """
        return len(self.idx_to_tok)


def decode_prediction_form(tokens: list[int], alphabet: Alphabet) -> tuple[str, tuple[tuple[int, str], ...]]:
    """Decode prediction tokens into the unmodified sequence and its AlphaBase modification sites.

    Parameters
    ----------
    tokens : list[int]
        Token indices of one prediction in ``alphabet``.
    alphabet : Alphabet
        Vocabulary the indices refer to.

    Returns
    -------
    tuple[str, tuple[tuple[int, str], ...]]
        Unmodified sequence and ``(site, name)`` pairs sorted by site, with 0 the N-terminus and
        -1 the C-terminus.
    """
    sequence, mods, sites = alphabet.tokens_to_mod_annotations(tokens)
    names = [name for name in mods.split(";") if name]
    positions = [int(site) for site in sites.split(";") if site]
    return sequence, tuple(sorted(zip(positions, names, strict=True)))


def encode_predictions(sequences: Iterable[str], alphabet: Alphabet) -> list[list[int]]:
    """Encode detokenized predictions with the current alphabet.

    Token IDs stored at inference follow the alphabet of that time, so the token names are read instead.

    Parameters
    ----------
    sequences : Iterable[str]
        Detokenized predictions, such as ``[Gln->pyro-Glu@Q^Any_N-term]DPQGK``.
    alphabet : Alphabet
        Vocabulary whose token names the predictions are written in.

    Returns
    -------
    list[list[int]]
        Token indices of each prediction, in input order.

    Raises
    ------
    ValueError
        If a prediction contains a token the alphabet lacks.
    """
    token_pattern = re.compile("|".join(map(re.escape, sorted(alphabet.tok_to_idx, key=len, reverse=True))))
    encoded: dict[str, list[int]] = {}
    ordered = list(sequences)
    for sequence in dict.fromkeys(ordered):
        tokens = token_pattern.findall(sequence)
        if sum(map(len, tokens)) != len(sequence):
            raise ValueError(f"Prediction contains tokens outside the alphabet: {sequence}")
        encoded[sequence] = [alphabet.tok_to_idx[token] for token in tokens]
    return [encoded[sequence] for sequence in ordered]
