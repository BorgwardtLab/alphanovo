"""Tests for the tokenizers module, specifically the Alphabet class."""

import json

import pytest
import torch
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from alphabase.constants.modification import MOD_DF

from alphanovo.constants import METAPTCM_MODIFICATIONS, MODIFICATIONS, SMILES_EQUIVALENCES
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError
from alphanovo.tokenizers import Alphabet, reverse_peptide_token_tensors, to_canonical_token_order


class TestAlphabetTokenMapping:
    """Test suite for token-to-index and index-to-token mappings."""

    def test_tok_to_idx_contiguous_indices(self, alphabet):
        """Test that indices are contiguous (no gaps)."""
        all_indices = sorted(set(alphabet.tok_to_idx.values()))
        expected_indices = list(range(len(all_indices)))
        assert all_indices == expected_indices

    def test_tok_to_idx_handles_smiles_equivalences(self, alphabet):
        """Test that SMILES equivalences map to the same index."""
        for equiv_tok, target_tok in SMILES_EQUIVALENCES.items():
            assert alphabet.tok_to_idx[equiv_tok] == alphabet.tok_to_idx[target_tok]

    def test_idx_to_tok_no_duplicate_values(self, alphabet):
        """Test that each index maps to exactly one token."""
        indices = list(alphabet.idx_to_tok.keys())
        assert len(indices) == len(set(indices))

    def test_mass_equivalences_idx_mapping(self, alphabet):
        """Test that mass_equivalences_idx correctly maps indices."""
        for orig_tok, equiv_tok in alphabet.mass_equivalences.items():
            orig_idx = alphabet.tok_to_idx[orig_tok]
            equiv_idx = alphabet.tok_to_idx[equiv_tok]
            assert alphabet.mass_equivalences_idx[orig_idx] == equiv_idx

    def test_mass_equivalences_group_isobars_from_different_sums(self):
        modifications = {**MODIFICATIONS, "[Phe->Gly@F]": MOD_DF.loc["Phe->Gly@F", "mass"]}

        assert Alphabet(modifications=modifications).mass_equivalences["[Phe->Gly@F]"] == "G"

    @pytest.mark.parametrize(
        ("masses", "expected"),
        [
            ({"A": 100.0, "B": 100.0 + 0.75e-6, "C": 100.0 + 1.5e-6}, {"B": "A"}),
            ({"A": 100.0, "B": 100.0 + 4e-5}, {}),
        ],
    )
    def test_mass_equivalences_keep_distinct_representatives(self, masses, expected):
        assert Alphabet._generate_mass_equivalences(masses) == expected

    def test_mod_to_unmod_idx_mapping(self, alphabet):
        """Test that modified tokens map to their unmodified counterparts."""
        for mod_idx, unmod_idx in alphabet.mod_to_unmod_idx.items():
            mod_token = alphabet.idx_to_tok[mod_idx]
            unmod_token = alphabet.idx_to_tok[unmod_idx]
            # Modified token should contain '@'
            assert "@" in mod_token
            # Unmodified token should be a single character
            assert len(unmod_token) == 1
            # The unmodified character should be at the end of modified token
            assert unmod_token in mod_token

    @pytest.mark.parametrize(("residue", "canonical"), [("N", "D"), ("Q", "E")])
    def test_chemical_aliases_export_as_canonical_residues(self, alphabet, residue, canonical):
        tokens = alphabet.encode(residue, f"Deamidated@{residue}", "1")
        tokens_canonical = alphabet.encode(canonical, "", "")

        assert alphabet.tokens_to_mod_annotations(tokens) == (canonical, "", "")
        assert alphabet.get_sequence_mass(tokens, charge=2) == alphabet.get_sequence_mass(tokens_canonical, charge=2)

    def test_vocab_size_property(self, alphabet):
        """Test that vocab_size returns correct number of unique indices."""
        assert alphabet.vocab_size == len(alphabet.idx_to_tok)
        # Should be less than or equal to number of tokens due to equivalences
        assert alphabet.vocab_size <= len(alphabet.tokens)

    def test_metaptcm_modifications_are_tokens(self, alphabet):
        """All observed MetaPTM modification names are part of the default alphabet."""
        missing = [f"[{mod}]" for mod in METAPTCM_MODIFICATIONS if f"[{mod}]" not in alphabet.tok_to_idx]
        assert missing == []

    def test_contiguous_indices_after_all_equivalences(self, alphabet):
        """Test that indices remain contiguous after applying all equivalences."""
        # Check that idx_to_tok (final vocabulary after equivalences) has contiguous indices
        all_indices = sorted(alphabet.idx_to_tok.keys())
        expected_indices = list(range(len(all_indices)))
        assert all_indices == expected_indices, (
            f"Indices are not contiguous. Got {all_indices[:10]}...{all_indices[-10:]}, "
            f"expected {expected_indices[:10]}...{expected_indices[-10:]}"
        )

        # Verify that vocab_size matches the number of unique indices
        assert alphabet.vocab_size == len(all_indices)

        # Check that after SMILES equivalences, unique indices are still contiguous
        unique_indices_after_smiles = sorted(set(alphabet.tok_to_idx.values()))
        expected_smiles_indices = list(range(len(unique_indices_after_smiles)))
        assert unique_indices_after_smiles == expected_smiles_indices, (
            f"Indices after SMILES equivalences are not contiguous. "
            f"Got {unique_indices_after_smiles[:10]}...{unique_indices_after_smiles[-10:]}, "
            f"expected {expected_smiles_indices[:10]}...{expected_smiles_indices[-10:]}"
        )

        # Check that mass equivalences map to valid indices in the vocabulary
        if alphabet.mass_equivalences_idx:
            mass_equiv_indices = set(alphabet.mass_equivalences_idx.values())
            # All mass equivalent indices should be in the vocabulary
            assert all(idx in alphabet.idx_to_tok for idx in mass_equiv_indices), (
                "Some mass equivalent indices are not in the vocabulary"
            )
            # All source indices should also be in the vocabulary
            mass_source_indices = set(alphabet.mass_equivalences_idx.keys())
            assert all(idx in alphabet.idx_to_tok for idx in mass_source_indices), (
                "Some mass equivalent source indices are not in the vocabulary"
            )


class TestAlphabetSerialization:
    @pytest.mark.parametrize("definitions_reversed", [False, True])
    @pytest.mark.parametrize("catalogue_changed", [False, True])
    def test_roundtrip_preserves_recorded_definitions_and_masses(
        self, alphabet, tmp_path, monkeypatch, definitions_reversed, catalogue_changed
    ):
        amino_acids = alphabet.amino_acids[::-1] if definitions_reversed else alphabet.amino_acids
        modifications = (
            dict(reversed(alphabet.modifications.items())) if definitions_reversed else alphabet.modifications
        )
        recorded = Alphabet(
            amino_acids=amino_acids,
            modifications=modifications,
            smiles_equivalences=alphabet.smiles_equivalences,
        )
        token_index = recorded.tok_to_idx["M"]
        recorded.idx_to_mass[token_index] += 0.000007
        recorded.token_masses[token_index] = recorded.idx_to_mass[token_index]
        path = tmp_path / "alphabet.json"
        recorded.save(path)
        if catalogue_changed:
            masses_catalogue = AA_ASCII_MASS.copy()
            masses_catalogue[ord("I")] += 0.25
            masses_catalogue[ord("N")] += 0.25
            monkeypatch.setattr("alphanovo.tokenizers.tokenizers.AA_ASCII_MASS", masses_catalogue)

        restored = Alphabet.load(path)

        assert restored.amino_acids == recorded.amino_acids
        assert restored.modifications == recorded.modifications
        assert restored.tokens == recorded.tokens
        assert restored.masses == recorded.masses
        assert restored.idx_to_mass == recorded.idx_to_mass
        assert restored.smiles_equivalences == recorded.smiles_equivalences
        assert restored.tok_to_idx == recorded.tok_to_idx
        assert restored.idx_to_tok == recorded.idx_to_tok
        assert restored.idx_to_single_char == recorded.idx_to_single_char
        assert restored.modification_sites == recorded.modification_sites
        assert restored.mod_to_unmod_idx == recorded.mod_to_unmod_idx
        assert restored.mass_equivalences == recorded.mass_equivalences
        assert restored.mass_equivalences_idx == recorded.mass_equivalences_idx
        assert restored.aa_neg_mass == recorded.aa_neg_mass
        assert torch.equal(restored.token_masses, recorded.token_masses)
        assert torch.equal(restored.possible_n_term_mod_tokens, recorded.possible_n_term_mod_tokens)
        assert torch.equal(restored.possible_c_term_mod_tokens, recorded.possible_c_term_mod_tokens)

    def test_load_rejects_inconsistent_token_order(self, alphabet, tmp_path):
        path = tmp_path / "alphabet.json"
        alphabet.save(path)
        alphabet_data = json.loads(path.read_text())
        alphabet_data["tokens"].reverse()
        path.write_text(json.dumps(alphabet_data))

        with pytest.raises(ValueError, match="recorded token order"):
            Alphabet.load(path)


class TestAlphabetSingleCharMapping:
    """Test suite for single character mapping functionality."""

    def test_idx_to_single_char_covers_all_indices(self, alphabet):
        """Test that all indices have a single character mapping."""
        for idx in alphabet.idx_to_tok:
            assert idx in alphabet.idx_to_single_char
            assert len(alphabet.idx_to_single_char[idx]) == 1

    def test_idx_to_single_char_no_collisions(self, alphabet):
        """Test that there are no character collisions."""
        used_chars = list(alphabet.idx_to_single_char.values())
        assert len(used_chars) == len(set(used_chars))

    def test_idx_to_single_char_preserves_single_tokens(self, alphabet):
        """Test that single-character tokens map to themselves."""
        for idx, tok in alphabet.idx_to_tok.items():
            if len(tok) == 1:
                assert alphabet.idx_to_single_char[idx] == tok


class TestAlphabetModifications:
    """Test suite for apply_modifications method."""

    @pytest.mark.parametrize(
        ("sequence", "mods", "sites", "expected"),
        [
            ("PEPTIDE", "", "", list("PEPTIDE")),
            ("PEPTMDE", "Oxidation@M", "5", ["P", "E", "P", "T", "[Oxidation@M]", "D", "E"]),
            (
                "PEMTNDE",
                "Oxidation@M;Deamidated@N",
                "3;5",
                ["P", "E", "[Oxidation@M]", "T", "[Deamidated@N]", "D", "E"],
            ),
            ("PEPTIDE", "Acetyl@Any_N-term", "0", ["[Acetyl@Any_N-term]", *"PEPTIDE"]),
            ("PEPTIDE", "Amidated@Any_C-term", "-1", [*"PEPTIDE", "[Amidated@Any_C-term]"]),
        ],
        ids=["unmodified", "single-residue", "multiple-residues", "n-terminal", "c-terminal"],
    )
    def test_modification_placement_and_encoding(self, alphabet, sequence, mods, sites, expected):
        assert alphabet.apply_modifications(sequence, mods, sites) == expected
        assert alphabet.tokenize(sequence, mods, sites) == expected
        encoded = alphabet.encode(sequence, mods, sites)
        assert encoded == [alphabet.tok_to_idx[token] for token in expected]
        assert all(isinstance(index, int) and 0 <= index < alphabet.vocab_size for index in encoded)

    @pytest.mark.parametrize(
        ("sequence", "mods", "sites", "expected_tokens", "charge", "expected_mz"),
        [
            (
                "QKPHPSMEKHPPRTT",
                "Gln->pyro-Glu@Q^Any_N-term;Oxidation@M",
                "1;7",
                [
                    "[Gln->pyro-Glu@Q^Any_N-term]",
                    "K",
                    "P",
                    "H",
                    "P",
                    "S",
                    "[Oxidation@M]",
                    "E",
                    "K",
                    "H",
                    "P",
                    "P",
                    "R",
                    "T",
                    "T",
                ],
                4,
                443.22425,
            ),
            (
                "AAVAVGAASGC",
                "Acetyl@Any_N-term;Carbamidomethyl@C",
                "0;11",
                [
                    "[Acetyl@Any_N-term]",
                    "A",
                    "A",
                    "V",
                    "A",
                    "V",
                    "G",
                    "A",
                    "A",
                    "S",
                    "G",
                    "[Carbamidomethyl@C]",
                ],
                2,
                488.23184,
            ),
        ],
    )
    def test_apply_modifications_and_mass(
        self,
        alphabet,
        sequence,
        mods,
        sites,
        expected_tokens,
        charge,
        expected_mz,
    ):
        """Ensure complex modification combinations preserve residue alignment and masses."""

        tokens = alphabet.apply_modifications(sequence, mods, sites)
        assert tokens == expected_tokens

        token_indices = alphabet.encode(sequence, mods, sites)
        token_tensor = torch.tensor(token_indices, dtype=torch.long)
        mz = alphabet.calc_mass_batch_from_tokens(
            token_tensor.unsqueeze(0), torch.tensor([charge], dtype=torch.float32)
        ).item()
        assert mz == pytest.approx(expected_mz, rel=1e-4)

        tokenized = alphabet.tokenize(sequence, mods, sites)
        assert tokenized == expected_tokens

        mass = alphabet.get_sequence_mass(token_indices, charge)
        assert mass == pytest.approx(expected_mz, rel=0, abs=1e-4)


class TestAlphabetTokenization:
    """Test suite for tokenize and encode methods."""

    def test_encode_sequence_with_unknown_residue(self, alphabet, test_peptide_base):
        """Unknown residues cannot silently become encodable targets."""
        peptide_with_unknown = f"{test_peptide_base}Z"
        with pytest.raises(UnsupportedPeptideEncodingError, match="fixed vocabulary"):
            alphabet.encode(peptide_with_unknown, "", "")

    @pytest.mark.parametrize(
        ("sequence", "mods", "mod_sites"),
        [
            ("PEPTIDE", "", ""),
            ("PEMTIDE", "Oxidation@M", "3"),
            ("PEPTIDE", "Acetyl@Any_N-term", "0"),
            ("EEPTIDE", "Glu->pyro-Glu@E^Any_N-term", "1"),
            ("PEPTIDE", "Amidated@Any_C-term", "-1"),
            ("PEMTIDE", "Acetyl@Any_N-term;Oxidation@M;Amidated@Any_C-term", "0;3;-1"),
            ("EEPTIDE", "Acetyl@Any_N-term;Glu->pyro-Glu@E^Any_N-term", "0;1"),
        ],
        ids=[
            "unmodified",
            "in_sequence_replace",
            "n_term_terminus_add",
            "n_term_residue_replace",
            "c_term_add",
            "multi_mod",
            "terminus_and_residue",
        ],
    )
    def test_encoded_length_matches_encode(self, alphabet, sequence, mods, mod_sites):
        """``encoded_length`` must equal ``len(encode)`` for every mod placement.

        Guards the closed-form length (used to filter over-length peptides) against
        any future tokenizer change that would make a modification expand to a
        different number of tokens.
        """
        assert alphabet.encoded_length(sequence, mods, mod_sites) == len(alphabet.encode(sequence, mods, mod_sites))

    @pytest.mark.parametrize("encode", [Alphabet.encoded_length, Alphabet.encode])
    def test_encoded_length_rejects_out_of_range_mod_site(self, alphabet, encode):
        """Invalid positive mod sites fail before length filtering can mask them."""
        with pytest.raises(ValueError, match="does not match site"):
            encode(alphabet, "PEP", "Oxidation@M", "99")


class TestAlphabetDecoding:
    """Test suite for decode method and its variants."""

    def test_decode_1d_tensor(self, alphabet, test_peptide_base):
        """Test decoding a 1D tensor."""
        indices = torch.tensor([alphabet.tok_to_idx[c] for c in test_peptide_base])
        result = alphabet.decode(indices)
        assert result == test_peptide_base

    def test_decode_2d_tensor(self, alphabet, test_peptide_base, test_peptide_protein):
        """Test decoding a 2D tensor (batch)."""
        indices = torch.tensor(
            [
                [alphabet.tok_to_idx[c] for c in test_peptide_base],
                [alphabet.tok_to_idx[c] for c in test_peptide_protein],
            ]
        )
        result = alphabet.decode(indices)
        assert len(result) == 2
        assert result[0] == test_peptide_base
        assert result[1] == test_peptide_protein

    def test_decode_with_special_tokens_removal(self, alphabet):
        """Test decoding with special token removal."""
        indices = torch.tensor(
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["P"],
                alphabet.tok_to_idx["E"],
                alphabet.tok_to_idx["P"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ]
        )
        result = alphabet.decode(indices, remove_special_tokens=True)
        assert result == "PEP"

    def test_decode_to_single_char(self, alphabet, test_peptide_base):
        """Test decoding to single characters."""
        indices = torch.tensor([alphabet.tok_to_idx[c] for c in test_peptide_base])
        result = alphabet.decode(indices, to_single_char=True)
        assert len(result) == 7
        assert all(len(c) == 1 for c in result)

    def test_decode_remove_modifications(self, alphabet):
        encoded = alphabet.encode("PEPTMDE", "Oxidation@M", "5")
        assert alphabet.decode(encoded, remove_special_tokens=True) == "PEPT[Oxidation@M]DE"
        assert alphabet.decode(encoded, remove_special_tokens=True, remove_modifications=True) == "PEPTMDE"

    def test_decode_stops_at_first_eos(self, alphabet):
        tokens = [
            alphabet.cls_idx,
            *alphabet.encode("PEP", "", ""),
            alphabet.eos_idx,
            *alphabet.encode("TIDE", "", ""),
            alphabet.eos_idx,
        ]
        assert alphabet.decode(tokens, remove_special_tokens=True) == "PEP"

    def test_decode_drops_padding_inside_sequence(self, alphabet):
        tokens = [
            alphabet.cls_idx,
            *alphabet.encode("PE", "", ""),
            alphabet.padding_idx,
            *alphabet.encode("P", "", ""),
            alphabet.eos_idx,
        ]
        assert alphabet.decode(tokens, remove_special_tokens=True) == "PEP"

    def test_decode_without_eos_keeps_everything(self, alphabet):
        tokens = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.padding_idx, alphabet.padding_idx]
        assert alphabet.decode(tokens, remove_special_tokens=True) == "PEPTIDE"

    @pytest.mark.parametrize(
        ("token", "expected"),
        [
            ("L", "I"),
            ("[Deamidated@N]", "D"),
            ("[Glu->pyro-Glu@E^Any_N-term]", "[Gln->pyro-Glu@Q^Any_N-term]"),
        ],
    )
    def test_decode_to_mass_equivalent(self, alphabet, token, expected):
        indices = torch.tensor([alphabet.tok_to_idx[token]])

        assert alphabet.decode(indices, to_mass_equivalent=True) == expected

    def test_decode_list_of_tensors(self, alphabet):
        """Test decoding a list of tensors."""
        tensor_list = [
            torch.tensor([alphabet.tok_to_idx[c] for c in "PEP"]),
            torch.tensor([alphabet.tok_to_idx[c] for c in "PROTEIN"]),
        ]
        result = alphabet.decode(tensor_list)
        assert result[0] == "PEP"
        assert result[1] == "PROTEIN"


class TestAlphabetSpecialTokens:
    """Test suite for special token handling."""

    def test_remove_special_tokens_1d(self, alphabet):
        """Test removing special tokens from 1D tensor."""
        tokens = torch.tensor(
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["P"],
                alphabet.tok_to_idx["E"],
                alphabet.tok_to_idx["P"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ]
        )
        result = alphabet.remove_special_tokens(tokens)
        assert len(result) == 3
        assert alphabet.cls_idx not in result
        assert alphabet.eos_idx not in result
        assert alphabet.padding_idx not in result

    def test_remove_special_tokens_2d(self, alphabet):
        """Test removing special tokens from 2D tensor."""
        tokens = torch.tensor(
            [
                [alphabet.cls_idx, alphabet.tok_to_idx["P"], alphabet.tok_to_idx["E"], alphabet.eos_idx],
                [alphabet.cls_idx, alphabet.tok_to_idx["A"], alphabet.padding_idx, alphabet.padding_idx],
            ]
        )
        result = alphabet.remove_special_tokens(tokens)
        assert len(result) == 2
        # First sequence: P, E
        assert len(result[0]) == 2
        # Second sequence: A (no EOS, so padding is removed)
        assert len(result[1]) == 1

    def test_remove_special_tokens_stops_at_first_eos(self, alphabet):
        """Test that special token removal stops at first EOS."""
        tokens = torch.tensor(
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["P"],
                alphabet.eos_idx,
                alphabet.tok_to_idx["E"],  # This should be excluded
            ]
        )
        result = alphabet.remove_special_tokens(tokens)
        assert len(result) == 1
        assert result[0] == alphabet.tok_to_idx["P"]


class TestAlphabetMassCalculations:
    """Test suite for mass calculation methods."""

    @pytest.mark.parametrize(
        ("token", "residue"),
        [("[Pro->(2S,4R)-4-fluoroproline@P]", "P"), ("[Glc-TA@Any_N-term]", None)],
    )
    def test_mass_tables_preserve_precision_before_float32_conversion(self, alphabet, token, residue):
        mass_residue = AA_ASCII_MASS[ord(residue)] if residue is not None else 0.0

        assert alphabet.masses[token] == mass_residue + MODIFICATIONS[token]
        assert alphabet.idx_to_mass[alphabet.tok_to_idx[token]] == alphabet.masses[token]

    def test_get_sequence_mass_simple(self, alphabet):
        """Test mass calculation for a simple peptide from both tensor and list input."""
        expected = (3 * float(alphabet.token_masses[alphabet.tok_to_idx["A"]]) + MASS_H2O + MASS_PROTON) / 1
        indices = [alphabet.tok_to_idx[c] for c in "AAA"]

        assert alphabet.get_sequence_mass(torch.tensor(indices), charge=1) == pytest.approx(expected, abs=1e-4)
        assert alphabet.get_sequence_mass(indices, charge=1) == pytest.approx(expected, abs=1e-4)

    def test_get_sequence_mass_with_charge(self, alphabet):
        """Test mass calculation with different charges."""
        tokens = torch.tensor([alphabet.tok_to_idx[c] for c in "AAA"])
        mass_charge_1 = alphabet.get_sequence_mass(tokens, charge=1)
        mass_charge_2 = alphabet.get_sequence_mass(tokens, charge=2)
        # Higher charge should give smaller m/z
        assert mass_charge_2 < mass_charge_1

    def test_get_sequence_mass_filters_special_tokens(self, alphabet):
        """Test that special tokens are excluded from mass calculation."""
        tokens_with_special = torch.tensor(
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["A"],
                alphabet.tok_to_idx["A"],
                alphabet.eos_idx,
            ]
        )
        tokens_without_special = torch.tensor(
            [
                alphabet.tok_to_idx["A"],
                alphabet.tok_to_idx["A"],
            ]
        )
        mass_with = alphabet.get_sequence_mass(tokens_with_special, charge=1)
        mass_without = alphabet.get_sequence_mass(tokens_without_special, charge=1)
        assert abs(mass_with - mass_without) < 0.01

    def test_calc_mass_batch_from_tokens(self, alphabet):
        """Test batch mass calculation."""
        batch = torch.tensor(
            [
                [alphabet.tok_to_idx["A"], alphabet.tok_to_idx["A"], alphabet.padding_idx],
                [alphabet.tok_to_idx["G"], alphabet.tok_to_idx["G"], alphabet.tok_to_idx["G"]],
            ]
        )
        charges = torch.tensor([1, 2])
        masses = alphabet.calc_mass_batch_from_tokens(batch, charges)
        assert masses.shape == (2,)
        assert all(m > 0 for m in masses)

    def test_calc_mass_batch_handles_padding(self, alphabet):
        """Test that padding is excluded from batch mass calculation."""
        batch = torch.tensor(
            [
                [alphabet.tok_to_idx["A"], alphabet.tok_to_idx["A"], alphabet.padding_idx, alphabet.padding_idx],
                [alphabet.tok_to_idx["A"], alphabet.tok_to_idx["A"], alphabet.tok_to_idx["A"], alphabet.padding_idx],
            ]
        )
        charges = torch.tensor([1, 1])
        masses = alphabet.calc_mass_batch_from_tokens(batch, charges)
        # Second sequence has 3 As, first has 2 As
        assert masses[1] > masses[0]

    def test_calc_mass_batch_device_preservation(self, alphabet):
        """Test that mass calculation preserves device."""
        batch = torch.tensor([[alphabet.tok_to_idx["A"], alphabet.tok_to_idx["A"]]])
        charges = torch.tensor([1])

        # CPU test
        masses_cpu = alphabet.calc_mass_batch_from_tokens(batch, charges)
        assert masses_cpu.device.type == "cpu"

        # GPU test if available
        if torch.cuda.is_available():
            batch_cuda = batch.cuda()
            charges_cuda = charges.cuda()
            masses_cuda = alphabet.calc_mass_batch_from_tokens(batch_cuda, charges_cuda)
            assert masses_cuda.device.type == "cuda"


class TestAlphabetEdgeCases:
    """Test suite for edge cases and error handling."""

    def test_empty_sequence_tokenization(self, alphabet):
        """Test tokenization of empty sequence."""
        result = alphabet.tokenize("", "", "")
        assert result == []

    def test_empty_sequence_encoding(self, alphabet):
        """Test encoding of empty sequence."""
        result = alphabet.encode("", "", "")
        assert result == []

    def test_empty_tensor_decoding(self, alphabet):
        """Test decoding of empty tensor."""
        empty_tensor = torch.tensor([], dtype=torch.long)
        result = alphabet.decode(empty_tensor)
        assert result == ""

    def test_single_token_operations(self, alphabet):
        """Test operations on single token."""
        token_idx = alphabet.tok_to_idx["A"]
        tensor = torch.tensor([token_idx])
        result = alphabet.decode(tensor)
        assert result == "A"

    def test_modification_without_base_aa(self, alphabet, test_peptide_base):
        """Test handling of terminal modifications."""
        # Terminal modifications don't have base amino acids
        result = alphabet.tokenize(test_peptide_base, "Acetyl@Any_N-term", "0")
        assert "[Acetyl@Any_N-term]" in result


class TestAlphabetPadToLength:
    """Test suite for Alphabet.pad_to_length method."""

    def test_pad_1d_tensor_padding(self, alphabet):
        """Test padding a 1D tensor that needs padding."""
        seq = torch.tensor([1, 2, 3])
        result = alphabet.pad_to_length(seq, 5)

        assert result.shape == (5,)
        assert torch.equal(result[:3], seq)
        assert torch.all(result[3:] == alphabet.padding_idx)

    def test_pad_1d_tensor_truncation(self, alphabet):
        """Test truncating a 1D tensor that's too long."""
        seq = torch.tensor([1, 2, 3, 4, 5])
        result = alphabet.pad_to_length(seq, 3)

        assert result.shape == (3,)
        assert torch.equal(result, seq[:3])

    def test_pad_1d_tensor_exact_length(self, alphabet):
        """Test 1D tensor that's already the target length."""
        seq = torch.tensor([1, 2, 3])
        result = alphabet.pad_to_length(seq, 3)

        assert result.shape == (3,)
        assert torch.equal(result, seq)

    def test_pad_2d_tensor_padding(self, alphabet):
        """Test padding a 2D tensor (batch of sequences)."""
        batch = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result = alphabet.pad_to_length(batch, 5)

        assert result.shape == (2, 5)
        assert torch.equal(result[:, :3], batch)
        assert torch.all(result[:, 3:] == alphabet.padding_idx)

    def test_pad_2d_tensor_truncation(self, alphabet):
        """Test truncating a 2D tensor."""
        batch = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        result = alphabet.pad_to_length(batch, 2)

        assert result.shape == (2, 2)
        assert torch.equal(result, batch[:, :2])

    def test_pad_2d_tensor_exact_length(self, alphabet):
        """Test 2D tensor that's already the target length."""
        batch = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result = alphabet.pad_to_length(batch, 3)

        assert result.shape == (2, 3)
        assert torch.equal(result, batch)

    def test_pad_3d_tensor_padding(self, alphabet):
        """Test padding a 3D tensor (beam search results)."""
        # Shape: (batch=2, beams=3, seq_len=4)
        beams = torch.tensor(
            [
                [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
                [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]],
            ]
        )
        result = alphabet.pad_to_length(beams, 6)

        assert result.shape == (2, 3, 6)
        assert torch.equal(result[:, :, :4], beams)
        assert torch.all(result[:, :, 4:] == alphabet.padding_idx)

    def test_pad_3d_tensor_truncation(self, alphabet):
        """Test truncating a 3D tensor."""
        # Shape: (batch=2, beams=3, seq_len=5)
        beams = torch.randint(1, 10, (2, 3, 5))
        result = alphabet.pad_to_length(beams, 3)

        assert result.shape == (2, 3, 3)
        assert torch.equal(result, beams[:, :, :3])

    def test_pad_3d_tensor_exact_length(self, alphabet):
        """Test 3D tensor that's already the target length."""
        beams = torch.randint(1, 10, (2, 3, 4))
        result = alphabet.pad_to_length(beams, 4)

        assert result.shape == (2, 3, 4)
        assert torch.equal(result, beams)

    def test_pad_list_of_tensors(self, alphabet):
        """Test padding a list of 1D tensors of varying lengths."""
        tensors = [
            torch.tensor([1, 2, 3]),
            torch.tensor([4, 5]),
            torch.tensor([6, 7, 8, 9]),
        ]
        result = alphabet.pad_to_length(tensors, 5)

        assert result.shape == (3, 5)
        # Check first tensor
        assert torch.equal(result[0, :3], tensors[0])
        assert torch.all(result[0, 3:] == alphabet.padding_idx)
        # Check second tensor
        assert torch.equal(result[1, :2], tensors[1])
        assert torch.all(result[1, 2:] == alphabet.padding_idx)
        # Check third tensor
        assert torch.equal(result[2, :4], tensors[2])
        assert torch.all(result[2, 4:] == alphabet.padding_idx)

    def test_pad_list_truncation(self, alphabet):
        """Test truncating a list of tensors."""
        tensors = [
            torch.tensor([1, 2, 3, 4, 5]),
            torch.tensor([6, 7, 8, 9, 10]),
        ]
        result = alphabet.pad_to_length(tensors, 3)

        assert result.shape == (2, 3)
        assert torch.equal(result[0], tensors[0][:3])
        assert torch.equal(result[1], tensors[1][:3])

    def test_pad_preserves_dtype(self, alphabet):
        """Test that padding preserves the original tensor dtype."""
        seq_int32 = torch.tensor([1, 2, 3], dtype=torch.int32)
        result_int32 = alphabet.pad_to_length(seq_int32, 5)
        assert result_int32.dtype == torch.int32

        seq_int64 = torch.tensor([1, 2, 3], dtype=torch.int64)
        result_int64 = alphabet.pad_to_length(seq_int64, 5)
        assert result_int64.dtype == torch.int64

    def test_pad_preserves_device(self, alphabet):
        """Test that padding preserves the original tensor device."""
        seq = torch.tensor([1, 2, 3])
        result = alphabet.pad_to_length(seq, 5)
        assert result.device == seq.device

        if torch.cuda.is_available():
            seq_cuda = seq.cuda()
            result_cuda = alphabet.pad_to_length(seq_cuda, 5)
            assert result_cuda.device == seq_cuda.device

    def test_pad_4d_tensor_supported(self, alphabet):
        """Test padding on tensors with more than 3 dimensions."""
        tensor_4d = torch.randint(0, 10, (2, 3, 4, 2))
        result = alphabet.pad_to_length(tensor_4d, 6)
        assert result.shape == (2, 3, 4, 6)
        assert torch.equal(result[..., :2], tensor_4d[..., :2])
        assert torch.all(result[..., 2:] == alphabet.padding_idx)

    def test_pad_empty_list_raises_error(self, alphabet):
        """Test that an empty list raises an error."""
        with pytest.raises(RuntimeError, match="stack expects a non-empty TensorList"):
            alphabet.pad_to_length([], 5)

    def test_pad_single_element_sequences(self, alphabet):
        """Test padding sequences with single elements."""
        # 1D
        seq_1d = torch.tensor([5])
        result_1d = alphabet.pad_to_length(seq_1d, 3)
        assert result_1d.shape == (3,)
        assert result_1d[0] == 5
        assert torch.all(result_1d[1:] == alphabet.padding_idx)

        # 2D
        seq_2d = torch.tensor([[5], [6]])
        result_2d = alphabet.pad_to_length(seq_2d, 3)
        assert result_2d.shape == (2, 3)
        assert result_2d[0, 0] == 5
        assert result_2d[1, 0] == 6
        assert torch.all(result_2d[:, 1:] == alphabet.padding_idx)

        # 3D
        seq_3d = torch.tensor([[[5]], [[6]]])
        result_3d = alphabet.pad_to_length(seq_3d, 3)
        assert result_3d.shape == (2, 1, 3)
        assert result_3d[0, 0, 0] == 5
        assert result_3d[1, 0, 0] == 6
        assert torch.all(result_3d[:, :, 1:] == alphabet.padding_idx)

    def test_pad_zero_length_target_truncates_completely(self, alphabet):
        """Test that target length of 0 returns empty sequences."""
        seq_1d = torch.tensor([1, 2, 3])
        result_1d = alphabet.pad_to_length(seq_1d, 0)
        assert result_1d.shape == (0,)

        seq_2d = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result_2d = alphabet.pad_to_length(seq_2d, 0)
        assert result_2d.shape == (2, 0)

        seq_3d = torch.randint(0, 10, (2, 3, 4))
        result_3d = alphabet.pad_to_length(seq_3d, 0)
        assert result_3d.shape == (2, 3, 0)

    def test_pad_returns_mask(self, alphabet):
        """Test optional padding mask."""
        seq = torch.tensor([1, 2, 3])
        padded, mask = alphabet.pad_to_length(seq, 5, return_mask=True)
        assert torch.equal(padded, torch.tensor([1, 2, 3, alphabet.padding_idx, alphabet.padding_idx]))
        assert torch.equal(mask, torch.tensor([False, False, False, True, True]))

    def test_pad_along_specific_dimension(self, alphabet):
        """Test padding along a non-trailing dimension."""
        logits = torch.randn(2, 3, 5)
        padded, mask = alphabet.pad_to_length(logits, 5, dim=1, return_mask=True)
        assert padded.shape == (2, 5, 5)
        assert torch.equal(padded[:, :3], logits)
        assert torch.all(~mask[:, :3])
        assert torch.all(mask[:, 3:])
        assert torch.all(padded[:, 3:] == alphabet.padding_idx)

    def test_truncate_along_specific_dimension(self, alphabet):
        """Test truncation along a chosen dimension."""
        logits = torch.randn(2, 6, 5)
        truncated = alphabet.pad_to_length(logits, 4, dim=1)
        assert truncated.shape == (2, 4, 5)
        assert torch.equal(truncated, logits[:, :4])


class TestTerminalModificationTokenSets:
    """Tests for the standalone terminal-modification token partition."""

    def test_terminal_mod_sets_partition_standalone_from_anchored_mods(self, alphabet):
        n_tokens = {alphabet.idx_to_tok[idx] for idx in alphabet.possible_n_term_mod_tokens.tolist()}
        c_tokens = {alphabet.idx_to_tok[idx] for idx in alphabet.possible_c_term_mod_tokens.tolist()}

        assert "[Acetyl@Any_N-term]" in n_tokens
        assert "[Acetyl@Protein_N-term]" in n_tokens
        assert "[Amidated@Any_C-term]" in c_tokens
        assert "[Gln->pyro-Glu@Q^Any_N-term]" not in n_tokens
        assert not n_tokens & c_tokens
        assert all("_N-term" in token and "^" not in token for token in n_tokens)
        assert all("_C-term" in token and "^" not in token for token in c_tokens)


class TestDecodeDirection:
    """Tests for checkpoint-order targets and canonical output conversion."""

    def test_reverse_tensor_preserves_cls_eos_and_padding(self, alphabet):
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        tokens = torch.tensor(
            [
                [alphabet.cls_idx, token_a, token_c, alphabet.eos_idx, alphabet.padding_idx],
                [alphabet.cls_idx, token_c, alphabet.eos_idx, alphabet.padding_idx, alphabet.padding_idx],
            ]
        )

        reversed_tokens = reverse_peptide_token_tensors(tokens, alphabet)

        assert reversed_tokens.tolist() == [
            [alphabet.cls_idx, token_c, token_a, alphabet.eos_idx, alphabet.padding_idx],
            [alphabet.cls_idx, token_c, alphabet.eos_idx, alphabet.padding_idx, alphabet.padding_idx],
        ]

    def test_reverse_tensor_supports_one_dimensional_tokens_without_eos(self, alphabet):
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        tokens = torch.tensor([alphabet.cls_idx, token_a, token_c])

        reversed_tokens = reverse_peptide_token_tensors(tokens, alphabet)

        assert reversed_tokens.tolist() == [alphabet.cls_idx, token_c, token_a]

    def test_reverse_tensor_includes_padding_before_eos_in_peptide_span(self, alphabet):
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        token_g = alphabet.tok_to_idx["G"]
        tokens = torch.tensor(
            [[token_a, token_c, alphabet.padding_idx, token_g, alphabet.eos_idx, alphabet.padding_idx]]
        )

        reversed_tokens = reverse_peptide_token_tensors(tokens, alphabet)

        assert reversed_tokens.tolist() == [
            [token_g, alphabet.padding_idx, token_c, token_a, alphabet.eos_idx, alphabet.padding_idx]
        ]

    def test_reverse_tensor_does_not_extract_device_scalars(self, alphabet, monkeypatch):
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        tokens = torch.tensor(
            [
                [alphabet.cls_idx, token_a, token_c, alphabet.eos_idx],
                [token_c, token_a, alphabet.padding_idx, alphabet.padding_idx],
            ]
        )

        with monkeypatch.context() as context:
            context.setattr(torch.Tensor, "item", lambda *_args, **_kwargs: pytest.fail("unexpected Tensor.item()"))
            reversed_tokens = reverse_peptide_token_tensors(tokens, alphabet)

        assert reversed_tokens.tolist() == [
            [alphabet.cls_idx, token_c, token_a, alphabet.eos_idx],
            [token_a, token_c, alphabet.padding_idx, alphabet.padding_idx],
        ]

    def test_canonicalization_supports_beam_and_greedy_shapes(self, alphabet):
        token_a = alphabet.tok_to_idx["A"]
        token_c = alphabet.tok_to_idx["C"]
        greedy = torch.tensor([[token_c, token_a, alphabet.eos_idx]])
        beams = torch.tensor([[[alphabet.cls_idx, token_c, token_a, alphabet.eos_idx]]])

        assert to_canonical_token_order(greedy, "c_to_n", alphabet).tolist() == [[token_a, token_c, alphabet.eos_idx]]
        assert to_canonical_token_order(beams, "c_to_n", alphabet).tolist() == [
            [[alphabet.cls_idx, token_a, token_c, alphabet.eos_idx]]
        ]


@pytest.mark.parametrize(("shape", "expected"), [((0,), ""), ((0, 3), []), ((2, 0), ["", ""])])
def test_decode_empty_tensor_shapes(alphabet, shape, expected):
    assert alphabet.decode(torch.empty(shape, dtype=torch.long), remove_special_tokens=True) == expected


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_decode_combined_flags_preserves_batch_and_input(alphabet, device):
    tokens = [
        alphabet.cls_idx,
        *alphabet.encode("MIL", "Oxidation@M", "1"),
        alphabet.eos_idx,
        *alphabet.encode("PEP", "", ""),
    ]
    batch = torch.tensor([tokens, tokens], device=device)
    original = batch.clone()
    expected = "".join(
        alphabet.idx_to_tok[alphabet.mass_equivalences_idx.get(idx, idx)]
        for idx in alphabet.encode("MIL", "Oxidation@M", "1")
    )
    assert alphabet.decode(batch, remove_special_tokens=True, to_mass_equivalent=True) == [expected, expected]
    assert alphabet.decode(batch, remove_special_tokens=True, remove_modifications=True) == ["MIL", "MIL"]
    for strip in (False, True):
        alphabet.decode(batch, remove_special_tokens=strip, to_mass_equivalent=True)
    torch.testing.assert_close(batch, original)
    filtered = alphabet.remove_special_tokens(batch)
    assert all(row.device == batch.device for row in filtered)
    assert alphabet.decode(filtered, remove_modifications=True) == ["MIL", "MIL"]


def test_decode_combines_modifications_mass_equivalence_and_single_char(alphabet):
    tokens = alphabet.encode("MIL", "Oxidation@M", "1")
    mapped = [alphabet.mass_equivalences_idx.get(idx, idx) for idx in tokens]
    mapped = [alphabet.mod_to_unmod_idx.get(idx, idx) for idx in mapped]
    expected = "".join(alphabet.idx_to_single_char[idx] for idx in mapped)
    assert alphabet.decode(tokens, to_mass_equivalent=True, remove_modifications=True, to_single_char=True) == expected


@pytest.mark.parametrize("shape", [(), (1, 2, 3)])
def test_decode_rejects_unsupported_tensor_dimensions(alphabet, shape):
    with pytest.raises(ValueError, match="Expected 1D or 2D tensor"):
        alphabet.decode(torch.zeros(shape, dtype=torch.long))
