#!/usr/bin/env python3
"""Unit tests for AlphaPeptDeep calibration features.

Tests PTM conversion, ProForma formatting, and feature computation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Add utils to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from alphapeptdeep_features import (
    ALPHANOVO_TO_UNIMOD,
    INSTRUMENT_TYPE_MAPPING,
    _find_matching_ions,
    convert_alphanovo_to_proforma,
    get_alphapeptdeep_instrument_type,
    tokenize_proforma_sequence,
)


class TestAlphanovoToUnimodMapping:
    """Tests for the ALPHANOVO_TO_UNIMOD mapping dictionary."""

    def test_carbamidomethyl_mapping(self):
        """Test that Carbamidomethyl@C maps to UNIMOD:4."""
        assert ALPHANOVO_TO_UNIMOD["[Carbamidomethyl@C]"] == 4

    def test_oxidation_mapping(self):
        """Test that Oxidation@M maps to UNIMOD:35."""
        assert ALPHANOVO_TO_UNIMOD["[Oxidation@M]"] == 35

    def test_phospho_mappings(self):
        """Test that Phospho modifications map to UNIMOD:21."""
        assert ALPHANOVO_TO_UNIMOD["[Phospho@S]"] == 21
        assert ALPHANOVO_TO_UNIMOD["[Phospho@T]"] == 21

    def test_acetyl_mappings(self):
        """Test that Acetyl modifications map to UNIMOD:1."""
        assert ALPHANOVO_TO_UNIMOD["[Acetyl@Any_N-term]"] == 1
        assert ALPHANOVO_TO_UNIMOD["[Acetyl@Protein_N-term]"] == 1
        assert ALPHANOVO_TO_UNIMOD["[Acetyl@K]"] == 1

    def test_deamidation_mappings(self):
        """Test that Deamidated modifications map to UNIMOD:7."""
        assert ALPHANOVO_TO_UNIMOD["[Deamidated@N]"] == 7
        assert ALPHANOVO_TO_UNIMOD["[Deamidated@Q]"] == 7

    def test_ubiquitination_mapping(self):
        """Test that GG@K maps to UNIMOD:121."""
        assert ALPHANOVO_TO_UNIMOD["[GG@K]"] == 121
        assert ALPHANOVO_TO_UNIMOD["[GG@Protein_N-term]"] == 121

    def test_pyro_glutamate_mappings(self):
        """Test pyro-glutamate modification mappings."""
        assert ALPHANOVO_TO_UNIMOD["[Gln->pyro-Glu@Q^Any_N-term]"] == 28
        assert ALPHANOVO_TO_UNIMOD["[Glu->pyro-Glu@E^Any_N-term]"] == 27

    def test_amidation_mapping(self):
        """Test that Amidated@Any_C-term maps to UNIMOD:2."""
        assert ALPHANOVO_TO_UNIMOD["[Amidated@Any_C-term]"] == 2


class TestConvertAlphanovoToProforma:
    """Tests for convert_alphanovo_to_proforma function."""

    def test_unmodified_peptide(self):
        """Test conversion of unmodified peptide."""
        tokens = ["A", "M", "K"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "AMK"

    def test_oxidation_modification(self):
        """Test conversion with Oxidation@M."""
        tokens = ["A", "M", "[Oxidation@M]", "K"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "AM[UNIMOD:35]K"

    def test_carbamidomethyl_modification(self):
        """Test conversion with Carbamidomethyl@C."""
        tokens = ["A", "C", "[Carbamidomethyl@C]", "K"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "AC[UNIMOD:4]K"

    def test_phosphorylation_serine(self):
        """Test conversion with Phospho@S."""
        tokens = ["P", "S", "[Phospho@S]", "K"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "PS[UNIMOD:21]K"

    def test_phosphorylation_threonine(self):
        """Test conversion with Phospho@T."""
        tokens = ["P", "T", "[Phospho@T]", "R"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "PT[UNIMOD:21]R"

    def test_n_terminal_acetylation(self):
        """Test conversion with N-terminal acetylation."""
        tokens = ["[Acetyl@Any_N-term]", "A", "K"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "[UNIMOD:1]-AK"

    def test_c_terminal_amidation(self):
        """Test conversion with C-terminal amidation."""
        tokens = ["A", "K", "[Amidated@Any_C-term]"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "AK-[UNIMOD:2]"

    def test_both_terminal_modifications(self):
        """Test conversion with both N-terminal and C-terminal modifications."""
        tokens = ["[Acetyl@Any_N-term]", "A", "K", "[Amidated@Any_C-term]"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "[UNIMOD:1]-AK-[UNIMOD:2]"

    def test_multiple_modifications(self):
        """Test conversion with multiple modifications."""
        tokens = ["A", "M", "[Oxidation@M]", "C", "[Carbamidomethyl@C]", "K"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "AM[UNIMOD:35]C[UNIMOD:4]K"

    def test_deamidation(self):
        """Test conversion with Deamidated modifications."""
        tokens = ["P", "N", "[Deamidated@N]", "K"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "PN[UNIMOD:7]K"

    def test_ubiquitination(self):
        """Test conversion with GG@K (ubiquitination)."""
        tokens = ["A", "K", "[GG@K]", "R"]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "AK[UNIMOD:121]R"

    def test_empty_tokens(self):
        """Test conversion with empty token list."""
        result = convert_alphanovo_to_proforma([])
        assert result == ""

    def test_complex_peptide(self):
        """Test conversion of a complex peptide with multiple PTMs."""
        tokens = [
            "[Acetyl@Any_N-term]",
            "M",
            "[Oxidation@M]",
            "A",
            "S",
            "[Phospho@S]",
            "C",
            "[Carbamidomethyl@C]",
            "K",
        ]
        result = convert_alphanovo_to_proforma(tokens)
        assert result == "[UNIMOD:1]-M[UNIMOD:35]AS[UNIMOD:21]C[UNIMOD:4]K"


class TestTokenizeProformaSequence:
    """Tests for tokenize_proforma_sequence function."""

    def test_unmodified_sequence(self):
        """Test tokenization of unmodified sequence."""
        result = tokenize_proforma_sequence("AMK")
        assert result == ["A", "M", "K"]

    def test_sequence_with_modification(self):
        """Test tokenization of sequence with modification."""
        result = tokenize_proforma_sequence("AM[UNIMOD:35]K")
        assert result == ["A", "M", "[UNIMOD:35]", "K"]

    def test_sequence_with_n_terminal_mod(self):
        """Test tokenization with N-terminal modification."""
        result = tokenize_proforma_sequence("[UNIMOD:1]-AK")
        assert result == ["[UNIMOD:1]", "A", "K"]

    def test_sequence_with_c_terminal_mod(self):
        """Test tokenization with C-terminal modification."""
        result = tokenize_proforma_sequence("AK-[UNIMOD:2]")
        assert result == ["A", "K", "[UNIMOD:2]"]

    def test_sequence_with_multiple_mods(self):
        """Test tokenization with multiple modifications."""
        result = tokenize_proforma_sequence("AM[UNIMOD:35]C[UNIMOD:4]K")
        assert result == ["A", "M", "[UNIMOD:35]", "C", "[UNIMOD:4]", "K"]


class TestFindMatchingIons:
    """Tests for _find_matching_ions function."""

    def test_perfect_match(self):
        """Test perfect match between source and target."""
        source_mz = [100.0, 200.0, 300.0]
        target_mz = [100.0, 200.0, 300.0]
        target_int = [1.0, 1.0, 1.0]
        match_rate, match_int = _find_matching_ions(source_mz, target_mz, target_int, 0.1)
        assert match_rate == 1.0
        assert match_int == 1.0

    def test_partial_match(self):
        """Test partial match."""
        source_mz = [100.0, 200.0, 300.0]
        target_mz = [100.0, 250.0, 300.0]
        target_int = [1.0, 1.0, 1.0]
        match_rate, match_int = _find_matching_ions(source_mz, target_mz, target_int, 0.1)
        assert match_rate == pytest.approx(2.0 / 3.0)

    def test_no_match(self):
        """Test no match."""
        source_mz = [100.0, 200.0, 300.0]
        target_mz = [150.0, 250.0, 350.0]
        target_int = [1.0, 1.0, 1.0]
        match_rate, match_int = _find_matching_ions(source_mz, target_mz, target_int, 0.1)
        assert match_rate == 0.0

    def test_tolerance_matching(self):
        """Test matching within tolerance."""
        source_mz = [100.05]
        target_mz = [100.0]
        target_int = [1.0]
        match_rate, match_int = _find_matching_ions(source_mz, target_mz, target_int, 0.1)
        assert match_rate == 1.0

    def test_empty_source(self):
        """Test with empty source."""
        source_mz = []
        target_mz = [100.0]
        target_int = [1.0]
        match_rate, match_int = _find_matching_ions(source_mz, target_mz, target_int, 0.1)
        assert match_rate == 0.0
        assert match_int == 0.0

    def test_numpy_arrays(self):
        """Test with numpy arrays."""
        source_mz = np.array([100.0, 200.0])
        target_mz = np.array([100.0, 200.0])
        target_int = np.array([0.5, 0.5])
        match_rate, match_int = _find_matching_ions(source_mz, target_mz, target_int, 0.1)
        assert match_rate == 1.0
        assert match_int == 1.0


class TestGetAlphapeptdeepInstrumentType:
    """Tests for get_alphapeptdeep_instrument_type function."""

    def test_lumos_mapping(self):
        """Test Lumos instrument mapping."""
        assert get_alphapeptdeep_instrument_type("lumos") == "Lumos"
        assert get_alphapeptdeep_instrument_type("Lumos") == "Lumos"

    def test_qe_mapping(self):
        """Test QE instrument mapping."""
        assert get_alphapeptdeep_instrument_type("qe") == "QE"
        assert get_alphapeptdeep_instrument_type("QE") == "QE"

    def test_qe_variants(self):
        """Test QE variant mappings."""
        assert get_alphapeptdeep_instrument_type("qehf") == "QE"
        assert get_alphapeptdeep_instrument_type("qehfx") == "QE"
        assert get_alphapeptdeep_instrument_type("exploris") == "QE"
        assert get_alphapeptdeep_instrument_type("exploris480") == "QE"

    def test_timstof_mapping(self):
        """Test timsTOF mapping."""
        assert get_alphapeptdeep_instrument_type("timstof") == "timsTOF"

    def test_astral_mapping(self):
        """Test Astral (ThermoTOF) mapping."""
        assert get_alphapeptdeep_instrument_type("astral") == "ThermoTOF"

    def test_sciex_mapping(self):
        """Test SciexTOF mapping."""
        assert get_alphapeptdeep_instrument_type("sciextof") == "SciexTOF"

    def test_orbitrap_variants(self):
        """Test Orbitrap variant mappings (should map to Lumos)."""
        assert get_alphapeptdeep_instrument_type("fusion") == "Lumos"
        assert get_alphapeptdeep_instrument_type("eclipse") == "Lumos"
        assert get_alphapeptdeep_instrument_type("velos") == "Lumos"

    def test_unknown_defaults_to_qe(self):
        """Test that unknown instruments default to QE."""
        assert get_alphapeptdeep_instrument_type("unknown_instrument") == "QE"
        assert get_alphapeptdeep_instrument_type("") == "QE"

    def test_case_insensitive(self):
        """Test case insensitivity."""
        assert get_alphapeptdeep_instrument_type("LUMOS") == "Lumos"
        assert get_alphapeptdeep_instrument_type("TimsTOF") == "timsTOF"


class TestInstrumentTypeMapping:
    """Tests for INSTRUMENT_TYPE_MAPPING dictionary."""

    def test_all_mappings_valid(self):
        """Test that all mappings are valid AlphaPeptDeep instrument types."""
        valid_types = {"QE", "Lumos", "timsTOF", "ThermoTOF", "SciexTOF"}
        for instrument, mapped_type in INSTRUMENT_TYPE_MAPPING.items():
            assert mapped_type in valid_types, f"Invalid mapping for {instrument}: {mapped_type}"

    def test_expected_instruments_present(self):
        """Test that expected instruments are in the mapping."""
        expected = ["lumos", "qe", "timstof", "astral", "exploris", "fusion", "eclipse"]
        for instrument in expected:
            assert instrument in INSTRUMENT_TYPE_MAPPING, f"Missing instrument: {instrument}"


class TestRoundTripConversion:
    """Tests for round-trip conversion (AlphaNovo -> ProForma -> tokens)."""

    @pytest.mark.parametrize(
        "tokens",
        [
            ["A", "M", "K"],
            ["A", "M", "[Oxidation@M]", "K"],
            ["P", "S", "[Phospho@S]", "K"],
            ["A", "C", "[Carbamidomethyl@C]", "K"],
        ],
    )
    def test_simple_round_trip(self, tokens):
        """Test that simple peptides survive round-trip conversion."""
        proforma = convert_alphanovo_to_proforma(tokens)
        # Note: round-trip won't be exact for AlphaNovo tokens because
        # the UNIMOD notation is different, but the sequence should be preserved
        result_tokens = tokenize_proforma_sequence(proforma)
        # Extract amino acids only
        aa_original = [t for t in tokens if len(t) == 1 and t.isupper()]
        aa_result = [t for t in result_tokens if len(t) == 1 and t.isupper()]
        assert aa_original == aa_result


@pytest.fixture
def sample_metadata():
    """Create sample metadata DataFrame for testing."""
    import pandas as pd

    return pd.DataFrame(
        {
            "prediction": [
                ["A", "M", "[Oxidation@M]", "K"],
                ["P", "S", "[Phospho@S]", "R"],
                ["A", "C", "[Carbamidomethyl@C]", "K"],
            ],
            "precursor_charge": [2, 2, 3],
            "mz_array": [
                [100.0, 200.0, 300.0],
                [150.0, 250.0, 350.0],
                [175.0, 275.0, 375.0],
            ],
            "intensity_array": [
                [1.0, 0.5, 0.3],
                [0.8, 0.6, 0.4],
                [0.9, 0.7, 0.5],
            ],
        }
    )


class TestAlphaPeptDeepFeaturesClass:
    """Tests for AlphaPeptDeepFeatures class (without peptdeep dependency)."""

    def test_feature_name(self):
        """Test that feature name is correct."""
        from alphapeptdeep_features import AlphaPeptDeepFeatures

        features = AlphaPeptDeepFeatures()
        assert features.name == "AlphaPeptDeep Features"

    def test_feature_columns(self):
        """Test that feature columns are correct."""
        from alphapeptdeep_features import AlphaPeptDeepFeatures

        features = AlphaPeptDeepFeatures()
        assert features.columns == ["ion_matches", "ion_match_intensity"]

    def test_dependencies_empty(self):
        """Test that dependencies is empty."""
        from alphapeptdeep_features import AlphaPeptDeepFeatures

        features = AlphaPeptDeepFeatures()
        assert features.dependencies == []

    def test_default_parameters(self):
        """Test default parameter values."""
        from alphapeptdeep_features import AlphaPeptDeepFeatures

        features = AlphaPeptDeepFeatures()
        assert features.mz_tolerance == 0.02
        assert features.instrument_type == "QE"
        assert features.collision_energy == 25.0

    def test_custom_parameters(self):
        """Test custom parameter values."""
        from alphapeptdeep_features import AlphaPeptDeepFeatures

        features = AlphaPeptDeepFeatures(
            mz_tolerance=0.05,
            instrument_type="Lumos",
            collision_energy=30.0,
        )
        assert features.mz_tolerance == 0.05
        assert features.instrument_type == "Lumos"
        assert features.collision_energy == 30.0


class TestAlphaPeptDeepChimericFeaturesClass:
    """Tests for AlphaPeptDeepChimericFeatures class (without peptdeep dependency)."""

    def test_feature_name(self):
        """Test that feature name is correct."""
        from alphapeptdeep_features import AlphaPeptDeepChimericFeatures

        features = AlphaPeptDeepChimericFeatures()
        assert features.name == "AlphaPeptDeep Chimeric Features"

    def test_feature_columns(self):
        """Test that feature columns are correct."""
        from alphapeptdeep_features import AlphaPeptDeepChimericFeatures

        features = AlphaPeptDeepChimericFeatures()
        assert features.columns == ["chimeric_ion_matches", "chimeric_ion_match_intensity"]

    def test_dependencies_empty(self):
        """Test that dependencies is empty."""
        from alphapeptdeep_features import AlphaPeptDeepChimericFeatures

        features = AlphaPeptDeepChimericFeatures()
        assert features.dependencies == []
