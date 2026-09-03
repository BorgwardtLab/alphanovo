"""
Test suite for alphanovo converter modules.

This module contains comprehensive tests for all converter functionality including:
- Base converter functionality
- MGF to HDF conversion
- mzML to HDF conversion
- HDF to MGF conversion
- Modification parsing
- Integration tests with real data files
"""

import re
import shutil
import subprocess
import tempfile
import warnings
from array import array
from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple
from unittest.mock import Mock, patch

import numpy as np
import pyteomics
import pytest
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here

from alphanovo.constants.constants import MODIFICATIONS
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.modification_parser import ModificationConfig, ModificationParser
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf, format_sequence_with_mods, process_folder
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS

# Test data paths
TEST_DATA_DIR = here() / "tests" / "test_data" / "conversion"

SMALL_MGF = TEST_DATA_DIR / "small.mgf"
SMALL_HDF = TEST_DATA_DIR / "small.hdf"
SMALL_MZML = TEST_DATA_DIR / "small.mzML"

ALPHANOVO_PPM_INFERENCE_WARNING_REGEX = r"AlphaNovo inference.*precursor_match_mode='ppm'"

_DEFAULT_ISOLATION_WINDOW = object()


def _mzml_spectrum(
    isolation_window=_DEFAULT_ISOLATION_WINDOW,
    *,
    scan_id: str = "scan=123",
    include_peaks: bool = False,
) -> dict:
    if isolation_window is _DEFAULT_ISOLATION_WINDOW:
        isolation_window = {
            "isolation window target m/z": 500.0,
            "isolation window lower offset": 0.7,
            "isolation window upper offset": 0.7,
        }
    precursor = {
        "selectedIonList": {
            "selectedIon": {
                "selected ion m/z": 500.0,
                "charge state": 2,
            }
        }
    }
    if isolation_window is not None:
        precursor["isolationWindow"] = isolation_window
    spectrum = {
        "precursorList": {"precursor": precursor},
        "scan start time": 100.0,
        "ms level": 2,
        "id": scan_id,
    }
    if include_peaks:
        spectrum["m/z array"] = [100.0, 200.0]
        spectrum["intensity array"] = [10.0, 20.0]
    return spectrum


class ConvertedMGF(NamedTuple):
    """Product of converting ``small.mgf`` to HDF once for the whole module.

    Attributes
    ----------
    hdf_path : Path
        Location of the converted HDF file.
    num_spectra : int
        Spectrum count reported by the converter.
    warning_count : int
        Number of ppm-inference warnings raised while converting.
    """

    hdf_path: Path
    num_spectra: int
    warning_count: int


@pytest.fixture(scope="module")
def converted_mgf(tmp_path_factory) -> ConvertedMGF:
    """Convert ``small.mgf`` to HDF once and share the product across tests."""
    output_folder = tmp_path_factory.mktemp("mgf_to_hdf")
    with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX) as caught:
        num_spectra = MGFParser.process_single_file(SMALL_MGF, output_folder)
    return ConvertedMGF(output_folder / "small.hdf", num_spectra, len(caught))


@pytest.fixture(scope="module")
def converted_mzml(tmp_path_factory) -> tuple[Path, int]:
    """Convert the 21 MB ``small.mzML`` to HDF once and share the product across tests."""
    output_folder = tmp_path_factory.mktemp("mzml_to_hdf")
    num_spectra = MzMLParser.process_single_file(SMALL_MZML, output_folder)
    return output_folder / "small.hdf", num_spectra


class TestBaseSpectrumConverter:
    """Test the base converter functionality."""

    def test_validate_spectrum_arrays_valid(self):
        """Test validation passes for valid arrays."""
        mz_array = [100.0, 200.0, 300.0]
        intensity_array = [10.0, 20.0, 30.0]

        # Should not raise any exception
        BaseSpectrumConverter.validate_spectrum_arrays(mz_array, intensity_array)

    def test_validate_spectrum_arrays_empty_mz(self):
        """Test validation fails for empty m/z array."""
        mz_array = []
        intensity_array = [10.0, 20.0, 30.0]

        with pytest.raises(ValueError, match="Spectrum m/z or intensity data is missing"):
            BaseSpectrumConverter.validate_spectrum_arrays(mz_array, intensity_array)

    def test_validate_spectrum_arrays_empty_intensity(self):
        """Test validation fails for empty intensity array."""
        mz_array = [100.0, 200.0, 300.0]
        intensity_array = []

        with pytest.raises(ValueError, match="Spectrum m/z or intensity data is missing"):
            BaseSpectrumConverter.validate_spectrum_arrays(mz_array, intensity_array)

    def test_create_fragment_data(self):
        """Test creation of fragment data."""
        mz_array = [100.0, 200.0, 300.0]
        intensity_array = [10.0, 20.0, 30.0]
        fragment_mz = array("d")
        fragment_intensity = array("d")

        start_idx, stop_idx = BaseSpectrumConverter.create_fragment_data(
            mz_array, intensity_array, fragment_mz, fragment_intensity
        )

        assert start_idx == 0
        assert stop_idx == 3
        assert len(fragment_mz) == 3
        assert len(fragment_intensity) == 3
        assert list(fragment_mz) == [100.0, 200.0, 300.0]
        assert list(fragment_intensity) == [10.0, 20.0, 30.0]

    def test_create_fragment_data_with_existing_data(self):
        """Test fragment data creation with existing data in list."""
        mz_array = [400.0, 500.0]
        intensity_array = [40.0, 50.0]
        fragment_mz = array("d", [100.0])
        fragment_intensity = array("d", [10.0])

        start_idx, stop_idx = BaseSpectrumConverter.create_fragment_data(
            mz_array, intensity_array, fragment_mz, fragment_intensity
        )

        assert start_idx == 1
        assert stop_idx == 3
        assert len(fragment_mz) == 3
        assert len(fragment_intensity) == 3

    def test_resolve_file_patterns_direct_file(self):
        """Test resolving direct file paths."""
        # Use existing test file
        files = BaseSpectrumConverter.resolve_file_patterns([str(SMALL_MGF)])
        assert len(files) == 1
        assert files[0] == SMALL_MGF

    def test_resolve_file_patterns_glob(self):
        """Test resolving glob patterns."""
        pattern = str(TEST_DATA_DIR / "*.mgf")
        files = BaseSpectrumConverter.resolve_file_patterns([pattern])

        # Should find at least small.mgf and small.mgf
        assert len(files) >= 1
        assert any(f.name == "small.mgf" for f in files)

    def test_resolve_file_patterns_no_matches(self):
        """Test error when no files match pattern."""
        with pytest.raises(ValueError, match="No files found matching patterns"):
            BaseSpectrumConverter.resolve_file_patterns(["nonexistent/*.xyz"])

    def test_save_results(self, test_peptide_base):
        """Test saving results to HDF file."""
        precursor_list = [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt": 100.0,
                "sequence": test_peptide_base,
                "nAA": 7,
                "flat_frag_start_idx": 0,
                "flat_frag_stop_idx": 2,
            }
        ]
        fragment_mz = array("d", [100.0, 200.0])
        fragment_intensity = array("d", [10.0, 20.0])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)
            output_filename = "test.hdf"

            BaseSpectrumConverter.save_results(
                precursor_list,
                fragment_mz,
                fragment_intensity,
                output_folder,
                output_filename,
            )

            # Verify file was created
            output_path = output_folder / output_filename
            assert output_path.exists()

            # Verify content
            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_path))
            assert len(speclib.precursor_df) == 1
            assert len(speclib._fragment_df) == 2

            # Verify rt_norm was calculated
            assert "rt_norm" in speclib.precursor_df.columns
            assert speclib.precursor_df["rt_norm"].iloc[0] == 1.0  # 100/100 = 1.0

    def test_save_results_rt_norm_calculation(self, test_peptide_base):
        """Test that rt_norm is correctly calculated from rt values."""
        precursor_list = [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt": 50.0,
                "sequence": test_peptide_base,
                "nAA": 7,
                "flat_frag_start_idx": 0,
                "flat_frag_stop_idx": 1,
            },
            {
                "charge": 3,
                "precursor_mz": 600.0,
                "rt": 100.0,
                "sequence": test_peptide_base,
                "nAA": 7,
                "flat_frag_start_idx": 1,
                "flat_frag_stop_idx": 2,
            },
        ]
        fragment_mz = array("d", [100.0, 200.0])
        fragment_intensity = array("d", [10.0, 20.0])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)
            output_filename = "test_rt_norm.hdf"

            BaseSpectrumConverter.save_results(
                precursor_list,
                fragment_mz,
                fragment_intensity,
                output_folder,
                output_filename,
            )

            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_folder / output_filename))

            # rt_norm should be rt / max(rt) = [50/100, 100/100] = [0.5, 1.0]
            assert "rt_norm" in speclib.precursor_df.columns
            np.testing.assert_allclose(speclib.precursor_df["rt_norm"].values, [0.5, 1.0])

    def test_save_results_rt_norm_zero_rt(self, test_peptide_base, caplog):
        """Test that rt_norm is set to 0 when all RT values are zero."""
        precursor_list = [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt": 0.0,
                "sequence": test_peptide_base,
                "nAA": 7,
                "flat_frag_start_idx": 0,
                "flat_frag_stop_idx": 1,
            },
        ]
        fragment_mz = array("d", [100.0])
        fragment_intensity = array("d", [10.0])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)
            output_filename = "test_rt_zero.hdf"

            BaseSpectrumConverter.save_results(
                precursor_list,
                fragment_mz,
                fragment_intensity,
                output_folder,
                output_filename,
            )

            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_folder / output_filename))

            assert "rt_norm" in speclib.precursor_df.columns
            assert speclib.precursor_df["rt_norm"].iloc[0] == 0.0
            assert "RT max is 0.0 (expected > 0)" in caplog.text

    def test_save_results_rt_norm_missing_rt(self, test_peptide_base, caplog):
        """Test that rt_norm is set to 0 when RT column is missing."""
        precursor_list = [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "sequence": test_peptide_base,
                "nAA": 7,
                "flat_frag_start_idx": 0,
                "flat_frag_stop_idx": 1,
            },
        ]
        fragment_mz = array("d", [100.0])
        fragment_intensity = array("d", [10.0])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)
            output_filename = "test_rt_missing.hdf"

            BaseSpectrumConverter.save_results(
                precursor_list,
                fragment_mz,
                fragment_intensity,
                output_folder,
                output_filename,
            )

            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_folder / output_filename))

            assert "rt_norm" in speclib.precursor_df.columns
            assert speclib.precursor_df["rt_norm"].iloc[0] == 0.0
            assert "RT column not found" in caplog.text

    def test_validate_precursor_data_missing_field(self):
        """Test validation fails when required fields are missing."""

        class TestConverter(BaseSpectrumConverter):
            REQUIRED_PRECURSOR_FIELDS = ("charge", "precursor_mz", "rt")

            @classmethod
            def process_single_file(cls, file_path, output_folder):
                pass

        converter = TestConverter()

        # Missing 'rt' field
        precursor_data = {"charge": 2, "precursor_mz": 500.0}

        with pytest.raises(ValueError, match="Missing required fields"):
            converter.validate_precursor_data(precursor_data)

    def test_validate_precursor_data_none_value(self):
        """Test validation fails when required fields are None."""

        class TestConverter(BaseSpectrumConverter):
            REQUIRED_PRECURSOR_FIELDS = ("charge", "precursor_mz", "rt")

            @classmethod
            def process_single_file(cls, file_path, output_folder):
                pass

        converter = TestConverter()

        # 'rt' field is None
        precursor_data = {"charge": 2, "precursor_mz": 500.0, "rt": None}

        with pytest.raises(ValueError, match="Missing required fields"):
            converter.validate_precursor_data(precursor_data)

    def test_validate_precursor_data_valid(self):
        """Test validation passes for valid precursor data."""

        class TestConverter(BaseSpectrumConverter):
            REQUIRED_PRECURSOR_FIELDS = ("charge", "precursor_mz", "rt")

            @classmethod
            def process_single_file(cls, file_path, output_folder):
                pass

        converter = TestConverter()

        precursor_data = {"charge": 2, "precursor_mz": 500.0, "rt": 100.0}

        # Should not raise any exception
        converter.validate_precursor_data(precursor_data)


class TestModificationConfig:
    """Test the ModificationConfig class."""

    def test_modification_types(self):
        """Test that modifications include various types."""
        mod_names = [mod.name for mod in ModificationConfig.ALLOWED_MODIFICATIONS]

        # Should include oxidation, deamidation, carbamidomethyl, etc.
        assert any("Oxidation@M" in name for name in mod_names)
        assert any("Carbamidomethyl@C" in name for name in mod_names)
        assert any("N-term" in name for name in mod_names)

    def test_expanded_residue_masses(self):
        """ModaNovo's expanded residues must be allowed with their Unimod masses.

        The alphabet-derived entries carry the full-precision monoisotopic delta,
        so they are only equal to the published three-decimal value within the
        rounding the parser's mass tolerance already absorbs.
        """
        masses = {(mod.residue, mod.name): mod.mass_shift for mod in ModificationConfig.ALLOWED_MODIFICATIONS}

        assert masses[("K", "GG@K")] == pytest.approx(114.043, abs=1e-3)
        assert masses[("K", "Acetyl@K")] == pytest.approx(42.011, abs=1e-3)
        assert masses[("K", "Methyl@K")] == pytest.approx(14.016, abs=1e-3)
        assert masses[("R", "Methyl@R")] == pytest.approx(14.016, abs=1e-3)
        assert masses[("R", "Deamidated@R")] == pytest.approx(0.984, abs=1e-3)
        assert masses[("S", "HexNAc@S")] == 203.079
        assert masses[("T", "HexNAc@T")] == 203.079
        assert masses[("E", "Glu->pyro-Glu@E^Any_N-term")] == pytest.approx(-18.011, abs=1e-3)

    def test_allow_list_is_derived_from_the_model_alphabet(self):
        """Every allowed modification must come from the alphabet or the competitor extras.

        The allow-list used to be a hand-written literal that silently discarded
        ground-truth PSMs carrying any of the alphabet's other modifications.
        Re-hardcoding it would reintroduce that loss, so pin the provenance.
        """
        alphabet_names = {token.strip("[]") for token in MODIFICATIONS}
        competitor_names = {mod.name for mod in ModificationConfig.COMPETITOR_ONLY_MODIFICATIONS}

        ungrounded = [
            mod.name
            for mod in ModificationConfig.ALLOWED_MODIFICATIONS
            if mod.name not in alphabet_names and mod.name not in competitor_names
        ]

        assert ungrounded == []
        assert competitor_names.isdisjoint(alphabet_names)
        assert len(ModificationConfig.ALLOWED_MODIFICATIONS) > len(competitor_names)


class TestModificationParser:
    """Test the ModificationParser class."""

    def test_get_modification_name_exact_match(self):
        """Test getting modification name for exact match."""
        result = ModificationParser.get_modification_name("M", 15.995, 1)
        assert result == "Oxidation@M"

    def test_get_modification_name_within_tolerance(self):
        """Test getting modification name within mass tolerance."""
        result = ModificationParser.get_modification_name("M", 15.996, 1)  # Slightly off
        assert result == "Oxidation@M"

    def test_get_modification_name_outside_tolerance(self):
        """Test no match when outside mass tolerance."""
        result = ModificationParser.get_modification_name("M", 16.5, 1)  # Too far off
        assert result is None

    def test_get_modification_name_nterm(self):
        """Test N-terminal modification matching."""
        result = ModificationParser.get_modification_name(None, 42.011, 0)
        assert result == "Acetyl@Any_N-term"

    def test_parse_modifications_simple_sequence(self, test_peptide_base):
        """Test parsing simple unmodified sequence."""
        sequence = test_peptide_base
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == test_peptide_base
        assert mods == []
        assert mod_sites == []
        assert n_aa == 7

    def test_parse_modifications_with_oxidation(self):
        """Test parsing sequence with oxidation."""
        sequence = "PEPTM+15.995IDE"
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPTMIDE"
        assert mods == ["Oxidation@M"]
        assert mod_sites == [5]
        assert n_aa == 8

    def test_parse_modifications_nterm_acetyl(self, test_peptide_base):
        """Test parsing sequence with N-terminal acetylation."""
        sequence = "+42.011" + test_peptide_base
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == test_peptide_base
        assert mods == ["Acetyl@Any_N-term"]
        assert mod_sites == [0]
        assert n_aa == 7

    def test_parse_modifications_nterm_mass_with_hyphen_delimiter(self, test_peptide_base):
        """A hyphen may delimit a bare N-terminal mass from the peptide."""
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(f"+42.011-{test_peptide_base}")

        assert aa_seq == test_peptide_base
        assert mods == ["Acetyl@Any_N-term"]
        assert mod_sites == [0]
        assert n_aa == 7

    def test_parse_modifications_multiple_mods(self):
        """Test parsing sequence with multiple modifications."""
        sequence = "+42.011PEPTM+15.995IDE"
        aa_seq, mods, mod_sites, _n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPTMIDE"
        assert len(mods) == 2
        assert "Acetyl@Any_N-term" in mods
        assert "Oxidation@M" in mods
        assert 0 in mod_sites
        assert 5 in mod_sites

    def test_parse_modifications_adjacent_proforma_mods(self):
        """Adjacent bracketed ProForma modifications should keep residue positions."""
        sequence = "PEPC[Carbamidomethyl]M[Oxidation]IDE"
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPCMIDE"
        assert mods == ["Carbamidomethyl@C", "Oxidation@M"]
        assert mod_sites == [4, 5]
        assert n_aa == 8

    def test_parse_modifications_with_unsigned_proforma_masses(self):
        """Unsigned bracketed numbers are mass shifts, not ontology names."""
        sequence = "PEPC[57.020]M[15.995]IDE"

        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPCMIDE"
        assert mods == ["Carbamidomethyl@C", "Oxidation@M"]
        assert mod_sites == [4, 5]
        assert n_aa == 8

    def test_parse_modifications_unknown_mod(self):
        """Test error on unknown modification."""
        sequence = "PEPTM+999.999IDE"  # Unknown mass shift

        with pytest.raises(ValueError, match="Unknown modification"):
            ModificationParser.parse_modifications(sequence)

    def test_malformed_pyro_glu_is_strict_by_default(self):
        """Malformed pyro-Glu must FAIL by default so cells whose HDF dropped it stay aligned.

        The paired HDFs built by mgf_to_speclib (strict parser) dropped these
        spectra, so the competitor scorer must drop them too unless a cell
        explicitly opts in.
        """
        with pytest.raises(ValueError, match="Unknown N-terminal modification"):
            ModificationParser.parse_modifications("-145.085QTSEFLPSLF")
        with pytest.raises(ValueError, match="Unknown N-terminal modification"):
            ModificationParser.parse_modifications("-147.053EKSGDVEM")

    def test_malformed_pyro_glu_q_opt_in_parses_to_standard(self):
        """With opt-in, the -145.085 encoding of Gln->pyro-Glu parses identically to -17.027.

        A cell whose HDF KEEPS these spectra (HDF count == MGF count) opts in so
        the competitor denominator matches AlphaNovo's.
        """
        malformed = ModificationParser.parse_modifications("-145.085QTSEFLPSLF", accept_malformed_pyroglu=True)
        standard = ModificationParser.parse_modifications("-17.027QTSEFLPSLF")

        assert malformed == standard
        assert malformed[0] == "QTSEFLPSLF"
        assert malformed[1] == ["Gln->pyro-Glu@Q^Any_N-term"]
        assert malformed[2] == [0]

    def test_malformed_pyro_glu_e_opt_in_parses_to_standard(self):
        """With opt-in, the -147.053 encoding of Glu->pyro-Glu parses identically to -18.011."""
        malformed = ModificationParser.parse_modifications("-147.053EKSGDVEM", accept_malformed_pyroglu=True)
        standard = ModificationParser.parse_modifications("-18.011EKSGDVEM", accept_malformed_pyroglu=True)

        assert malformed == standard
        assert malformed[0] == "EKSGDVEM"
        assert malformed[1] == ["Glu->pyro-Glu@E^Any_N-term"]
        assert malformed[2] == [0]

    def test_malformed_pyro_glu_opt_in_reaches_the_residue_branch(self):
        """The opt-in must also hold where the malformed shift sits on an interior residue.

        The numeric parser resolves a leading shift and an interior shift through
        two different call sites, so an interior ``-145.085`` is the only place the
        opt-in can silently go missing.
        """
        with pytest.raises(ValueError, match="Unknown modification at position 5"):
            ModificationParser.parse_modifications("PEPTQ-145.085IDE")
        with pytest.raises(ValueError, match="Unknown modification at position 5"):
            ModificationParser.parse_modifications("PEPTE-147.053IDE")

        assert ModificationParser.parse_modifications("PEPTQ-145.085IDE", accept_malformed_pyroglu=True) == (
            "PEPTQIDE",
            ["Gln->pyro-Glu@Q^Any_N-term"],
            [5],
            8,
        )
        assert ModificationParser.parse_modifications("PEPTE-147.053IDE", accept_malformed_pyroglu=True) == (
            "PEPTEIDE",
            ["Glu->pyro-Glu@E^Any_N-term"],
            [5],
            8,
        )

    def test_malformed_pyro_glu_opt_in_applies_to_bracket_notation(self):
        """A ProForma terminal tag must honour the opt-in exactly like the bare numeric."""
        with pytest.raises(ValueError, match="Unknown N-terminal modification"):
            ModificationParser.parse_modifications("[-145.085]-QTSEFLPSLF")

        assert ModificationParser.parse_modifications(
            "[-145.085]-QTSEFLPSLF", accept_malformed_pyroglu=True
        ) == ModificationParser.parse_modifications("-145.085QTSEFLPSLF", accept_malformed_pyroglu=True)

    @pytest.mark.parametrize("sequence", ["-145.085KPEPTIDE", "[-145.085]-KPEPTIDE", "-147.053KPEPTIDE"])
    def test_malformed_pyro_glu_opt_in_stays_residue_anchored(self, sequence):
        """The opt-in widens the vocabulary, not the site: -145.085 is Q-only, -147.053 E-only.

        Both parsers fall back to a residue-free N-terminal lookup when the first
        residue resolves nothing, and that fallback must not admit these encodings
        on an arbitrary residue.
        """
        with pytest.raises(ValueError, match="Unknown N-terminal modification"):
            ModificationParser.parse_modifications(sequence, accept_malformed_pyroglu=True)

    def test_parse_modifications_invalid_format(self):
        """Test error on invalid sequence format."""
        sequence = "PEP@TIDE"  # Invalid character

        with pytest.raises(ValueError, match="Invalid sequence format"):
            ModificationParser.parse_modifications(sequence)

    def test_parse_modifications_negative_mass(self):
        """Test parsing with negative mass shift."""
        sequence = "+42.011Q-17.027PEPTIDE"
        aa_seq, mods, _mod_sites, _n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "QPEPTIDE"
        assert len(mods) == 2
        assert "Acetyl@Any_N-term" in mods
        assert "Gln->pyro-Glu@Q^Any_N-term" in mods

    @pytest.mark.parametrize(
        ("sequence", "expected_aa", "expected_mod", "expected_site"),
        [
            ("PEPTIDEK[+114.043]", "PEPTIDEK", "GG@K", 8),
            ("PEPTIDEK[+42.011]", "PEPTIDEK", "Acetyl@K", 8),
            ("PEPTIDEK[+14.016]", "PEPTIDEK", "Methyl@K", 8),
            ("PEPTIDER[+14.016]", "PEPTIDER", "Methyl@R", 8),
            ("PEPTIDER[+0.984]", "PEPTIDER", "Deamidated@R", 8),
            ("PEPTIDES[+203.079]", "PEPTIDES", "HexNAc@S", 8),
            ("PEPTIDET[+203.079]", "PEPTIDET", "HexNAc@T", 8),
            ("E[-18.011]PEPTIDE", "EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", 1),
        ],
    )
    def test_expanded_residues_parse(self, sequence, expected_aa, expected_mod, expected_site):
        """ModaNovo's expanded residues must parse, not fail.

        A parse failure nulls the confidence and drops the PSM from the
        confidence-gated metrics; an unmatched PTM must stay an ordinary miss.
        """
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == expected_aa
        assert mods == [expected_mod]
        assert mod_sites == [expected_site]
        assert n_aa == len(expected_aa)

    @pytest.mark.parametrize(
        ("sequence", "expected"),
        [
            ("[+42.011]-GKGPAGPR", ("GKGPAGPR", ["Acetyl@Any_N-term"], [0], 8)),
            ("[+43.006]-MHLANLK", ("MHLANLK", ["Carbamyl@Any_N-term"], [0], 7)),
            ("[-17.027]-QTSEFLPSLF", ("QTSEFLPSLF", ["Gln->pyro-Glu@Q^Any_N-term"], [0], 10)),
        ],
    )
    def test_proforma_terminal_bracket_sequence(self, sequence, expected):
        """ModaNovo writes N-terminal mods as a bracket tag with a '-' linker."""
        assert ModificationParser.parse_modifications(sequence) == expected

    def test_bracket_and_numeric_notation_agree(self):
        """ModaNovo's ProForma brackets and Casanovo's bare numerics must parse identically."""
        bracket = ModificationParser.parse_modifications("[+42.011]-M[+15.995]PEPTC[+57.021]IDE")
        numeric = ModificationParser.parse_modifications("+42.011M+15.995PEPTC+57.021IDE")

        assert bracket == numeric
        assert bracket == (
            "MPEPTCIDE",
            ["Acetyl@Any_N-term", "Oxidation@M", "Carbamidomethyl@C"],
            [0, 1, 6],
            9,
        )

    def test_bare_numeric_sequence_never_reaches_proforma_parser(self, monkeypatch):
        """Casanovo/AdaNovo output has no brackets and must keep taking the numeric path."""
        seen = []
        monkeypatch.setattr(
            ModificationParser,
            "_parse_proforma",
            staticmethod(lambda seq, **_kwargs: seen.append(seq)),
        )

        result = ModificationParser.parse_modifications("+42.011PEPTM+15.995IDEC+57.021")

        assert seen == []
        assert result == (
            "PEPTMIDEC",
            ["Acetyl@Any_N-term", "Oxidation@M", "Carbamidomethyl@C"],
            [0, 5, 9],
            9,
        )

    def test_nterm_acetyl_on_lysine_stays_terminal(self):
        """A leading +42.011 is the N-terminal acetyl even when the first residue is K.

        The lysine side-chain acetyl shares its mass, so only the bracket notation
        that attaches the tag to the residue may resolve to it.
        """
        assert ModificationParser.parse_modifications("+42.011KPEPTIDE") == (
            "KPEPTIDE",
            ["Acetyl@Any_N-term"],
            [0],
            8,
        )
        assert ModificationParser.parse_modifications("K[+42.011]PEPTIDE") == (
            "KPEPTIDE",
            ["Acetyl@K"],
            [1],
            8,
        )

    @pytest.mark.parametrize(
        ("sequence", "message"),
        [
            ("PEPT[+999.999]IDE", "Unknown modification at position 4"),
            ("[+999.999]-PEPTIDE", "Unknown N-terminal modification"),
            ("M[Acetyl]PEPTIDE", "Unknown modifications"),
            ("PEP[TIDE", "Invalid sequence format"),
            ("PEP[]TIDE", "Invalid sequence format"),
        ],
    )
    def test_bracket_sequences_still_raise_when_unparseable(self, sequence, message):
        """Both parse paths reject an unknown modification; neither silently falls back."""
        with pytest.raises(ValueError, match=message):
            ModificationParser.parse_modifications(sequence)

    @pytest.mark.parametrize(
        ("sequence", "expected"),
        [
            ("EQMM(+15.99)PER", ("EQMMPER", ["Oxidation@M"], [4], 7)),
            ("DC(+57.02)C(+57.02)PEPR", ("DCCPEPR", ["Carbamidomethyl@C", "Carbamidomethyl@C"], [2, 3], 7)),
            ("VEN(+.98)GNEATESVK", ("VENGNEATESVK", ["Deamidated@N"], [3], 12)),
            ("PEPTQ(+.98)IDE", ("PEPTQIDE", ["Deamidated@Q"], [5], 8)),
            ("(+42.01)PEPTIDE", ("PEPTIDE", ["Acetyl@Any_N-term"], [0], 7)),
        ],
    )
    def test_parenthesised_two_decimal_mass_shifts_parse(self, sequence, expected):
        """AdaNovo parenthesises its mass shifts and rounds them to two decimals.

        The mass tolerance absorbs the rounding, and '+.98' has no integer part.
        """
        assert ModificationParser.parse_modifications(sequence) == expected

    def test_parenthesised_and_bare_notation_agree(self):
        """AdaNovo's parentheses and Casanovo's bare numerics must parse identically."""
        parenthesised = ModificationParser.parse_modifications("(+42.01)M(+15.99)PEPTC(+57.02)IDE")
        bare = ModificationParser.parse_modifications("+42.011M+15.995PEPTC+57.021IDE")

        assert parenthesised == bare

    def test_parenthesised_mass_stays_residue_specific(self):
        """A rounded mass still has to match the residue it sits on.

        +15.99 is not a counter-example any more: the alphabet carries
        4-hydroxyproline, so it legitimately resolves on P as well as on M.
        """
        assert ModificationParser.parse_modifications("PEM(+15.99)PTIDE")[1] == ["Oxidation@M"]
        assert ModificationParser.parse_modifications("PEM(+57.02)PTIDE")[1] == ["Carbamidomethyl@M"]

        with pytest.raises(ValueError, match="Unknown modification at position 1"):
            ModificationParser.parse_modifications("P(+57.02)EPTIDE")

    @pytest.mark.parametrize(
        ("sequence", "message"),
        [
            ("M(+15.99PER", "Invalid sequence format"),
            ("MC+57.02)PEPR", "Invalid sequence format"),
            ("PEP()TIDE", "Invalid sequence format"),
            ("M(Oxidation)PEP", "Invalid sequence format"),
            ("M(+999.99)PER", "Unknown modification at position 1"),
            ("(+999.99)PEPTIDE", "Unknown N-terminal modification"),
        ],
    )
    def test_parenthesised_sequences_still_raise_when_unparseable(self, sequence, message):
        """An unbalanced parenthesis or an unresolvable mass must raise, never fall back."""
        with pytest.raises(ValueError, match=message):
            ModificationParser.parse_modifications(sequence)


class TestMGFParser:
    """Test the MGFParser class."""

    def test_extract_charge_simple(self):
        """Test extracting charge from params."""
        params = {"charge": "2+"}
        charge = MGFParser._extract_charge(params)
        assert charge == 2

    def test_extract_charge_multiple_digits(self):
        """Test extracting multi-digit charge."""
        params = {"charge": "10+"}
        charge = MGFParser._extract_charge(params)
        assert charge == 10

    def test_extract_retention_time_seconds(self):
        """Test extracting retention time in seconds."""
        params = {"rtinseconds": "120.5"}
        rt = MGFParser._extract_retention_time(params)
        assert rt == 120.5

    def test_extract_retention_time_minutes(self):
        """Test extracting retention time in minutes (converts to seconds)."""
        params = {"rtinminutes": "2.5"}
        rt = MGFParser._extract_retention_time(params)
        assert rt == 150.0

    def test_extract_retention_time_default(self):
        """Test default retention time when missing."""
        params = {}
        rt = MGFParser._extract_retention_time(params)
        assert rt == 0.0

    def test_extract_isolation_window_explicit_offsets(self):
        params = {
            "isolation_window_target_mz": "500.0",
            "isolation_window_lower_offset": "0.6",
            "isolation_window_upper_offset": "0.8",
        }

        window = MGFParser._extract_isolation_window_info(params)

        assert window == {
            "isolation_window_target_mz": 500.0,
            "isolation_window_lower_offset": 0.6,
            "isolation_window_upper_offset": 0.8,
        }

    def test_extract_isolation_window_total_width(self):
        params = {
            "isolation_window_target_mz": "500.0",
            "isolation_width": "1.4",
        }

        window = MGFParser._extract_isolation_window_info(params)

        assert window == {
            "isolation_window_target_mz": 500.0,
            "isolation_window_lower_offset": 0.7,
            "isolation_window_upper_offset": 0.7,
        }

    def test_extract_isolation_window_explicit_offsets_take_precedence(self):
        params = {
            "isolation_window_target_mz": "500.0",
            "isolation_window_lower_offset": "0.6",
            "isolation_window_upper_offset": "0.8",
            "isolation_width": "10.0",
        }

        window = MGFParser._extract_isolation_window_info(params)

        assert window["isolation_window_lower_offset"] == 0.6
        assert window["isolation_window_upper_offset"] == 0.8

    @pytest.mark.parametrize(
        "params",
        [
            pytest.param({}, id="absent"),
            pytest.param({"isolation_width": "1.4"}, id="width-without-target"),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "0.7",
                },
                id="partial-offsets",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "0.7",
                    "isolation_width": "1.4",
                },
                id="partial-offsets-do-not-fall-back-to-width",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "not-a-number",
                    "isolation_window_lower_offset": "0.7",
                    "isolation_window_upper_offset": "0.7",
                },
                id="nonnumeric",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "inf",
                    "isolation_window_upper_offset": "0.7",
                },
                id="nonfinite",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_window_lower_offset": "-0.1",
                    "isolation_window_upper_offset": "0.7",
                },
                id="negative-offset",
            ),
            pytest.param(
                {
                    "isolation_window_target_mz": "500.0",
                    "isolation_width": "-1.4",
                },
                id="negative-width",
            ),
        ],
    )
    def test_extract_isolation_window_invalid_metadata_returns_nan(self, params):
        window = MGFParser._extract_isolation_window_info(params)

        assert set(window) == set(ISOLATION_WINDOW_COLUMNS)
        assert all(np.isnan(value) for value in window.values())

    @patch("subprocess.run")
    @patch("builtins.open")
    def test_count_spectra_fallback(self, mock_open, mock_run):
        """Test fallback counting method when subprocess fails."""
        # Make subprocess fail
        mock_run.side_effect = subprocess.CalledProcessError(2, "Subprocess failed")

        # Mock file content
        mock_file = Mock()
        mock_file.__iter__ = Mock(return_value=iter(["BEGIN IONS\n", "TITLE=Test\n", "BEGIN IONS\n", "TITLE=Test2\n"]))
        mock_open.return_value.__enter__.return_value = mock_file

        count = MGFParser.count_spectra("test.mgf")
        assert count == 2


class TestMzMLParser:
    """Test the MzMLParser class."""

    def test_extract_precursor_info_simple(self):
        """Test extracting precursor info from spectrum dict."""
        spectrum = _mzml_spectrum()

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert info["precursor_mz"] == 500.0
        assert info["charge"] == 2
        assert info["rt"] == 100.0
        assert info["spec_idx"] == 123
        assert info["ms_level"] == 2

    def test_extract_precursor_info_lists(self):
        """Test extracting precursor info when values are in lists."""
        spectrum = _mzml_spectrum(scan_id="scan_123")

        info = MzMLParser._extract_precursor_info(spectrum, 5)

        assert info["precursor_mz"] == 500.0
        assert info["charge"] == 2
        assert info["rt"] == 100.0
        assert info["spec_idx"] == 5

    def test_extract_precursor_info_with_isolation_window(self):
        """Test extracting precursor isolation-window metadata from spectrum dict."""
        spectrum = _mzml_spectrum(
            isolation_window={
                "isolation window target m/z": 501.0,
                "isolation window lower offset": 0.4,
                "isolation window upper offset": 0.6,
            }
        )

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert info["precursor_mz"] == 500.0
        assert info["isolation_window_target_mz"] == 501.0
        assert info["isolation_window_lower_offset"] == 0.4
        assert info["isolation_window_upper_offset"] == 0.6

    def test_extract_precursor_info_without_isolation_window_records_nan(self, caplog):
        """A missing isolation window is recorded as NaN and warned, not raised.

        Enforcement is deferred to the inference scoring chokepoint (window mode).
        """
        spectrum = _mzml_spectrum(isolation_window=None)

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert np.isnan(info["isolation_window_target_mz"])
        assert np.isnan(info["isolation_window_lower_offset"])
        assert np.isnan(info["isolation_window_upper_offset"])
        assert "no isolation window" in caplog.text

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("isolation window target m/z", float("inf")),
            ("isolation window lower offset", "bad"),
            ("isolation window upper offset", -0.1),
        ],
    )
    def test_extract_precursor_info_malformed_isolation_window_records_nan(self, field, value, caplog):
        """Malformed isolation-window metadata is recorded as NaN and warned, not raised."""
        isolation_window = {
            "isolation window target m/z": 501.0,
            "isolation window lower offset": 0.4,
            "isolation window upper offset": 0.6,
        }
        isolation_window[field] = value
        spectrum = _mzml_spectrum(isolation_window=isolation_window)

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert np.isnan(info["isolation_window_target_mz"])
        assert np.isnan(info["isolation_window_lower_offset"])
        assert np.isnan(info["isolation_window_upper_offset"])
        assert "recording nan" in caplog.text.lower()

    def test_process_single_file_records_nan_for_incomplete_isolation_window(self, tmp_path, monkeypatch, caplog):
        """An incomplete isolation window is recorded as NaN; the spectrum is still written."""
        spectrum = _mzml_spectrum(
            isolation_window={
                "isolation window target m/z": 501.0,
                "isolation window lower offset": 0.4,
            },
            include_peaks=True,
        )
        monkeypatch.setattr(
            "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML",
            lambda *args, **kwargs: nullcontext(iter([spectrum])),
        )

        count = MzMLParser.process_single_file(tmp_path / "bad.mzML", tmp_path)

        assert count == 1
        assert "missing isolation-window field" in caplog.text


class TestSpecLibToMGF:
    """Test the spectral library to MGF conversion functions."""

    def test_format_sequence_with_mods_no_mods(self, test_peptide_base):
        """Test formatting sequence without modifications."""
        sequence = test_peptide_base
        mods_str = ""
        mod_sites_str = ""

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == test_peptide_base

    def test_format_sequence_with_mods_oxidation(self):
        """Test formatting sequence with oxidation."""
        sequence = "PEPTMIDE"
        mods_str = "Oxidation@M"
        mod_sites_str = "5"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "PEPTM+15.995IDE"

    @pytest.mark.parametrize(
        ("sequence", "modification", "expected"),
        [
            pytest.param(
                "QTSEFLPSLF",
                "Gln->pyro-Glu@Q^Any_N-term",
                "Q-17.027TSEFLPSLF",
                id="glutamine",
            ),
            pytest.param(
                "ETAAKIW",
                "Glu->pyro-Glu@E^Any_N-term",
                "E-18.011TAAKIW",
                id="glutamate",
            ),
        ],
    )
    def test_format_sequence_with_residue_specific_nterm_modification(
        self,
        sequence,
        modification,
        expected,
    ):
        result = format_sequence_with_mods(sequence, modification, "1")

        assert result == expected
        assert ModificationParser.parse_modifications(result) == (
            sequence,
            [modification],
            [1],
            len(sequence),
        )

    def test_format_sequence_with_mods_nterm(self, test_peptide_base):
        """Test formatting sequence with N-terminal modification."""
        sequence = test_peptide_base
        mods_str = "Acetyl@Any_N-term"
        mod_sites_str = "0"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "+42.011" + test_peptide_base

    def test_format_sequence_with_mods_multiple(self):
        """Test formatting sequence with multiple modifications."""
        sequence = "PEPTMIDE"
        mods_str = "Acetyl@Any_N-term;Oxidation@M"
        mod_sites_str = "0;5"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "+42.011PEPTM+15.995IDE"

    def test_format_sequence_with_mods_unknown(self, test_peptide_base):
        """Test formatting with unknown modification shows warning."""
        sequence = test_peptide_base
        mods_str = "UnknownMod@P"
        mod_sites_str = "1"

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)

            assert result == test_peptide_base  # Unknown mod skipped
            assert len(w) == 1
            assert "Unknown modification" in str(w[0].message)


class TestIntegratedConversions:
    """Integration tests using real test data files."""

    def test_mgf_to_hdf_conversion(self, converted_mgf):
        """Test complete MGF to HDF conversion without window metadata."""
        assert converted_mgf.warning_count == 1
        assert converted_mgf.num_spectra > 0
        assert converted_mgf.hdf_path.exists()

        speclib = SpecLibFlat()
        speclib.load_hdf(str(converted_mgf.hdf_path))
        assert len(speclib.precursor_df) == converted_mgf.num_spectra
        window_columns = list(ISOLATION_WINDOW_COLUMNS)
        assert speclib.precursor_df[window_columns].isna().all().all()

    def test_mgf_to_hdf_conversion_persists_isolation_width(self, tmp_path):
        mgf_file = tmp_path / "with_windows.mgf"
        mgf_file.write_text(
            """BEGIN IONS
TITLE=Index=1,SourceFile=with_windows
PEPMASS=500.0
CHARGE=2+
RTINSECONDS=10.0
ISOLATION_WINDOW_TARGET_MZ=500.1
ISOLATION_WIDTH=1.4
100.0 10.0
END IONS
"""
        )

        num_spectra = MGFParser.process_single_file(mgf_file, tmp_path)

        assert num_spectra == 1
        speclib = SpecLibFlat()
        speclib.load_hdf(str(tmp_path / "with_windows.hdf"))
        row = speclib.precursor_df.iloc[0]
        assert row["isolation_window_target_mz"] == pytest.approx(500.1)
        assert row["isolation_window_lower_offset"] == pytest.approx(0.7)
        assert row["isolation_window_upper_offset"] == pytest.approx(0.7)

    def test_mzml_to_hdf_conversion(self, converted_mzml):
        """Test complete mzML to HDF conversion."""
        hdf_path, num_spectra = converted_mzml
        assert hdf_path.exists()
        assert num_spectra > 0

        speclib = SpecLibFlat()
        speclib.load_hdf(str(hdf_path))
        assert len(speclib.precursor_df) == num_spectra
        np.testing.assert_allclose(
            speclib.precursor_df["isolation_window_lower_offset"].dropna().unique(),
            [0.699999988079],
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            speclib.precursor_df["isolation_window_upper_offset"].dropna().unique(),
            [0.699999988079],
            rtol=1e-6,
        )
        assert speclib.precursor_df["isolation_window_target_mz"].notna().any()

    def test_hdf_to_mgf_conversion(self):
        """Test complete HDF to MGF conversion."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = Path(temp_dir) / "output.mgf"

            # Convert the file
            convert_speclib_to_mgf(SMALL_HDF, output_file)

            # Check output file exists and has content
            assert output_file.exists()
            assert output_file.stat().st_size > 0

            # Verify MGF format
            with open(output_file) as f:
                content = f.read()
                assert "BEGIN IONS" in content
                assert "END IONS" in content

    def test_process_folder_conversion(self):
        """Test folder processing for HDF to MGF conversion."""
        with tempfile.TemporaryDirectory() as temp_dir:
            input_folder = Path(temp_dir) / "input"
            output_folder = Path(temp_dir) / "output"

            # Copy test file to input folder
            input_folder.mkdir()

            shutil.copy2(SMALL_HDF, input_folder / "test.hdf")

            # Process folder
            process_folder(input_folder, output_folder)

            # Check output
            output_file = output_folder / "test.mgf"
            assert output_file.exists()

    def test_file_pattern_processing(self):
        """Test processing files using patterns."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Use pattern to find MGF files
            pattern = str(TEST_DATA_DIR / "small.mgf")

            # This should process without errors
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                BaseSpectrumConverter.process_file_patterns([pattern], output_folder, MGFParser, n_jobs=1)

    def test_parallel_processing(self):
        """Test parallel processing functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Test with n_jobs > 1 (but still using only one file)
            files = [SMALL_MGF]
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                MGFParser.process_files_parallel(files, output_folder, n_jobs=2, description="Test parallel processing")

            # Should complete without errors
            output_file = output_folder / "small.hdf"
            assert output_file.exists()


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_mgf_parser_malformed_spectrum(self):
        """Test MGF parser raises ValueError for malformed spectrum."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create malformed MGF file
            malformed_mgf = Path(temp_dir) / "malformed.mgf"
            with open(malformed_mgf, "w") as f:
                f.write("BEGIN IONS\n")
                f.write("TITLE=Test\n")
                f.write("PEPMASS=\n")  # Missing value
                f.write("CHARGE=invalid\n")  # Invalid charge
                f.write("END IONS\n")

            output_folder = Path(temp_dir) / "output"
            output_folder.mkdir()

            # Should raise ValueError for malformed spectrum
            with pytest.raises(pyteomics.auxiliary.structures.PyteomicsError):
                MGFParser.process_single_file(malformed_mgf, output_folder)

    def test_empty_file_handling(self):
        """Test handling of empty files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            empty_mgf = Path(temp_dir) / "empty.mgf"
            empty_mgf.touch()  # Create empty file

            output_folder = Path(temp_dir) / "output"
            output_folder.mkdir()

            # Should raise ValueError for empty file
            with pytest.raises(ValueError):
                MGFParser.process_single_file(empty_mgf, output_folder)

    def test_invalid_hdf_file(self):
        """Test error handling for invalid HDF files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_hdf = Path(temp_dir) / "invalid.hdf"
            invalid_hdf.write_text("This is not an HDF file")

            output_mgf = Path(temp_dir) / "output.mgf"

            # Should raise appropriate error
            with pytest.raises(typer.Exit):
                convert_speclib_to_mgf(invalid_hdf, output_mgf)

    def test_nonexistent_input_file(self):
        """Test error handling for nonexistent input files."""
        nonexistent_file = Path("does_not_exist.mgf")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Should raise appropriate error
            with pytest.raises(FileNotFoundError):
                MGFParser.process_single_file(nonexistent_file, output_folder)


def _assert_column_values_match(converted, reference, column):
    """Assert two precursor columns hold the same values, tolerating integer width."""
    if np.issubdtype(converted.dtype, np.integer) and np.issubdtype(reference.dtype, np.integer):
        np.testing.assert_array_equal(
            converted.values, reference.values, err_msg=f"Integer column {column} values don't match"
        )
    elif np.issubdtype(converted.dtype, np.floating) and np.issubdtype(reference.dtype, np.floating):
        np.testing.assert_allclose(
            converted.values,
            reference.values,
            rtol=1e-5,
            atol=1e-8,
            err_msg=f"Float column {column} values don't match",
        )
    else:
        np.testing.assert_array_equal(converted.values, reference.values, err_msg=f"Column {column} values don't match")


def _parse_mgf_content(mgf_path):
    """Parse MGF file and extract comparable data."""
    spectra = []
    with open(mgf_path) as f:
        content = f.read()

    # Split by spectrum
    spectrum_blocks = content.split("BEGIN IONS")[1:]  # Skip empty first element

    for block in spectrum_blocks:
        if "END IONS" not in block:
            continue

        lines = block.strip().split("\n")
        spectrum_data = {}
        peaks = []

        for line in lines:
            stripped_line = line.strip()
            if stripped_line.startswith("PEPMASS="):
                spectrum_data["pepmass"] = float(stripped_line.split("=")[1])
            elif stripped_line.startswith("CHARGE="):
                spectrum_data["charge"] = int(stripped_line.split("=")[1].replace("+", ""))
            elif stripped_line.startswith("SEQ="):
                spectrum_data["sequence"] = stripped_line.split("=")[1]
            elif stripped_line.startswith("RTINSECONDS="):
                spectrum_data["rt"] = float(stripped_line.split("=")[1])
            elif " " in stripped_line and not stripped_line.startswith(("TITLE=", "END")):
                # This should be a peak line
                try:
                    mz, intensity = map(float, stripped_line.split())
                    peaks.append((mz, intensity))
                except ValueError:
                    continue

        spectrum_data["peaks"] = peaks
        spectra.append(spectrum_data)

    return spectra


class TestReferenceFileComparison:
    """Test that conversion outputs match reference files in the conversion directory."""

    def test_hdf_to_mgf_matches_reference(self, tmp_path):
        """Test that HDF to MGF conversion produces output matching the reference MGF file."""
        converted_path = tmp_path / "converted.mgf"
        convert_speclib_to_mgf(SMALL_HDF, converted_path)

        converted_spectra = _parse_mgf_content(converted_path)
        reference_spectra = _parse_mgf_content(SMALL_MGF)

        assert len(converted_spectra) == len(reference_spectra)

        for conv_spec, ref_spec in zip(converted_spectra, reference_spectra, strict=False):
            if "pepmass" in conv_spec and "pepmass" in ref_spec:
                assert abs(conv_spec["pepmass"] - ref_spec["pepmass"]) < 1e-6
            if "charge" in conv_spec and "charge" in ref_spec:
                assert conv_spec["charge"] == ref_spec["charge"]
            if "rt" in conv_spec and "rt" in ref_spec:
                assert abs(conv_spec["rt"] - ref_spec["rt"]) < 1e-6

            assert len(conv_spec["peaks"]) == len(ref_spec["peaks"])
            for (conv_mz, conv_int), (ref_mz, ref_int) in zip(conv_spec["peaks"], ref_spec["peaks"], strict=False):
                assert abs(conv_mz - ref_mz) < 1e-6
                assert abs(conv_int - ref_int) < 1e-6

    def _extract_mgf_key_data(self, mgf_content):
        """Extract comparable data from MGF content."""
        data = {}

        # Extract peak data
        peak_pattern = r"(\d+\.?\d*)\s+(\d+\.?\d*)"
        peaks = []
        for match in re.finditer(peak_pattern, mgf_content):
            mz, intensity = float(match.group(1)), float(match.group(2))
            peaks.append((mz, intensity))
        data["peaks"] = sorted(peaks)  # Sort for consistent comparison

        # Extract metadata
        if "PEPMASS=" in mgf_content:
            pepmass = re.search(r"PEPMASS=([^\n]+)", mgf_content)
            if pepmass:
                data["pepmass"] = float(pepmass.group(1))

        if "CHARGE=" in mgf_content:
            charge = re.search(r"CHARGE=([^\n]+)", mgf_content)
            if charge:
                data["charge"] = charge.group(1).strip()

        return data

    def _compare_mgf_data(self, original_data, final_data):
        """Compare extracted MGF data for consistency."""
        # Compare metadata
        if "pepmass" in original_data and "pepmass" in final_data:
            assert abs(original_data["pepmass"] - final_data["pepmass"]) < 1e-6
        if "charge" in original_data and "charge" in final_data:
            assert original_data["charge"] == final_data["charge"]

        # Compare peaks
        assert len(original_data["peaks"]) == len(final_data["peaks"])
        for (orig_mz, orig_int), (final_mz, final_int) in zip(
            original_data["peaks"], final_data["peaks"], strict=False
        ):
            assert abs(orig_mz - final_mz) < 1e-6
            assert abs(orig_int - final_int) < 1e-6

    def test_round_trip_consistency_with_reference(self, converted_mgf, tmp_path):
        """Test that round-trip conversion (MGF -> HDF -> MGF) produces consistent results."""
        final_mgf = tmp_path / "final.mgf"
        convert_speclib_to_mgf(converted_mgf.hdf_path, final_mgf)

        original_data = self._extract_mgf_key_data(SMALL_MGF.read_text())
        final_data = self._extract_mgf_key_data(final_mgf.read_text())

        self._compare_mgf_data(original_data, final_data)

    def test_mzml_conversion_preserves_data_integrity(self, converted_mzml):
        """Test that mzML to HDF conversion preserves data integrity."""
        hdf_path, _ = converted_mzml

        reference_lib = SpecLibFlat()
        reference_lib.load_hdf(str(SMALL_HDF))

        converted_lib = SpecLibFlat()
        converted_lib.load_hdf(str(hdf_path))

        assert converted_lib.precursor_df.shape[0] == reference_lib.precursor_df.shape[0]
        assert converted_lib._fragment_df.shape[0] == reference_lib._fragment_df.shape[0]

        required_precursor_cols = [
            "charge",
            "precursor_mz",
            "rt",
            "nAA",
            "sequence",
            "flat_frag_start_idx",
            "flat_frag_stop_idx",
            "spec_idx",
            "ms_level",
        ]
        for col in required_precursor_cols:
            assert col in converted_lib.precursor_df.columns
            assert col in reference_lib.precursor_df.columns

        for col in ["mz", "intensity"]:
            assert col in converted_lib._fragment_df.columns
            assert col in reference_lib._fragment_df.columns

        common_cols = set(converted_lib.precursor_df.columns) & set(reference_lib.precursor_df.columns)
        for col in common_cols:
            _assert_column_values_match(converted_lib.precursor_df[col], reference_lib.precursor_df[col], col)

    def test_conversion_preserves_data_integrity(self, converted_mgf):
        """Test that MGF to HDF conversion preserves precursor and fragment data."""
        reference_lib = SpecLibFlat()
        reference_lib.load_hdf(str(SMALL_HDF))

        converted_lib = SpecLibFlat()
        converted_lib.load_hdf(str(converted_mgf.hdf_path))

        assert converted_lib.precursor_df.shape[0] == reference_lib.precursor_df.shape[0]
        assert converted_lib._fragment_df.shape[0] == reference_lib._fragment_df.shape[0]

        required_precursor_cols = [
            "charge",
            "precursor_mz",
            "rt",
            "nAA",
            "sequence",
            "flat_frag_start_idx",
            "flat_frag_stop_idx",
            "spec_idx",
        ]
        for col in required_precursor_cols:
            assert col in converted_lib.precursor_df.columns
            assert col in reference_lib.precursor_df.columns

        for col in ["mz", "intensity"]:
            np.testing.assert_allclose(
                converted_lib._fragment_df[col].values,
                reference_lib._fragment_df[col].values,
                rtol=1e-5,
                atol=1e-8,
                err_msg=f"Fragment column {col} values don't match",
            )

        common_cols = set(converted_lib.precursor_df.columns) & set(reference_lib.precursor_df.columns)
        for col in common_cols:
            if col in ISOLATION_WINDOW_COLUMNS:
                assert converted_lib.precursor_df[col].isna().all()
                assert reference_lib.precursor_df[col].notna().all()
                continue
            _assert_column_values_match(converted_lib.precursor_df[col], reference_lib.precursor_df[col], col)
