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
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyteomics
import pytest
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here

from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.modification_parser import Modification, ModificationConfig, ModificationParser
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf, format_sequence_with_mods, process_folder
from alphanovo.utils.windows import ISOLATION_WINDOW_COLUMNS

# Test data paths
TEST_DATA_DIR = here() / "tests" / "test_data" / "conversion"

SMALL_MGF = TEST_DATA_DIR / "small.mgf"
SMALL_HDF = TEST_DATA_DIR / "small.hdf"
SMALL_MZML = TEST_DATA_DIR / "small.mzML"

ALPHANOVO_PPM_INFERENCE_WARNING_REGEX = r"AlphaNovo inference.*precursor_match_mode='ppm'"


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


class TestModification:
    """Test the Modification dataclass."""

    def test_modification_creation(self):
        """Test creating a modification object."""
        mod = Modification(residue="M", mass_shift=15.995, name="Oxidation@M")

        assert mod.residue == "M"
        assert mod.mass_shift == 15.995
        assert mod.name == "Oxidation@M"
        assert mod.position is None

    def test_modification_with_position(self):
        """Test creating a modification with position."""
        mod = Modification(residue=None, mass_shift=42.011, name="Acetyl@Any_N-term", position=0)

        assert mod.residue is None
        assert mod.position == 0


class TestModificationConfig:
    """Test the ModificationConfig class."""

    def test_allowed_modifications_exist(self):
        """Test that allowed modifications are defined."""
        assert len(ModificationConfig.ALLOWED_MODIFICATIONS) > 0
        assert ModificationConfig.MASS_TOLERANCE == 0.01

    def test_modification_types(self):
        """Test that modifications include various types."""
        mod_names = [mod.name for mod in ModificationConfig.ALLOWED_MODIFICATIONS]

        # Should include oxidation, deamidation, carbamidomethyl, etc.
        assert any("Oxidation@M" in name for name in mod_names)
        assert any("Carbamidomethyl@C" in name for name in mod_names)
        assert any("N-term" in name for name in mod_names)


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

    def test_parse_modifications_unknown_mod(self):
        """Test error on unknown modification."""
        sequence = "PEPTM+999.999IDE"  # Unknown mass shift

        with pytest.raises(ValueError, match="Unknown modification"):
            ModificationParser.parse_modifications(sequence)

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
    def test_count_spectra_subprocess(self, mock_run):
        """Test counting spectra using subprocess."""
        mock_run.return_value.stdout = "5\n"
        mock_run.return_value.returncode = 0

        count = MGFParser.count_spectra("test.mgf")
        assert count == 5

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

    def test_required_precursor_fields(self):
        """Test that required fields are defined."""
        assert "charge" in MGFParser.REQUIRED_PRECURSOR_FIELDS
        assert "precursor_mz" in MGFParser.REQUIRED_PRECURSOR_FIELDS
        assert "rt" in MGFParser.REQUIRED_PRECURSOR_FIELDS
        assert "nAA" in MGFParser.REQUIRED_PRECURSOR_FIELDS


class TestMzMLParser:
    """Test the MzMLParser class."""

    def test_extract_precursor_info_simple(self):
        """Test extracting precursor info from spectrum dict."""
        spectrum = {
            "precursorList": {
                "precursor": {
                    "isolationWindow": {
                        "isolation window target m/z": 500.0,
                        "isolation window lower offset": 0.7,
                        "isolation window upper offset": 0.7,
                    },
                    "selectedIonList": {
                        "selectedIon": {
                            "selected ion m/z": 500.0,
                            "charge state": 2,
                        }
                    },
                }
            },
            "scan start time": 100.0,
            "ms level": 2,
            "id": "scan=123",
        }

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert info["precursor_mz"] == 500.0
        assert info["charge"] == 2
        assert info["rt"] == 100.0
        assert info["spec_idx"] == 123
        assert info["ms_level"] == 2

    def test_extract_precursor_info_lists(self):
        """Test extracting precursor info when values are in lists."""
        spectrum = {
            "precursorList": {
                "precursor": {
                    "isolationWindow": {
                        "isolation window target m/z": 500.0,
                        "isolation window lower offset": 0.7,
                        "isolation window upper offset": 0.7,
                    },
                    "selectedIonList": {
                        "selectedIon": {
                            "selected ion m/z": 500.0,
                            "charge state": 2,
                        }
                    },
                }
            },
            "scan start time": 100.0,
            "ms level": 2,
            "id": "scan_123",
        }

        info = MzMLParser._extract_precursor_info(spectrum, 5)

        assert info["precursor_mz"] == 500.0
        assert info["charge"] == 2
        assert info["rt"] == 100.0
        assert info["spec_idx"] == 5

    def test_extract_precursor_info_with_isolation_window(self):
        """Test extracting precursor isolation-window metadata from spectrum dict."""
        spectrum = {
            "precursorList": {
                "precursor": {
                    "isolationWindow": {
                        "isolation window target m/z": 501.0,
                        "isolation window lower offset": 0.4,
                        "isolation window upper offset": 0.6,
                    },
                    "selectedIonList": {
                        "selectedIon": {
                            "selected ion m/z": 500.0,
                            "charge state": 2,
                        }
                    },
                }
            },
            "scan start time": 100.0,
            "ms level": 2,
            "id": "scan=123",
        }

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert info["precursor_mz"] == 500.0
        assert info["isolation_window_target_mz"] == 501.0
        assert info["isolation_window_lower_offset"] == 0.4
        assert info["isolation_window_upper_offset"] == 0.6

    def test_extract_precursor_info_without_isolation_window_records_nan(self, caplog):
        """A missing isolation window is recorded as NaN and warned, not raised.

        Enforcement is deferred to the inference scoring chokepoint (window mode).
        """
        spectrum = {
            "precursorList": {
                "precursor": {
                    "selectedIonList": {
                        "selectedIon": {
                            "selected ion m/z": 500.0,
                            "charge state": 2,
                        }
                    }
                }
            },
            "scan start time": 100.0,
            "ms level": 2,
            "id": "scan=123",
        }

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
        spectrum = {
            "precursorList": {
                "precursor": {
                    "isolationWindow": isolation_window,
                    "selectedIonList": {
                        "selectedIon": {
                            "selected ion m/z": 500.0,
                            "charge state": 2,
                        }
                    },
                }
            },
            "scan start time": 100.0,
            "ms level": 2,
            "id": "scan=123",
        }

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert np.isnan(info["isolation_window_target_mz"])
        assert np.isnan(info["isolation_window_lower_offset"])
        assert np.isnan(info["isolation_window_upper_offset"])
        assert "recording nan" in caplog.text.lower()

    def test_process_single_file_records_nan_for_incomplete_isolation_window(self, tmp_path, monkeypatch, caplog):
        """An incomplete isolation window is recorded as NaN; the spectrum is still written."""

        class FakeMzML:
            def __init__(self, spectra):
                self.spectra = spectra

            def __enter__(self):
                return iter(self.spectra)

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

        spectrum = {
            "precursorList": {
                "precursor": {
                    "isolationWindow": {
                        "isolation window target m/z": 501.0,
                        "isolation window lower offset": 0.4,
                    },
                    "selectedIonList": {
                        "selectedIon": {
                            "selected ion m/z": 500.0,
                            "charge state": 2,
                        }
                    },
                }
            },
            "scan start time": 100.0,
            "ms level": 2,
            "id": "scan=123",
            "m/z array": [100.0, 200.0],
            "intensity array": [10.0, 20.0],
        }
        monkeypatch.setattr(
            "alphanovo.utils.converters.mzml_to_speclib.mzml.MzML",
            lambda *args, **kwargs: FakeMzML([spectrum]),
        )

        count = MzMLParser.process_single_file(tmp_path / "bad.mzML", tmp_path)

        assert count == 1
        assert "missing isolation-window field" in caplog.text

    def test_required_precursor_fields(self):
        """Test that required fields are defined."""
        assert "charge" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "precursor_mz" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "rt" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "spec_idx" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "ms_level" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "spec_idx" in MzMLParser.REQUIRED_PRECURSOR_FIELDS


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

    def test_mgf_to_hdf_conversion(self):
        """Test complete MGF to HDF conversion without window metadata."""
        if not SMALL_MGF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX) as caught:
                num_spectra = MGFParser.process_single_file(SMALL_MGF, output_folder)

            assert len(caught) == 1
            output_file = output_folder / "small.hdf"
            assert output_file.exists()

            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_file))
            assert len(speclib.precursor_df) == num_spectra
            assert len(speclib._fragment_df) >= 0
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

    def test_mzml_to_hdf_conversion(self):
        """Test complete mzML to HDF conversion."""
        if not SMALL_MZML.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Process the file
            num_spectra = MzMLParser.process_single_file(SMALL_MZML, output_folder)

            # Check output file exists
            output_file = output_folder / "small.hdf"
            assert output_file.exists()
            assert num_spectra >= 0

            # Load and verify content
            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_file))
            assert len(speclib.precursor_df) == num_spectra
            assert "isolation_window_target_mz" in speclib.precursor_df.columns
            assert "isolation_window_lower_offset" in speclib.precursor_df.columns
            assert "isolation_window_upper_offset" in speclib.precursor_df.columns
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

    def test_hdf_to_mgf_conversion(self):
        """Test complete HDF to MGF conversion."""
        if not SMALL_HDF.exists():
            pytest.skip("Test data file not found")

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

    def test_round_trip_conversion(self):
        """Test round-trip conversion: MGF -> HDF -> MGF."""
        if not SMALL_MGF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Step 1: MGF -> HDF
            hdf_file = temp_path / "intermediate.hdf"
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                MGFParser.process_single_file(SMALL_MGF, temp_path)
            hdf_file = temp_path / "small.hdf"  # MGFParser names it after input file
            assert hdf_file.exists()

            # Step 2: HDF -> MGF
            final_mgf = temp_path / "final.mgf"
            convert_speclib_to_mgf(hdf_file, final_mgf)
            assert final_mgf.exists()

            # Verify final MGF has proper format
            with open(final_mgf) as f:
                content = f.read()
                assert "BEGIN IONS" in content
                assert "END IONS" in content

    def test_process_folder_conversion(self):
        """Test folder processing for HDF to MGF conversion."""
        if not SMALL_HDF.exists():
            pytest.skip("Test data file not found")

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

    @pytest.mark.skipif(not SMALL_MGF.exists(), reason="Large test file not available")
    def test_large_file_processing(self):
        """Test processing larger files to ensure scalability."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Process the larger file
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                num_spectra = MGFParser.process_single_file(SMALL_MGF, output_folder)

            # Should process without errors
            assert num_spectra > 0

            output_file = output_folder / "small.hdf"
            assert output_file.exists()

    def test_file_pattern_processing(self):
        """Test processing files using patterns."""
        if not TEST_DATA_DIR.exists():
            pytest.skip("Test data directory not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Use pattern to find MGF files
            pattern = str(TEST_DATA_DIR / "small.mgf")

            # This should process without errors
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                BaseSpectrumConverter.process_file_patterns([pattern], output_folder, MGFParser, n_jobs=1)

    def test_parallel_processing(self):
        """Test parallel processing functionality."""
        if not SMALL_MGF.exists():
            pytest.skip("Test data file not found")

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

    def test_mgf_to_hdf_matches_reference(self):
        """Test that MGF to HDF conversion produces output matching the reference HDF file."""
        if not SMALL_MGF.exists() or not SMALL_HDF.exists():
            pytest.skip("Test data files not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Convert MGF to HDF
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                _ = MGFParser.process_single_file(SMALL_MGF, output_folder)
            converted_hdf = output_folder / "small.hdf"

            # Load both the converted and reference files
            converted_lib = SpecLibFlat()
            converted_lib.load_hdf(str(converted_hdf))

            reference_lib = SpecLibFlat()
            reference_lib.load_hdf(str(SMALL_HDF))

            # Compare basic structure
            assert len(converted_lib.precursor_df) == len(reference_lib.precursor_df)
            assert len(converted_lib._fragment_df) == len(reference_lib._fragment_df)

            # Compare precursor data (allowing for minor numerical differences)
            for col in ["charge", "precursor_mz", "rt", "nAA"]:
                if col in converted_lib.precursor_df.columns and col in reference_lib.precursor_df.columns:
                    converted_vals = converted_lib.precursor_df[col].values
                    reference_vals = reference_lib.precursor_df[col].values

                    if np.issubdtype(converted_vals.dtype, np.floating):
                        # For floating point values, use approximate equality
                        np.testing.assert_allclose(converted_vals, reference_vals, rtol=1e-5, atol=1e-8)
                    else:
                        # For integer/string values, use exact equality
                        np.testing.assert_array_equal(converted_vals, reference_vals)

            # Compare fragment data
            for col in ["mz", "intensity"]:
                if col in converted_lib._fragment_df.columns and col in reference_lib._fragment_df.columns:
                    converted_vals = converted_lib._fragment_df[col].values
                    reference_vals = reference_lib._fragment_df[col].values
                    np.testing.assert_allclose(converted_vals, reference_vals, rtol=1e-5, atol=1e-8)

    def test_hdf_to_mgf_matches_reference(self):
        """Test that HDF to MGF conversion produces output matching the reference MGF file."""
        if not SMALL_HDF.exists() or not SMALL_MGF.exists():
            pytest.skip("Test data files not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            converted_mgf = Path(temp_dir) / "converted.mgf"

            # Convert HDF to MGF
            convert_speclib_to_mgf(SMALL_HDF, converted_mgf)

            # Read both files and compare content
            converted_spectra = _parse_mgf_content(converted_mgf)
            reference_spectra = _parse_mgf_content(SMALL_MGF)

            # Compare number of spectra
            assert len(converted_spectra) == len(reference_spectra)

            # Compare each spectrum
            for conv_spec, ref_spec in zip(converted_spectra, reference_spectra, strict=False):
                # Compare metadata (with tolerance for floating point)
                if "pepmass" in conv_spec and "pepmass" in ref_spec:
                    assert abs(conv_spec["pepmass"] - ref_spec["pepmass"]) < 1e-6
                if "charge" in conv_spec and "charge" in ref_spec:
                    assert conv_spec["charge"] == ref_spec["charge"]
                if "rt" in conv_spec and "rt" in ref_spec:
                    assert abs(conv_spec["rt"] - ref_spec["rt"]) < 1e-6

                # Compare peaks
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

    def _perform_round_trip_conversion(self, input_mgf_path, temp_path):
        """Perform MGF -> HDF -> MGF round-trip conversion."""
        # Step 1: MGF -> HDF
        with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
            MGFParser.process_single_file(input_mgf_path, temp_path)
        intermediate_hdf = temp_path / "small.hdf"  # MGFParser names it after input

        # Step 2: HDF -> MGF
        final_mgf = temp_path / "final.mgf"
        convert_speclib_to_mgf(intermediate_hdf, final_mgf)

        return final_mgf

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

    def test_round_trip_consistency_with_reference(self):
        """Test that round-trip conversion (MGF -> HDF -> MGF) produces consistent results."""
        if not SMALL_MGF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Perform round-trip conversion
            final_mgf = self._perform_round_trip_conversion(SMALL_MGF, temp_path)

            # Read original and final MGF files
            with open(SMALL_MGF) as f:
                original_content = f.read()
            with open(final_mgf) as f:
                final_content = f.read()

            # Extract and compare key data
            original_data = self._extract_mgf_key_data(original_content)
            final_data = self._extract_mgf_key_data(final_content)

            self._compare_mgf_data(original_data, final_data)

    @pytest.mark.skipif(not SMALL_MGF.exists() or not SMALL_HDF.exists(), reason="Large test files not available")
    def test_large_file_conversion_matches_reference(self):
        """Test that large file conversions produce output matching reference files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Convert large MGF to HDF
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                _ = MGFParser.process_single_file(SMALL_MGF, output_folder)
            converted_hdf = output_folder / "small.hdf"

            # Load both files
            converted_lib = SpecLibFlat()
            converted_lib.load_hdf(str(converted_hdf))

            reference_lib = SpecLibFlat()
            reference_lib.load_hdf(str(SMALL_HDF))

            # Compare basic structure
            assert len(converted_lib.precursor_df) == len(reference_lib.precursor_df)
            assert len(converted_lib._fragment_df) == len(reference_lib._fragment_df)

            # For large files, do statistical comparison rather than exact comparison
            # Compare means and standard deviations of key columns
            for col in ["charge", "precursor_mz", "rt"]:
                if col in converted_lib.precursor_df.columns and col in reference_lib.precursor_df.columns:
                    conv_mean = converted_lib.precursor_df[col].mean()
                    ref_mean = reference_lib.precursor_df[col].mean()
                    conv_std = converted_lib.precursor_df[col].std()
                    ref_std = reference_lib.precursor_df[col].std()

                    # Allow for small differences in floating point calculations
                    np.testing.assert_allclose(
                        conv_mean,
                        ref_mean,
                        rtol=1e-5,
                        atol=1e-8,
                        equal_nan=True,
                        err_msg=f"Mean values for {col} don't match",
                    )
                    np.testing.assert_allclose(
                        conv_std,
                        ref_std,
                        rtol=1e-5,
                        atol=1e-8,
                        equal_nan=True,
                        err_msg=f"Std values for {col} don't match",
                    )

    def test_mzml_conversion_preserves_data_integrity(self):
        """Test that mzML to HDF conversion preserves data integrity."""
        if not SMALL_MZML.exists() or not SMALL_HDF.exists():
            pytest.skip("Test data files not found")

        # Load reference HDF file
        reference_lib = SpecLibFlat()
        reference_lib.load_hdf(str(SMALL_HDF))

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Convert MZML to HDF
            MzMLParser.process_single_file(SMALL_MZML, output_folder)
            converted_hdf = output_folder / "small.hdf"

            converted_lib = SpecLibFlat()
            converted_lib.load_hdf(str(converted_hdf))

            # Test specific data integrity requirements
            # Check that we have the same number of spectra (rows), but allow column differences

            assert converted_lib.precursor_df.shape[0] == reference_lib.precursor_df.shape[0]
            assert converted_lib._fragment_df.shape[0] == reference_lib._fragment_df.shape[0]

            # Check that all required columns exist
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
                "spec_idx",
            ]
            required_fragment_cols = ["mz", "intensity"]

            for col in required_precursor_cols:
                assert col in converted_lib.precursor_df.columns
                assert col in reference_lib.precursor_df.columns

            for col in required_fragment_cols:
                assert col in converted_lib._fragment_df.columns
                assert col in reference_lib._fragment_df.columns

            # Check that data in common columns matches
            common_cols = set(converted_lib.precursor_df.columns) & set(reference_lib.precursor_df.columns)
            for col in common_cols:
                conv_dtype = converted_lib.precursor_df[col].dtype
                ref_dtype = reference_lib.precursor_df[col].dtype

                # Allow for some dtype flexibility (e.g., int32 vs int64)
                if np.issubdtype(conv_dtype, np.integer) and np.issubdtype(ref_dtype, np.integer):
                    # For integer columns, check exact match
                    np.testing.assert_array_equal(
                        converted_lib.precursor_df[col].values,
                        reference_lib.precursor_df[col].values,
                        err_msg=f"Integer column {col} values don't match",
                    )
                elif np.issubdtype(conv_dtype, np.floating) and np.issubdtype(ref_dtype, np.floating):
                    # For floating point columns, use approximate equality
                    np.testing.assert_allclose(
                        converted_lib.precursor_df[col].values,
                        reference_lib.precursor_df[col].values,
                        rtol=1e-5,
                        atol=1e-8,
                        err_msg=f"Float column {col} values don't match",
                    )
                else:
                    # For string/object columns, check exact match
                    np.testing.assert_array_equal(
                        converted_lib.precursor_df[col].values,
                        reference_lib.precursor_df[col].values,
                        err_msg=f"Column {col} values don't match",
                    )

    def test_conversion_preserves_data_integrity(self):
        """Test that conversions preserve data integrity by comparing specific fields."""
        if not SMALL_MGF.exists() or not SMALL_HDF.exists():
            pytest.skip("Test data files not found")

        # Load reference HDF file
        reference_lib = SpecLibFlat()
        reference_lib.load_hdf(str(SMALL_HDF))

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Convert MGF to HDF
            with pytest.warns(UserWarning, match=ALPHANOVO_PPM_INFERENCE_WARNING_REGEX):
                MGFParser.process_single_file(SMALL_MGF, output_folder)
            converted_hdf = output_folder / "small.hdf"

            converted_lib = SpecLibFlat()
            converted_lib.load_hdf(str(converted_hdf))

            # Test specific data integrity requirements
            # Check that we have the same number of spectra (rows), but allow column differences
            assert converted_lib.precursor_df.shape[0] == reference_lib.precursor_df.shape[0]
            assert converted_lib._fragment_df.shape[0] == reference_lib._fragment_df.shape[0]

            # Check that all required columns exist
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
            required_fragment_cols = ["mz", "intensity"]

            for col in required_precursor_cols:
                assert col in converted_lib.precursor_df.columns
                assert col in reference_lib.precursor_df.columns

            for col in required_fragment_cols:
                assert col in converted_lib._fragment_df.columns
                assert col in reference_lib._fragment_df.columns

            # Check that data in common columns matches
            common_cols = set(converted_lib.precursor_df.columns) & set(reference_lib.precursor_df.columns)
            for col in common_cols:
                if col in ISOLATION_WINDOW_COLUMNS:
                    assert converted_lib.precursor_df[col].isna().all()
                    assert reference_lib.precursor_df[col].notna().all()
                    continue

                conv_dtype = converted_lib.precursor_df[col].dtype
                ref_dtype = reference_lib.precursor_df[col].dtype

                # Allow for some dtype flexibility (e.g., int32 vs int64)
                if np.issubdtype(conv_dtype, np.integer) and np.issubdtype(ref_dtype, np.integer):
                    # For integer columns, check exact match
                    np.testing.assert_array_equal(
                        converted_lib.precursor_df[col].values,
                        reference_lib.precursor_df[col].values,
                        err_msg=f"Integer column {col} values don't match",
                    )
                elif np.issubdtype(conv_dtype, np.floating) and np.issubdtype(ref_dtype, np.floating):
                    # For floating point columns, use approximate equality
                    np.testing.assert_allclose(
                        converted_lib.precursor_df[col].values,
                        reference_lib.precursor_df[col].values,
                        rtol=1e-5,
                        atol=1e-8,
                        err_msg=f"Float column {col} values don't match",
                    )
                else:
                    # For string/object columns, check exact match
                    np.testing.assert_array_equal(
                        converted_lib.precursor_df[col].values,
                        reference_lib.precursor_df[col].values,
                        err_msg=f"Column {col} values don't match",
                    )
