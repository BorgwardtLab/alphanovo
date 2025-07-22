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

import shutil
import tempfile
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from pyprojroot import here

from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.mgf_to_speclib import (
    MGFParser,
    Modification,
    ModificationConfig,
    ModificationParser,
)
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.speclib_to_mgf import (
    convert_speclib_to_mgf,
    format_sequence_with_mods,
    process_folder,
)

# Test data paths
TEST_DATA_DIR = here() / "tests" / "test_data" / "conversion"
TINY_MGF = TEST_DATA_DIR / "tiny.mgf"
TINY_HDF = TEST_DATA_DIR / "tiny.hdf"
TINY_MZML = TEST_DATA_DIR / "tiny.mzML"
SMALL_MGF = TEST_DATA_DIR / "small.mgf"
SMALL_HDF = TEST_DATA_DIR / "small.hdf"
SMALL_MZML = TEST_DATA_DIR / "small.mzML"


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
        fragment_list = []

        start_idx, stop_idx = BaseSpectrumConverter.create_fragment_data(mz_array, intensity_array, fragment_list)

        assert start_idx == 0
        assert stop_idx == 3
        assert len(fragment_list) == 3
        assert fragment_list[0] == {"mz": 100.0, "intensity": 10.0}
        assert fragment_list[1] == {"mz": 200.0, "intensity": 20.0}
        assert fragment_list[2] == {"mz": 300.0, "intensity": 30.0}

    def test_create_fragment_data_with_existing_data(self):
        """Test fragment data creation with existing data in list."""
        mz_array = [400.0, 500.0]
        intensity_array = [40.0, 50.0]
        fragment_list = [{"mz": 100.0, "intensity": 10.0}]  # Pre-existing data

        start_idx, stop_idx = BaseSpectrumConverter.create_fragment_data(mz_array, intensity_array, fragment_list)

        assert start_idx == 1
        assert stop_idx == 3
        assert len(fragment_list) == 3

    def test_resolve_file_patterns_direct_file(self):
        """Test resolving direct file paths."""
        # Use existing test file
        files = BaseSpectrumConverter.resolve_file_patterns([str(TINY_MGF)])
        assert len(files) == 1
        assert files[0] == TINY_MGF

    def test_resolve_file_patterns_glob(self):
        """Test resolving glob patterns."""
        pattern = str(TEST_DATA_DIR / "*.mgf")
        files = BaseSpectrumConverter.resolve_file_patterns([pattern])

        # Should find at least tiny.mgf and small.mgf
        assert len(files) >= 2
        assert any(f.name == "tiny.mgf" for f in files)

    def test_resolve_file_patterns_no_matches(self):
        """Test error when no files match pattern."""
        with pytest.raises(ValueError, match="No files found matching patterns"):
            BaseSpectrumConverter.resolve_file_patterns(["nonexistent/*.xyz"])

    def test_save_results(self):
        """Test saving results to HDF file."""
        precursor_list = [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt": 100.0,
                "sequence": "PEPTIDE",
                "nAA": 7,
                "flat_frag_start_idx": 0,
                "flat_frag_stop_idx": 2,
            }
        ]
        fragment_list = [
            {"mz": 100.0, "intensity": 10.0},
            {"mz": 200.0, "intensity": 20.0},
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)
            output_filename = "test.hdf"

            BaseSpectrumConverter.save_results(precursor_list, fragment_list, output_folder, output_filename)

            # Verify file was created
            output_path = output_folder / output_filename
            assert output_path.exists()

            # Verify content
            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_path))
            assert len(speclib.precursor_df) == 1
            assert len(speclib._fragment_df) == 2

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

        with pytest.raises(ValueError, match="Missing required value in precursor data"):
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

        with pytest.raises(ValueError, match="Missing required value in precursor data"):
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

    def test_parse_modifications_simple_sequence(self):
        """Test parsing simple unmodified sequence."""
        sequence = "PEPTIDE"
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPTIDE"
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

    def test_parse_modifications_nterm_acetyl(self):
        """Test parsing sequence with N-terminal acetylation."""
        sequence = "+42.011PEPTIDE"
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPTIDE"
        assert mods == ["Acetyl@Any_N-term"]
        assert mod_sites == [0]
        assert n_aa == 7

    def test_parse_modifications_multiple_mods(self):
        """Test parsing sequence with multiple modifications."""
        sequence = "+42.011PEPTM+15.995IDE"
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

        assert aa_seq == "PEPTMIDE"
        assert len(mods) == 2
        assert "Acetyl@Any_N-term" in mods
        assert "Oxidation@M" in mods
        assert 0 in mod_sites
        assert 5 in mod_sites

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
        aa_seq, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)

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
        """Test extracting retention time in minutes."""
        params = {"rtinminutes": "2.5"}
        rt = MGFParser._extract_retention_time(params)
        assert rt == 2.5

    def test_extract_retention_time_default(self):
        """Test default retention time when missing."""
        params = {}
        rt = MGFParser._extract_retention_time(params)
        assert rt == 0.0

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
        mock_run.side_effect = Exception("Subprocess failed")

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
            "precursor m/z": 500.0,
            "charge state": 2,
            "scan start time": 100.0,
            "ms level": 2,
            "id": "scan_123",
        }

        info = MzMLParser._extract_precursor_info(spectrum, 0)

        assert info["precursor_mz"] == 500.0
        assert info["charge"] == 2
        assert info["rt"] == 100.0
        assert info["spectrum_index"] == 0
        assert info["ms_level"] == 2
        assert info["scan_id"] == "scan_123"

    def test_extract_precursor_info_lists(self):
        """Test extracting precursor info when values are in lists."""
        spectrum = {
            "precursor m/z": [500.0],
            "charge state": [2],
            "scan start time": [100.0],
        }

        info = MzMLParser._extract_precursor_info(spectrum, 5)

        assert info["precursor_mz"] == 500.0
        assert info["charge"] == 2
        assert info["rt"] == 100.0
        assert info["spectrum_index"] == 5

    def test_extract_precursor_info_missing_values(self):
        """Test extracting precursor info with missing values."""
        spectrum = {}

        info = MzMLParser._extract_precursor_info(spectrum, 10)

        assert info["precursor_mz"] == 0.0
        assert info["charge"] == 0
        assert info["rt"] == 0.0
        assert info["spectrum_index"] == 10

    def test_required_precursor_fields(self):
        """Test that required fields are defined."""
        assert "charge" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "precursor_mz" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "rt" in MzMLParser.REQUIRED_PRECURSOR_FIELDS
        assert "spectrum_index" in MzMLParser.REQUIRED_PRECURSOR_FIELDS


class TestSpecLibToMGF:
    """Test the spectral library to MGF conversion functions."""

    def test_format_sequence_with_mods_no_mods(self):
        """Test formatting sequence without modifications."""
        sequence = "PEPTIDE"
        mods_str = ""
        mod_sites_str = ""

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "PEPTIDE"

    def test_format_sequence_with_mods_oxidation(self):
        """Test formatting sequence with oxidation."""
        sequence = "PEPTMIDE"
        mods_str = "Oxidation@M"
        mod_sites_str = "5"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "PEPTM+15.995IDE"

    def test_format_sequence_with_mods_nterm(self):
        """Test formatting sequence with N-terminal modification."""
        sequence = "PEPTIDE"
        mods_str = "Acetyl@Any_N-term"
        mod_sites_str = "0"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "+42.011PEPTIDE"

    def test_format_sequence_with_mods_multiple(self):
        """Test formatting sequence with multiple modifications."""
        sequence = "PEPTMIDE"
        mods_str = "Acetyl@Any_N-term;Oxidation@M"
        mod_sites_str = "0;5"

        result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)
        assert result == "+42.011PEPTM+15.995IDE"

    def test_format_sequence_with_mods_unknown(self):
        """Test formatting with unknown modification shows warning."""
        sequence = "PEPTIDE"
        mods_str = "UnknownMod@P"
        mod_sites_str = "1"

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = format_sequence_with_mods(sequence, mods_str, mod_sites_str)

            assert result == "PEPTIDE"  # Unknown mod skipped
            assert len(w) == 1
            assert "Unknown modification" in str(w[0].message)


class TestIntegratedConversions:
    """Integration tests using real test data files."""

    def test_mgf_to_hdf_conversion(self):
        """Test complete MGF to HDF conversion."""
        if not TINY_MGF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Process the file
            num_spectra = MGFParser.process_single_file(TINY_MGF, output_folder)

            # Check output file exists
            output_file = output_folder / "tiny.hdf"
            assert output_file.exists()
            assert num_spectra >= 0

            # Load and verify content
            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_file))
            assert len(speclib.precursor_df) == num_spectra
            assert len(speclib._fragment_df) >= 0

    def test_mzml_to_hdf_conversion(self):
        """Test complete mzML to HDF conversion."""
        if not TINY_MZML.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Process the file
            num_spectra = MzMLParser.process_single_file(TINY_MZML, output_folder)

            # Check output file exists
            output_file = output_folder / "tiny.hdf"
            assert output_file.exists()
            assert num_spectra >= 0

            # Load and verify content
            speclib = SpecLibFlat()
            speclib.load_hdf(str(output_file))
            assert len(speclib.precursor_df) == num_spectra

    def test_hdf_to_mgf_conversion(self):
        """Test complete HDF to MGF conversion."""
        if not TINY_HDF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = Path(temp_dir) / "output.mgf"

            # Convert the file
            convert_speclib_to_mgf(TINY_HDF, output_file)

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
        if not TINY_MGF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Step 1: MGF -> HDF
            hdf_file = temp_path / "intermediate.hdf"
            MGFParser.process_single_file(TINY_MGF, temp_path)
            hdf_file = temp_path / "tiny.hdf"  # MGFParser names it after input file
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
        if not TINY_HDF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            input_folder = Path(temp_dir) / "input"
            output_folder = Path(temp_dir) / "output"

            # Copy test file to input folder
            input_folder.mkdir()

            shutil.copy2(TINY_HDF, input_folder / "test.hdf")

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
            pattern = str(TEST_DATA_DIR / "tiny.mgf")

            # This should process without errors
            BaseSpectrumConverter.process_file_patterns([pattern], output_folder, MGFParser, n_jobs=1)

    def test_parallel_processing(self):
        """Test parallel processing functionality."""
        if not TINY_MGF.exists():
            pytest.skip("Test data file not found")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_folder = Path(temp_dir)

            # Test with n_jobs > 1 (but still using only one file)
            files = [TINY_MGF]
            MGFParser.process_files_parallel(files, output_folder, n_jobs=2, description="Test parallel processing")

            # Should complete without errors
            output_file = output_folder / "tiny.hdf"
            assert output_file.exists()


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_mgf_parser_malformed_spectrum(self):
        """Test MGF parser handles malformed spectrum gracefully."""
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

            # Should handle errors gracefully
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ = MGFParser.process_single_file(malformed_mgf, output_folder)

            # Should create output file even if no valid spectra
            output_file = output_folder / "malformed.hdf"
            assert output_file.exists()

    def test_empty_file_handling(self):
        """Test handling of empty files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            empty_mgf = Path(temp_dir) / "empty.mgf"
            empty_mgf.touch()  # Create empty file

            output_folder = Path(temp_dir) / "output"
            output_folder.mkdir()

            # Should handle empty file gracefully
            num_spectra = MGFParser.process_single_file(empty_mgf, output_folder)
            assert num_spectra == 0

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
