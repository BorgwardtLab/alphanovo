"""
Module for converting MGF files to HDF spectral library format.

This module provides functionality to parse MGF (Mascot Generic Format) files
and convert them into HDF spectral library format. It handles peptide modifications,
spectrum parsing, and chunked processing of large files.
"""

import re
import subprocess
import warnings
from array import array
from pathlib import Path

from pyteomics import mgf
from tqdm import tqdm

from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.modification_parser import ModificationParser


class MGFParser(BaseSpectrumConverter):
    """
    Class for parsing MGF files and creating dataframes.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = ("charge", "precursor_mz", "rt", "nAA", "spec_idx")

    @staticmethod
    def _parse_scan_number(scan_number: str, index: int) -> int:
        if scan_number.isdigit():
            return int(scan_number)

        match = re.search(r"Index=(\d+)", scan_number)
        if match:
            return int(match.group(1))

        return index

    @staticmethod
    def _extract_charge(params: dict) -> int:
        """
        Extract charge from spectrum params.

        Parameters
        ----------
        params : dict
            Dictionary containing spectrum parameters

        Returns
        -------
        int
            The charge state
        """
        return int(re.sub(r"\D", "", str(params["charge"])))

    @staticmethod
    def _extract_retention_time(params: dict) -> float:
        """
        Extract retention time from spectrum params.

        Parameters
        ----------
        params : dict
            Dictionary containing spectrum parameters

        Returns
        -------
        float
            The retention time in seconds
        """
        if "rtinseconds" in params:
            return float(params["rtinseconds"])
        if "rtinminutes" in params:
            return float(params["rtinminutes"]) * 60
        return 0.0

    @staticmethod
    def count_spectra(mgf_file_path: str) -> int:
        """
        Count the total number of spectra in an MGF file using a shell command.

        Parameters
        ----------
        mgf_file_path : str
            Path to the MGF file

        Returns
        -------
        int
            Number of spectra in the file
        """
        try:
            result = subprocess.run(  # noqa: S602
                f"grep -c 'BEGIN IONS' {mgf_file_path}",
                shell=True,
                capture_output=True,
                text=True,
                check=True,
            )
            return int(result.stdout.strip())
        except subprocess.CalledProcessError:
            count = 0
            with open(mgf_file_path) as f:
                for line in f:
                    if line.strip() == "BEGIN IONS":
                        count += 1
            return count

    @classmethod
    def process_single_file(cls, mgf_file: Path, output_folder: Path) -> int:
        """
        Process a single MGF file and save the result.

        Parameters
        ----------
        mgf_file : Path
            Path to the MGF file
        output_folder : Path
            The folder to save the output files

        Returns
        -------
        int
            Number of processed spectra
        """
        precursor_list = []
        fragment_mz = array("d")
        fragment_intensity = array("d")

        total_spectra = cls.count_spectra(str(mgf_file))
        spectra_iterator = mgf.read(str(mgf_file), use_index=False)

        for spectrum in tqdm(
            spectra_iterator,
            total=total_spectra,
            desc=f"Processing {mgf_file.name}",
        ):
            try:
                params = spectrum.get("params", {})

                charge = cls._extract_charge(params)
                precursor_mz = float(params["pepmass"][0])
                rt = cls._extract_retention_time(params)
                sequence = params.get("seq")
                scan_id = cls._parse_scan_number(params.get("title", ""), 0)
                if sequence:
                    aa_sequence, mods, mod_sites, n_aa = ModificationParser.parse_modifications(sequence)
                else:
                    aa_sequence = ""
                    mods = []
                    mod_sites = []
                    n_aa = 0

                mz_array = spectrum.get("m/z array", [])
                intensity_array = spectrum.get("intensity array", [])
                cls.validate_spectrum_arrays(mz_array, intensity_array)

                fragment_start_idx, fragment_stop_idx = cls.create_fragment_data(
                    mz_array, intensity_array, fragment_mz, fragment_intensity
                )

                precursor_data = {
                    "charge": charge,
                    "precursor_mz": precursor_mz,
                    "rt": rt,
                    "mods": ";".join(mods) if mods else "",
                    "mod_sites": ";".join(map(str, mod_sites)) if mod_sites else "",
                    "sequence": aa_sequence,
                    "nAA": n_aa,
                    "flat_frag_start_idx": fragment_start_idx,
                    "flat_frag_stop_idx": fragment_stop_idx,
                    "spec_idx": scan_id,
                }

                temp_instance = cls()
                temp_instance.validate_precursor_data(precursor_data)

                precursor_list.append(precursor_data)

            except Exception as e:  # noqa: BLE001
                warnings.warn(f"Error processing spectrum in {mgf_file.name}: {e!s}")
                continue

        output_filename = mgf_file.stem + ".hdf"
        cls.save_results(
            precursor_list,
            fragment_mz,
            fragment_intensity,
            output_folder,
            output_filename,
        )
        return len(precursor_list)


def main() -> None:
    """Convert MGF files to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("MGF", "*.mgf", MGFParser)
    app()


if __name__ == "__main__":
    main()
