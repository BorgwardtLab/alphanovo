"""
Module for converting MGF files to HDF spectral library format.

This module provides functionality to parse MGF (Mascot Generic Format) files
and convert them into HDF spectral library format. It handles peptide modifications,
spectrum parsing, and chunked processing of large files.
"""

import math
import re
import subprocess
import warnings
from array import array
from pathlib import Path

from pyteomics import mgf
from tqdm import tqdm

from alphanovo.errors import IsolationWindowInvalid
from alphanovo.utils.converters.base_converter import BaseSpectrumConverter
from alphanovo.utils.converters.modification_parser import ModificationParser
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_values


class MGFParser(BaseSpectrumConverter):
    """
    Class for parsing MGF files and creating dataframes.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = ("charge", "precursor_mz", "rt", "nAA", "spec_idx")
    ISOLATION_WIDTH_FIELD = "isolation_width"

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
    def _extract_isolation_window_info(params: dict) -> dict[str, float]:
        """Extract a canonical isolation window from MGF spectrum parameters.

        Parameters
        ----------
        params : dict
            Lowercase per-spectrum parameters produced by Pyteomics.

        Returns
        -------
        dict[str, float]
            Canonical target, lower-offset, and upper-offset values. All three
            values are ``NaN`` when metadata is absent, incomplete, or invalid.
        """
        target_field, lower_field, upper_field = ISOLATION_WINDOW_COLUMNS
        nan_window = dict.fromkeys(ISOLATION_WINDOW_COLUMNS, math.nan)
        has_target = target_field in params
        has_lower = lower_field in params
        has_upper = upper_field in params
        has_width = MGFParser.ISOLATION_WIDTH_FIELD in params

        if not has_target:
            return nan_window
        if has_lower != has_upper:
            return nan_window
        if not has_lower and not has_width:
            return nan_window

        try:
            target_mz = float(params[target_field])
            if has_lower:
                lower_offset = float(params[lower_field])
                upper_offset = float(params[upper_field])
            else:
                width = float(params[MGFParser.ISOLATION_WIDTH_FIELD])
                lower_offset = width / 2
                upper_offset = width / 2
            validate_isolation_window_values(target_mz, lower_offset, upper_offset)
        except (TypeError, ValueError, IsolationWindowInvalid):
            return nan_window

        return {
            target_field: target_mz,
            lower_field: lower_offset,
            upper_field: upper_offset,
        }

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
            result = subprocess.run(  # noqa: S603
                ["grep", "-c", "BEGIN IONS", str(mgf_file_path)],  # noqa: S607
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
    def process_single_file(
        cls,
        file_path: Path,
        output_folder: Path,
        *,
        accept_malformed_pyroglu: bool = False,
    ) -> int:
        """
        Process a single MGF file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the MGF file
        output_folder : Path
            The folder to save the output files
        accept_malformed_pyroglu : bool, optional
            Parse legacy terminal ``-145.085``/``-147.053`` pyro-Glu encodings.

        Returns
        -------
        int
            Number of processed spectra
        """
        precursor_list = []
        fragment_mz = array("d")
        fragment_intensity = array("d")
        missing_isolation_window_count = 0

        total_spectra = cls.count_spectra(str(file_path))
        spectra_iterator = mgf.read(str(file_path), use_index=False)

        for spectrum in tqdm(
            spectra_iterator,
            total=total_spectra,
            desc=f"Processing {file_path.name}",
        ):
            try:
                params = spectrum.get("params", {})
                isolation_window = cls._extract_isolation_window_info(params)

                charge = cls._extract_charge(params)
                precursor_mz = float(params["pepmass"][0])
                rt = cls._extract_retention_time(params)
                sequence = params.get("seq")
                scan_value = str(params.get("scans", params.get("title", "")))
                scan_id = cls._parse_scan_number(scan_value, 0)
                if sequence:
                    aa_sequence, mods, mod_sites, n_aa = ModificationParser.parse_modifications(
                        sequence,
                        accept_malformed_pyroglu=accept_malformed_pyroglu,
                    )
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
                    **isolation_window,
                }

                cls.validate_precursor_data(precursor_data)
                if math.isnan(isolation_window[ISOLATION_WINDOW_COLUMNS[0]]):
                    missing_isolation_window_count += 1

                precursor_list.append(precursor_data)

            except Exception as e:  # noqa: BLE001
                warnings.warn(f"Error processing spectrum in {file_path.name}: {e!s}")
                continue

        if missing_isolation_window_count:
            warnings.warn(
                f"{file_path.name}: {missing_isolation_window_count}/{len(precursor_list)} converted spectra "
                "lack a complete valid isolation window. AlphaNovo inference using the affected spectra "
                "must set inference.precursor_match_mode='ppm'; precursor_match_mode='window' will reject them.",
                stacklevel=2,
            )
        dropped = total_spectra - len(precursor_list)
        if dropped:
            warnings.warn(
                f"{file_path.name}: dropped {dropped} of {total_spectra} spectra during conversion "
                "(failed validation/parsing)"
            )

        output_filename = file_path.stem + ".hdf"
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
