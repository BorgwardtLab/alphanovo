"""
Module for converting mzML files to HDF spectral library format.

This module provides functionality to parse mzML files using pyteomics
and convert them into HDF spectral library format. It tracks spectrum indices.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from loguru import logger
from pyteomics import mzml
from tqdm import tqdm

from alphanovo.utils.converters.base_converter import BaseSpectrumConverter

warnings.filterwarnings("ignore")


class MzMLParser(BaseSpectrumConverter):
    """
    Class for parsing mzML files and creating spectral library dataframes.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS = (
        "charge",
        "precursor_mz",
        "rt",
        "spectrum_index",
    )

    @staticmethod
    def _extract_precursor_info(spectrum: dict, spectrum_index: int) -> dict:
        """
        Extract precursor information from spectrum.

        Parameters
        ----------
        spectrum : dict
            Spectrum dictionary from pyteomics
        spectrum_index : int
            Index/position of this spectrum in the file

        Returns
        -------
        dict
            Precursor information dictionary
        """
        # Extract basic precursor info
        precursor_mz = spectrum.get("precursor m/z", 0.0)
        if isinstance(precursor_mz, (list, tuple)):
            precursor_mz = float(precursor_mz[0])
        else:
            precursor_mz = float(precursor_mz) if precursor_mz else 0.0

        # Extract charge
        charge = spectrum.get("charge state", 0)
        if isinstance(charge, (list, tuple)):
            charge = int(charge[0]) if charge[0] else 0
        else:
            charge = int(charge) if charge else 0

        # Extract retention time
        rt = spectrum.get("scan start time", 0.0)
        if isinstance(rt, (list, tuple)):
            rt = float(rt[0]) if rt[0] else 0.0
        else:
            rt = float(rt) if rt else 0.0

        return {
            "precursor_mz": precursor_mz,
            "charge": charge,
            "rt": rt,
            "spectrum_index": spectrum_index,
            "ms_level": spectrum.get("ms level", 2),
            "scan_id": spectrum.get("id", f"scan_{spectrum_index}"),
        }

    @classmethod
    def process_single_file(cls, mzml_file: Path, output_folder: Path) -> int:
        """
        Process a single mzML file and save the result.

        Parameters
        ----------
        mzml_file : Path
            Path to the mzML file
        output_folder : Path
            The folder to save the output files

        Returns
        -------
        int
            Number of processed spectra
        """
        precursor_list = []
        fragment_list = []

        logger.info(f"Processing {mzml_file.name}...")

        # Open mzML file
        with mzml.MzML(str(mzml_file)) as mzml_reader:
            # Process each spectrum
            for spectrum_index, spectrum in enumerate(tqdm(mzml_reader, desc=f"Processing {mzml_file.name}")):
                try:
                    if spectrum.get("ms level", None) != 2:
                        continue

                    # Extract precursor information
                    precursor_data = cls._extract_precursor_info(spectrum, spectrum_index)

                    # Add source file information
                    precursor_data["source_file"] = mzml_file.name

                    # Extract spectrum data
                    mz_array = spectrum.get("m/z array", [])
                    intensity_array = spectrum.get("intensity array", [])
                    cls.validate_spectrum_arrays(mz_array, intensity_array)

                    # Add fragment data
                    fragment_start_idx, fragment_stop_idx = cls.create_fragment_data(
                        mz_array, intensity_array, fragment_list
                    )

                    # Add indexing info to precursor data
                    precursor_data.update(
                        {
                            "flat_frag_start_idx": fragment_start_idx,
                            "flat_frag_stop_idx": fragment_stop_idx,
                            "nAA": 0,  # Unknown for raw mzML data
                            "sequence": "",  # No sequence in raw mzML
                            "mods": "",
                            "mod_sites": "",
                        }
                    )

                    # Use instance method for validation but create temporary instance
                    temp_instance = cls()
                    temp_instance.validate_precursor_data(precursor_data)

                    precursor_list.append(precursor_data)

                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Error processing spectrum {spectrum_index} in {mzml_file.name}: {e}")
                    continue

        # Save the processed file
        output_filename = mzml_file.stem + ".hdf"
        cls.save_results(
            precursor_list,
            fragment_list,
            output_folder,
            output_filename,
        )
        return len(precursor_list)

    @classmethod
    def process_mzml_files(
        cls,
        input_folder: Path,
        output_folder: Path,
        n_jobs: int = 1,
    ) -> None:
        """
        Process multiple mzML files in parallel.

        Parameters
        ----------
        input_folder : Path
            Path to folder containing mzML files
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        """
        cls.process_files_parallel(
            input_folder,
            output_folder,
            "*.mzML",
            n_jobs=n_jobs,
            description="Processing mzML files",
        )


def main() -> None:
    """Convert mzML files to HDF spectral library format."""
    app = BaseSpectrumConverter.create_cli_app("mzML", "*.mzML", MzMLParser)
    app()


if __name__ == "__main__":
    main()
