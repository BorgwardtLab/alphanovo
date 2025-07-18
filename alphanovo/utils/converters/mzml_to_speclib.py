"""
Module for converting mzML files to HDF spectral library format.

This module provides functionality to parse mzML files using pyteomics
and convert them into HDF spectral library format. It tracks machine information
and spectrum indices.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from pyteomics import mzml
from tqdm import tqdm

from alphanovo.utils.data import distribute_function, make_chunks

warnings.filterwarnings("ignore")


@dataclass
class InstrumentInfo:
    """
    Class for storing instrument/machine information from mzML files.

    Parameters
    ----------
    instrument_model : str, optional
        The instrument model name
    manufacturer : str, optional
        The instrument manufacturer
    software_version : str, optional
        The acquisition software version
    source_file : str, optional
        Original source file name
    """

    instrument_model: str | None = None
    manufacturer: str | None = None
    software_version: str | None = None
    source_file: str | None = None


class MzMLParser:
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
    def _extract_instrument_info(mzml_reader: mzml.MzML) -> InstrumentInfo:
        """
        Extract instrument information from mzML file header.

        Parameters
        ----------
        mzml_reader : pyteomics.mzml.MzML
            The mzML reader object

        Returns
        -------
        InstrumentInfo
            Extracted instrument information
        """
        instrument_info = InstrumentInfo()

        try:
            if hasattr(mzml_reader, "iterfind"):
                for elem in mzml_reader.iterfind("instrumentConfiguration"):
                    if "instrument model" in elem:
                        instrument_info.instrument_model = elem["instrument model"]
                    if "manufacturer" in elem:
                        instrument_info.manufacturer = elem["manufacturer"]

                for elem in mzml_reader.iterfind("software"):
                    if "version" in elem:
                        instrument_info.software_version = elem["version"]

        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not extract instrument info: {e}")

        return instrument_info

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

        precursor_mz = spectrum.get("precursor m/z", 0.0)
        if isinstance(precursor_mz, (list, tuple)):
            precursor_mz = float(precursor_mz[0])
        else:
            precursor_mz = float(precursor_mz) if precursor_mz else 0.0

        charge = spectrum.get("charge state", 0)
        if isinstance(charge, (list, tuple)):
            charge = int(charge[0]) if charge[0] else 0
        else:
            charge = int(charge) if charge else 0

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

    @staticmethod
    def _validate_spectrum_data(mz_array: list[float], intensity_array: list[float]) -> None:
        """
        Validate spectrum arrays are not empty.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values

        Raises
        ------
        ValueError
            If either array is empty
        """
        if len(mz_array) == 0 or len(intensity_array) == 0:
            raise ValueError("Spectrum m/z or intensity data is missing.")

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

        with mzml.MzML(str(mzml_file)) as mzml_reader:
            instrument_info = cls._extract_instrument_info(mzml_reader)
            instrument_info.source_file = mzml_file.name

            for spectrum_index, spectrum in enumerate(tqdm(mzml_reader, desc=f"Processing {mzml_file.name}")):
                try:
                    if spectrum.get("ms level", None) != 2:
                        continue

                    precursor_data = cls._extract_precursor_info(spectrum, spectrum_index)

                    precursor_data.update(
                        {
                            "instrument_model": instrument_info.instrument_model or "",
                            "manufacturer": instrument_info.manufacturer or "",
                            "software_version": instrument_info.software_version or "",
                            "source_file": instrument_info.source_file,
                        }
                    )

                    mz_array = spectrum.get("m/z array", [])
                    intensity_array = spectrum.get("intensity array", [])
                    cls._validate_spectrum_data(mz_array, intensity_array)

                    fragment_start_idx = len(fragment_list)
                    fragment_list.extend(
                        [
                            {"mz": mz, "intensity": intensity}
                            for mz, intensity in zip(mz_array, intensity_array, strict=False)
                        ]
                    )
                    fragment_stop_idx = len(fragment_list)

                    precursor_data.update(
                        {
                            "flat_frag_start_idx": fragment_start_idx,
                            "flat_frag_stop_idx": fragment_stop_idx,
                            "nAA": 0,
                            "sequence": "",
                            "mods": "",
                            "mod_sites": "",
                        }
                    )

                    if any(
                        key not in precursor_data or precursor_data[key] is None
                        for key in cls.REQUIRED_PRECURSOR_FIELDS
                    ):
                        raise ValueError(f"Missing required value in precursor data: {precursor_data}")  # noqa: TRY301

                    precursor_list.append(precursor_data)

                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Error processing spectrum {spectrum_index} in {mzml_file.name}: {e}")
                    continue

        output_filename = mzml_file.stem + ".hdf"
        cls._save_results(
            precursor_list,
            fragment_list,
            output_folder,
            output_filename,
        )
        return len(precursor_list)

    @staticmethod
    def _save_results(
        precursor_list: list[dict],
        fragment_list: list[dict],
        output_folder: Path,
        output_filename: str,
    ) -> None:
        """
        Save processed data as a spectral library.

        Parameters
        ----------
        precursor_list : list of dict
            List of precursor data dictionaries
        fragment_list : list of dict
            List of fragment data dictionaries
        output_folder : Path
            Output directory path
        output_filename : str
            Name for output file
        """
        precursor_df = pd.DataFrame(precursor_list)
        fragment_df = pd.DataFrame(fragment_list)

        speclib = SpecLibFlat()
        speclib.precursor_df = precursor_df
        speclib._fragment_df = fragment_df
        speclib._protein_df = pd.DataFrame()

        speclib.save_hdf(str(output_folder / output_filename))

        logger.info(f"\nSaved {output_filename}:")
        logger.info(f"Number of precursors: {len(precursor_df)}")
        logger.info(f"Number of fragments: {len(fragment_df)}")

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
        mzml_files = list(input_folder.glob("*.mzML"))
        if not mzml_files:
            raise ValueError(f"No mzML files found in {input_folder}")

        logger.info(f"Found {len(mzml_files)} mzML files to process")

        if n_jobs == 1:
            for mzml_file in mzml_files:
                cls.process_single_file(mzml_file, output_folder)
        else:
            chunks = make_chunks(mzml_files, n=10)
            distribute_function(
                func=cls.process_file_worker,
                X=chunks,
                cls=cls,
                n_jobs=n_jobs,
                description="Processing mzML files",
                total=len(chunks),
                output_folder=output_folder,
            )

    @staticmethod
    def process_file_worker(files: list[Path], output_folder: Path, cls: type[MzMLParser]) -> None:
        """Process a batch of mzML files and convert them to HDF format.

        Parameters
        ----------
        files : List[Path]
            List of paths to mzML files to process
        output_folder : Path
            Directory where the output HDF files will be saved
        cls : type[MzMLParser]
            The MzMLParser class
        """
        for mzml_file in files:
            cls.process_single_file(mzml_file, output_folder)


def main() -> None:
    """Convert mzML files to HDF spectral library format."""

    app = typer.Typer()

    @app.command()
    def convert(
        input_dir: Annotated[
            Path,
            typer.Argument(help="Path to input directory containing mzML files"),
        ],
        output_dir: Annotated[Path, typer.Argument(help="Output directory for HDF files")],
        n_jobs: Annotated[
            int,
            typer.Option(help="Number of parallel jobs to run"),
        ] = 1,
    ) -> None:
        """Convert mzML files to HDF spectral library format with parallel processing."""
        output_dir.mkdir(parents=True, exist_ok=True)

        MzMLParser.process_mzml_files(
            input_dir,
            output_dir,
            n_jobs=n_jobs,
        )

    app()


if __name__ == "__main__":
    main()
