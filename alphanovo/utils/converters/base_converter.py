"""
Base converter module for shared functionality between different spectrum file format converters.

This module provides common functionality for converting various spectrum file formats
(MGF, mzML, etc.) to HDF spectral library format.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.utils.data import distribute_function, make_chunks

warnings.filterwarnings("ignore")


class BaseSpectrumConverter(ABC):
    """
    Abstract base class for spectrum file converters.

    This class contains shared functionality for processing spectrum files
    and converting them to HDF spectral library format.

    Attributes
    ----------
    REQUIRED_PRECURSOR_FIELDS : tuple of str
        Required fields that must be present in precursor data
    """

    REQUIRED_PRECURSOR_FIELDS: tuple[str, ...] = ()

    @staticmethod
    def validate_spectrum_arrays(mz_array: list[float], intensity_array: list[float]) -> None:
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

    @staticmethod
    def create_fragment_data(
        mz_array: list[float],
        intensity_array: list[float],
        fragment_list: list[dict],
    ) -> tuple[int, int]:
        """
        Create fragment data entries and return start/stop indices.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values
        fragment_list : list of dict
            List to append fragment data to

        Returns
        -------
        tuple[int, int]
            Start and stop indices for the fragment data
        """
        fragment_start_idx = len(fragment_list)
        fragment_list.extend(
            [{"mz": mz, "intensity": intensity} for mz, intensity in zip(mz_array, intensity_array, strict=False)]
        )
        fragment_stop_idx = len(fragment_list)
        return fragment_start_idx, fragment_stop_idx

    @staticmethod
    def save_results(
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
    def process_files_parallel(
        cls,
        input_folder: Path,
        output_folder: Path,
        file_pattern: str,
        n_jobs: int = 1,
        description: str = "Processing files",
    ) -> None:
        """
        Process multiple files in parallel.

        Parameters
        ----------
        input_folder : Path
            Path to folder containing input files
        output_folder : Path
            Output directory for HDF files
        file_pattern : str
            File pattern to match (e.g., "*.mgf", "*.mzML")
        n_jobs : int
            Number of parallel jobs to run
        description : str
            Description for progress bar
        """
        files = list(input_folder.glob(file_pattern))
        if not files:
            raise ValueError(f"No {file_pattern} files found in {input_folder}")

        logger.info(f"Found {len(files)} {file_pattern} files to process")

        if n_jobs == 1:
            # Process sequentially
            for file_path in files:
                cls.process_single_file(file_path, output_folder)
        else:
            # Process in parallel
            chunks = make_chunks(files, n=10)
            distribute_function(
                func=cls.process_file_worker,
                X=chunks,
                cls=cls,
                n_jobs=n_jobs,
                description=description,
                total=len(chunks),
                output_folder=output_folder,
            )

    @staticmethod
    def process_file_worker(files: list[Path], output_folder: Path, cls: type[BaseSpectrumConverter]) -> None:
        """
        Process a batch of files and convert them to HDF format.

        Parameters
        ----------
        files : list[Path]
            List of paths to files to process
        output_folder : Path
            Directory where the output HDF files will be saved
        cls : type[BaseSpectrumConverter]
            The converter class
        """
        for file_path in files:
            cls.process_single_file(file_path, output_folder)

    def validate_precursor_data(self, precursor_data: dict) -> None:
        """
        Validate that precursor data contains all required fields.

        Parameters
        ----------
        precursor_data : dict
            Dictionary containing precursor data

        Raises
        ------
        ValueError
            If required fields are missing
        """
        if any(key not in precursor_data or precursor_data[key] is None for key in self.REQUIRED_PRECURSOR_FIELDS):
            raise ValueError(f"Missing required value in precursor data: {precursor_data}")

    @classmethod
    @abstractmethod
    def process_single_file(cls, file_path: Path, output_folder: Path) -> int:
        """
        Process a single file and save the result.

        Parameters
        ----------
        file_path : Path
            Path to the input file
        output_folder : Path
            The folder to save the output files

        Returns
        -------
        int
            Number of processed spectra
        """

    @staticmethod
    def create_cli_app(
        file_type: str,
        file_extension: str,
        converter_class: type[BaseSpectrumConverter],
    ) -> typer.Typer:
        """
        Create a standardized CLI application for file conversion.

        Parameters
        ----------
        file_type : str
            Human-readable file type name (e.g., "MGF", "mzML")
        file_extension : str
            File extension pattern (e.g., "*.mgf", "*.mzML")
        converter_class : type[BaseSpectrumConverter]
            The converter class to use

        Returns
        -------
        typer.Typer
            Configured typer application
        """
        app = typer.Typer()

        @app.command()
        def convert(
            input_dir: Annotated[
                Path,
                typer.Argument(help="Path to input directory containing files"),
            ],
            output_dir: Annotated[Path, typer.Argument(help="Output directory for HDF files")],
            n_jobs: Annotated[
                int,
                typer.Option(help="Number of parallel jobs to run"),
            ] = 1,
        ) -> None:
            """Convert files to HDF spectral library format with parallel processing."""
            # Update the help text dynamically
            convert.__annotations__["input_dir"] = Annotated[
                Path,
                typer.Argument(help=f"Path to input directory containing {file_type} files"),
            ]

            output_dir.mkdir(parents=True, exist_ok=True)

            converter_class.process_files_parallel(
                input_dir,
                output_dir,
                file_extension,
                n_jobs=n_jobs,
                description=f"Processing {file_type} files",
            )

        return app
