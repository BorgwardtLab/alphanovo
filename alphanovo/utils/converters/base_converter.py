"""
Base converter module for shared functionality between different spectrum file format converters.

This module provides common functionality for converting various spectrum file formats
(MGF, mzML, etc.) to HDF spectral library format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from array import array
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.utils.data import distribute_function, make_chunks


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
        fragment_mz: array,
        fragment_intensity: array,
    ) -> tuple[int, int]:
        """
        Append fragment m/z and intensity arrays to compact buffers.

        Parameters
        ----------
        mz_array : list of float
            List of m/z values
        intensity_array : list of float
            List of intensity values
        fragment_mz : array
            Buffer for m/z values
        fragment_intensity : array
            Buffer for intensity values

        Returns
        -------
        tuple[int, int]
            Start and stop indices for the fragment data
        """
        fragment_start_idx = len(fragment_mz)
        fragment_mz.extend(mz_array)
        fragment_intensity.extend(intensity_array)
        fragment_stop_idx = len(fragment_mz)
        return fragment_start_idx, fragment_stop_idx

    @staticmethod
    def save_results(
        precursor_list: list[dict],
        fragment_mz: array,
        fragment_intensity: array,
        output_folder: Path,
        output_filename: str,
    ) -> None:
        """
        Save processed data as a spectral library.

        Parameters
        ----------
        precursor_list : list of dict
            List of precursor data dictionaries
        fragment_mz : array
            Flattened fragment m/z values
        fragment_intensity : array
            Flattened fragment intensity values
        output_folder : Path
            Output directory path
        output_filename : str
            Name for output file
        """
        if len(precursor_list) == 0 or len(fragment_mz) == 0:
            raise ValueError("No precursor or fragment data to save.")
        if len(fragment_mz) != len(fragment_intensity):
            raise ValueError("Fragment m/z and intensity buffers have mismatched lengths.")

        precursor_df = pd.DataFrame(precursor_list)
        fragment_df = pd.DataFrame(
            {
                "mz": np.frombuffer(fragment_mz, dtype=np.float64),
                "intensity": np.frombuffer(fragment_intensity, dtype=np.float64),
            }
        )

        if "mods" not in precursor_df.columns:
            precursor_df["mods"] = ""
        if "mod_sites" not in precursor_df.columns:
            precursor_df["mod_sites"] = ""

        rt_max = precursor_df["rt"].max() if "rt" in precursor_df.columns else 0
        if rt_max > 0:
            precursor_df["rt_norm"] = precursor_df["rt"] / rt_max
        else:
            if "rt" not in precursor_df.columns:
                logger.warning("RT column not found in precursor data. Setting rt_norm to 0.")
            else:
                logger.warning(f"RT max is {rt_max} (expected > 0). Likely missing in the file. Setting rt_norm to 0.")
            precursor_df["rt_norm"] = 0.0

        speclib = SpecLibFlat()
        speclib._precursor_df = precursor_df
        speclib._fragment_df = fragment_df
        speclib._protein_df = pd.DataFrame()

        speclib.save_hdf(str(output_folder / output_filename))

        logger.info(f"\nSaved {output_filename}:")
        logger.info(f"Number of precursors: {len(precursor_df)}")
        logger.info(f"Number of fragments: {len(fragment_df)}")

    @staticmethod
    def resolve_file_patterns(file_patterns: list[str]) -> list[Path]:
        """
        Resolve file patterns (like *.hdf, *.mgf) to actual file paths.

        Parameters
        ----------
        file_patterns : list of str
            List of file patterns or explicit file paths

        Returns
        -------
        list[Path]
            List of resolved file paths

        Raises
        ------
        ValueError
            If no files are found matching the patterns
        """
        all_files = []

        for pattern in file_patterns:
            pattern_path = Path(pattern)

            if pattern_path.is_file():
                all_files.append(pattern_path)
            else:
                matched_files = list(pattern_path.parent.glob(pattern_path.name))
                if matched_files:
                    all_files.extend(matched_files)
                else:
                    logger.warning(f"No files found matching pattern: {pattern}")

        if not all_files:
            raise ValueError(f"No files found matching patterns: {file_patterns}")

        return list({f for f in dict.fromkeys(all_files) if f.is_file()})

    @classmethod
    def process_files_parallel(
        cls,
        input_files: list[Path],
        output_folder: Path,
        n_jobs: int = 1,
        description: str = "Processing files",
    ) -> None:
        """
        Process multiple files in parallel.

        Parameters
        ----------
        input_files : list[Path]
            List of input file paths to process
        output_folder : Path
            Output directory for HDF files
        n_jobs : int
            Number of parallel jobs to run
        description : str
            Description for progress bar
        """
        if not input_files:
            raise ValueError("No input files provided")

        logger.info(f"Found {len(input_files)} files to process")

        if n_jobs == 1:
            for file_path in input_files:
                cls.process_single_file(file_path, output_folder)
        else:
            chunks = make_chunks(input_files, n=10)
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

    @classmethod
    def validate_precursor_data(cls, precursor_data: dict) -> None:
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
        missing_fields = [
            key for key in cls.REQUIRED_PRECURSOR_FIELDS if key not in precursor_data or precursor_data[key] is None
        ]
        if missing_fields:
            raise ValueError(f"Missing required fields: {missing_fields} in {precursor_data}")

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
    def process_file_patterns(
        file_patterns: list[str],
        output_folder: Path,
        converter_class: type[BaseSpectrumConverter],
        n_jobs: int = 1,
        description: str = "Processing files",
    ) -> None:
        """
        Process files from patterns or explicit file paths.

        Parameters
        ----------
        file_patterns : list[str]
            List of file patterns (like "*.hdf", "*.mgf") or explicit file paths
        output_folder : Path
            Output directory for processed files
        converter_class : type[BaseSpectrumConverter]
            The converter class to use
        n_jobs : int
            Number of parallel jobs to run
        description : str
            Description for progress bar
        """
        files = BaseSpectrumConverter.resolve_file_patterns(file_patterns)

        if len(files) == 1:
            logger.info(f"Processing single file: {files[0]}")
            converter_class.process_single_file(files[0], output_folder)
        else:
            logger.info(f"Processing {len(files)} files")
            converter_class.process_files_parallel(
                files,
                output_folder,
                n_jobs=n_jobs,
                description=description,
            )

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
            files: Annotated[
                list[str],
                typer.Argument(help="File patterns (like *.hdf, *.mgf) or explicit file paths to convert"),
            ],
            output_dir: Annotated[Path, typer.Option("--output", "-o", help="Output directory for converted files")],
            n_jobs: Annotated[
                int,
                typer.Option("--jobs", "-j", help="Number of parallel jobs to run"),
            ] = 1,
        ) -> None:
            """Convert files to HDF spectral library format with parallel processing."""
            output_dir.mkdir(parents=True, exist_ok=True)

            BaseSpectrumConverter.process_file_patterns(
                files,
                output_dir,
                converter_class,
                n_jobs=n_jobs,
                description=f"Processing {file_type} files",
            )

        convert.__doc__ = f"Convert {file_type} files to HDF spectral library format with parallel processing."

        return app
