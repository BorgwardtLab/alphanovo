import glob
import sys
from pathlib import Path
from typing import List

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphapeptseq.dataset.dataset import LibLoader


class CustomLibLoader(LibLoader):
    """
    Custom LibLoader that takes a specific list of files to load,
    bypassing the root directory scanning mechanism of the parent LibLoader.
    It uses LibLoader's default precursor and fragment columns.
    """

    def __init__(
        self,
        files_to_load: List[str],
        min_sequence_coverage: float = 0.0,
    ):
        self._min_sequence_coverage = min_sequence_coverage

        self.library = SpecLibFlat()

        self._accumlated_precursors, self._accumlated_fragments = (
            self._load_speclibs(files_to_load)
        )

        self.library.precursor_df = self._accumlated_precursors
        self.library._fragment_df = self._accumlated_fragments
        logger.info(
            f"CustomLibLoader finished merging. "
            f"Precursors: {len(self.library.precursor_df)}, "
            f"Fragments: {len(self.library._fragment_df)}"
        )

    def get_library(self) -> SpecLibFlat:
        return self.library


app = typer.Typer(
    help="Merge multiple HDF spectral library files into a single HDF file."
)


@app.command()
def main(
    input_patterns: List[str] = typer.Argument(
        ...,
        help="List of input HDF file paths or glob patterns (e.g., 'dir1/*.hdf', 'specific_file.h5'). Enclose glob patterns in quotes.",
    ),
    output_file: str = typer.Argument(
        ..., help="Path for the merged output HDF file."
    ),
    min_sequence_coverage: float = typer.Option(
        0.0,
        help="Minimum sequence coverage to filter precursors by. Precursors with coverage below this value will be excluded.",
        min=0.0,
        max=1.0,
    ),
):
    """
    Merges spectral libraries from specified HDF files/patterns into a single output HDF file.
    """
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    )

    actual_hdf_files: List[str] = []
    for pattern in input_patterns:
        expanded_paths = glob.glob(pattern, recursive=True)
        for path_str in expanded_paths:
            p = Path(path_str)
            if p.is_file() and p.suffix.lower() in [".hdf", ".h5"]:
                actual_hdf_files.append(str(p.resolve().absolute()))

    actual_hdf_files = sorted(list(set(actual_hdf_files)))

    if not actual_hdf_files:
        logger.error(
            f"No HDF files found for the given patterns: {input_patterns}"
        )
        raise typer.Exit(code=1)

    logger.info(
        f"Found {len(actual_hdf_files)} HDF files to merge:"
    )
    for f_path in actual_hdf_files:
        logger.info(f"  - {f_path}")


    output_p = Path(output_file)
    if output_p.is_dir():
        logger.error(
            f"Output path '{output_file}' is a directory. Please specify a file path."
        )
        raise typer.Exit(code=1)
    
    if output_p.suffix.lower() not in [".hdf", ".h5"]:
        logger.warning(f"Output file '{output_file}' does not have an .hdf or .h5 extension. Proceeding anyway.")


    output_p.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Starting library merging process...")
    loader = CustomLibLoader(
        files_to_load=actual_hdf_files,
        min_sequence_coverage=min_sequence_coverage,
    )
    merged_library = loader.get_library()

    if merged_library.precursor_df.empty:
        logger.warning(
            "The merged library is empty. No output file will be saved."
        )
    else:
        logger.info(
            f"Saving merged library with {len(merged_library.precursor_df)} precursors to: {output_file}"
        )
        merged_library.save_hdf(output_file)
        logger.success(
            f"Successfully saved merged library to: {output_file}"
        )


if __name__ == "__main__":
    app()
