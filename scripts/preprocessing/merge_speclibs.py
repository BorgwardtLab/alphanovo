import glob
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.spectra_utils import load_speclibs
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import (
    ISOLATION_WINDOW_COLUMNS,
    validate_hdf_file_isolation_windows,
    validate_isolation_window_metadata,
)


def _validate_input_hdf_files(hdf_files: list[str]) -> None:
    """Validate isolation-window metadata in every input HDF file."""
    logger.info("Validating isolation-window metadata...")
    for hdf_path in hdf_files:
        validate_hdf_file_isolation_windows(Path(hdf_path))


def discover_all_precursor_columns(hdf_files: list[str]) -> list[str]:
    """Discover all unique precursor columns across all HDF files.

    Parameters
    ----------
    hdf_files : list[str]
        List of HDF file paths to scan.

    Returns
    -------
    list[str]
        List of all unique column names found.
    """
    all_columns: set[str] = set()
    for file_path in hdf_files:
        with h5py.File(file_path, "r") as f:
            all_columns.update(f["library"]["precursor_df"].keys())
    return list(all_columns)


app = typer.Typer(help="Merge multiple HDF spectral library files into a single HDF file.")


@app.command()
def main(
    input_patterns: list[str] = typer.Argument(
        ...,
        help="List of input HDF file paths or glob patterns (e.g., 'dir1/*.hdf', 'specific_file.h5'). Enclose glob patterns in quotes.",
    ),
    output_file: str = typer.Argument(..., help="Path for the merged output HDF file."),
    min_sequence_coverage: float = typer.Option(
        0.0,
        help="Minimum sequence coverage to filter precursors by. Precursors with coverage below this value will be excluded.",
        min=0.0,
        max=1.0,
    ),
) -> None:
    """Merges spectral libraries from specified HDF files/patterns into a single output HDF file."""
    configure_logging()

    actual_hdf_files: list[str] = []
    for pattern in input_patterns:
        expanded_paths = glob.glob(pattern, recursive=True)
        for path_str in expanded_paths:
            p = Path(path_str)
            if p.is_file() and p.suffix.lower() in [".hdf", ".h5"]:
                actual_hdf_files.append(str(p.resolve().absolute()))

    actual_hdf_files = sorted(set(actual_hdf_files))

    if not actual_hdf_files:
        logger.error(f"No HDF files found for the given patterns: {input_patterns}")
        raise typer.Exit(code=1)

    logger.info(f"Found {len(actual_hdf_files)} HDF files to merge:")
    for f_path in actual_hdf_files:
        logger.info(f"  - {f_path}")

    output_p = Path(output_file)
    if output_p.is_dir():
        logger.error(f"Output path '{output_file}' is a directory. Please specify a file path.")
        raise typer.Exit(code=1)

    if output_p.suffix.lower() not in [".hdf", ".h5"]:
        logger.warning(f"Output file '{output_file}' does not have an .hdf or .h5 extension. Proceeding anyway.")

    output_p.parent.mkdir(parents=True, exist_ok=True)

    _validate_input_hdf_files(actual_hdf_files)

    logger.info("Discovering all precursor columns...")
    all_columns = discover_all_precursor_columns(actual_hdf_files)
    logger.info(f"Found {len(all_columns)} columns: {sorted(all_columns)}")

    logger.info("Starting library merging process...")
    columns = ColumnConfig.build_precursor_columns(all_columns, include_sequence_coverage=min_sequence_coverage > 0)
    fragment_columns = ColumnConfig.build_fragment_columns()
    precursors, fragments = load_speclibs(
        actual_hdf_files,
        columns,
        fragment_columns,
        min_sequence_coverage=min_sequence_coverage,
        optional_columns=set(ISOLATION_WINDOW_COLUMNS),
    )
    validate_isolation_window_metadata(precursors, where="merged precursor dataframe")
    spec_col = precursors["spec_idx"]
    if (spec_col == 0).all():
        precursors["spec_idx"] = np.arange(len(precursors), dtype=int)
    merged_library = SpecLibFlat()
    merged_library._precursor_df = precursors
    merged_library._fragment_df = fragments
    merged_library._protein_df = pd.DataFrame()

    if merged_library.precursor_df.empty:
        logger.warning("The merged library is empty. No output file will be saved.")
    else:
        logger.info(f"Saving merged library with {len(merged_library.precursor_df)} precursors to: {output_file}")
        merged_library.save_hdf(output_file)
        logger.success(f"Successfully saved merged library to: {output_file}")


if __name__ == "__main__":
    app()
