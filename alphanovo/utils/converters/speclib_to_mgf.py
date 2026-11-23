"""Export HDF spectral libraries as MGF files."""

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from tqdm import tqdm

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.peptides import format_sequence_with_mods
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS


def convert_speclib_to_mgf(
    input_hdf: Path,
    output_mgf: Path,
    *,
    mode: ConversionMode = ConversionMode.LABELED,
) -> None:
    """
    Loads a SpecLibFlat from HDF and writes it to an MGF file.

    Parameters
    ----------
    input_hdf : Path
        Path to the input HDF spectral library file.
    output_mgf : Path
        Path for the output MGF file.
    mode : ConversionMode, optional
        Preserve valid labels and reject invalid labels by default, or omit all peptide
        annotations in ``spectra-only`` mode.

    Notes
    -----
    Export the acquisition-reported ``precursor_mz_observed`` as ``PEPMASS`` and the
    library's ``charge`` column, and retain its peptide annotations. The
    search-engine ``precursor_mz`` is never exported. Populate ``charge`` upstream
    with acquisition charge; search-engine assignments can differ.

    Raises
    ------
    ValueError
        If the library has no ``precursor_mz_observed`` column.
    """
    logger.info(f"Loading spectral library from {input_hdf}...")
    speclib = SpecLibFlat()
    try:
        speclib.load_hdf(str(input_hdf))
    except Exception as e:
        logger.error(f"Error loading HDF file: {e}")
        raise typer.Exit(code=1) from e

    logger.info(f"Loaded {len(speclib.precursor_df)} precursors.")
    logger.info(f"Writing MGF to {output_mgf}...")

    mode = ConversionMode(mode)
    ColumnConfig.require_precursor_mz_observed(speclib.precursor_df.columns, source=input_hdf)
    precursor_df = mode.apply_labels(speclib.precursor_df, source=str(input_hdf))
    fragment_df = speclib._fragment_df

    output_mgf.parent.mkdir(parents=True, exist_ok=True)

    with open(output_mgf, "w") as outfile:
        for _idx, precursor in tqdm(
            precursor_df.iterrows(),
            total=len(precursor_df),
            desc="Writing MGF entries",
        ):
            pepmass = precursor[ColumnConfig.precursor_mz_observed_col]
            charge = precursor["charge"]
            rt = precursor["rt"]
            sequence = precursor["sequence"]
            mods = precursor["mods"]
            mod_sites = precursor["mod_sites"]
            frag_start = int(precursor["flat_frag_start_idx"])
            frag_end = int(precursor["flat_frag_stop_idx"])
            spec_idx = precursor["spec_idx"]
            source_file = precursor.get("source_file", input_hdf.name)
            title = precursor.get("spectrum_title", f"Index={spec_idx},SourceFile={input_hdf.stem}")

            fragments = fragment_df.iloc[frag_start:frag_end]

            outfile.write("BEGIN IONS\n")
            outfile.write(f"TITLE={title}\nSCANS={spec_idx}\n")
            outfile.write(f"SOURCE_FILE={source_file}\n")
            outfile.write(f"PEPMASS={pepmass}\n")
            if pd.notna(charge) and charge > 0:
                outfile.write(f"CHARGE={int(charge)}+\n")
            if rt > 0:
                outfile.write(f"RTINSECONDS={rt}\n")
            if mode.preserves_labels:
                formatted_seq = format_sequence_with_mods(sequence, mods, mod_sites)
                outfile.write(f"SEQ={formatted_seq}\n")
            for name in ISOLATION_WINDOW_COLUMNS:
                if name in precursor and pd.notna(precursor[name]):
                    outfile.write(f"{name.upper()}={precursor[name]}\n")

            fragment_lines = [f"{frag.mz} {frag.intensity}\n" for frag in fragments.itertuples()]
            outfile.write("".join(fragment_lines))

            outfile.write("END IONS\n\n")

    logger.info(f"Successfully wrote {len(precursor_df)} spectra to {output_mgf}")


def process_folder(
    input_folder: Path,
    output_folder: Path,
    *,
    mode: ConversionMode = ConversionMode.LABELED,
) -> None:
    """
    Process all HDF files in a folder and convert them to MGF format.

    Parameters
    ----------
    input_folder : Path
        Path to folder containing HDF files
    output_folder : Path
        Output directory for MGF files
    mode : ConversionMode, optional
        Preserve valid labels and reject invalid labels by default, or discard all labels.

    Raises
    ------
    ValueError
        If the input folder contains no HDF files.
    ExceptionGroup
        If any conversions fail, after all input files have been attempted.
    """
    hdf_files = sorted(input_folder.glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {input_folder}")

    logger.info(f"Found {len(hdf_files)} HDF files to process")

    failures = []
    for hdf_file in tqdm(hdf_files, desc="Converting HDF files to MGF"):
        output_mgf = output_folder / f"{hdf_file.stem}.mgf"
        try:
            convert_speclib_to_mgf(hdf_file, output_mgf, mode=mode)
        except Exception as error:  # noqa: BLE001 # Report per-file failures after all conversions finish.
            error.add_note(f"Input file: {hdf_file}")
            failures.append((hdf_file, error))

    if failures:
        paths_failed = "\n".join(str(path) for path, _ in failures)
        raise ExceptionGroup(
            f"Failed to convert {len(failures)} file(s):\n{paths_failed}",
            [error for _, error in failures],
        )


def main() -> None:
    """Run the HDF-to-MGF conversion CLI."""
    app = typer.Typer(help="Convert HDF spectral library files back to MGF format.")

    @app.command()
    def convert(
        input_path: Annotated[
            Path,
            typer.Argument(
                exists=True,
                readable=True,
                resolve_path=True,
                help="Path to input HDF file or directory containing HDF files.",
            ),
        ],
        output_path: Annotated[
            Path,
            typer.Argument(
                resolve_path=True,
                help="Path for output MGF file (for single file) or directory (for folder processing).",
            ),
        ],
        mode: Annotated[
            ConversionMode,
            typer.Option("--mode", help="Validate and preserve peptide labels or discard all labels"),
        ] = ConversionMode.LABELED,
    ) -> None:
        """Converts HDF spectral library file(s) to MGF format."""
        if input_path.is_file():
            if not output_path.suffix:
                output_path.mkdir(parents=True, exist_ok=True)
                output_mgf = output_path / f"{input_path.stem}.mgf"
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_mgf = output_path

            convert_speclib_to_mgf(input_path, output_mgf, mode=mode)

        elif input_path.is_dir():
            output_path.mkdir(parents=True, exist_ok=True)
            process_folder(input_path, output_path, mode=mode)
        else:
            raise typer.BadParameter(f"Input path does not exist: {input_path}")

    app()


if __name__ == "__main__":
    main()
