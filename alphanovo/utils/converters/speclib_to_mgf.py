"""
Module for converting HDF spectral library format back to MGF files.

This module provides functionality to load spectral libraries from HDF format
and write them out as MGF (Mascot Generic Format) files.
"""

import warnings
from pathlib import Path
from typing import Annotated

import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from tqdm import tqdm

from alphanovo.tokenizers.tokenizers import Alphabet

_ALPHABET = Alphabet()
_MASSES = _ALPHABET.masses


def _get_mass_shift(mod_name: str) -> float | None:
    """Return the mass *delta* for a modification name.

    Parameters
    ----------
    mod_name : str
        Modification name in alphabase format, e.g. ``"Oxidation@M"`` or
        ``"Acetyl@Any_N-term"``.

    Returns
    -------
    float | None
        The delta mass (Da) rounded to 3 decimals, or ``None`` if the
        modification is unknown.
    """

    token_key = f"[{mod_name}]"
    if token_key not in _MASSES:
        logger.warning(f"Unknown modification '{mod_name}', skipping.")
        return None

    total_mass = _MASSES[token_key]

    try:
        _, location = mod_name.split("@", 1)
    except ValueError:
        logger.warning(f"Unknown modification '{mod_name}', skipping.")
        return None

    if "^" in location:
        residue, _ = location.split("^", 1)
    else:
        residue = location

    if len(residue) == 1 and residue in _MASSES:
        return round(total_mass - _MASSES[residue], 3)
    return round(total_mass, 3)


def format_sequence_with_mods(sequence: str, mods_str: str, mod_sites_str: str) -> str:
    """
    Formats the sequence string with modifications for the MGF SEQ field.

    Parameters
    ----------
    sequence : str
        The base amino acid sequence.
    mods_str : str
        Semicolon-separated string of modification names.
    mod_sites_str : str
        Semicolon-separated string of modification site indices (0-based for N-term, 1-based for residues).

    Returns
    -------
    str
        The formatted sequence string for MGF.
    """
    if not mods_str:
        return sequence

    mods = mods_str.split(";")
    sites = [int(s) for s in mod_sites_str.split(";")]

    site_to_mod = dict(zip(sites, mods, strict=False))

    nterm_prefix = ""
    if 0 in site_to_mod:
        mod_name = site_to_mod[0]
        mass_shift = _get_mass_shift(mod_name)
        if mass_shift is not None:
            nterm_prefix = f"{mass_shift:+.3f}"
        else:
            warnings.warn(f"Unknown N-terminal modification '{mod_name}', skipping.")

    result_sequence = ""
    for i, residue in enumerate(sequence):
        position = i + 1
        result_sequence += residue
        if position in site_to_mod:
            mod_name = site_to_mod[position]
            mass_shift = _get_mass_shift(mod_name)
            if mass_shift is not None:
                result_sequence += f"{mass_shift:+.3f}"
            else:
                warnings.warn(f"Unknown modification '{mod_name}' at position {position}, skipping.")

    return nterm_prefix + result_sequence


def convert_speclib_to_mgf(input_hdf: Path, output_mgf: Path) -> None:
    """
    Loads a SpecLibFlat from HDF and writes it to an MGF file.

    Parameters
    ----------
    input_hdf : Path
        Path to the input HDF spectral library file.
    output_mgf : Path
        Path for the output MGF file.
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

    precursor_df = speclib.precursor_df
    fragment_df = speclib._fragment_df

    output_mgf.parent.mkdir(parents=True, exist_ok=True)

    with open(output_mgf, "w") as outfile:
        for _idx, precursor in tqdm(
            precursor_df.iterrows(),
            total=len(precursor_df),
            desc="Writing MGF entries",
        ):
            pepmass = precursor["precursor_mz"]
            charge = int(precursor["charge"])
            rt = precursor.get("rt", 0.0)
            sequence = precursor["sequence"]
            mods = precursor.get("mods", "")
            mod_sites = precursor.get("mod_sites", "")
            frag_start = int(precursor["flat_frag_start_idx"])
            frag_end = int(precursor["flat_frag_stop_idx"])
            spec_idx = precursor["spec_idx"]

            formatted_seq = format_sequence_with_mods(str(sequence), mods or "", mod_sites or "")

            fragments = fragment_df.iloc[frag_start:frag_end]

            outfile.write("BEGIN IONS\n")
            outfile.write(f"TITLE=Index={spec_idx},SourceFile={input_hdf.stem}\n")
            outfile.write(f"PEPMASS={pepmass}\n")
            outfile.write(f"CHARGE={charge}+\n")
            if rt > 0:
                outfile.write(f"RTINSECONDS={rt}\n")
            outfile.write(f"SEQ={formatted_seq}\n")

            fragment_lines = [f"{frag.mz} {frag.intensity}\n" for frag in fragments.itertuples()]
            outfile.write("".join(fragment_lines))

            outfile.write("END IONS\n\n")

    logger.info(f"Successfully wrote {len(precursor_df)} spectra to {output_mgf}")


def process_folder(input_folder: Path, output_folder: Path) -> None:
    """
    Process all HDF files in a folder and convert them to MGF format.

    Parameters
    ----------
    input_folder : Path
        Path to folder containing HDF files
    output_folder : Path
        Output directory for MGF files
    """
    hdf_files = list(input_folder.glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {input_folder}")

    logger.info(f"Found {len(hdf_files)} HDF files to process")

    for hdf_file in tqdm(hdf_files, desc="Converting HDF files to MGF"):
        output_mgf = output_folder / f"{hdf_file.stem}.mgf"
        convert_speclib_to_mgf(hdf_file, output_mgf)


def main() -> None:
    """Main function to handle CLI."""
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
    ) -> None:
        """Converts HDF spectral library file(s) to MGF format."""
        if input_path.is_file():
            if not output_path.suffix:
                output_path.mkdir(parents=True, exist_ok=True)
                output_mgf = output_path / f"{input_path.stem}.mgf"
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_mgf = output_path

            convert_speclib_to_mgf(input_path, output_mgf)

        elif input_path.is_dir():
            output_path.mkdir(parents=True, exist_ok=True)
            process_folder(input_path, output_path)
        else:
            raise typer.BadParameter(f"Input path does not exist: {input_path}")

    app()


if __name__ == "__main__":
    main()
