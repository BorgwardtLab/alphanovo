"""
Filter MGF files by removing spectra with sequences present in exclusion set.
"""

import re
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import typer
from pyteomics import mgf
from tqdm import tqdm
from loguru import logger

app = typer.Typer()


def get_sequence_from_params(params: Dict) -> Optional[str]:
    """Extract peptide sequence from spectrum parameters."""
    sequence = params.get("seq")
    if not sequence:
        return None

    aa_sequence = ""
    sequence = sequence.strip()
    nterm_pattern = re.compile(r"^([+-]?[0-9]*\.?[0-9]+)")

    # Skip any N-terminal modifications
    for _ in range(3):
        nterm_match = nterm_pattern.match(sequence)
        if nterm_match:
            sequence = sequence[nterm_match.end() :]
        else:
            break

    pattern = re.compile(r"([A-Z])(?:\+([-]?[0-9]*\.?[0-9]+))?")
    idx = 0
    while idx < len(sequence):
        match = pattern.match(sequence, idx)
        if not match:
            return None

        residue = match.group(1)
        aa_sequence += residue
        idx = match.end()

    return aa_sequence


def filter_mgf_file(
    input_file: Path,
    output_file: Path,
    exclusion_sequences: Set[str],
) -> Tuple[int, int]:
    """
    Filter an MGF file, writing only spectra whose sequences are not in exclusion set.

    Parameters
    ----------
    input_file : Path
        Path to input MGF file
    output_file : Path
        Path to output filtered MGF file
    exclusion_sequences : Set[str]
        Set of peptide sequences to exclude

    Returns
    -------
    Tuple[int, int]
        Number of total spectra, number of kept spectra
    """
    total_spectra = 0
    kept_spectra = 0
    filtered_spectra = []

    for spectrum in tqdm(mgf.read(str(input_file), use_index=False), desc=f"Filtering {input_file.name}"):
        total_spectra += 1

        params = spectrum.get("params", {})
        sequence = get_sequence_from_params(params)

        if not sequence or sequence in exclusion_sequences:
            continue

        filtered_spectra.append(spectrum)
        kept_spectra += 1

    mgf.write(filtered_spectra, str(output_file))

    return total_spectra, kept_spectra


def load_exclusion_sequences(file_path: Optional[Path]) -> Set[str]:
    """Load sequences from a file into a set."""
    if file_path and file_path.exists():
        with open(file_path, "r") as f:
            return set(line.strip() for line in f)
    return set()


@app.command()
def filter_mgf(
    input_dir: Path = typer.Argument(..., help="Directory containing MGF files"),
    output_dir: Path = typer.Argument(..., help="Output directory for filtered MGF files"),
    exclusion_file: Optional[Path] = typer.Option(None, help="File with sequences to exclude"),
):
    """
    Filter MGF files by removing spectra with sequences present in exclusion set.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    exclusion_sequences = load_exclusion_sequences(exclusion_file)
    logger.info(f"Loaded {len(exclusion_sequences)} sequences to exclude")

    mgf_files = list(input_dir.glob("*.mgf"))
    if not mgf_files:
        logger.info(f"No MGF files found in {input_dir}")
        return

    logger.info(f"Found {len(mgf_files)} MGF files to process")

    total_stats = {"total": 0, "kept": 0}
    for mgf_file in mgf_files:
        output_file = output_dir / mgf_file.name
        total, kept = filter_mgf_file(mgf_file, output_file, exclusion_sequences)

        total_stats["total"] += total
        total_stats["kept"] += kept

        logger.info(f"Filtered {mgf_file.name}: {kept}/{total} spectra kept ({kept/total*100:.1f}%)")

    logger.info(
        f"Total: {total_stats['kept']}/{total_stats['total']} spectra kept ({total_stats['kept']/total_stats['total']*100:.1f}%)"
    )


if __name__ == "__main__":
    app()
