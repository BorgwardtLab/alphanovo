"""Filter MGF files by removing spectra with sequences present in exclusion set."""

from pathlib import Path

import typer
from loguru import logger
from pyteomics import mgf
from tqdm import tqdm

from alphanovo.peptides import parse_modified_sequence

app = typer.Typer()


def get_sequence_from_params(params: dict) -> str | None:
    """Extract the unmodified backbone from a spectrum's peptide label.

    Parameters
    ----------
    params : dict
        MGF spectrum metadata, including its optional ``seq`` label.

    Returns
    -------
    str or None
        Amino-acid sequence, or None for a missing or invalid label.
    """
    sequence = params.get("seq")
    if not sequence:
        return None

    try:
        aa_sequence, _, _, _ = parse_modified_sequence(sequence)
    except ValueError:
        return None
    return aa_sequence or None


def filter_mgf_file(
    input_file: Path,
    output_file: Path,
    exclusion_sequences: set[str],
) -> tuple[int, int]:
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


def load_exclusion_sequences(file_path: Path | None) -> set[str]:
    """Load sequences from a file into a set."""
    if file_path and file_path.exists():
        with open(file_path) as f:
            return {line.strip() for line in f}
    return set()


@app.command()
def filter_mgf(
    input_dir: Path = typer.Argument(..., help="Directory containing MGF files"),
    output_dir: Path = typer.Argument(..., help="Output directory for filtered MGF files"),
    exclusion_file: Path | None = typer.Option(None, help="File with sequences to exclude"),
) -> None:
    """Filter MGF files by removing spectra with sequences present in exclusion set."""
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

        logger.info(f"Filtered {mgf_file.name}: {kept}/{total} spectra kept ({kept / total * 100:.1f}%)")

    logger.info(
        f"Total: {total_stats['kept']}/{total_stats['total']} spectra kept ({total_stats['kept'] / total_stats['total'] * 100:.1f}%)"
    )


if __name__ == "__main__":
    app()
