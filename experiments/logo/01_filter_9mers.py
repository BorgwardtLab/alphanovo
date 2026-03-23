"""Filter peptide sequences from a FASTA file by length.

Pipeline
--------
::

    peptides.fasta
          |
          v
    +-----------------+
    | Parse FASTA     |  Read all entries (supports .fasta.gz).
    +-----------------+
          |
          v
    +-----------------+
    | Strip tokens &  |  Remove special tokens (<unk>, <pad>, ...)
    | modifications   |  and modification annotations
    |                 |  e.g. M(ox) -> M, C+57.021 -> C.
    +-----------------+
          |
          v
    +-----------------+
    | Filter length   |  Keep only sequences of exactly
    |                 |  --length residues (default: 9).
    +-----------------+
          |
          v
    +-----------------+
    | Validate AA     |  Discard sequences with non-standard
    |                 |  amino acids (e.g. <unk> tokens).
    +-----------------+
          |
          v
    +-----------------+
    | I/L normalize   |  If --normalize-il, replace all L
    | (optional)      |  with I (mass-spec indistinguishable).
    +-----------------+
          |
          v
    +-----------------+
    | Deduplicate     |  Keep unique sequences only.
    +-----------------+
          |
          v
    filtered_9mers.tsv
    (column: peptide)
"""

import gzip
import re
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer()

MODIFICATION_PATTERN = re.compile(r"\([^)]+\)|\+[0-9]*\.?[0-9]+")
SPECIAL_TOKEN_PATTERN = re.compile(r"<[^>]+>")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def parse_peptide_fasta(fasta_path: Path) -> list[str]:
    """Parse a FASTA file and return all sequences.

    Parameters
    ----------
    fasta_path : Path
        Path to the FASTA file. Supports ``.fasta.gz`` compression.

    Returns
    -------
    list[str]
        Peptide sequences extracted from the FASTA entries.
    """
    open_fn = gzip.open if str(fasta_path).lower().endswith(".gz") else open

    sequences: list[str] = []
    current_seq_parts: list[str] = []

    with open_fn(fasta_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if current_seq_parts:
                    sequences.append("".join(current_seq_parts))
                    current_seq_parts = []
            else:
                current_seq_parts.append(stripped)
        if current_seq_parts:
            sequences.append("".join(current_seq_parts))

    return sequences


def strip_annotations(sequence: str) -> str:
    """Remove special tokens and modification annotations from a peptide sequence.

    Parameters
    ----------
    sequence : str
        Peptide sequence potentially containing special tokens like
        ``<unk>``, ``<pad>`` and modifications like ``M(ox)`` or
        ``C+57.021``.

    Returns
    -------
    str
        Clean amino acid sequence.
    """
    cleaned = SPECIAL_TOKEN_PATTERN.sub("", sequence)
    return MODIFICATION_PATTERN.sub("", cleaned)


def normalize_il(sequence: str) -> str:
    """Replace all leucine (L) with isoleucine (I).

    I and L are indistinguishable by mass spectrometry, so this
    collapses them into a single representation.

    Parameters
    ----------
    sequence : str
        Amino acid sequence.

    Returns
    -------
    str
        Sequence with all L replaced by I.
    """
    return sequence.replace("L", "I")


def filter_peptides(
    sequences: list[str],
    length: int,
    *,
    apply_il_normalization: bool = False,
) -> list[str]:
    """Filter sequences to a target length after stripping modifications.

    Parameters
    ----------
    sequences : list[str]
        Raw peptide sequences.
    length : int
        Target peptide length to keep.
    apply_il_normalization : bool
        If True, replace L with I before deduplication.

    Returns
    -------
    list[str]
        Sorted list of unique peptides matching the target length.
    """
    unique: set[str] = set()
    skipped = 0
    for seq in sequences:
        cleaned = strip_annotations(seq)
        if len(cleaned) != length:
            continue
        if not all(c in VALID_AA for c in cleaned):
            skipped += 1
            continue
        if apply_il_normalization:
            cleaned = normalize_il(cleaned)
        unique.add(cleaned)
    if skipped:
        logger.warning(f"Skipped {skipped} sequences with non-standard amino acids")
    return sorted(unique)


def write_tsv(peptides: list[str], output_path: Path) -> None:
    """Write peptides to a TSV file with a header row.

    Parameters
    ----------
    peptides : list[str]
        Peptide sequences to write.
    output_path : Path
        Destination file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(["peptide\n", *(f"{pep}\n" for pep in peptides)])


@app.command()
def main(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input FASTA file path"),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output TSV file path"),
    length: int = typer.Option(9, "--length", "-l", help="Peptide length to keep"),
    il_normalize: bool = typer.Option(  # noqa: FBT001
        default=True, help="Replace L with I (mass-spec equivalent). Use --no-il-normalize to disable."
    ),
) -> None:
    """Filter peptide sequences from a FASTA file by length."""
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        raise typer.Exit(code=1)

    logger.info(f"Reading FASTA from {input_path}")
    sequences = parse_peptide_fasta(input_path)
    logger.info(f"Total sequences read: {len(sequences)}")

    if not sequences:
        logger.warning("No sequences found in input file")
        write_tsv([], output_path)
        raise typer.Exit(code=0)

    filtered = filter_peptides(sequences, length, apply_il_normalization=il_normalize)
    logger.info(f"{length}-mers found: {len(filtered)} unique (from {len(sequences)} total)")

    write_tsv(filtered, output_path)
    logger.info(f"Wrote {len(filtered)} peptides to {output_path}")


if __name__ == "__main__":
    app()
