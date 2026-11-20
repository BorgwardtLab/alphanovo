"""Append literal, distinct aligned V(D)J sequences from the 18 donors to the reference FASTA.

The AIRR input FASTAs contain productive heavy and light chains. Retain amino
acid spelling, including I/L, and emit the pooled sequences in lexical order.
The BCR accessions match the identifiers in the archived DIA-NN reports.
"""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from alphanovo.utils.logging import configure_logging


def main(
    airr_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    reference_fasta: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option(file_okay=False)],
) -> None:
    """Build the pooled repertoire search FASTA and count its entries.

    Parameters
    ----------
    airr_dir : pathlib.Path
        Directory of aligned V(D)J FASTAs named Ind1.ig.fasta through Ind18.ig.fasta.
    reference_fasta : pathlib.Path
        Human UniProt and contaminant proteins.
    output_dir : pathlib.Path
        Directory for the combined FASTA and database entry counts.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "build_bcr_target.log")
    sequences = set()
    for donor in range(1, 19):
        path = airr_dir / f"Ind{donor}.ig.fasta"
        with path.open() as source:
            sequences.update(sequence for _, sequence in SimpleFastaParser(source))
    with TemporaryDirectory(dir=output_dir) as temporary:
        fasta = Path(temporary) / "uniprot_contaminants_bcr.fasta"
        reference_count = 0
        with reference_fasta.open("rb") as source, fasta.open("wb") as target:
            last_line = b""
            for line in source:
                target.write(line)
                reference_count += int(line.startswith(b">"))
                last_line = line
            if last_line and not last_line.endswith(b"\n"):
                target.write(b"\n")
            for sequence in sorted(sequences):
                identifier = hashlib.sha256(sequence.encode("ascii")).hexdigest()
                target.write(
                    f">BCR_{identifier} source=BCR sequence_field=sequence_alignment_aa\n{sequence}\n".encode()
                )
        fasta.replace(output_dir / fasta.name)
    counts = {
        "reference_records": reference_count,
        "bcr_literal_sequences": len(sequences),
        "combined_target_records": reference_count + len(sequences),
    }
    (output_dir / "database_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    logger.info("Pooled repertoire search database counts: {}", counts)


if __name__ == "__main__":
    typer.run(main)
