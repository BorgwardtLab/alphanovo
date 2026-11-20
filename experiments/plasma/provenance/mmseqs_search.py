"""Run MMseqs against the combined NCBI and UniRef90 target on the residual peptide queries."""

import subprocess
import tempfile
from pathlib import Path

from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from experiments.plasma.provenance.mmseqs_target import stage_target
from experiments.plasma.provenance.search_residual_mmseqs import PreparedTarget, search_parameters, write_accepted_hits


def search(  # noqa: PLR0913
    query_fasta: Path,
    target: PreparedTarget,
    accepted_hits: Path,
    scratch_dir: Path,
    threads: int,
    memory_limit: str,
    target_scratch_dir: Path | None,
) -> None:
    """Retrieve and filter partial alignments to the full configured database.

    Parameters
    ----------
    query_fasta : Path
        Complete original predicted peptide sequences.
    target : PreparedTarget
        MMseqs binary and source database prefix.
    accepted_hits : Path
        Compressed TSV of alignments passing the identity and coverage thresholds.
    scratch_dir : Path
        Local scratch for raw retrieval and the MMseqs work directory.
    threads : int
        Search workers.
    memory_limit : str
        Memory limit per native search split.
    target_scratch_dir : Path or None
        Copy the complete target here before searching, if configured.
    """
    with query_fasta.open() as handle:
        sequences = dict(SimpleFastaParser(handle))
    with tempfile.TemporaryDirectory(prefix="mmseqs-", dir=scratch_dir) as temporary:
        work = Path(temporary)
        raw = work / "raw.tsv"
        with (
            stage_target(target, target_scratch_dir) as local,
            (accepted_hits.parent / "mmseqs.log").open("w") as log,
        ):
            command = [
                str(local.mmseqs),
                "easy-search",
                str(query_fasta),
                str(local.database),
                str(raw),
                str(work / "tmp"),
                *search_parameters(threads, memory_limit),
            ]
            logger.info("Searching {} complete predictions against {}", len(sequences), target.database)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)  # noqa: S603
        with tempfile.TemporaryDirectory(dir=accepted_hits.parent) as staging:
            staged = Path(staging) / accepted_hits.name
            write_accepted_hits(raw, staged, sequences)
            staged.replace(accepted_hits)
