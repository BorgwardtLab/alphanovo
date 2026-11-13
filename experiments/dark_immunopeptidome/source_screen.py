"""Match noncanonical MPNST peptides to sources outside the searched reference.

The sources are named protein sets with their own substitution depth: the bovine proteome
(serum in the culture medium), the expression constructs of the cell lines (selection markers,
Cas9, firefly luciferase and viral proteins), and the UHGP-100 proteins of the bacterial genera
found as reagent contaminants. A peptide matches a source when an I/L-collapsed spelling within
that depth of mass-equivalent substitutions occurs in one of its proteins; each source keeps the
earliest depth. Matched peptides leave the noncanonical population of Figure 6.
"""

from pathlib import Path

import pandas as pd
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from alphanovo.utils.fasta_mapping import parse_fasta
from experiments.dark_immunopeptidome import mpnst_dia


def genus_proteins(catalogue: Path, metadata: Path, genera: list[str]) -> dict[str, str]:
    """UHGP proteins of the genomes whose GTDB lineage names one of ``genera``.

    Parameters
    ----------
    catalogue : Path
        UHGP protein FASTA with ``<genome>_<protein number>`` identifiers.
    metadata : Path
        UHGP genome table with ``Genome`` and ``Lineage`` columns.
    genera : list of str
        GTDB genus names, without the ``g__`` prefix.

    Returns
    -------
    dict of str to str
        Protein identifiers mapped to sequences.
    """
    lineages = pd.read_csv(metadata, sep="\t", usecols=["Genome", "Lineage"])
    genus = lineages["Lineage"].str.extract(r"g__([^;]+)", expand=False)
    genomes = set(lineages.loc[genus.isin(genera), "Genome"])
    with catalogue.open() as handle:
        proteins = {
            title.split()[0]: sequence
            for title, sequence in SimpleFastaParser(handle)
            if title.split("_", 1)[0] in genomes
        }
    logger.info("{} proteins from {} genomes of {}", len(proteins), len(genomes), genera)
    return proteins


def source_matches(peptides: set[str], sources: dict[str, tuple[dict[str, str], int]]) -> pd.DataFrame:
    """Earliest-depth matches of the peptides to each source.

    Parameters
    ----------
    peptides : set of str
        I/L-normalised peptides.
    sources : dict of str to tuple
        Source name mapped to its proteins and the deepest substitution count searched.

    Returns
    -------
    pd.DataFrame
        One row per matched peptide and source: ``peptide``, ``source``, ``spelling``,
        ``substitutions`` and the ``proteins`` containing the spelling.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.source_screen import source_matches
    >>> sources = {"bovine": ({"B1": "MKAAGGLLK"}, 2), "construct": ({"C1": "PEPTIDE"}, 0)}
    >>> matches = source_matches({"AANIIK", "PEPTIDE", "WWW"}, sources)
    >>> matches[["peptide", "source", "substitutions"]].values.tolist()
    [['AANIIK', 'bovine', 1], ['PEPTIDE', 'construct', 0]]
    """
    frames = [
        mpnst_dia.earliest_matches(peptides, proteins, depth).assign(source=name)
        for name, (proteins, depth) in sources.items()
    ]
    columns = ["peptide", "source", "spelling", "substitutions", "proteins"]
    return pd.concat(frames, ignore_index=True)[columns]


def read_sources(fastas: dict[str, list[Path]], depth: int) -> dict[str, tuple[dict[str, str], int]]:
    """Proteins of each named source FASTA set, searched to ``depth`` substitutions."""
    return {
        name: ({identifier: sequence for path in paths for identifier, sequence in parse_fasta(path).items()}, depth)
        for name, paths in fastas.items()
    }
