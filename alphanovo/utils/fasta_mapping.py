"""alphanovo.utils.fasta_mapping

Utility functions to map short peptide sequences to proteins in a FASTA file.

The core functionality is provided by :pyfunc:`peptide_search`, which uses an
Aho-Corasick automaton to efficiently
search for all occurrences of *k*-mer peptide sequences across a set of protein
sequences in a FASTA file.

Typical usage example
---------------------
>>> peptides = {"ABCDEFGHI", "PQRSTUVWX"}
>>> not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, "proteome.fasta", peptide_length=9)

The function returns three collections:
1. ``not_found`` - peptides that were **not** observed in any protein.
2. ``pep_to_prot`` - mapping [peptide -> set of protein identifiers].
3. ``prot_to_pep`` - reverse mapping [protein identifier -> set of peptides].
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import ahocorasick

__all__ = [
    "parse_fasta",
    "peptide_search",
]


def parse_fasta(fasta_path: str | Path) -> dict[str, str]:
    """Parse a FASTA file into a dictionary mapping identifiers to sequences.

    Parameters
    ----------
    fasta_path : str | pathlib.Path
        Path to the FASTA file on disk. Both uncompressed and gzip-compressed
        (``*.gz``) files are supported transparently.

    Returns
    -------
    dict[str, str]
        Mapping from protein identifier (the *first* whitespace-delimited token
        after the leading ``>``) to the concatenated amino-acid sequence.
    """

    sequences: dict[str, str] = {}
    current_id: str | None = None
    current_seq: list[str] = []

    open_fn = (lambda p, mode: __import__("gzip").open(p, mode)) if str(fasta_path).endswith(".gz") else open  # type: ignore[arg-type]

    with open_fn(fasta_path, "rt", encoding="utf-8") as handle:  # type: ignore[arg-type]
        for line in handle:
            line = line.strip()  # noqa: PLW2901
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq)
                current_id = line[1:].split(maxsplit=1)[0]
                current_seq = []
            else:
                current_seq.append(line)
        if current_id is not None:
            sequences[current_id] = "".join(current_seq)

    return sequences


def peptide_search(
    peptide_list: Iterable[str],
    fasta_path: str | Path,
    peptide_length: int = 9,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Search *k*-mer peptides in a FASTA file and build mapping tables.

    The search is performed with an Aho-Corasick automaton, which allows for
    simultaneous matching of many peptide patterns in linear time with respect
    to the total length of protein sequences.

    Parameters
    ----------
    peptide_list : Iterable[str]
        Collection (any iterable) of peptide strings to be searched for.
    fasta_path : str | pathlib.Path
        Path to the FASTA file containing protein sequences.
    peptide_length : int, default=9
        Only peptides of exactly this length are considered. This behaviour can
        be changed by passing a different value.

    Returns
    -------
    tuple[set[str], dict[str, set[str]], dict[str, set[str]]]
        * ``not_found`` - peptides from *peptide_list* that are absent from every protein sequence.
        * ``peptide_to_proteins`` - mapping from peptide to the set of protein IDs where it occurs.
        * ``protein_to_peptides`` - reverse mapping from protein ID to the set of peptides found within that protein.
    """

    fasta = parse_fasta(fasta_path)

    peptides: set[str] = {p for p in peptide_list if isinstance(p, str) and len(p) == peptide_length}

    automaton: ahocorasick.Automaton[str, str] = ahocorasick.Automaton()
    for pep in peptides:
        automaton.add_word(pep, pep)
    automaton.make_automaton()

    peptide_to_proteins: dict[str, set[str]] = defaultdict(set)
    protein_to_peptides: dict[str, set[str]] = defaultdict(set)

    for prot_id, seq in fasta.items():
        for _, pep in automaton.iter(seq):
            peptide_to_proteins[pep].add(prot_id)
            protein_to_peptides[prot_id].add(pep)

    not_found: set[str] = peptides - peptide_to_proteins.keys()

    return not_found, peptide_to_proteins, protein_to_peptides
