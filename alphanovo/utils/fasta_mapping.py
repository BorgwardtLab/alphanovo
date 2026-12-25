"""alphanovo.utils.fasta_mapping

Utility functions to map short peptide sequences to proteins in a FASTA file.

The core functionality is provided by :pyfunc:`peptide_search`, which uses an
Aho-Corasick automaton to efficiently
search for all occurrences of *k*-mer peptide sequences across a set of protein
sequences in a FASTA file.

Example
-------
>>> from pyprojroot import here
>>> from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search
>>> fasta = parse_fasta(here() / "tests/test_data/toy_proteome.fasta")
>>> not_found, pep_to_prot, prot_to_pep = peptide_search(["ACD", "FGH", "XYZ"], fasta)
>>> sorted(not_found)
['XYZ']
>>> sorted(prot_to_pep["TOY_PROT_ALPHA"])
['ACD', 'FGH']

The function returns three collections:
1. ``not_found`` - peptides that were **not** observed in any protein.
2. ``pep_to_prot`` - mapping [peptide -> set of protein identifiers].
3. ``prot_to_pep`` - reverse mapping [protein identifier -> set of peptides].
"""

import multiprocessing
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import ahocorasick
import numpy as np
from loguru import logger

from alphanovo.constants.search import APPENDED_PREFIX
from alphanovo.utils.io import open_fasta, read_fasta_records

__all__ = [
    "appended_accession",
    "appended_records",
    "load_reference_fasta",
    "matched_peptides",
    "parse_fasta",
    "peptide_search",
    "read_reference_records",
    "scan_protein_slices",
    "validate_fasta_format",
]

_WORKER_SCAN: tuple = ()


def _identity(value: str) -> str:
    return value


def _validate_fasta_lines(handle) -> tuple[bool, str]:  # noqa: ANN001
    """Validate FASTA content from file handle."""
    first_content_line = None
    sequence_count = 0
    current_has_sequence = False

    for line in handle:
        stripped = line.strip()
        if not stripped:
            continue

        if first_content_line is None:
            first_content_line = stripped
            if not stripped.startswith(">"):
                return False, f"Invalid FASTA: first non-empty line must start with '>', got: {stripped[:50]}"
            sequence_count = 1
        elif stripped.startswith(">"):
            if not current_has_sequence:
                return False, "Invalid FASTA: header found with no sequence"
            sequence_count += 1
            current_has_sequence = False
        else:
            current_has_sequence = True

    if first_content_line is None:
        return False, "Invalid FASTA: file is empty or contains only whitespace"
    if not current_has_sequence:
        return False, "Invalid FASTA: file ends with header but no sequence"

    return True, f"Valid FASTA with {sequence_count} sequence(s)"


def validate_fasta_format(fasta_path: str | Path) -> tuple[bool, str]:
    """Validate that a file is in valid FASTA format.

    Performs basic validation to ensure the file can be parsed as FASTA:
    - File must not be empty
    - First non-empty line must be a header (start with '>')
    - At least one sequence entry must be present

    Parameters
    ----------
    fasta_path : str | pathlib.Path
        Path to the FASTA file to validate.

    Returns
    -------
    tuple[bool, str]
        (is_valid, message) - True with success message if valid,
        False with error description if invalid.

    Examples
    --------
    >>> from pyprojroot import here
    >>> is_valid, msg = validate_fasta_format(here() / "tests/test_data/toy_proteome.fasta")
    >>> is_valid
    True
    >>> "3 sequence" in msg
    True
    """
    with open_fasta(Path(fasta_path)) as handle:
        return _validate_fasta_lines(handle)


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
    for header, sequence in read_fasta_records(fasta_path):
        identifier = header.split(maxsplit=1)[0]
        if identifier in sequences:
            logger.warning(f"Duplicate protein ID found: {identifier}")
        sequences[identifier] = sequence
    return sequences


def peptide_search[ProteinId: Hashable](
    peptide_list: Iterable[str],
    fasta: dict[ProteinId, str],
    normalizer: Callable[[str], str] | None = None,
) -> tuple[set[str], dict[str, set[ProteinId]], dict[ProteinId, set[str]]]:
    """Search *k*-mer peptides in a FASTA and build mapping tables.

    The search is performed with an Aho-Corasick automaton, which allows for
    simultaneous matching of many peptide patterns in linear time with respect
    to the total length of protein sequences.

    Parameters
    ----------
    peptide_list : Iterable[str]
        Collection (any iterable) of peptide strings to be searched for.
    fasta : dict[ProteinId, str]
        Protein IDs mapped to sequences. A key can include both the source path and full FASTA header.
    normalizer : Callable[[str], str] | None, optional
        Function applied to both peptide strings and protein sequences prior to
        matching (e.g., to perform case folding or I/L collapsing). When ``None``,
        strings are matched as-is.

    Returns
    -------
    tuple[set[str], dict[str, set[ProteinId]], dict[ProteinId, set[str]]]
        * ``not_found`` - peptides from *peptide_list* that are absent from every protein sequence.
        * ``peptide_to_proteins`` - mapping from peptide to the set of protein IDs where it occurs.
        * ``protein_to_peptides`` - reverse mapping from protein ID to the set of peptides found within that protein.
    """

    if normalizer is None:
        normalizer = _identity

    normalized_to_original: dict[str, set[str]] = defaultdict(set)
    original_peptides: set[str] = set()
    for index, pep in enumerate(peptide_list):
        if not isinstance(pep, str):
            msg = f"peptide_list must contain only str values; received {type(pep).__name__} at position {index}"
            raise TypeError(msg)
        original_peptides.add(pep)
        normalized_to_original[normalizer(pep)].add(pep)

    if not original_peptides:
        logger.warning("No peptides provided")
        return set(), {}, {}

    automaton = ahocorasick.Automaton()
    for pep in normalized_to_original:
        automaton.add_word(pep, pep)
    automaton.make_automaton()

    peptide_to_proteins: dict[str, set[ProteinId]] = defaultdict(set)
    protein_to_peptides: dict[ProteinId, set[str]] = defaultdict(set)

    for prot_id, seq in fasta.items():
        normalized_seq = normalizer(seq)
        for _end_index, normalized_peptide in automaton.iter(normalized_seq):
            for original in normalized_to_original[normalized_peptide]:
                peptide_to_proteins[original].add(prot_id)
                protein_to_peptides[prot_id].add(original)

    not_found: set[str] = original_peptides - set(peptide_to_proteins.keys())

    return not_found, peptide_to_proteins, protein_to_peptides


def _keep_worker_scan(scan: Callable[[list], object], proteins: list) -> None:
    global _WORKER_SCAN  # noqa: PLW0603
    _WORKER_SCAN = (scan, proteins)


def _scan_slice(bounds: tuple[int, int]) -> object:
    scan, proteins = _WORKER_SCAN
    start, stop = bounds
    return scan(proteins[start:stop])


def scan_protein_slices(scan: Callable[[list], object], proteins: list, workers: int) -> list:
    """Apply a scan to disjoint slices of a protein reference in forked processes.

    Forked workers inherit ``scan`` and ``proteins`` from the parent through the
    pool initializer instead of receiving pickled copies, so ``scan`` can be a
    closure over large read-only state such as an Aho-Corasick automaton. With more than one worker the
    reference is cut into four slices per worker to balance uneven slices.
    A worker killed by the operating system raises ``BrokenProcessPool``.

    Parameters
    ----------
    scan : Callable[[list], object]
        Function applied to each slice of ``proteins``.
    proteins : list
        Protein sequences or (ID, sequence) pairs.
    workers : int
        Processes scanning slices; one scans the whole list in this process.

    Returns
    -------
    list
        One result per slice, in slice order.

    Example
    -------
    >>> from alphanovo.utils.fasta_mapping import scan_protein_slices
    >>> scan_protein_slices(len, ["MPEPTIDEK", "ACDIKM", "GGG"], workers=1)
    [3]
    >>> sum(scan_protein_slices(sum, list(range(10)), workers=2))
    45
    """
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}")
    if workers == 1:
        return [scan(proteins)]
    edges = np.linspace(0, len(proteins), workers * 4 + 1, dtype=np.int64)
    bounds = [(int(start), int(stop)) for start, stop in pairwise(edges) if stop > start]
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=_keep_worker_scan,
        initargs=(scan, proteins),
    ) as pool:
        return list(pool.map(_scan_slice, bounds))


def matched_peptides(
    peptides: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = _identity,
    workers: int = 1,
) -> set[str]:
    """Return the peptides that occur in any protein sequence.

    Answers the membership question of :func:`peptide_search` without building
    protein mappings, and splits the reference scan across forked processes that
    share one automaton.

    Parameters
    ----------
    peptides : Iterable[str]
        Peptide strings to search for.
    fasta : dict[str, str]
        Protein IDs mapped to sequences.
    normalizer : Callable[[str], str], optional
        Applied to peptides and protein sequences before matching.
    workers : int, optional
        Processes scanning disjoint slices of the reference.

    Returns
    -------
    set[str]
        Input peptides whose normalized form occurs in at least one protein.

    Example
    -------
    >>> from alphanovo.utils.fasta_mapping import matched_peptides
    >>> sorted(matched_peptides(["ACD", "XYZ", "LKM"], {"P1": "ACDIKM"}, str.upper, workers=2))
    ['ACD']
    """
    normalized_to_original: dict[str, list[str]] = defaultdict(list)
    for peptide in dict.fromkeys(peptides):
        normalized_to_original[normalizer(peptide)].append(peptide)
    if not normalized_to_original:
        return set()

    keys = list(normalized_to_original)
    automaton = ahocorasick.Automaton()
    for index, key in enumerate(keys):
        automaton.add_word(key, index)
    automaton.make_automaton()

    def matched_indices(sequences: list[str]) -> np.ndarray:
        found = {index for sequence in sequences for _end, index in automaton.iter(normalizer(sequence))}
        return np.fromiter(found, dtype=np.int64, count=len(found))

    parts = scan_protein_slices(matched_indices, list(fasta.values()), workers)
    matched = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    return {peptide for index in matched for peptide in normalized_to_original[keys[index]]}


def appended_accession(tag: str) -> str:
    """Name an appended FASTA entry with its tag as both identifier and entry name.

    Parameters
    ----------
    tag : str
        Unique identifier of the appended entry.

    Returns
    -------
    str
        Accession ``a|{tag}|{tag}``.

    Example
    -------
    >>> from alphanovo.utils.fasta_mapping import appended_accession
    >>> appended_accession("alphanovo_1")
    'a|alphanovo_1|alphanovo_1'
    """
    return f"{APPENDED_PREFIX}{tag}|{tag}"


def appended_records(sequences: Iterable[str], tag: str) -> list[tuple[str, str]]:
    """Name sequences as appended FASTA records numbered from one in order.

    Parameters
    ----------
    sequences : Iterable[str]
        Sequences to append.
    tag : str
        Shared tag of the records, numbered ``{tag}_1``, ``{tag}_2``, ...

    Returns
    -------
    list of tuple of (str, str)
        Header from :func:`appended_accession` and sequence of each record.

    Example
    -------
    >>> from alphanovo.utils.fasta_mapping import appended_records
    >>> appended_records(["PEPTIDEK", "KEDITPEP"], "entrap")
    [('a|entrap_1|entrap_1', 'PEPTIDEK'), ('a|entrap_2|entrap_2', 'KEDITPEP')]
    """
    return [(appended_accession(f"{tag}_{index}"), sequence) for index, sequence in enumerate(sequences, start=1)]


def read_reference_records(input_fasta_paths: list[Path]) -> Iterator[tuple[Path, str, str, str]]:
    """Read validated reference proteins without discarding source files or annotations.

    Parameters
    ----------
    input_fasta_paths : list of Path
        Plain or gzip-compressed reference FASTAs.

    Yields
    ------
    tuple of Path, str, str, str
        FASTA path, protein identifier, full header and sequence.
    """
    if not input_fasta_paths:
        raise ValueError("At least one reference FASTA is required.")

    reference: dict[str, str] = {}
    for path in input_fasta_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Reference FASTA not found: {path}")
        is_valid, message = validate_fasta_format(path)
        if not is_valid:
            raise ValueError(f"Reference FASTA validation failed for {path}: {message}")
        for header, sequence in read_fasta_records(path):
            protein_id = header.split(maxsplit=1)[0]
            if protein_id in reference and reference[protein_id] != sequence:
                raise ValueError(f"Conflicting sequences for protein ID {protein_id!r} in {path}")
            reference[protein_id] = sequence
            yield path, protein_id, header, sequence


def load_reference_fasta(input_fasta_paths: list[Path]) -> dict[str, str]:
    """Load validated reference proteins, rejecting conflicting accessions.

    Parameters
    ----------
    input_fasta_paths : list of Path
        Plain or gzip-compressed reference FASTAs.

    Returns
    -------
    dict of str to str
        Protein accessions and sequences from every supplied reference.
    """
    return {identifier: sequence for _, identifier, _, sequence in read_reference_records(input_fasta_paths)}
