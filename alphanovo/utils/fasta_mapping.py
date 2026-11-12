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

import gzip
import multiprocessing
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import ahocorasick
import numpy as np
from loguru import logger

__all__ = [
    "matched_peptides",
    "parse_fasta",
    "peptide_search",
    "scan_protein_slices",
    "validate_fasta_format",
]

_WORKER_SCAN: tuple = ()


def _identity(value: str) -> str:
    return value


def _open_fasta(fasta_path: Path):  # noqa: ANN202
    """Return appropriate open function for fasta file (handles .gz)."""
    if str(fasta_path).lower().endswith(".gz"):
        return gzip.open(fasta_path, "rt", encoding="utf-8")
    return open(fasta_path, encoding="utf-8")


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
    with _open_fasta(Path(fasta_path)) as handle:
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
    current_id: str | None = None
    current_seq: list[str] = []

    if str(fasta_path).lower().endswith(".gz"):
        open_fn = gzip.open
    else:
        open_fn = open

    with open_fn(fasta_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()  # noqa: PLW2901
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq)
                current_id = line[1:].split(maxsplit=1)[0]
                if current_id in sequences:
                    logger.warning(f"Duplicate protein ID found: {current_id}")
                current_seq = []
            else:
                current_seq.append(line)
        if current_id is not None:
            sequences[current_id] = "".join(current_seq)

    return sequences


def peptide_search(
    peptide_list: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] | None = None,
) -> tuple[set[str], dict[str, set[str]], dict[str, set[str]]]:
    """Search *k*-mer peptides in a FASTA and build mapping tables.

    The search is performed with an Aho-Corasick automaton, which allows for
    simultaneous matching of many peptide patterns in linear time with respect
    to the total length of protein sequences.

    Parameters
    ----------
    peptide_list : Iterable[str]
        Collection (any iterable) of peptide strings to be searched for.
    fasta : dict[str, str]
        Dict mapping protein IDs to sequences (from parse_fasta).
    normalizer : Callable[[str], str] | None, optional
        Function applied to both peptide strings and protein sequences prior to
        matching (e.g., to perform case folding or I/L collapsing). When ``None``,
        strings are matched as-is.

    Returns
    -------
    tuple[set[str], dict[str, set[str]], dict[str, set[str]]]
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

    peptide_to_proteins: dict[str, set[str]] = defaultdict(set)
    protein_to_peptides: dict[str, set[str]] = defaultdict(set)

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


def _accepting_scan(
    automaton: ahocorasick.Automaton,
    normalizer: Callable[[str], str],
    groups: list[list[str]],
    accept: Callable[[str, str], bool],
) -> Callable[[list[str]], np.ndarray]:
    first = np.cumsum([0, *map(len, groups)])
    widths = [len(group[0]) for group in groups]

    def scan(sequences: list[str]) -> np.ndarray:
        found: set[int] = set()
        for sequence in sequences:
            for end, index in automaton.iter(normalizer(sequence)):
                segment = sequence[end + 1 - widths[index] : end + 1]
                found.update(
                    first[index] + member for member, peptide in enumerate(groups[index]) if accept(peptide, segment)
                )
        return np.fromiter(found, dtype=np.int64, count=len(found))

    return scan


def matched_peptides(
    peptides: Iterable[str],
    fasta: dict[str, str],
    normalizer: Callable[[str], str] = _identity,
    workers: int = 1,
    accept: Callable[[str, str], bool] | None = None,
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
    accept : Callable[[str, str], bool] | None, optional
        Called with an input peptide and the protein segment its normalized form
        occurs at. The peptide then counts only when some occurrence is accepted.
        The normalizer must keep every residue at its position.

    Returns
    -------
    set[str]
        Input peptides whose normalized form occurs in at least one protein.

    Example
    -------
    >>> from alphanovo.utils.fasta_mapping import matched_peptides
    >>> sorted(matched_peptides(["ACD", "XYZ", "LKM"], {"P1": "ACDIKM"}, str.upper, workers=2))
    ['ACD']
    >>> sorted(matched_peptides(["acd", "ikm"], {"P1": "ACDIKM"}, str.upper, accept=lambda _, segment: "K" in segment))
    ['ikm']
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

    groups = [normalized_to_original[key] for key in keys]
    scan = matched_indices if accept is None else _accepting_scan(automaton, normalizer, groups, accept)
    parts = scan_protein_slices(scan, list(fasta.values()), workers)
    found = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    if accept is None:
        return {peptide for index in found for peptide in groups[index]}
    originals = [peptide for group in groups for peptide in group]
    return {originals[index] for index in found}
