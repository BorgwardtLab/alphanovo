"""alphanovo.utils.fasta_mapping

Utility functions to map short peptide sequences to proteins in a FASTA file.

The core functionality is provided by :pyfunc:`peptide_search`, which uses an
Aho-Corasick automaton to efficiently
search for all occurrences of *k*-mer peptide sequences across a set of protein
sequences in a FASTA file.

Example
-------
>>> import tempfile
>>> from pathlib import Path
>>> from alphanovo.utils.fasta_mapping import peptide_search
>>> with tempfile.TemporaryDirectory() as tmpdir:
...     fasta_path = Path(tmpdir) / "toy_proteome.fasta"
...     _ = fasta_path.write_text(">P1\\nACDEFGHIK\\n", encoding="utf-8")
...     peptides = ["ACD", "FGH", "XYZ"]
...     not_found, pep_to_prot, prot_to_pep = peptide_search(peptides, fasta_path)
...     sorted_not_found = sorted(not_found)
...     sorted_peptides = sorted(prot_to_pep["P1"])
>>> sorted_not_found
['XYZ']
>>> sorted_peptides
['ACD', 'FGH']

The function returns three collections:
1. ``not_found`` - peptides that were **not** observed in any protein.
2. ``pep_to_prot`` - mapping [peptide -> set of protein identifiers].
3. ``prot_to_pep`` - reverse mapping [protein identifier -> set of peptides].
"""

import gzip
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import ahocorasick
from loguru import logger

__all__ = [
    "parse_fasta",
    "peptide_search",
    "validate_fasta_format",
]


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
    >>> import tempfile
    >>> from pathlib import Path
    >>> with tempfile.TemporaryDirectory() as tmpdir:
    ...     # Valid FASTA
    ...     valid_path = Path(tmpdir) / "valid.fasta"
    ...     _ = valid_path.write_text(">P1\\nACDEF\\n", encoding="utf-8")
    ...     is_valid, msg = validate_fasta_format(valid_path)
    >>> is_valid
    True
    >>> "1 sequence" in msg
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
    fasta_path: str | Path,
    normalizer: Callable[[str], str] | None = None,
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

    fasta = parse_fasta(fasta_path)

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
