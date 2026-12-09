"""Build shuffled controls for an existing candidate set.

Every original prediction, at every score and beam, excludes its literal
sequence, mass-equivalent alternatives and complete ambiguity patterns from
the controls. Every bag pattern is checked by its residue composition and
resolved positions, including patterns without a usable anchor.
"""

import multiprocessing
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from alphanovo.cli import dda_search
from alphanovo.constants.search import CONTROL_TAG, DECOY_PREFIX
from alphanovo.entrapment.panels import build_shuffled_pairs, prediction_frames, unexplained_by_reference
from alphanovo.utils.anchor_bag_matcher import parse_pattern, whole_pattern_match
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.fasta_mapping import appended_accession
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence


def _composition(sequence: str) -> str:
    return "".join(sorted(sequence.replace("[", "").replace("]", "")))


def group_patterns(patterns: set[str], compositions: set[str]) -> dict[str, list[tuple[str, list[str | Counter]]]]:
    """Group the complete patterns of the given compositions by composition.

    A pattern only matches sequences with its own composition, so patterns of other compositions
    can never match and are not parsed.
    """
    kept = {}
    for original in patterns:
        pattern = normalize_peptide_sequence(original)
        composition = _composition(pattern)
        if composition in compositions:
            kept[pattern] = composition
    grouped = defaultdict(list)
    for pattern in sorted(kept):
        elements = parse_pattern(pattern)
        if not elements:
            raise ValueError("Empty prediction bag pattern cannot establish disjointness")
        grouped[kept[pattern]].append((pattern, elements))
    return dict(grouped)


def matching_patterns(sequences: set[str], patterns: dict) -> dict[str, str]:
    """Map each sequence that a grouped bag pattern spells, I/L-normalized, to its first such pattern."""
    matches = {}
    for sequence in sequences:
        normalized = normalize_peptide_sequence(sequence)
        for pattern, elements in patterns.get(_composition(normalized), ()):
            if whole_pattern_match(elements, normalized):
                matches[sequence] = pattern
                break
    return matches


def _file_universe(path: Path, target_lengths: set[int]) -> tuple[set[str], set[str]]:
    sequences: set[str] = set()
    patterns: set[str] = set()
    for frame in prediction_frames([path], [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_BAGS]):
        predicted = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
        sequences.update(predicted.dropna())
        bags = frame[PREDICTION_COLUMN_BAGS].astype("string").str.strip().str.upper()
        if ((bags.isna() | bags.eq("")) & predicted.str.len().isin(target_lengths)).any():
            raise ValueError("Missing prediction bags for a target length")
        literal = bags.loc[bags.notna() & bags.ne("") & ~bags.str.contains("[", regex=False)].map(
            normalize_peptide_sequence
        )
        patterns.update(literal[literal.ne(predicted.loc[literal.index])])
        bags = bags.dropna()
        patterns.update(bags[bags.str.contains("[", regex=False)].map(normalize_peptide_sequence))
    return sequences, patterns


def prediction_universe(predictions: list[Path], target_lengths: set[int], workers: int) -> tuple[set[str], set[str]]:
    """Read predictions at every score and beam, without the candidate selection filters.

    Controls are screened against every bag pattern and every literal alternative spelling, so a
    prediction of a target length without its bag would leave the screen incomplete and raises.

    Parameters
    ----------
    predictions : list of pathlib.Path
        Original prediction CSVs.
    target_lengths : set[int]
        Lengths of the targets whose shuffles are screened.
    workers : int
        Processes reading the CSVs, one file each at a time.

    Returns
    -------
    tuple
        Every proposed sequence and every proposed bag pattern.
    """
    sequences: set[str] = set()
    patterns: set[str] = set()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for file_sequences, file_patterns in pool.map(_file_universe, predictions, repeat(target_lengths)):
            sequences |= file_sequences
            patterns |= file_patterns
    return sequences, patterns


def shuffled_controls(  # noqa: PLR0913 - keyword-only screening options
    targets: list[str],
    universe: set[str],
    patterns: set[str],
    reference: dict[str, str],
    workers: int,
    *,
    fixed_n_terminal_targets: frozenset[str] = frozenset(),
    mass_equiv_chunk_size: int | None = None,
) -> tuple[list[tuple[str, str]], list[dict[str, object]], list[str]]:
    """Pair candidates with shuffles that no prediction proposed and the reference does not explain.

    Parameters
    ----------
    targets : list of str
        Literal candidates with distinct I/L-normalized identities.
    universe : set of str
        Every sequence proposed at any score and beam.
    patterns : set of str
        Every proposed bag pattern.
    reference : dict of str to str
        Reference proteins the controls are screened against.
    workers : int
        Processes scanning the reference.
    fixed_n_terminal_targets : frozenset of str
        Candidates whose shuffles also keep the N-terminal residue in place.
    mass_equiv_chunk_size : int or None
        Batching of the reference screen, as in :func:`unexplained_by_reference`.

    Returns
    -------
    tuple
        Sorted (candidate, control) pairs, one screening record per pass and the dropped candidates.
    """
    # Every control is a permutation of its candidate, so only patterns of candidate compositions can match one.
    ambiguity = group_patterns(patterns, {_composition(normalize_peptide_sequence(target)) for target in targets})

    def screen(candidates: list[tuple[str, str]]) -> set[str]:
        sequences = {sequence for _, sequence in candidates}
        return unexplained_by_reference(
            sequences - matching_patterns(sequences, ambiguity).keys(),
            reference,
            workers,
            mass_equiv_chunk_size=mass_equiv_chunk_size,
        )

    return build_shuffled_pairs(targets, universe, screen, fixed_n_terminal_targets=fixed_n_terminal_targets)


def write_interleaved_database(source_targets: Path, reference_decoys: Path, pairs: list, destination: Path) -> None:
    """Place each candidate beside its control, if it has one, followed by their search decoys.

    Parameters
    ----------
    source_targets : pathlib.Path
        Frozen candidate FASTA, preserving the original headers and order.
    reference_decoys : pathlib.Path
        Existing reference target/decoy FASTA, copied unchanged.
    pairs : list of tuple
        Candidate/control pairs; candidates without a control are written alone.
    destination : pathlib.Path
        New search database. Temporary appended FASTAs are written beside it and removed.
    """
    records = list(read_fasta_records(source_targets))
    controls = dict(pairs)
    appended = destination.with_name("appended.faa")
    with appended.open("x") as handle:
        for header, sequence in records:
            handle.write(f">{header}\n{sequence}\n")
            control = controls.get(normalize_peptide_sequence(sequence))
            if control is not None:
                handle.write(f">{appended_accession(f'{CONTROL_TAG}pooled_{sequence}')}\n{control}\n")
    decoys = destination.with_name("appended_target_decoy.faa")
    dda_search.prepare_target_decoys(appended, decoys)
    appended_records = dict(read_fasta_records(decoys))
    with destination.open("xb") as output, reference_decoys.open("rb") as reference:
        shutil.copyfileobj(reference, output, 8 * 1024 * 1024)
        output.write(b"\n")
        for header, sequence in records:
            control_header = appended_accession(f"{CONTROL_TAG}pooled_{sequence}")
            for accession in (header, control_header, f"{DECOY_PREFIX}{header}", f"{DECOY_PREFIX}{control_header}"):
                if accession in appended_records:
                    output.write(f">{accession}\n{appended_records[accession]}\n".encode())
    appended.unlink()
    decoys.unlink()
