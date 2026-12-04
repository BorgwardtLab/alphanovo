"""Build shuffled controls for an existing candidate set.

Every original prediction, at every score and beam, excludes its literal
sequence, mass-equivalent alternatives and complete ambiguity patterns from
the controls. Every bag pattern is checked by its residue composition and
resolved positions, including patterns without a usable anchor.
"""

import shutil
from collections import Counter, defaultdict
from pathlib import Path

from alphanovo.cli import dda_search
from alphanovo.cli.extend_fasta import appended_accession
from alphanovo.constants.search import DECOY_PREFIX
from alphanovo.entrapment.panels import build_shuffled_pairs, prediction_frames, unexplained_by_reference
from alphanovo.utils.anchor_bag_matcher import parse_pattern, whole_pattern_match
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence


def group_patterns(patterns: set[str]) -> dict[str, list[tuple[str, list[str | Counter]]]]:
    """Group complete patterns by composition, which every matching sequence must share."""
    grouped = defaultdict(list)
    for original in sorted(patterns):
        pattern = normalize_peptide_sequence(original)
        elements = parse_pattern(pattern)
        if not elements:
            raise ValueError("Empty prediction bag pattern cannot establish disjointness")
        sequence = pattern.replace("[", "").replace("]", "")
        grouped["".join(sorted(sequence))].append((pattern, elements))
    return dict(grouped)


def matching_patterns(sequences: set[str], patterns: dict) -> dict[str, str]:
    """Map each sequence that a grouped bag pattern spells, I/L-normalized, to its first such pattern."""
    matches = {}
    for sequence in sequences:
        normalized = normalize_peptide_sequence(sequence)
        for pattern, elements in patterns.get("".join(sorted(normalized)), ()):
            if whole_pattern_match(elements, normalized):
                matches[sequence] = pattern
                break
    return matches


def prediction_universe(
    predictions: list[Path], *, required_bag_lengths: set[int] | None = None
) -> tuple[set[str], set[str]]:
    """Read predictions at every score and beam, without the candidate selection filters.

    Parameters
    ----------
    predictions : list of pathlib.Path
        Original prediction CSVs.
    required_bag_lengths : set[int] or None
        For these peptide lengths, require bag evidence on every predicted sequence.

    Returns
    -------
    tuple
        Every proposed sequence and every proposed bag pattern.
    """
    sequences: set[str] = set()
    patterns: set[str] = set()
    columns = [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_BAGS]
    for frame in prediction_frames(predictions, columns):
        predicted = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
        sequences.update(predicted.dropna())
        bags = frame[PREDICTION_COLUMN_BAGS].astype("string").str.strip().str.upper()
        if required_bag_lengths is not None:
            if ((bags.isna() | bags.eq("")) & predicted.str.len().isin(required_bag_lengths)).any():
                raise ValueError("Missing prediction bags for a target length")
            # Literal alternatives also constrain plasma shuffles when their spelling differs.
            literal = bags.loc[bags.notna() & bags.ne("") & ~bags.str.contains("[", regex=False)].map(
                normalize_peptide_sequence
            )
            patterns.update(literal[literal.ne(predicted.loc[literal.index])])
        bags = bags.dropna()
        patterns.update(bags[bags.str.contains("[", regex=False)].map(normalize_peptide_sequence))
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
    mass_equiv_batch_workers: int = 1,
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
    mass_equiv_chunk_size, mass_equiv_batch_workers
        Batching of the reference screen, as in :func:`unexplained_by_reference`.

    Returns
    -------
    tuple
        Sorted (candidate, control) pairs, one screening record per pass and the dropped candidates.
    """
    ambiguity = group_patterns(patterns)

    def screen(candidates: list[tuple[str, str]]) -> set[str]:
        sequences = {sequence for _, sequence in candidates}
        return unexplained_by_reference(
            sequences - matching_patterns(sequences, ambiguity).keys(),
            reference,
            workers,
            mass_equiv_chunk_size=mass_equiv_chunk_size,
            mass_equiv_batch_workers=mass_equiv_batch_workers,
        )

    return build_shuffled_pairs(targets, universe, screen, fixed_n_terminal_targets=fixed_n_terminal_targets)


def write_interleaved_database(source_targets: Path, reference_decoys: Path, pairs: list, destination: Path) -> None:
    """Place each candidate beside its control, followed by their search decoys.

    Parameters
    ----------
    source_targets : pathlib.Path
        Frozen candidate FASTA, preserving the original headers and order.
    reference_decoys : pathlib.Path
        Existing reference target/decoy FASTA, copied unchanged.
    pairs : list of tuple
        Complete candidate/control pairing.
    destination : pathlib.Path
        New search database. Temporary appended FASTAs are written beside it.
    """
    records = list(read_fasta_records(source_targets))
    controls = dict(pairs)
    appended = destination.with_name("appended.faa")
    with appended.open("x") as handle:
        for header, sequence in records:
            control = controls[normalize_peptide_sequence(sequence)]
            handle.write(f">{header}\n{sequence}\n>{appended_accession(f'entrap_pooled_{sequence}')}\n{control}\n")
    decoys = destination.with_name("appended_target_decoy.faa")
    dda_search.prepare_target_decoys(appended, decoys)
    appended_records = dict(read_fasta_records(decoys))
    with destination.open("xb") as output, reference_decoys.open("rb") as reference:
        shutil.copyfileobj(reference, output, 8 * 1024 * 1024)
        output.write(b"\n")
        for header, sequence in records:
            control_header = appended_accession(f"entrap_pooled_{sequence}")
            for accession in (header, control_header, f"{DECOY_PREFIX}{header}", f"{DECOY_PREFIX}{control_header}"):
                if accession in appended_records:
                    output.write(f">{accession}\n{appended_records[accession]}\n".encode())
