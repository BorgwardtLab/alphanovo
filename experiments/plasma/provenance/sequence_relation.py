"""Scan FASTAs with complete recorded peptide relations and uncapped bag orders.

Anchor-bag patterns are searched only when they hold a fixed stretch that can seed the
search (``is_searchable_pattern``), the rule ``extend_fasta`` uses. A peptide whose spectrum
fixes no residue keeps its exact, I/L-equivalent and mass-equivalent searches.
"""

import csv
import gc
import hashlib
import multiprocessing
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import ahocorasick
from Bio.SeqIO.FastaIO import SimpleFastaParser

from alphanovo.utils.anchor_bag_matcher import (
    PatternVariant,
    _compute_element_lengths,
    build_flat_proteome,
    expand_pattern_variants,
    find_anchor_positions,
    is_searchable_pattern,
    match_pattern,
    parse_pattern,
    select_seed,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence

RESIDUES_PER_CHUNK = 5_000_000


class _WorkerState:
    automaton = None
    patterns = ()


def resolved_bag_variants(evidence: PeptideMappingEvidence, pattern: str) -> tuple[PatternVariant, ...]:
    """Resolve the remaining expansion budget before combining peptide indexes.

    Parameters
    ----------
    evidence : PeptideMappingEvidence
        Raw patterns or complete coordinate-projected variants.
    pattern : str
        One pattern belonging to that peptide's evidence.

    Returns
    -------
    tuple[PatternVariant, ...]
        Final variants requiring no further mass expansion.
    """
    parsed = parse_pattern(pattern)
    if evidence.anchor_bag_representation == "raw":
        return tuple(expand_pattern_variants(pattern, parsed))
    if evidence.anchor_bag_representation == "projected_complete":
        return (PatternVariant(pattern, tuple(parsed), "original"),)
    raise ValueError(f"Unknown anchor-bag representation: {evidence.anchor_bag_representation}")


def resolved_bag_patterns(evidence: PeptideMappingEvidence) -> tuple[str, ...]:
    """Render final bag variants for matchers whose expansion must stay disabled.

    Parameters
    ----------
    evidence : PeptideMappingEvidence
        One peptide's representation-tagged evidence.

    Returns
    -------
    tuple[str, ...]
        Deduplicated final patterns, including ordered anchors and unordered bags.
    """
    patterns = set()
    for pattern in evidence.anchor_bags:
        for variant in resolved_bag_variants(evidence, pattern):
            patterns.add(
                "".join(
                    element if isinstance(element, str) else "[" + "".join(sorted(element.elements())) + "]"
                    for element in variant.elements
                )
            )
    return tuple(sorted(patterns))


def _prepare(evidence: dict[str, PeptideMappingEvidence]) -> tuple:
    strings, patterns = defaultdict(set), defaultdict(set)
    for peptide, item in evidence.items():
        strings[normalize_peptide_sequence(peptide)].add((peptide, "exact_il"))
        for variant in item.mass_equivalents:
            strings[normalize_peptide_sequence(variant)].add((peptide, "mass_equivalent"))
        for pattern in resolved_bag_patterns(item):
            patterns[pattern].add(peptide)
    automaton = ahocorasick.Automaton()
    for sequence, associations in strings.items():
        if not sequence:
            raise ValueError("Empty sequence relation")
        automaton.add_word(sequence, (len(sequence), tuple(sorted(associations))))
    if strings:
        automaton.make_automaton()
    prepared = []
    for pattern, peptides in sorted(patterns.items()):
        elements = parse_pattern(pattern)
        if not elements:
            raise ValueError("Empty anchor-bag relation")
        if is_searchable_pattern(pattern):
            prepared.append((pattern, tuple(sorted(peptides)), elements))
    return automaton if strings else None, tuple(prepared)


def _bag_hits(sequences: list[str], patterns: tuple) -> Iterator[tuple]:
    if not patterns:
        return
    lengths = [_compute_element_lengths(elements) for _, _, elements in patterns]
    flat = build_flat_proteome({str(i): sequence for i, sequence in enumerate(sequences)}, pad=max(map(sum, lengths)))
    seeds = {
        select_seed(elements, element_lengths)[1]
        for (_, _, elements), element_lengths in zip(patterns, lengths, strict=True)
    }
    positions = find_anchor_positions(sorted(seeds), flat)
    for pattern, peptides, elements in patterns:
        for match in match_pattern(elements, positions, flat):
            index = int(match.protein_id)
            assert 0 <= match.start < match.end <= len(sequences[index])
            for peptide in peptides:
                yield index, peptide, "anchor_bag", match.start, match.end, pattern


def iter_relation_matches(
    sequences: list[str], automaton: ahocorasick.Automaton | None, patterns: tuple
) -> Iterator[tuple[int, str, str, int, int, str]]:
    """Find every recorded peptide relation on the target sequences.

    Parameters
    ----------
    sequences : list[str]
        Uppercase target sequences in input order.
    automaton : ahocorasick.Automaton or None
        Prepared exact, I/L-equivalent and mass-equivalent strings.
    patterns : tuple
        Prepared symbolic anchor-bag patterns.

    Yields
    ------
    tuple[int, str, str, int, int, str]
        Target index, peptide, method, zero-based half-open span and bag pattern.
    """
    yield from _bag_hits(sequences, patterns)
    if automaton is None:
        return
    for index, sequence in enumerate(sequences):
        for end, (length, associations) in automaton.iter(normalize_peptide_sequence(sequence)):
            start, stop = end + 1 - length, end + 1
            for peptide, method in associations:
                resolved_method = method
                if method == "exact_il":
                    resolved_method = "exact" if sequence[start:stop] == peptide else "il_equivalent"
                yield index, peptide, resolved_method, start, stop, ""


def _scan(records: list) -> list[dict]:
    sequences = [record[2] for record in records]
    hits = set(iter_relation_matches(sequences, _WorkerState.automaton, _WorkerState.patterns))
    rows = []
    for index, peptide, method, start, stop, pattern in sorted(hits):
        source, header, sequence = records[index]
        accession, _, description = header.partition(" ")
        rows.append(
            {
                "peptide": peptide,
                "source_fasta": source,
                "accession": accession,
                "description": description,
                "sequence_id": hashlib.sha256(sequence.encode()).hexdigest(),
                "start": start,
                "stop": stop,
                "matched_sequence": sequence[start:stop],
                "method": method,
                "pattern": pattern,
            }
        )
    return rows


def _chunks(fastas: list[Path]) -> Iterator[list]:
    records, residues = [], 0
    for path in fastas:
        source = str(path.resolve())
        with path.open() as handle:
            for header, raw_sequence in SimpleFastaParser(handle):
                sequence = raw_sequence.upper()
                if not header or not sequence:
                    raise ValueError(f"Empty FASTA entry in {path}")
                records.append((source, header, sequence))
                residues += len(sequence)
                if residues >= RESIDUES_PER_CHUNK:
                    yield records
                    records, residues = [], 0
    if records:
        yield records


def scan_fastas(evidence: dict[str, PeptideMappingEvidence], fastas: list[Path], output: Path, workers: int) -> None:
    """Write all full-relation spans without enumerating bag permutations.

    Parameters
    ----------
    evidence : dict
        Validated, peptide-coordinate projected stage-one evidence.
    fastas : list[Path]
        Reference sequences, read without modification.
    output : Path
        New match TSV, with zero-based half-open spans and literal target spelling.
    workers : int
        Forked CPU workers; queued chunks are bounded by this count.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    fields = [
        "peptide",
        "source_fasta",
        "accession",
        "description",
        "sequence_id",
        "start",
        "stop",
        "matched_sequence",
        "method",
        "pattern",
    ]
    _WorkerState.automaton, _WorkerState.patterns = _prepare(evidence)
    try:
        with output.open("x") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            if not evidence:
                return
            chunks = iter(_chunks(fastas))
            if workers == 1:
                for chunk in chunks:
                    writer.writerows(_scan(chunk))
                return
            gc.collect()
            gc.freeze()
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
                while batch := list(islice(chunks, workers * 2)):
                    for rows in pool.map(_scan, batch, chunksize=1):
                        writer.writerows(rows)
    finally:
        _WorkerState.automaton, _WorkerState.patterns = None, ()
        gc.unfreeze()
