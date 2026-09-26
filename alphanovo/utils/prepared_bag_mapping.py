"""Reusable, read-only indices for the existing anchor-bag matcher."""

from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Self

import ahocorasick
import numpy as np

from alphanovo.utils.anchor_bag_matcher import (
    VERIFY_CHUNK_SIZE,
    PreparedPattern,
    _verify,
    build_flat_proteome,
    parse_pattern,
    prepare_pattern,
)
from alphanovo.utils.peptides import normalize_peptide_sequence


def _freeze(values: array | np.ndarray, columns: int = 1) -> np.ndarray:
    """Copy numeric storage into immutable bytes, not merely a write-disabled owner."""
    result = np.frombuffer(values.tobytes(), dtype=np.int64)
    return result if columns == 1 else result.reshape(-1, columns)


def _group_rows(groups: array, group_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return CSR offsets and a stable permutation for packed group numbers."""
    values = np.frombuffer(groups, dtype=np.int64)
    offsets = np.empty(group_count + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(values, minlength=group_count), out=offsets[1:])
    return _freeze(offsets), np.argsort(values, kind="stable")


def _pack_verifier(prepared: PreparedPattern) -> tuple[bytes, array, array, bytearray]:
    """Encode complete verifier identity, including empty-bag lengths, without object graphs."""
    residues = array("q", (value for step in prepared.residue_steps for value in step))
    bags = array("q")
    bag_bytes = bytearray()
    for offset, length, bag in prepared.bag_steps:
        begin = len(bag_bytes)
        bag_bytes.extend(bag)
        bags.extend((offset, length, begin, len(bag_bytes)))
    seed = prepared.seed_anchor
    header = array("q", (prepared.total_length, prepared.seed_offset, len(seed), len(residues), len(bags)))
    key = b"".join((header.tobytes(), seed.encode("ascii"), residues.tobytes(), bags.tobytes(), bag_bytes))
    return key, residues, bags, bag_bytes


@dataclass(frozen=True, slots=True)
class PreparedBagIndex:
    """Compile anchor-bag queries once for repeated, independent FASTA scans.

    Construct an index with :meth:`build`. Seed selection and verification use
    the existing anchor-bag matcher without mass-equivalence expansion. Aliases
    with identical compiled verification steps share those steps, but retain
    all their query IDs. Unsearchable queries still contribute to ``query_count``.

    Persistent verification tables are NumPy views of immutable bytes. The
    integer-valued Aho-Corasick automaton is compiled only during construction
    and never modified during scanning. Both can be inherited copy-on-write by
    forkserver workers without traversing a per-query Python object graph.

    Attributes
    ----------
    query_count : int
        Number of input queries, including unsearchable queries.
    memory_bytes : int
        Packed table payload plus the automaton's reported node/link storage.
        Excludes Python object headers, construction scratch space, and per-scan
        proteome buffers, seed occurrences, and verification temporaries.
    """

    query_count: int
    memory_bytes: int
    _automaton: ahocorasick.Automaton
    _seed_lengths: np.ndarray
    _seed_offsets: np.ndarray
    _seed_patterns: np.ndarray
    _patterns: np.ndarray
    _residue_steps: np.ndarray
    _bag_steps: np.ndarray
    _bag_residues: np.ndarray
    _query_offsets: np.ndarray
    _query_ids: np.ndarray
    _max_length: int

    @classmethod
    def build(
        cls,
        queries: Iterable[tuple[int, str]],
        *,
        normalizer: Callable[[str], str] = normalize_peptide_sequence,
    ) -> Self:
        """Compile queries into a reusable, read-only seed and verification index.

        Parameters
        ----------
        queries : Iterable[tuple[int, str]]
            Unique signed 64-bit query IDs paired with anchor-bag patterns.
            The iterable is consumed once. Distinct IDs are retained even when
            their patterns normalize identically.
        normalizer : Callable[[str], str], optional
            Applied by ``parse_pattern`` to anchors and bag residues. Use the
            same normalization convention when scanning a reference.

        Returns
        -------
        PreparedBagIndex
            Compiled index with no retained parsed patterns or mutable counters.

        Raises
        ------
        ValueError
            If a query contains invalid bracket syntax, as in ``parse_pattern``.
        """
        automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
        seed_ids: dict[str, int] = {}
        pattern_ids: dict[bytes, int] = {}
        seed_lengths = array("q")
        pattern_seeds = array("q")
        patterns = array("q")
        residue_steps = array("q")
        bag_steps = array("q")
        bag_residues = bytearray()
        query_patterns = array("q")
        query_ids = array("q")
        query_count = 0
        max_length = 0
        residue_counts = np.zeros(256, dtype=np.int64)

        for query_id, pattern in queries:
            query_count += 1
            prepared = prepare_pattern(parse_pattern(pattern, normalizer), residue_counts)
            if prepared is None:
                continue

            key, residues, bags, bag_bytes = _pack_verifier(prepared)
            seed = prepared.seed_anchor
            pattern_id = pattern_ids.get(key)
            if pattern_id is None:
                pattern_id = len(pattern_ids)
                pattern_ids[key] = pattern_id
                seed_id = seed_ids.get(seed)
                if seed_id is None:
                    seed_id = len(seed_ids)
                    seed_ids[seed] = seed_id
                    seed_lengths.append(len(seed))
                    automaton.add_word(seed, seed_id)
                pattern_seeds.append(seed_id)
                residue_begin = len(residue_steps) // 2
                bag_begin = len(bag_steps) // 4
                residue_steps.extend(residues)
                byte_begin = len(bag_residues)
                for offset, length, begin, end in np.frombuffer(bags, dtype=np.int64).reshape(-1, 4):
                    bag_steps.extend((offset, length, byte_begin + begin, byte_begin + end))
                bag_residues.extend(bag_bytes)
                patterns.extend(
                    (
                        prepared.total_length,
                        prepared.seed_offset,
                        residue_begin,
                        len(residue_steps) // 2,
                        bag_begin,
                        len(bag_steps) // 4,
                    ),
                )
                max_length = max(max_length, prepared.total_length)
            query_patterns.append(pattern_id)
            query_ids.append(query_id)

        if seed_ids:
            automaton.make_automaton()
        seed_offsets, seed_patterns = _group_rows(pattern_seeds, len(seed_ids))
        query_offsets, query_order = _group_rows(query_patterns, len(pattern_ids))
        tables = (
            _freeze(seed_lengths),
            seed_offsets,
            _freeze(seed_patterns),
            _freeze(patterns, 6),
            _freeze(residue_steps, 2),
            _freeze(bag_steps, 4),
            np.frombuffer(bytes(bag_residues), dtype=np.uint8),
            query_offsets,
            _freeze(np.frombuffer(query_ids, dtype=np.int64)[query_order]),
        )
        memory_bytes = sum(table.nbytes for table in tables) + automaton.get_stats()["total_size"]
        return cls(query_count, memory_bytes, automaton, *tables, max_length)

    def iter_hits(
        self,
        fasta: Mapping[str, str],
        *,
        normalizer: Callable[[str], str] = normalize_peptide_sequence,
    ) -> Iterator[tuple[int, str]]:
        """Yield each matching query ID and protein record ID once.

        Parameters
        ----------
        fasta : Mapping[str, str]
            Protein record IDs and sequences. Identical sequences under distinct
            record IDs remain distinct matches.
        normalizer : Callable[[str], str], optional
            Reference normalizer passed to ``build_flat_proteome``. This should
            follow the normalization convention used to build the index.

        Yields
        ------
        tuple[int, str]
            Query ID and matching record ID. Repeated occurrences in a record
            produce one hit per query; output order is unspecified.

        Notes
        -----
        Each call flattens the reference once and scans it once for compiled
        seeds. Only patterns with an observed seed receive local verification
        views. Matching delegates exact residue and bag checks to the existing
        verifier, in bounded candidate chunks. No reverse hit map is built and
        no index storage is mutated, including when an iterator is abandoned.
        """
        if self._seed_lengths.size == 0 or not fasta:
            return
        flat = build_flat_proteome(fasta, normalizer, pad=self._max_length)
        positions = self._seed_positions(flat.buffer)

        for seed_id, occurrences in positions.items():
            seed_positions = np.frombuffer(occurrences, dtype=np.int64)
            lo, hi = self._seed_offsets[seed_id : seed_id + 2]
            for pattern_id in self._seed_patterns[lo:hi]:
                total_length, seed_offset, residue_lo, residue_hi, bag_lo, bag_hi = self._patterns[pattern_id]
                residue_steps = [
                    (int(offset), int(residue)) for offset, residue in self._residue_steps[residue_lo:residue_hi]
                ]
                residue_steps.sort(key=lambda step: flat.residue_counts[step[1]])
                bag_steps = [
                    (int(offset), int(length), self._bag_residues[begin:end])
                    for offset, length, begin, end in self._bag_steps[bag_lo:bag_hi]
                ]
                # _verify consumes only the steps; the seed is already matched.
                prepared = PreparedPattern(int(total_length), "", int(seed_offset), residue_steps, bag_steps)
                query_lo, query_hi = self._query_offsets[pattern_id : pattern_id + 2]
                query_ids = self._query_ids[query_lo:query_hi]
                last_protein = -1
                for begin in range(0, seed_positions.size, VERIFY_CHUNK_SIZE):
                    starts = seed_positions[begin : begin + VERIFY_CHUNK_SIZE] - seed_offset
                    starts = starts[starts >= 0]
                    matches = _verify(prepared, starts, flat.buffer)
                    if matches.size == 0:
                        continue
                    proteins = np.searchsorted(flat.protein_starts, matches, side="right") - 1
                    # Seed occurrences and surviving starts are ordered, so one
                    # integer also deduplicates matches across candidate chunks.
                    for protein_index in np.unique(proteins):
                        if protein_index == last_protein:
                            continue
                        last_protein = int(protein_index)
                        record_id = flat.protein_ids[last_protein]
                        for query_id in query_ids:
                            yield int(query_id), record_id

    def _seed_positions(self, buffer: np.ndarray) -> dict[int, array]:
        # Decode directly, avoiding a second intermediate bytes copy.
        text = str(buffer, "ascii")
        positions: dict[int, array] = {}
        for end, seed_id in self._automaton.iter(text):
            occurrences = positions.get(seed_id)
            if occurrences is None:
                occurrences = array("q")
                positions[seed_id] = occurrences
            occurrences.append(end + 1 - int(self._seed_lengths[seed_id]))
        return positions
