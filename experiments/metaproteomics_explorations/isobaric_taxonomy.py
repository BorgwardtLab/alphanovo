"""All-hit NCBI attribution under the existing depth-two isobaric matching rules.

UniRef100's ``TaxID`` describes the cluster, not its representative organism. No
organism name, UHGP identifier, or precursor-only mass match supplies taxonomy.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import ahocorasick
import pandas as pd
from loguru import logger

from alphanovo.utils.mass_equivalent import build_swap_table
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.dda_verification import _depth2_patterns

RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
_TAXID_TOKEN = re.compile(r"(?<!\S)TaxID=(\S*)")
_LINEAGE_CACHE_SIZE = 65_536


class ReferenceFiles(NamedTuple):
    """Complete protein FASTAs and one consistent NCBI taxonomy snapshot."""

    uniref_fasta: Path
    uhgp_fasta: Path
    nodes: Path
    names: Path


@dataclass
class _Matches:
    taxids: list[int]
    uniref_depths: list[int | None]
    uhgp_depths: list[int | None]
    incomplete: list[bool]
    uniref_hits: list[bool]
    uhgp_hits: list[bool]

    def merge_taxid(
        self,
        index: int,
        taxid: int,
        lineage: Callable[[int], tuple[int, ...] | None],
        *,
        incomplete: bool,
    ) -> None:
        if incomplete:
            self.incomplete[index] = True
            self.taxids[index] = 0
        if self.incomplete[index] or taxid == 0 or self.taxids[index] == taxid:
            return
        hit_path = lineage(taxid)
        if hit_path is None:
            self.incomplete[index] = True
            self.taxids[index] = 0
        elif self.taxids[index] == 0:
            self.taxids[index] = taxid
        else:
            current_path = lineage(self.taxids[index])
            assert current_path is not None
            self.taxids[index] = _common_ancestor(current_path, hit_path)


@dataclass
class _Taxonomy:
    parent: dict[int, int]
    rank: dict[int, str]
    name: dict[int, str]

    def lineage(self, taxid: int) -> tuple[int, ...] | None:
        """Root-first path, or unknown if ancestry or a requested rank's name is missing.

        Missing ranks are normal, and do not truncate the path. Missing parents,
        non-root self-links, and cycles are incomplete taxonomy, never resolved hits.
        """
        path: list[int] = []
        visited: set[int] = set()
        while taxid not in visited:
            parent = self.parent.get(taxid)
            if parent is None or (taxid in self.rank and taxid not in self.name):
                return None
            path.append(taxid)
            if taxid == 1:
                return tuple(reversed(path)) if parent == 1 else None
            visited.add(taxid)
            taxid = parent
        return None


def _load_taxonomy(nodes: Path, names: Path) -> _Taxonomy:
    """Keep parent links and only the scientific names used in the seven rank columns."""
    parent: dict[int, int] = {}
    rank: dict[int, str] = {}
    with nodes.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split("|", 3)
            try:
                taxid, parent_taxid = int(fields[0]), int(fields[1])
                ncbi_rank = fields[2].strip()
            except (ValueError, IndexError) as exc:
                msg = f"Malformed NCBI nodes record at {nodes}:{line_number}"
                raise ValueError(msg) from exc
            if taxid <= 0 or parent_taxid <= 0 or taxid in parent:
                msg = f"Invalid or duplicate NCBI taxid at {nodes}:{line_number}"
                raise ValueError(msg)
            parent[taxid] = parent_taxid
            output_rank = "domain" if ncbi_rank == "superkingdom" else ncbi_rank
            if output_rank in RANKS:
                rank[taxid] = output_rank
    scientific_names: dict[int, str] = {}
    with names.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.split("|", 4)
            try:
                taxid = int(fields[0])
                scientific = fields[3].strip() == "scientific name"
            except (ValueError, IndexError) as exc:
                msg = f"Malformed NCBI names record at {names}:{line_number}"
                raise ValueError(msg) from exc
            if scientific and taxid in rank:
                name = fields[1].strip()
                if not name or (taxid in scientific_names and scientific_names[taxid] != name):
                    msg = f"Missing or conflicting scientific name at {names}:{line_number}"
                    raise ValueError(msg)
                scientific_names[taxid] = name
    return _Taxonomy(parent, rank, scientific_names)


def _query_automaton(peptides: list[str]) -> ahocorasick.Automaton:
    """Index one batch directly, retaining every owner of a shared variant.

    Only one query's variant dictionary is live at a time; the automaton itself
    owns the lists, avoiding a second batch-sized pattern-to-owner dictionary.
    """
    automaton = ahocorasick.Automaton()
    swap_table = build_swap_table()
    for index, peptide in enumerate(peptides):
        for pattern, depth in _depth2_patterns(peptide, swap_table).items():
            owners = automaton.get(pattern, None)
            if owners is None:
                automaton.add_word(pattern, [(index, depth)])
            else:
                owners.append((index, depth))
        if (index + 1) % 1000 == 0:
            logger.info(f"Indexed {index + 1:,}/{len(peptides):,} peptides; {len(automaton):,} distinct patterns")
    automaton.make_automaton()
    return automaton


def _uniref_taxid(header: str) -> int:
    """Require one positive integer cluster TaxID token on every matching entry."""
    tokens = _TAXID_TOKEN.findall(header)
    if len(tokens) != 1 or not tokens[0].isascii() or not tokens[0].isdigit() or int(tokens[0]) <= 0:
        msg = f"Matching UniRef header must contain exactly one positive integer TaxID: {header!r}"
        raise ValueError(msg)
    return int(tokens[0])


def _common_ancestor(first: tuple[int, ...], second: tuple[int, ...]) -> int:
    common = 1
    for current, matched in zip(first, second, strict=False):
        if current != matched:
            break
        common = current
    return common


def _read_fasta_partition(path: Path, partition: int, partitions: int) -> Iterator[tuple[str, str]]:
    """Seek to a byte range and yield complete records whose headers start there."""
    size = path.stat().st_size
    start, end = size * partition // partitions, size * (partition + 1) // partitions
    if start == end:
        return
    with path.open("rb") as handle:
        # Inspect one boundary byte, not the preceding range. This keeps a header
        # starting exactly at start, but discards a partial UTF-8 line undecoded.
        if start:
            handle.seek(start - 1)
            handle.readline()
        header: str | None = None
        chunks: list[str] = []
        while header is not None or handle.tell() < end:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.startswith(b">"):
                if header is not None:
                    yield header, "".join(chunks)
                if offset >= end:
                    return
                header = line[1:].decode("utf-8").rstrip("\r\n")
                chunks = []
            elif header is not None:
                chunks.append(line.decode("utf-8").strip())
        if header is not None:
            yield header, "".join(chunks)


def _scan_uniref(
    automaton: ahocorasick.Automaton,
    records: Iterator[tuple[str, str]],
    taxonomy: _Taxonomy,
    count: int,
) -> tuple[list[int], list[int | None], list[bool]]:
    """Reduce every hit online, irrespective of its depth; never store protein-hit tables."""
    taxids = [0] * count
    depths: list[int | None] = [None] * count
    incomplete = [False] * count
    previous_taxids = [0] * count
    # The cache lives only for this scan and cannot grow with the entire reference.
    lineage = lru_cache(maxsize=_LINEAGE_CACHE_SIZE)(taxonomy.lineage)
    for header, sequence in records:
        hit_taxid: int | None = None
        hit_path: tuple[int, ...] | None = None
        for _, owners in automaton.iter(normalize_peptide_sequence(sequence)):
            if hit_taxid is None:
                hit_taxid = _uniref_taxid(header)
                hit_path = lineage(hit_taxid)
            for index, depth in owners:
                if depths[index] is None or depth < depths[index]:
                    depths[index] = depth
                if incomplete[index] or previous_taxids[index] == hit_taxid:
                    continue
                previous_taxids[index] = hit_taxid
                if hit_path is None:
                    taxids[index] = 0
                    incomplete[index] = True
                elif taxids[index] == 0:
                    taxids[index] = hit_taxid
                elif taxids[index] != hit_taxid:
                    current_path = lineage(taxids[index])
                    # Every accumulated nonzero taxid came from a complete root-first path.
                    assert current_path is not None
                    taxids[index] = _common_ancestor(current_path, hit_path)
    return taxids, depths, incomplete


def _scan_presence(
    automaton: ahocorasick.Automaton,
    records: Iterator[tuple[str, str]],
    count: int,
) -> list[int | None]:
    """UHGP supplies presence and minimum substitution depth, never NCBI taxonomy."""
    depths: list[int | None] = [None] * count
    for scanned, (_, sequence) in enumerate(records, start=1):
        for _, owners in automaton.iter(normalize_peptide_sequence(sequence)):
            for index, depth in owners:
                if depths[index] is None or depth < depths[index]:
                    depths[index] = depth
        if scanned % 1_000_000 == 0:
            logger.info(f"Mapped {scanned:,} UHGP-90 entries")
    return depths


def scan_peptides(
    peptides: list[str],
    references: ReferenceFiles,
    *,
    reference_partition: int = 0,
    reference_partitions: int = 1,
) -> pd.DataFrame:
    """Map a query batch using all depth-zero, -one and -two isobaric UniRef hits.

    Inputs and reference sequences use the package's case/whitespace and I/L
    normalization. Duplicate normalized inputs are collapsed in first-occurrence
    order; empty normalized sequences are rejected. Every distinct query is returned,
    including queries absent from both references. ``taxid=0`` means no resolved
    taxonomy (either no UniRef match or an incomplete matching taxon's lineage).

    Strict unknown policy: ANY hit with an absent TaxID, broken/cyclic ancestry,
    or missing scientific name at a requested rank invalidates that query's whole
    taxonomy, setting ``taxonomy_incomplete=True`` and all ranks missing. This is
    irreversible even if other hits resolve. A malformed matching UniRef TaxID
    token raises instead of silently ignoring the protein. No missing intermediate
    rank is fabricated or allowed to hide a known lower rank. Rank names are labels;
    nullable ``<rank>_taxid`` columns preserve identity even for homonymous taxa.

    ``uniref_depth`` and ``uhgp90_depth`` are nullable minimum depths, diagnostic
    only: exact hits do not override deeper matches in the NCBI LCA. UHGP does not
    contribute taxa. One automaton is built for this input batch, then each
    uncompressed FASTA is scanned only over its proportional byte partition.
    Records belong to the partition containing their header's starting byte;
    owned records are read in full, including sequences crossing the range end.
    Callers shard queries independently to bound automaton memory.
    Resident matching state scales with batch variants, not reference hit counts;
    NCBI parent/rank/name tables and a bounded lineage cache are also resident.

    Parameters
    ----------
    peptides : list[str]
        Peptide sequences to normalize and map.
    references : ReferenceFiles
        UniRef100 and UHGP90 FASTAs, plus NCBI nodes and scientific names.
    reference_partition : int, optional
        Zero-based byte partition to scan in each reference.
    reference_partitions : int, optional
        Number of disjoint reference partitions; one scans each complete FASTA.

    Returns
    -------
    pandas.DataFrame
        One row per normalized query, including no-hit rows, with catalogue
        presence, minimum substitution depths, all-hit TaxID and ranked lineage.
    """
    uniref_fasta, uhgp_fasta, nodes, names = references
    if type(reference_partitions) is not int or reference_partitions < 1:
        msg = "reference_partitions must be a positive integer"
        raise ValueError(msg)
    if type(reference_partition) is not int or not 0 <= reference_partition < reference_partitions:
        msg = "reference_partition must be an integer in [0, reference_partitions)"
        raise ValueError(msg)
    normalized: dict[str, None] = {}
    for peptide in peptides:
        norm = normalize_peptide_sequence(peptide)
        if not norm:
            msg = "Peptide queries must not normalize to an empty sequence"
            raise ValueError(msg)
        normalized.setdefault(norm, None)
    queries = list(normalized)
    del normalized
    count = len(queries)
    taxids = [0] * count
    uniref_depths: list[int | None] = [None] * count
    uhgp_depths: list[int | None] = [None] * count
    incomplete = [False] * count
    taxonomy: _Taxonomy | None = None
    if queries:
        taxonomy = _load_taxonomy(nodes, names)
        logger.info(f"Building depth-two mapping automaton for {count:,} distinct peptides")
        automaton = _query_automaton(queries)
        logger.info(f"Mapping UniRef100 partition {reference_partition}/{reference_partitions}: {uniref_fasta}")
        taxids, uniref_depths, incomplete = _scan_uniref(
            automaton, _read_fasta_partition(uniref_fasta, reference_partition, reference_partitions), taxonomy, count
        )
        logger.info(f"Mapping UHGP-90 partition {reference_partition}/{reference_partitions}: {uhgp_fasta}")
        uhgp_depths = _scan_presence(
            automaton, _read_fasta_partition(uhgp_fasta, reference_partition, reference_partitions), count
        )
    matches = _Matches(
        taxids,
        uniref_depths,
        uhgp_depths,
        incomplete,
        [depth is not None for depth in uniref_depths],
        [depth is not None for depth in uhgp_depths],
    )
    return _result_table(queries, matches, taxonomy)


def _result_table(
    queries: list[str],
    matches: _Matches,
    taxonomy: _Taxonomy | None,
) -> pd.DataFrame:
    """Construct the shared scan/merge schema and resolve ranks from final TaxIDs."""
    count = len(queries)
    rank_names: dict[str, list[str | None]] = {rank: [None] * count for rank in RANKS}
    rank_taxids: dict[str, list[int | None]] = {rank: [None] * count for rank in RANKS}
    for index, taxid in enumerate(matches.taxids):
        if taxid == 0:
            continue
        assert taxonomy is not None
        path = taxonomy.lineage(taxid)
        assert path is not None
        for ancestor in path:
            rank = taxonomy.rank.get(ancestor)
            if rank is not None:
                rank_names[rank][index] = taxonomy.name[ancestor]
                rank_taxids[rank][index] = ancestor
    return pd.DataFrame(
        {
            "norm": pd.array(queries, dtype="string"),
            "taxid": pd.array(matches.taxids, dtype="int64"),
            **{rank: pd.array(values, dtype="string") for rank, values in rank_names.items()},
            "uniref_hit": pd.array(matches.uniref_hits, dtype="bool"),
            "uhgp90_hit": pd.array(matches.uhgp_hits, dtype="bool"),
            "uniref_depth": pd.array(matches.uniref_depths, dtype="Int64"),
            "uhgp90_depth": pd.array(matches.uhgp_depths, dtype="Int64"),
            "taxonomy_incomplete": pd.array(matches.incomplete, dtype="bool"),
            **{f"{rank}_taxid": pd.array(values, dtype="Int64") for rank, values in rank_taxids.items()},
        }
    )


def merge_partitions(partitions: list[pd.DataFrame], nodes: Path, names: Path) -> pd.DataFrame:
    """Reduce query/reference-grid results in first-occurrence query order.

    Partial TaxIDs summarize all hits, not just hits at the minimum depth. Their
    NCBI LCA is therefore the all-reference LCA. Any incomplete hit is irreversible,
    while no-hit rows are neutral. Rank labels and IDs are regenerated, never
    selected from a partial result. The NCBI taxonomy is loaded once for the grid.

    Parameters
    ----------
    partitions : list[pandas.DataFrame]
        Partial scan results, possibly covering disjoint query groups.
    nodes : pathlib.Path
        NCBI taxonomy parent and rank records used by every partial scan.
    names : pathlib.Path
        Scientific names from that same taxonomy dump.

    Returns
    -------
    pandas.DataFrame
        One row per normalized query in first-occurrence order, with all-partition
        taxonomy and catalogue presence in the same schema as ``scan_peptides``.
    """
    taxonomy = _load_taxonomy(nodes, names)
    lineage = lru_cache(maxsize=_LINEAGE_CACHE_SIZE)(taxonomy.lineage)
    indices: dict[str, int] = {}
    matches = _Matches([], [], [], [], [], [])
    for partition in partitions:
        for row in partition.itertuples(index=False):
            norm = row.norm
            index = indices.get(norm)
            if index is None:
                index = len(indices)
                indices[norm] = index
                matches.taxids.append(0)
                matches.uniref_depths.append(None)
                matches.uhgp_depths.append(None)
                matches.incomplete.append(False)
                matches.uniref_hits.append(False)
                matches.uhgp_hits.append(False)
            matches.uniref_hits[index] |= bool(row.uniref_hit)
            matches.uhgp_hits[index] |= bool(row.uhgp90_hit)
            for depths, depth in ((matches.uniref_depths, row.uniref_depth), (matches.uhgp_depths, row.uhgp90_depth)):
                if pd.notna(depth) and (depths[index] is None or depth < depths[index]):
                    depths[index] = int(depth)
            matches.merge_taxid(
                index,
                int(row.taxid),
                lineage,
                incomplete=bool(row.taxonomy_incomplete or (row.uniref_hit and row.taxid == 0)),
            )
    return _result_table(list(indices), matches, taxonomy)
