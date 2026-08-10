"""Search an optional AIRR repertoire and build its residue-order-shuffled empirical nulls.

AIRR (Adaptive Immune Receptor Repertoire) data is a separate sequencing readout of the same
donor's own antibody and T-cell-receptor genes. Those genes are assembled by cutting and
rejoining germline segments, so their sequences are not in the reference genome and can only be
searched against the donor's own sequenced repertoire.
"""

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import factorial
from pathlib import Path
from typing import BinaryIO, TextIO

import ahocorasick
import numpy as np
import pandas as pd

from kaleidoscope.deliverables import (
    PROVENANCE_COLUMNS,
    REALIZATION_COLUMNS,
    cast_provenance_schema,
    cast_realization_schema,
    collapse_match_modes,
)
from kaleidoscope.orf import Orf, OrfLocus
from kaleidoscope.search import Hit, PeptideSearcher, normalize_il

PRODUCTIVE_TRUE = frozenset({"1", "t", "true"})
PRODUCTIVE_FALSE = frozenset({"", "0", "f", "false"})
ID_FIELDS = ("sequence_id", "rearrangement_id")
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYX")
CHAIN_PREFIXES = ("IGH", "IGK", "IGL")


@dataclass(frozen=True)
class AirrRecord:
    """One productive immunoglobulin rearrangement with source identity."""

    record_id: str
    sequence: str
    chain: str
    source_locus: str


def _is_productive(value: object, *, row_number: int) -> bool:
    normalized = str(value).strip().casefold()
    if normalized in PRODUCTIVE_TRUE:
        return True
    if normalized in PRODUCTIVE_FALSE:
        return False
    raise ValueError(f"AIRR row {row_number} has invalid productive value {value!r}")


def _chain(locus: object) -> str | None:
    normalized = str(locus).strip().upper()
    return next((chain for chain in CHAIN_PREFIXES if normalized == chain), None)


def _record_id(row: Mapping[str, object]) -> str | None:
    for field in ID_FIELDS:
        raw = row.get(field, "")
        value = "" if raw is None else str(raw).strip()
        if value:
            return value
    return None


def _gene_call(value: object) -> str:
    if value is None:
        return ""
    first = str(value).split(",", maxsplit=1)[0].strip()
    return first.split("*", maxsplit=1)[0]


def _ungap_amino_acids(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().upper().replace(".", "").replace("-", "")


class _JunctionAnnotationError(ValueError):
    pass


def _unique_subsequence_interval(sequence: str, subsequence: str, *, field: str, row_number: int) -> tuple[int, int]:
    starts = [match.start() for match in re.finditer(f"(?={re.escape(subsequence)})", sequence)]
    if len(starts) != 1:
        raise ValueError(f"AIRR row {row_number} {field} must occur exactly once in sequence_alignment_aa")
    return starts[0], starts[0] + len(subsequence)


def _junction_interval(row: Mapping[str, object], sequence: str, *, row_number: int) -> tuple[int, int]:
    annotated = False
    for field in ("junction_aa", "cdr3_aa"):
        subsequence = _ungap_amino_acids(row.get(field, ""))
        if not subsequence:
            continue
        annotated = True
        try:
            return _unique_subsequence_interval(
                sequence,
                subsequence,
                field=field,
                row_number=row_number,
            )
        except ValueError:
            continue
    if annotated:
        raise _JunctionAnnotationError(
            f"AIRR row {row_number} has no junction_aa or cdr3_aa annotation "
            "that occurs exactly once in sequence_alignment_aa"
        )
    raise _JunctionAnnotationError(f"AIRR row {row_number} needs a non-empty junction_aa or cdr3_aa annotation")


def _source_locus(
    row: Mapping[str, object],
    *,
    chain: str,
    sequence: str,
    row_number: int,
) -> str:
    junction_start, junction_end = _junction_interval(row, sequence, row_number=row_number)
    v_call = _gene_call(row.get("v_call", ""))
    j_call = _gene_call(row.get("j_call", ""))
    if not v_call or not j_call:
        raise ValueError(f"AIRR row {row_number} needs non-empty v_call and j_call annotations")
    if not v_call.startswith(f"{chain}V") or not j_call.startswith(f"{chain}J"):
        raise ValueError(f"AIRR row {row_number} V/J calls do not match locus {chain}")
    junction = sequence[junction_start:junction_end]
    fields = {
        "chain": chain,
        "j_call": j_call,
        "junction_end": junction_end,
        "junction_sequence_sha256": hashlib.sha256(junction.encode()).hexdigest(),
        "junction_start": junction_start,
        "v_call": v_call,
    }
    return json.dumps(fields, sort_keys=True, separators=(",", ":"))


def _validate_header(fieldnames: list[str] | None) -> None:
    fields = set(fieldnames or [])
    required = {"sequence_alignment_aa", "productive", "locus", "v_call", "j_call"}
    missing = required - fields
    if not fields.intersection(ID_FIELDS):
        missing.add("sequence_id|rearrangement_id")
    if not fields.intersection({"junction_aa", "cdr3_aa"}):
        missing.add("junction_aa|cdr3_aa")
    if missing:
        raise ValueError(f"AIRR TSV is missing required columns: {sorted(missing)}")


def _read_airr_rows(handle: TextIO) -> tuple[list[AirrRecord], dict[str, int]]:  # noqa: C901
    records: list[AirrRecord] = []
    seen_ids: set[str] = set()
    selection = {
        "input_rows": 0,
        "excluded_nonproductive": 0,
        "excluded_non_ig_locus": 0,
        "excluded_empty_or_stop_sequence": 0,
        "excluded_missing_junction": 0,
        "excluded_inconsistent_junction": 0,
        "excluded_missing_vj_calls": 0,
        "excluded_missing_record_id": 0,
        "retained_records": 0,
    }
    reader = csv.DictReader(handle, delimiter="\t")
    _validate_header(reader.fieldnames)
    for row_number, row in enumerate(reader, start=2):
        selection["input_rows"] += 1
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"AIRR row {row_number} does not match the header field count")
        if not _is_productive(row.get("productive", ""), row_number=row_number):
            selection["excluded_nonproductive"] += 1
            continue
        chain = _chain(row.get("locus", ""))
        if chain is None:
            selection["excluded_non_ig_locus"] += 1
            continue
        sequence = _ungap_amino_acids(row.get("sequence_alignment_aa", ""))
        if not sequence or "*" in sequence:
            selection["excluded_empty_or_stop_sequence"] += 1
            continue
        unsupported = set(sequence) - AMINO_ACIDS
        if unsupported:
            raise ValueError(
                f"AIRR row {row_number} sequence_alignment_aa contains unsupported residues: {sorted(unsupported)}"
            )
        if not any(_ungap_amino_acids(row.get(field, "")) for field in ("junction_aa", "cdr3_aa")):
            selection["excluded_missing_junction"] += 1
            continue
        if not _gene_call(row.get("v_call", "")) or not _gene_call(row.get("j_call", "")):
            selection["excluded_missing_vj_calls"] += 1
            continue
        try:
            source_locus = _source_locus(
                row,
                chain=chain,
                sequence=sequence,
                row_number=row_number,
            )
        except _JunctionAnnotationError:
            selection["excluded_inconsistent_junction"] += 1
            continue
        record_id = _record_id(row)
        if record_id is None:
            selection["excluded_missing_record_id"] += 1
            continue
        if record_id in seen_ids:
            raise ValueError(f"AIRR record ID is not unique: {record_id!r}")
        seen_ids.add(record_id)
        records.append(
            AirrRecord(
                record_id=record_id,
                sequence=sequence,
                chain=chain,
                source_locus=source_locus,
            )
        )
        selection["retained_records"] += 1
    return records, selection


def _sha256_handle(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    offset = 0
    while chunk := os.pread(handle.fileno(), 1024 * 1024, offset):
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def _read_airr_snapshot(
    path: str | Path,
) -> tuple[list[AirrRecord], dict[str, object], dict[str, int]]:
    resolved = Path(path).resolve(strict=True)
    with resolved.open("rb") as binary:
        before = os.fstat(binary.fileno())
        if before.st_size == 0:
            raise ValueError("AIRR repertoire is empty")
        expected_digest = _sha256_handle(binary)
        binary.seek(-1, os.SEEK_END)
        if binary.read(1) != b"\n":
            raise ValueError("AIRR repertoire is truncated or lacks a terminal newline")
        binary.seek(0)
        text = io.TextIOWrapper(binary, encoding="utf-8", newline="")
        try:
            records, selection = _read_airr_rows(text)
        finally:
            text.detach()
        observed_digest = _sha256_handle(binary)
        after = os.fstat(binary.fileno())
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) or observed_digest != expected_digest:
        raise ValueError("AIRR repertoire changed while it was being read")
    identity: dict[str, object] = {
        "path": str(resolved),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "sha256": expected_digest,
    }
    return records, identity, selection


def read_airr_snapshot(path: str | Path) -> tuple[list[AirrRecord], dict[str, object]]:
    """Read AIRR records and content identity from one open file snapshot.

    Parameters
    ----------
    path : str or pathlib.Path
        AIRR rearrangement table.

    Returns
    -------
    tuple[list[AirrRecord], dict[str, object]]
        Selected productive rearrangements and their resolved path, size,
        modification time, and SHA-256 digest.
    """
    records, identity, _selection = _read_airr_snapshot(path)
    return records, identity


def read_airr_with_selection(
    path: str | Path,
) -> tuple[list[AirrRecord], dict[str, object], dict[str, int]]:
    """Read selected AIRR records with source identity and selection counts.

    Parameters
    ----------
    path : str or pathlib.Path
        AIRR rearrangement table.

    Returns
    -------
    tuple[list[AirrRecord], dict[str, object], dict[str, int]]
        Selected records, source identity, and non-overlapping row-selection
        counts.
    """
    return _read_airr_snapshot(path)


def read_airr(path: str | Path) -> list[AirrRecord]:
    """Read productive IGH/IGK/IGL amino-acid rearrangements from an AIRR TSV.

    Parameters
    ----------
    path : str or pathlib.Path
        AIRR rearrangement table.

    Returns
    -------
    list[AirrRecord]
        Productive rearrangements with their record and locus identities.
    """
    records, _identity = read_airr_snapshot(path)
    return records


def _airr_peptide_presence(records: list[AirrRecord], peptides: set[str]) -> set[str]:
    normalized_queries: dict[str, set[str]] = {}
    for peptide in peptides:
        normalized = normalize_il(peptide)
        if not normalized:
            raise ValueError("AIRR presence query peptides must not be empty")
        normalized_queries.setdefault(normalized, set()).add(peptide)
    if not normalized_queries:
        return set()
    if not records:
        raise ValueError("AIRR assay contains no productive IGH/IGK/IGL rearrangements")

    automaton = ahocorasick.Automaton()
    for normalized, originals in normalized_queries.items():
        automaton.add_word(normalized, tuple(sorted(originals)))
    automaton.make_automaton()

    present: set[str] = set()
    for record in records:
        for _end, originals in automaton.iter(normalize_il(record.sequence)):
            present.update(originals)
    return present


def airr_peptide_presence(path: str | Path, peptides: set[str]) -> set[str]:
    """Return which queried peptides occur in a productive AIRR repertoire.

    I/L is normalized, :func:`read_airr` strips alignment gaps, and each
    distinct query is added once to an Aho-Corasick automaton.
    """
    return _airr_peptide_presence(read_airr(path), peptides)


def airr_peptide_presence_snapshot(
    path: str | Path,
    peptides: set[str],
) -> tuple[set[str], dict[str, object]]:
    """Return peptide presence and identity from one AIRR file snapshot.

    Parameters
    ----------
    path : str or pathlib.Path
        AIRR rearrangement table.
    peptides : set[str]
        Resolved peptide queries.

    Returns
    -------
    tuple[set[str], dict[str, object]]
        Present queries and the resolved content identity used for the scan.
    """
    records, identity = read_airr_snapshot(path)
    return _airr_peptide_presence(records, peptides), identity


def _airr_orf(sequence: str, *, is_decoy: bool) -> Orf:
    locus = OrfLocus(
        locus_type="airr",
        strand="+",
        frame=0,
        chrom_len=len(sequence),
        coord_map=None,
        is_decoy=is_decoy,
    )
    return Orf(sequence, 0, locus)


@dataclass(frozen=True)
class _AirrNullComposition:
    residue_counts: tuple[tuple[str, int], ...]
    source_sequences: frozenset[str]
    permutation_count: int
    candidates: tuple[str, ...] | None


@dataclass(frozen=True)
class AirrNullPlan:
    """Checked plan for a null repertoire the same size as the real one.

    Attributes
    ----------
    source_sequences : tuple[str, ...]
        Distinct AIRR sequences after I/L normalization.
    compositions : tuple[_AirrNullComposition, ...]
        Groups of sources with the same residue counts, each with enough spare
        orderings for one decoy per source in every replicate.
    """

    source_sequences: tuple[str, ...]
    compositions: tuple[_AirrNullComposition, ...]


def _unique_permutation_count(residue_counts: tuple[tuple[str, int], ...]) -> int:
    count = factorial(sum(copies for _residue, copies in residue_counts))
    for _residue, copies in residue_counts:
        count //= factorial(copies)
    return count


def build_airr_null_plan(records: list[AirrRecord]) -> AirrNullPlan:
    """Build a null plan with one decoy per distinct source sequence.

    Parameters
    ----------
    records : list[AirrRecord]
        Selected productive immunoglobulin rearrangements.

    Returns
    -------
    AirrNullPlan
        Composition groups that can each supply one distinct decoy per source
        sequence, none equal to a real sequence.

    Raises
    ------
    ValueError
        If a composition group has fewer spare orderings than it has sources.
    """
    source_sequences = tuple(sorted({normalize_il(record.sequence) for record in records}))
    grouped: dict[tuple[tuple[str, int], ...], list[str]] = {}
    for sequence in source_sequences:
        residue_counts = tuple(sorted(Counter(sequence).items()))
        grouped.setdefault(residue_counts, []).append(sequence)

    compositions = []
    for residue_counts, sources in sorted(grouped.items()):
        permutation_count = _unique_permutation_count(residue_counts)
        source_set = frozenset(sources)
        candidates = (
            tuple(sequence for sequence in _distinct_permutations(residue_counts) if sequence not in source_set)
            if permutation_count <= 20_000
            else None
        )
        if permutation_count - len(sources) < len(sources):
            raise ValueError(
                f"AIRR composition class cannot provide an equal-size target-disjoint null: {residue_counts!r}"
            )
        compositions.append(
            _AirrNullComposition(
                residue_counts=residue_counts,
                source_sequences=source_set,
                permutation_count=permutation_count,
                candidates=candidates,
            )
        )
    return AirrNullPlan(source_sequences=source_sequences, compositions=tuple(compositions))


def _distinct_permutations(residue_counts: tuple[tuple[str, int], ...]) -> Iterator[str]:
    """Yield every distinct ordering of a residue multiset, in alphabetical order.

    ``residue_counts`` MUST be sorted ascending by residue. This is a next-permutation walk, so it
    only produces orderings at or after the one it is handed: ``(A,1),(C,1),(D,2)`` yields all 12,
    but the same residues passed as ``(D,2),(C,1),(A,1)`` yield 1. Nothing reports the shortfall,
    and the caller would then sample from a truncated candidate set skewed toward late orderings.
    `build_airr_null_plan` builds the tuple with ``sorted(Counter(...).items())``.
    """
    values = [residue for residue, copies in residue_counts for _ in range(copies)]
    assert values == sorted(values), "the multiset must arrive as its lexicographically smallest arrangement"
    while True:
        yield "".join(values)
        pivot = len(values) - 2
        while pivot >= 0 and values[pivot] >= values[pivot + 1]:
            pivot -= 1
        if pivot < 0:
            return
        successor = len(values) - 1
        while values[successor] <= values[pivot]:
            successor -= 1
        values[pivot], values[successor] = values[successor], values[pivot]
        values[pivot + 1 :] = reversed(values[pivot + 1 :])


def _sample_null_composition(
    composition: _AirrNullComposition,
    rng: np.random.Generator,
) -> list[str]:
    count = len(composition.source_sequences)
    if composition.candidates is not None:
        indices = rng.choice(len(composition.candidates), size=count, replace=False)
        return [composition.candidates[int(index)] for index in indices]

    residues = np.asarray(
        [residue for residue, copies in composition.residue_counts for _ in range(copies)],
        dtype="U1",
    )
    selected: list[str] = []
    selected_set: set[str] = set()
    for _attempt in range(max(1_000, 100 * count)):
        sequence = "".join(rng.permutation(residues))
        if sequence in composition.source_sequences or sequence in selected_set:
            continue
        selected.append(sequence)
        selected_set.add(sequence)
        if len(selected) == count:
            return selected
    raise RuntimeError("failed to sample a complete target-disjoint AIRR null composition")


def airr_null_sequences(
    plan: AirrNullPlan,
    *,
    replicate: int,
    seed: int,
) -> list[str]:
    """Generate one AIRR null repertoire, reproducible from the seed.

    Parameters
    ----------
    plan : AirrNullPlan
        Checked source sequences and composition groups.
    replicate : int
        Zero-based null replicate number.
    seed : int
        Base random seed shared by the run contract.

    Returns
    -------
    list[str]
        One decoy per source sequence: same residue counts as its source, all
        distinct, none equal to a real sequence.
    """
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise ValueError("AIRR null replicate must be a non-negative integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("AIRR null seed must be a non-negative integer")
    rng = np.random.default_rng(np.random.SeedSequence([seed, replicate]))
    sequences = [
        sequence for composition in plan.compositions for sequence in _sample_null_composition(composition, rng)
    ]
    if len(sequences) != len(plan.source_sequences) or len(set(sequences)) != len(sequences):
        raise RuntimeError("AIRR null repertoire does not preserve canonical source cardinality")
    return sequences


def airr_null_realizations(
    plan: AirrNullPlan,
    searcher: PeptideSearcher,
    *,
    replicate: int,
    seed: int,
    min_len: int,
) -> pd.DataFrame:
    """Search one shuffled AIRR null repertoire for candidate realizations.

    Parameters
    ----------
    plan : AirrNullPlan
        Checked source sequences and composition groups.
    searcher : PeptideSearcher
        Configured peptide searcher.
    replicate : int
        Zero-based null replicate number.
    seed : int
        Base random seed shared by the run contract.
    min_len : int
        Minimum realized peptide length.

    Returns
    -------
    pandas.DataFrame
        Deduplicated AIRR null realizations in the standard realization schema.
    """
    if isinstance(min_len, bool) or not isinstance(min_len, int) or min_len < 1:
        raise ValueError("AIRR realized-sequence min_len must be a positive integer")
    sequences = airr_null_sequences(plan, replicate=replicate, seed=seed)
    hits = [
        hit
        for hit in searcher.search(_airr_orf(sequence, is_decoy=True) for sequence in sequences)
        if len(hit.resolved_seq) >= min_len
    ]
    rows = [_realization_row(hit, is_decoy=True) for hit in hits]
    return cast_realization_schema(collapse_match_modes(pd.DataFrame(rows, columns=REALIZATION_COLUMNS)))


def _realization_row(hit: Hit, *, is_decoy: bool) -> dict[str, object]:
    return {
        "pattern": hit.pattern,
        "query_sequence": hit.query_sequence,
        "resolved_seq": normalize_il(hit.resolved_seq),
        "match_mode": hit.match_mode,
        "fragment_exact": "fragment_exact" in hit.search_routes,
        "bag_seeded": "bag_seeded" in hit.search_routes,
        "category": "IG",
        "is_decoy": is_decoy,
        "locus_type": "airr",
        "allele_path": "not_applicable",
    }


def _provenance_row(
    hit: Hit,
    record: AirrRecord,
    *,
    sample: str,
    max_source_score: float,
) -> dict[str, object]:
    start = hit.aa_start
    end = start + hit.match_len
    return {
        "sample": sample,
        "peptide": hit.query_sequence,
        "pattern": hit.pattern,
        "query_sequence": hit.query_sequence,
        "resolved_seq": normalize_il(hit.resolved_seq),
        "match_mode": hit.match_mode,
        "length": len(hit.resolved_seq),
        "max_source_score": max_source_score,
        "locus_type": "airr",
        "allele_path": "not_applicable",
        "source_record_id": record.record_id,
        "source_locus": record.source_locus,
        "source_sequence_hash": hashlib.sha256(record.sequence.encode()).hexdigest(),
        "source_start": start,
        "source_end": end,
        "chrom": "AIRR",
        "start": start,
        "end": end,
        "segments": "[]",
        "strand": "+",
        "frame": -1,
        "category": "IG",
        "variant_ids": "",
        "variant_display_ids": "[]",
        "variant_supported": False,
    }


def map_airr_records(
    records: list[AirrRecord],
    searcher: PeptideSearcher,
    query_scores: Mapping[tuple[str, str], float],
    sample: str,
    *,
    min_len: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Search selected AIRR records and retain target provenance.

    Parameters
    ----------
    records : list[AirrRecord]
        Selected productive immunoglobulin rearrangements.
    searcher : PeptideSearcher
        Configured peptide searcher.
    query_scores : Mapping[tuple[str, str], float]
        Maximum de novo score keyed by ``(pattern, query_sequence)``.
    sample : str
        Sample label written to provenance.
    min_len : int
        Minimum realized target sequence length.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        AIRR target provenance and target realization tables.
    """
    if isinstance(min_len, bool) or not isinstance(min_len, int) or min_len < 1:
        raise ValueError("AIRR realized-sequence min_len must be a positive integer")
    if not records:
        raise ValueError("AIRR assay contains no productive IGH/IGK/IGL rearrangements passing selection")
    provenance_rows: list[dict[str, object]] = []
    realization_rows: list[dict[str, object]] = []
    hits_by_sequence: dict[str, list[Hit]] = {}
    for record in records:
        if record.sequence not in hits_by_sequence:
            hits_by_sequence[record.sequence] = [
                hit
                for hit in searcher.search([_airr_orf(record.sequence, is_decoy=False)])
                if len(hit.resolved_seq) >= min_len
            ]
        for hit in hits_by_sequence[record.sequence]:
            provenance_rows.append(
                _provenance_row(
                    hit,
                    record,
                    sample=sample,
                    max_source_score=query_scores[(hit.pattern, hit.query_sequence)],
                )
            )
            realization_rows.append(_realization_row(hit, is_decoy=False))

    provenance = cast_provenance_schema(collapse_match_modes(pd.DataFrame(provenance_rows, columns=PROVENANCE_COLUMNS)))
    realizations = cast_realization_schema(
        collapse_match_modes(pd.DataFrame(realization_rows, columns=REALIZATION_COLUMNS))
    )
    return provenance, realizations


def map_airr_peptides(
    path: str | Path,
    searcher: PeptideSearcher,
    query_scores: Mapping[tuple[str, str], float],
    sample: str,
    *,
    min_len: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Search an AIRR repertoire as an optional target protein sequence database.

    Provenance keeps every rearrangement and every peptide occurrence.
    Realization rows are deduplicated: they name the candidate spectrum-level
    competition scores, not the source locus.

    Parameters
    ----------
    path : str or pathlib.Path
        AIRR TSV containing productive immunoglobulin rearrangements.
    searcher : PeptideSearcher
        Configured peptide searcher.
    query_scores : Mapping[tuple[str, str], float]
        Maximum de novo score keyed by ``(pattern, query_sequence)``.
    sample : str
        Sample label written to provenance.
    min_len : int
        Minimum realized target sequence length.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        AIRR target provenance and target realization tables.
    """
    records = read_airr(path)
    return map_airr_records(records, searcher, query_scores, sample, min_len=min_len)


def map_airr_peptides_with_selection(
    path: str | Path,
    searcher: PeptideSearcher,
    query_scores: Mapping[tuple[str, str], float],
    sample: str,
    *,
    min_len: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Search AIRR records and return the source-selection counts.

    Parameters
    ----------
    path : str or pathlib.Path
        AIRR TSV containing productive immunoglobulin rearrangements.
    searcher : PeptideSearcher
        Configured peptide searcher.
    query_scores : Mapping[tuple[str, str], float]
        Maximum de novo score keyed by ``(pattern, query_sequence)``.
    sample : str
        Sample label written to provenance.
    min_len : int
        Minimum realized target sequence length.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, dict[str, int]]
        AIRR target provenance, target realizations, and non-overlapping
        source-row selection counts.
    """
    records, _identity, selection = read_airr_with_selection(path)
    provenance, realizations = map_airr_records(
        records,
        searcher,
        query_scores,
        sample,
        min_len=min_len,
    )
    return provenance, realizations, selection
