"""Authoritatively linked UHGP member/representative locus comparisons."""

import hashlib
import json
import resource
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import Bio
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from Bio import SeqIO
from Bio.Align import PairwiseAligner
from loguru import logger

from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(pretty_exceptions_enable=False)

CRITERIA = {
    "aligner": "Bio.Align.PairwiseAligner",
    "biopython": Bio.__version__,
    "mode": "global",
    "match_score": 2.0,
    "mismatch_score": -1.0,
    "open_gap_score": -10.0,
    "extend_gap_score": -0.5,
    "terminal_gaps": "same penalties as internal gaps",
    "normalization": "alphanovo.utils.peptides.normalize_peptide_sequence",
    "coordinates": "0-based half-open, original protein and alignment-column coordinates",
    "unique_optimum_required": True,
    "minimum_paired_identity": 0.8,
    "minimum_shorter_protein_paired_coverage": 0.8,
    "anchor_residues": 5,
    "local_rule": "five immediate gap-free exact normalized residues on BOTH sides of the peptide",
    "terminal_rule": "representative terminal gap overlaps peptide; five immediate exact residues on opposite side",
    "exact_rule": "scan entire linked representative, independently of alignment ambiguity; searched-reference occurrence requires reconciliation",
    "multiple_links": "retain all authoritative links; multiplicity is not itself conflicting membership",
    "membership_attribution": "verified omission and valid_link require the peptide-bearing protein itself as an original UHGP90 member; indirect UHGP100-original links retained as context only",
    "ambiguity": "a second equally optimal full-protein alignment makes every locus unresolved",
    "noncanonical_residues": "any residue outside package STANDARD_AMINO_ACIDS in peptide alignment or immediate five-column flanks makes locus unresolved",
    "interpretation": "sequence differences only; no evolutionary direction or sample-specific genomic variant",
    "example_selection": "no examples selected in alignment stage; downstream selection must retain complete denominator",
}

PAIR_SCHEMA = pa.schema(
    [
        ("pair_id", pa.string()),
        ("protein_id", pa.string()),
        ("representative_id", pa.string()),
        ("original_member_ids", pa.list_(pa.string())),
        ("searched_protein_ids", pa.list_(pa.string())),
        ("direct_member_assignment", pa.bool_()),
        ("linkage_route", pa.string()),
        ("member_sequence", pa.string()),
        ("representative_sequence", pa.string()),
        ("member_alignment", pa.string()),
        ("representative_alignment", pa.string()),
        ("coordinates_json", pa.string()),
        ("alternative_coordinates_json", pa.string()),
        ("score", pa.float64()),
        ("unique_optimum", pa.bool_()),
        ("paired_identity", pa.float64()),
        ("shorter_paired_coverage", pa.float64()),
        ("reason", pa.string()),
    ]
)
LOCUS_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("protein_id", pa.string()),
        ("record_index", pa.int64()),
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("matched_sequence", pa.string()),
        ("representative_id", pa.string()),
        ("pair_id", pa.string()),
        ("locus_id", pa.string()),
        ("classification", pa.string()),
        ("reason", pa.string()),
        ("valid_link", pa.bool_()),
        ("direct_member_assignment", pa.bool_()),
        ("linkage_route", pa.string()),
        ("interpretable", pa.bool_()),
        ("verified_omission", pa.bool_()),
        ("local_substitution", pa.bool_()),
        ("local_indel", pa.bool_()),
        ("terminal_missing", pa.bool_()),
        ("alignment_start0", pa.int64()),
        ("alignment_end0", pa.int64()),
        ("representative_start0", pa.int64()),
        ("representative_end0", pa.int64()),
        ("member_aligned_locus", pa.string()),
        ("representative_aligned_locus", pa.string()),
        ("exact_representative_starts0", pa.list_(pa.int64())),
        ("left_anchor", pa.bool_()),
        ("right_anchor", pa.bool_()),
    ]
)
ALTERNATIVE_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("reference_id", pa.string()),
        ("sequence", pa.string()),
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("protein_nterm", pa.bool_()),
        ("locus_id", pa.string()),
        ("pair_id", pa.string()),
        ("classification", pa.string()),
        ("distinguishing_member_positions0", pa.list_(pa.int64())),
        ("distinguishing_member_boundaries0", pa.list_(pa.int64())),
        ("distinguishing_reference_boundaries0", pa.list_(pa.int64())),
        ("cut_mapping_json", pa.string()),
    ]
)


def _json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _fasta(path: Path, requested_ids: set[str] | None = None) -> tuple[dict[str, str], dict[str, list[str]]]:
    sequences, conflicts = {}, {}
    for record in SeqIO.parse(path, "fasta"):
        if requested_ids is not None and record.id not in requested_ids:
            continue
        sequence = str(record.seq)
        if record.id in sequences and sequences[record.id] != sequence:
            alternatives = conflicts.setdefault(record.id, [sequences[record.id]])
            if sequence not in alternatives:
                alternatives.append(sequence)
        else:
            sequences[record.id] = sequence
    return sequences, conflicts


def _align(member: str, representative: str, aligner: PairwiseAligner, max_cells: int) -> dict:
    result = {
        "member_sequence": member,
        "representative_sequence": representative,
        "member_alignment": None,
        "representative_alignment": None,
        "coordinates_json": None,
        "alternative_coordinates_json": None,
        "score": None,
        "unique_optimum": False,
        "paired_identity": None,
        "shorter_paired_coverage": None,
        "reason": "",
        "indices": None,
    }
    if not member or not representative:
        result["reason"] = "empty_protein_sequence"
        return result
    if len(member) * len(representative) > max_cells:
        result["reason"] = "alignment_cell_limit_unresolved"
        return result
    normalized_member = normalize_peptide_sequence(member)
    normalized_representative = normalize_peptide_sequence(representative)
    alignments = iter(aligner.align(normalized_member, normalized_representative))
    alignment = next(alignments)
    alternative = next(alignments, None)
    indices = alignment.indices
    paired = (indices[0] >= 0) & (indices[1] >= 0)
    identity = sum(normalized_member[a] == normalized_representative[b] for a, b in indices[:, paired].T) / max(
        1, int(paired.sum())
    )
    result.update(
        {
            "score": float(alignment.score),
            "unique_optimum": alternative is None,
            "coordinates_json": json.dumps(alignment.coordinates.tolist()),
            "alternative_coordinates_json": None
            if alternative is None
            else json.dumps(alternative.coordinates.tolist()),
            "member_alignment": "".join(member[i] if i >= 0 else "-" for i in indices[0]),
            "representative_alignment": "".join(representative[i] if i >= 0 else "-" for i in indices[1]),
            "paired_identity": identity,
            "shorter_paired_coverage": float(paired.sum()) / min(len(member), len(representative)),
            "indices": indices,
        }
    )
    if alternative is not None:
        result["reason"] = "multiple_optimal_alignments"
    elif identity < CRITERIA["minimum_paired_identity"]:
        result["reason"] = "low_paired_identity"
    elif result["shorter_paired_coverage"] < CRITERIA["minimum_shorter_protein_paired_coverage"]:
        result["reason"] = "low_shorter_protein_paired_coverage"
    return result


def _exact_starts(sequence: str, query: str) -> list[int]:
    starts = []
    start = sequence.find(query)
    while start >= 0:
        starts.append(start)
        start = sequence.find(query, start + 1)
    return starts


def _exact_flank_anchor(indices: np.ndarray, member: str, representative: str, left: int, right: int) -> bool:
    return (
        left >= 0
        and right <= indices.shape[1]
        and all(a >= 0 and b >= 0 and member[a] == representative[b] for a, b in indices[:, left:right].T)
    )


def assess_locus(
    hit: dict, pair: dict, representative_id: str | None, pair_id: str | None, unresolved_reason: str = ""
) -> dict:
    """Assess a member locus without interpreting nonunique alignment placements.

    Parameters
    ----------
    hit : dict
        Exact mapping witness with normalized peptide and member coordinates.
    pair : dict
        Full-protein comparison from the configured established aligner.
    representative_id, pair_id : str or None
        Authoritative representative and retained alignment identifiers.
    unresolved_reason : str
        Linkage or sequence prerequisite preventing interpretation.

    Returns
    -------
    dict
        Locus assessment with retained coordinates and explicitly overlapping flags.
    """
    result = dict.fromkeys(LOCUS_SCHEMA.names)
    result.update(
        {name: hit[name] for name in ("norm", "protein_id", "record_index", "start0", "end0", "matched_sequence")}
    )
    result.update(
        {
            "representative_id": representative_id,
            "pair_id": pair_id,
            "classification": "unresolved",
            "reason": unresolved_reason,
            "valid_link": representative_id is not None and not unresolved_reason,
            "interpretable": False,
            "verified_omission": False,
            "local_substitution": False,
            "local_indel": False,
            "terminal_missing": False,
            "exact_representative_starts0": [],
            "left_anchor": False,
            "right_anchor": False,
        }
    )
    if not pair:
        return result
    member = normalize_peptide_sequence(pair["member_sequence"])
    representative = normalize_peptide_sequence(pair["representative_sequence"])
    start, end = int(hit["start0"]), int(hit["end0"])
    if not 0 <= start < end <= len(member) or member[start:end] != hit["norm"]:
        raise ValueError(f"Member exact mapping witness does not reproduce: {hit}")
    exact_starts = _exact_starts(representative, hit["norm"])
    result["exact_representative_starts0"] = exact_starts
    indices = pair["indices"]
    if indices is not None:
        columns = np.flatnonzero((indices[0] >= start) & (indices[0] < end))
        lo, hi = int(columns[0]), int(columns[-1]) + 1
        rep_indices = indices[1, lo:hi]
        rep_residues = rep_indices[rep_indices >= 0]
        result.update(
            {
                "alignment_start0": lo,
                "alignment_end0": hi,
                "representative_start0": int(rep_residues[0]) if len(rep_residues) else None,
                "representative_end0": int(rep_residues[-1]) + 1 if len(rep_residues) else None,
                "member_aligned_locus": pair["member_alignment"][lo:hi],
                "representative_aligned_locus": pair["representative_alignment"][lo:hi],
            }
        )
    if exact_starts and unresolved_reason != "representative_not_in_searched_baseline":
        result.update(
            classification="exact_retained", reason="exact_peptide_in_searched_representative_requires_reconciliation"
        )
        return result
    if unresolved_reason or pair["reason"]:
        result["reason"] = unresolved_reason or pair["reason"]
        return result
    anchor = CRITERIA["anchor_residues"]
    context = indices[:, max(0, lo - anchor) : min(indices.shape[1], hi + anchor)]
    if any(
        (a >= 0 and member[a] not in STANDARD_AMINO_ACIDS) or (b >= 0 and representative[b] not in STANDARD_AMINO_ACIDS)
        for a, b in context.T
    ):
        result["reason"] = "noncanonical_residue_in_locus_or_flanking_context"
        return result

    left_anchor, right_anchor = (
        _exact_flank_anchor(indices, member, representative, lo - anchor, lo),
        _exact_flank_anchor(indices, member, representative, hi, hi + anchor),
    )
    result.update(left_anchor=left_anchor, right_anchor=right_anchor)
    occupied = np.flatnonzero(indices[1] >= 0)
    missing_left = lo < int(occupied[0])
    missing_right = hi > int(occupied[-1]) + 1
    substitutions = any(a >= 0 and b >= 0 and member[a] != representative[b] for a, b in indices[:, lo:hi].T)
    indel = bool(np.any(indices[:, lo:hi] < 0))
    if (missing_left and right_anchor) or (missing_right and left_anchor):
        result.update(
            classification="terminal_missing",
            terminal_missing=True,
            reason="terminal_representative_gap_with_opposite_exact_anchor",
        )
    elif left_anchor and right_anchor and indel:
        result.update(
            classification="local_indel",
            local_indel=True,
            local_substitution=substitutions,
            reason="internal_gap_with_bilateral_exact_anchors",
        )
    elif left_anchor and right_anchor and substitutions:
        result.update(
            classification="local_substitution",
            local_substitution=True,
            reason="substitutions_with_bilateral_exact_anchors",
        )
    else:
        result["reason"] = "insufficient_flank_anchors_or_unresolved_local_difference"
        return result
    result.update(interpretable=True, verified_omission=True)
    return result


def _alternative(locus: dict, pair: dict) -> dict:
    member = normalize_peptide_sequence(pair["member_sequence"])
    representative = normalize_peptide_sequence(pair["representative_sequence"])
    positions, boundaries = [], set()
    next_member = int(locus["start0"])
    for a, b in pair["indices"][:, locus["alignment_start0"] : locus["alignment_end0"]].T:
        if a >= 0:
            next_member = int(a) + 1
            if b < 0 or member[a] != representative[b]:
                positions.append(int(a) - int(locus["start0"]))
        else:
            boundaries.add(next_member - int(locus["start0"]))
    start, end = locus["representative_start0"], locus["representative_end0"]
    source_cuts = boundaries | {cut for position in positions for cut in (position, position + 1)}
    source_cuts = {cut for cut in source_cuts if 0 < cut < len(locus["norm"])}
    cut_mapping = {cut: set() for cut in sorted(source_cuts)}
    member_consumed, representative_consumed = 0, 0
    for a, b in pair["indices"][:, locus["alignment_start0"] : locus["alignment_end0"]].T:
        member_consumed += int(a >= 0)
        representative_consumed += int(b >= 0)
        if member_consumed in source_cuts and 0 < representative_consumed < end - start:
            cut_mapping[member_consumed].add(representative_consumed)
    return {
        "norm": locus["norm"],
        "reference_id": locus["representative_id"],
        "sequence": pair["representative_sequence"][start:end],
        "start0": start,
        "end0": end,
        "protein_nterm": start == 0,
        "locus_id": locus["locus_id"],
        "pair_id": locus["pair_id"],
        "classification": locus["classification"],
        "distinguishing_member_positions0": positions,
        "distinguishing_member_boundaries0": sorted(boundaries),
        "distinguishing_reference_boundaries0": sorted({cut for cuts in cut_mapping.values() for cut in cuts}),
        "cut_mapping_json": json.dumps({cut: sorted(cuts) for cut, cuts in cut_mapping.items()}, sort_keys=True),
    }


class _Rows:
    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self.writer = pq.ParquetWriter(path, schema, compression="zstd")
        self.schema = schema
        self.rows = []
        self.count = 0

    def add(self, row: dict) -> None:
        self.rows.append(row)
        self.count += 1
        if len(self.rows) >= 2048:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows.clear()

    def close(self) -> None:
        self.flush()
        self.writer.close()


@lru_cache(maxsize=1)
def _aligner() -> PairwiseAligner:
    return PairwiseAligner(
        **{
            key: CRITERIA[key]
            for key in ("mode", "match_score", "mismatch_score", "open_gap_score", "extend_gap_score")
        }
    )


def _compare_task(task: dict) -> tuple[dict | None, list[dict], list[dict]]:
    protein_id, representative_id = task["protein_id"], task["representative_id"]
    direct_assignment = protein_id in task["original_member_ids"]
    route = "direct_member_assignment" if direct_assignment else "via_uhgp100_original_member"
    pair, pair_id, pair_row = {}, None, None
    if task["can_align"]:
        pair_id = hashlib.sha256(json.dumps([protein_id, representative_id]).encode()).hexdigest()
        pair = _align(task["member"], task["representative"], _aligner(), task["max_cells"])
        pair_row = {key: value for key, value in pair.items() if key != "indices"}
        pair_row.update(
            pair_id=pair_id,
            protein_id=protein_id,
            representative_id=representative_id,
            original_member_ids=task["original_member_ids"],
            searched_protein_ids=task["searched_protein_ids"],
            direct_member_assignment=direct_assignment,
            linkage_route=route,
        )
    loci, alternatives = [], []
    for hit in task["witnesses"]:
        locus = assess_locus(hit, pair, representative_id, pair_id, task["reason"])
        locus.update(direct_member_assignment=direct_assignment, linkage_route=route)
        if not direct_assignment:
            locus.update(valid_link=False, verified_omission=False)
        if (
            not pair
            and task["searched_protein_ids"]
            and any(
                hit["norm"] in normalize_peptide_sequence(sequence) for sequence in task["representative_sequences"]
            )
        ):
            locus.update(
                classification="exact_retained",
                reason="exact_peptide_in_searched_representative_requires_reconciliation",
            )
        locus["locus_id"] = hashlib.sha256(
            json.dumps(
                [
                    hit["norm"],
                    protein_id,
                    int(hit["record_index"]),
                    int(hit["start0"]),
                    int(hit["end0"]),
                    representative_id,
                ]
            ).encode()
        ).hexdigest()
        if locus["interpretable"] and locus["representative_start0"] is not None:
            alternatives.append(_alternative(locus, pair))
        loci.append(locus)
    return pair_row, loci, alternatives


def _compare_batch(tasks: tuple[dict, ...]) -> list[tuple]:
    return [_compare_task(task) for task in tasks]


def _comparisons(tasks: Iterable[dict], workers: int, batch_size: int) -> Iterator[dict]:
    """Stream completed batches with bounded memory and stable record IDs, not row order."""
    if workers == 1:
        for task in tasks:
            yield _compare_task(task)
        return
    chunks = iter(batched(tasks, batch_size, strict=False))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = set()
        for _ in range(workers * 2):
            chunk = next(chunks, None)
            if chunk is None:
                break
            pending.add(pool.submit(_compare_batch, chunk))
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pending.remove(future)
                chunk = next(chunks, None)
                if chunk is not None:
                    pending.add(pool.submit(_compare_batch, chunk))
                yield from future.result()


def _alignment_prerequisite(  # noqa: PLR0913 -- explicit immutable inputs and stage state
    *,
    conflicts: set[str],
    links_available: bool,
    member_conflicts: dict,
    member_status: dict[str, str],
    original_members: dict,
    protein_id: str,
    representative_conflicts: dict,
    representative_id: str | None,
    representatives: dict,
    searched_ids: dict,
) -> tuple:
    can_align = False
    if representative_id is None:
        reason = "authoritative_link_missing" if links_available else "authoritative_linkage_unavailable"
    elif protein_id in member_conflicts:
        reason = "conflicting_member_sequences"
    elif representative_id in representative_conflicts:
        reason = "conflicting_representative_sequences"
    elif representative_id not in representatives:
        reason = "searched_representative_sequence_missing"
    else:
        if representative_id not in searched_ids:
            reason = "representative_not_in_searched_baseline"
        elif member_status[protein_id] != "complete":
            reason = "linkage_" + member_status[protein_id]
        elif conflicts.intersection(original_members[protein_id, representative_id]):
            reason = "conflicting_original_member_membership"
        else:
            reason = ""
        can_align = True
    return can_align, reason


def _alignment_tasks(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    conflicts: set[str],
    hit_records: dict,
    hits: pd.DataFrame,
    links_available: bool,
    links_by_member: dict,
    max_alignment_cells: int,
    member_conflicts: dict,
    member_status: dict[str, str],
    members: dict[str, str],
    original_members: dict,
    representative_conflicts: dict,
    representatives: dict[str, str],
    searched_ids: dict,
) -> Iterator[dict]:
    for protein_id, indices in hits.groupby("protein_id", sort=True).indices.items():
        witnesses = [hit_records[index] for index in indices]
        if protein_id not in members:
            raise ValueError(f"Exact-matched member missing from extracted FASTA: {protein_id}")
        member = members[protein_id]
        for hit in witnesses if protein_id not in member_conflicts else []:
            start, end = int(hit["start0"]), int(hit["end0"])
            if not 0 <= start < end <= len(member) or normalize_peptide_sequence(member[start:end]) != hit["norm"]:
                raise ValueError(f"Exact mapping witness fails extracted member check: {hit}")
        member_links = links_by_member.get(protein_id, [])
        for representative_id in member_links or [None]:
            can_align, reason = _alignment_prerequisite(
                conflicts=conflicts,
                links_available=links_available,
                member_conflicts=member_conflicts,
                member_status=member_status,
                original_members=original_members,
                protein_id=protein_id,
                representative_conflicts=representative_conflicts,
                representative_id=representative_id,
                representatives=representatives,
                searched_ids=searched_ids,
            )
            yield {
                "protein_id": protein_id,
                "representative_id": representative_id,
                "witnesses": witnesses,
                "member": member,
                "representative": representatives.get(representative_id),
                "representative_sequences": representative_conflicts.get(
                    representative_id, [representatives[representative_id]]
                )
                if representative_id in representatives
                else [],
                "can_align": can_align,
                "reason": reason,
                "max_cells": max_alignment_cells,
                "original_member_ids": original_members.get((protein_id, representative_id), []),
                "searched_protein_ids": searched_ids.get(representative_id, []),
            }


def _linkage_context(*, linkage: dict, root: Path) -> tuple:
    links_available = linkage["complete"]
    linkage_status = "complete" if links_available else linkage["status"]
    _require(
        links_available or linkage_status == "unavailable",
        "Linkage is incomplete; do not interpret missing links as unavailable",
    )
    links = (
        pd.read_parquet(root / "linkage/extracted/links.parquet")
        if links_available
        else pd.DataFrame(columns=["member_id", "representative_id", "original_member_id"])
    )
    representatives, representative_conflicts = (
        _fasta(root / "linkage/extracted/representatives.fasta") if links_available else ({}, {})
    )
    coverage = (
        pd.read_parquet(root / "linkage/extracted/coverage.parquet")
        if links_available
        else pd.DataFrame(columns=["member_id", "status"])
    )
    member_status = dict(zip(coverage["member_id"], coverage["status"], strict=True))
    conflicts = (
        set(pd.read_parquet(root / "linkage/extracted/conflicts.parquet")["original_member_id"])
        if links_available
        else set()
    )
    searched = (
        pd.read_csv(root / "linkage/extracted/searched_representatives.tsv", sep="\t", dtype=str)
        if links_available
        else pd.DataFrame(columns=["representative_id", "searched_protein_id"])
    )
    searched_ids = {
        representative: sorted(set(group["searched_protein_id"]))
        for representative, group in searched.groupby("representative_id", sort=False)
    }
    _require(
        not links_available
        or set(representatives) - set(searched_ids) == set(linkage["searched_representative_audit"]["missing"]),
        "Searched-representative witnesses disagree with linkage completion audit",
    )
    links_by_member = {
        member: group["representative_id"].drop_duplicates().tolist()
        for member, group in links.groupby("member_id", sort=False)
    }
    original_members = {
        (member, representative): sorted(set(group["original_member_id"]))
        for (member, representative), group in links.groupby(["member_id", "representative_id"], sort=False)
    }
    return (
        linkage_status,
        representatives,
        representative_conflicts,
        member_status,
        conflicts,
        searched_ids,
        links_by_member,
        original_members,
        links_available,
    )


def _write_alignment_results(  # noqa: PLR0913 -- explicit immutable inputs and stage state
    *,
    batch_size: int,
    conflicts: dict,
    destination: Path,
    hits: dict,
    links_available: bool,
    links_by_member: dict,
    max_alignment_cells: int,
    member_conflicts: dict,
    member_status: dict,
    members: dict,
    original_members: dict,
    representative_conflicts: dict,
    representatives: dict,
    searched_ids: dict,
    workers: int,
) -> tuple:
    pair_rows = _Rows(destination / "pairs.parquet", PAIR_SCHEMA)
    locus_rows = _Rows(destination / "loci.parquet", LOCUS_SCHEMA)
    alternative_rows = _Rows(destination / "alternatives.parquet", ALTERNATIVE_SCHEMA)
    class_peptides: dict[str, set[str]] = {}
    reason_counts: dict[str, int] = {}
    linked_peptides, interpreted_peptides, contradictions = set(), set(), set()
    next_progress = 1000
    alignment_started = time.monotonic()
    hit_records = hits.to_dict("records")

    try:
        for pair, loci, alternatives in _comparisons(
            _alignment_tasks(
                conflicts=conflicts,
                hit_records=hit_records,
                hits=hits,
                links_available=links_available,
                links_by_member=links_by_member,
                max_alignment_cells=max_alignment_cells,
                member_conflicts=member_conflicts,
                member_status=member_status,
                members=members,
                original_members=original_members,
                representative_conflicts=representative_conflicts,
                representatives=representatives,
                searched_ids=searched_ids,
            ),
            workers,
            batch_size,
        ):
            if pair is not None:
                pair_rows.add(pair)
            for alternative in alternatives:
                alternative_rows.add(alternative)
            for locus in loci:
                locus_rows.add(locus)
                norm = locus["norm"]
                class_peptides.setdefault(locus["classification"], set()).add(norm)
                reason_counts[locus["reason"]] = reason_counts.get(locus["reason"], 0) + 1
                if locus["valid_link"]:
                    linked_peptides.add(norm)
                if locus["interpretable"]:
                    interpreted_peptides.add(norm)
                if locus["classification"] == "exact_retained":
                    contradictions.add(norm)
            if pair_rows.count >= next_progress:
                elapsed = time.monotonic() - alignment_started
                logger.info(
                    "Retained {} pairs and {} locus/link assessments in {:.1f}s ({:.1f} pairs/s); peak RSS {} KiB",
                    pair_rows.count,
                    locus_rows.count,
                    elapsed,
                    pair_rows.count / elapsed,
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                next_progress = pair_rows.count + 1000
    finally:
        pair_rows.close()
        locus_rows.close()
        alternative_rows.close()
    return (
        pair_rows,
        locus_rows,
        alternative_rows,
        class_peptides,
        reason_counts,
        linked_peptides,
        interpreted_peptides,
        contradictions,
    )


@app.command()
def run(
    output_root: Path = typer.Option(...),
    max_alignment_cells: int = typer.Option(25_000_000, min=1),
    workers: int = typer.Option(1, min=1),
    batch_size: int = typer.Option(8, min=1),
) -> None:
    """Compare every eligible locus with every authoritative searched representative."""
    started = time.monotonic()
    root = output_root.resolve()
    destination = root / "alignments"
    destination.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(destination / "alignment.log")
    complete = destination / "COMPLETE.json"
    complete.unlink(missing_ok=True)
    criteria = dict(
        CRITERIA,
        max_alignment_cells=max_alignment_cells,
        resource_limit_rule="over-limit pairs retained as unresolved, never evidence of absence",
    )
    _json(destination / "criteria.json", criteria)
    mapping_complete = json.loads((root / "mapping/COMPLETE.json").read_text())
    _require(
        bool(
            mapping_complete["complete"]
            and mapping_complete["baseline"]["complete"]
            and mapping_complete["uhgp100"]["complete"]
        ),
        "Complete baseline and UHGP100 exact scans are required before locus assessment",
    )
    linkage = json.loads((root / "linkage/extracted/COMPLETE.json").read_text())
    eligible = set(pd.read_parquet(root / "mapping/eligible.parquet", columns=["norm"])["norm"])
    hits = pd.read_parquet(root / "mapping/uhgp100_hits.parquet")
    hits = hits[hits["norm"].isin(eligible)]
    _require(set(hits["norm"]) == eligible, "Eligible population includes peptides without retained exact UHGP100 loci")
    members, member_conflicts = _fasta(root / "mapping/members.fasta", set(hits["protein_id"]))
    (
        linkage_status,
        representatives,
        representative_conflicts,
        member_status,
        conflicts,
        searched_ids,
        links_by_member,
        original_members,
        links_available,
    ) = _linkage_context(linkage=linkage, root=root)
    logger.info(
        "Assessing {} physical loci for {} peptides through {} distinct member/representative pairs",
        len(hits),
        len(eligible),
        len(original_members),
    )
    (
        pair_rows,
        locus_rows,
        alternative_rows,
        class_peptides,
        reason_counts,
        linked_peptides,
        interpreted_peptides,
        contradictions,
    ) = _write_alignment_results(
        batch_size=batch_size,
        conflicts=conflicts,
        destination=destination,
        hits=hits,
        links_available=links_available,
        links_by_member=links_by_member,
        max_alignment_cells=max_alignment_cells,
        member_conflicts=member_conflicts,
        member_status=member_status,
        members=members,
        original_members=original_members,
        representative_conflicts=representative_conflicts,
        representatives=representatives,
        searched_ids=searched_ids,
        workers=workers,
    )
    summary = {
        "status": "reconciliation_required" if contradictions else "complete",
        "eligible_peptides": len(eligible),
        "exact_member_loci": len(hits),
        "linked_peptides": len(linked_peptides),
        "interpretable_peptides": len(interpreted_peptides),
        "pairs": pair_rows.count,
        "locus_link_assessments": locus_rows.count,
        "mapped_representative_alternatives": alternative_rows.count,
        "peptide_class_counts_overlapping": {key: len(value) for key, value in sorted(class_peptides.items())},
        "locus_reason_counts": reason_counts,
        "exact_retained_contradiction_peptides": sorted(contradictions),
        "linkage_status": linkage_status,
        "linkage_prerequisite": linkage.get("prerequisite"),
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "workers": workers,
        "batch_size": batch_size,
        "worker_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "command": sys.argv,
        "criteria": str(destination / "criteria.json"),
        "mapping_completion": mapping_complete,
        "linkage_completion": linkage,
        "denominator": "unique eligible normalized peptides; classifications may overlap across loci",
    }
    _json(destination / "summary.json", summary)
    if contradictions:
        logger.error(
            "{} peptides contradict baseline exact absence; reconcile references and mapping", len(contradictions)
        )
        raise ValueError(
            "Exact retained searched-reference peptides contradict globally absent eligibility; see alignment summary"
        )
    _json(complete, summary)
    logger.info("Completed {} locus/link assessments for {} eligible peptides", locus_rows.count, len(eligible))


if __name__ == "__main__":
    app()
