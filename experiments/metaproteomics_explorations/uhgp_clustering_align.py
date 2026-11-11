"""Compare peptide locations in UHGP proteins with their cluster representatives.

Each UHGP100 protein carrying an eligible peptide is aligned globally with every
UHGP90 representative it is linked to (Biopython ``PairwiseAligner``, I/L
normalized). A pair is interpretable when the optimal alignment is unique and
covers both proteins with high identity. A peptide location is then classified
from the aligned columns: a substitution or an indel needs five exact,
gap-free residues on both sides, and a missing terminus needs five on the
opposite side. Locations whose peptide still occurs in a searched
representative are exact retentions and contradict the baseline absence.
Residues outside the standard amino acids next to a location leave it
unresolved. Classes describe sequence differences only.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from Bio import SeqIO
from Bio.Align import PairwiseAligner
from loguru import logger

from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import STANDARD_AMINO_ACIDS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.metaproteome_inputs import write_json

ALIGNER = {
    "mode": "global",
    "match_score": 2.0,
    "mismatch_score": -1.0,
    "open_gap_score": -10.0,
    "extend_gap_score": -0.5,
}
MINIMUM_PAIRED_IDENTITY = 0.8
MINIMUM_SHORTER_PAIRED_COVERAGE = 0.8
ANCHOR_RESIDUES = 5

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
        ("start0", pa.int64()),
        ("end0", pa.int64()),
        ("representative_id", pa.string()),
        ("pair_id", pa.string()),
        ("locus_id", pa.string()),
        ("classification", pa.string()),
        ("reason", pa.string()),
        ("valid_link", pa.bool_()),
        ("direct_member_assignment", pa.bool_()),
        ("interpretable", pa.bool_()),
        ("verified_omission", pa.bool_()),
        ("local_substitution", pa.bool_()),
        ("local_indel", pa.bool_()),
        ("terminal_missing", pa.bool_()),
        ("alignment_start0", pa.int64()),
        ("alignment_end0", pa.int64()),
        ("representative_start0", pa.int64()),
        ("representative_end0", pa.int64()),
    ]
)


def _fasta(path: Path, requested_ids: set[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    sequences, conflicts = {}, {}
    with Path(path).open() as handle:
        for record in SeqIO.parse(handle, "fasta"):
            if record.id not in requested_ids:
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
    elif identity < MINIMUM_PAIRED_IDENTITY:
        result["reason"] = "low_paired_identity"
    elif result["shorter_paired_coverage"] < MINIMUM_SHORTER_PAIRED_COVERAGE:
        result["reason"] = "low_shorter_protein_paired_coverage"
    return result


def _exact_flank_anchor(indices: np.ndarray, member: str, representative: str, left: int, right: int) -> bool:
    return (
        left >= 0
        and right <= indices.shape[1]
        and all(a >= 0 and b >= 0 and member[a] == representative[b] for a, b in indices[:, left:right].T)
    )


def assess_locus(
    hit: dict, pair: dict, representative_id: str | None, pair_id: str | None, unresolved_reason: str = ""
) -> dict:
    """Check whether a peptide location differs from the linked cluster representative.

    Parameters
    ----------
    hit : dict
        Matching peptide, UHGP protein identifier and peptide positions.
    pair : dict
        Full-protein comparison from the configured established aligner.
    representative_id, pair_id : str or None
        Representative from the UHGP membership table and saved alignment identifier.
    unresolved_reason : str
        Reason a missing link or sequence prevents comparison.

    Returns
    -------
    dict
        Peptide positions and comparison results; more than one result flag can apply.
    """
    result = dict.fromkeys(LOCUS_SCHEMA.names)
    result.update({name: hit[name] for name in ("norm", "protein_id", "start0", "end0")})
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
        }
    )
    if not pair:
        return result
    member = normalize_peptide_sequence(pair["member_sequence"])
    representative = normalize_peptide_sequence(pair["representative_sequence"])
    start, end = int(hit["start0"]), int(hit["end0"])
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
            }
        )
    if hit["norm"] in representative:
        result.update(
            classification="exact_retained", reason="exact_peptide_in_searched_representative_requires_reconciliation"
        )
        return result
    if unresolved_reason or pair["reason"]:
        result["reason"] = unresolved_reason or pair["reason"]
        return result
    anchor = ANCHOR_RESIDUES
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


@lru_cache(maxsize=1)
def _aligner() -> PairwiseAligner:
    return PairwiseAligner(**ALIGNER)


def _compare_task(task: dict) -> tuple[dict | None, list[dict]]:
    protein_id, representative_id = task["protein_id"], task["representative_id"]
    direct_assignment = protein_id in task["original_member_ids"]
    route = "direct_member_assignment" if direct_assignment else "via_uhgp100_original_member"
    pair, pair_id, pair_row = {}, None, None
    if task["can_align"]:
        pair_id = json.dumps([protein_id, representative_id], separators=(",", ":"))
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
    loci = []
    for hit in task["witnesses"]:
        locus = assess_locus(hit, pair, representative_id, pair_id, task["reason"])
        locus["direct_member_assignment"] = direct_assignment
        if not direct_assignment:
            locus.update(valid_link=False, verified_omission=False)
        if (
            not pair
            and task["representative"] is not None
            and hit["norm"] in normalize_peptide_sequence(task["representative"])
        ):
            locus.update(
                classification="exact_retained",
                reason="exact_peptide_in_searched_representative_requires_reconciliation",
            )
        locus["locus_id"] = json.dumps(
            [
                hit["norm"],
                protein_id,
                int(hit["record_index"]),
                int(hit["start0"]),
                int(hit["end0"]),
                representative_id,
            ],
            separators=(",", ":"),
        )
        loci.append(locus)
    return pair_row, loci


def _unalignable_reason(protein_id: str, representative_id: str | None, lookups: dict) -> str | None:
    if representative_id is None:
        return "authoritative_link_missing"
    if protein_id in lookups["member_conflicts"]:
        return "conflicting_member_sequences"
    if representative_id not in lookups["representatives"]:
        return "searched_representative_sequence_missing"
    return None


def _linkage_caveat(protein_id: str, representative_id: str, lookups: dict) -> str:
    status = lookups["member_status"][protein_id]
    if status != "complete":
        return "linkage_" + status
    if lookups["conflicts"].intersection(lookups["original_members"][protein_id, representative_id]):
        return "conflicting_original_member_membership"
    return ""


def _tasks(root: Path, hits: pd.DataFrame, max_alignment_cells: int) -> list[dict]:
    members, member_conflicts = _fasta(root / "mapping/members.fasta", set(hits["protein_id"]))
    linkage = root / "linkage/extracted"
    representatives = parse_fasta(linkage / "representatives.fasta")
    links = pd.read_parquet(linkage / "links.parquet")
    coverage = pd.read_parquet(linkage / "coverage.parquet")
    lookups = {
        "member_conflicts": member_conflicts,
        "representatives": representatives,
        "member_status": dict(zip(coverage["member_id"], coverage["status"], strict=True)),
        "conflicts": set(pd.read_parquet(linkage / "conflicts.parquet")["original_member_id"]),
        "original_members": {
            key: sorted(set(group["original_member_id"]))
            for key, group in links.groupby(["member_id", "representative_id"], sort=False)
        },
    }
    links_by_member = {
        member: group["representative_id"].drop_duplicates().tolist()
        for member, group in links.groupby("member_id", sort=False)
    }
    hit_records = hits.to_dict("records")
    tasks = []
    for protein_id, indices in hits.groupby("protein_id", sort=True).indices.items():
        for representative_id in links_by_member.get(protein_id, [None]):
            reason = _unalignable_reason(protein_id, representative_id, lookups)
            can_align = reason is None
            if can_align:
                reason = _linkage_caveat(protein_id, representative_id, lookups)
            tasks.append(
                {
                    "protein_id": protein_id,
                    "representative_id": representative_id,
                    "witnesses": [hit_records[index] for index in indices],
                    "member": members[protein_id],
                    "representative": representatives.get(representative_id),
                    "can_align": can_align,
                    "reason": reason,
                    "max_cells": max_alignment_cells,
                    "original_member_ids": lookups["original_members"].get((protein_id, representative_id), []),
                    "searched_protein_ids": [representative_id] if representative_id in representatives else [],
                }
            )
    return tasks


def _summary(eligible: set[str], hits: pd.DataFrame, pairs: list, loci: list) -> dict:
    table = pd.DataFrame(loci, columns=["norm", "classification", "reason", "valid_link", "interpretable"])
    return {
        "eligible_peptides": len(eligible),
        "exact_member_loci": len(hits),
        "linked_peptides": int(table.loc[table.valid_link.astype(bool), "norm"].nunique()),
        "interpretable_peptides": int(table.loc[table.interpretable.astype(bool), "norm"].nunique()),
        "pairs": len(pairs),
        "locus_link_assessments": len(loci),
        "peptide_class_counts_overlapping": {
            key: int(value) for key, value in table.groupby("classification")["norm"].nunique().items()
        },
        "locus_reason_counts": {key: int(value) for key, value in table["reason"].value_counts().items()},
        "exact_retained_contradiction_peptides": sorted(
            table.loc[table.classification.eq("exact_retained"), "norm"].unique()
        ),
    }


def run(root: Path, *, workers: int, max_alignment_cells: int) -> None:
    """Compare each peptide location with its linked UHGP90 representatives.

    Parameters
    ----------
    root : Path
        Clustering directory with ``mapping/`` and ``linkage/extracted/`` results.
    workers : int
        Alignment processes.
    max_alignment_cells : int
        Largest member-by-representative length product aligned; larger pairs stay unresolved.

    Raises
    ------
    ValueError
        If an eligible peptide occurs exactly in a searched representative, which
        contradicts its absence from the baseline.
    """
    destination = root / "alignments"
    destination.mkdir()
    eligible = set(pd.read_parquet(root / "mapping/eligible.parquet", columns=["norm"])["norm"])
    hits = pd.read_parquet(root / "mapping/uhgp100_hits.parquet")
    hits = hits[hits["norm"].isin(eligible)]
    tasks = _tasks(root, hits, max_alignment_cells)
    logger.info("Aligning {} member/representative tasks for {} loci", len(tasks), len(hits))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(_compare_task, tasks, chunksize=8))
    pairs = [pair for pair, _ in results if pair is not None]
    loci = [locus for _, task_loci in results for locus in task_loci]
    for rows, schema, name in ((pairs, PAIR_SCHEMA, "pairs"), (loci, LOCUS_SCHEMA, "loci")):
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), destination / f"{name}.parquet", compression="zstd")
    summary = _summary(eligible, hits, pairs, loci)
    write_json(destination / "summary.json", summary)
    if summary["exact_retained_contradiction_peptides"]:
        raise ValueError("Eligible peptides occur exactly in searched representatives; see alignments/summary.json")
