"""Prepare complete original predictions for residual MMseqs retrieval.

Canonical evidence supplies each residual peptide's own original predictions.
Queries retain their complete predicted residue order, including bag positions,
with I/L normalization only. Identical queries share retrieval while the mapping
retains every peptide and literal original; no mass variants are generated.
"""

import csv
import hashlib
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

from alphanovo.utils.io import write_json_atomic
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence


def prepare_predicted_query_plan(
    directory: Path, evidence: Mapping[str, PeptideMappingEvidence], workflow: str
) -> dict:
    """Write deduplicated complete queries with every original-to-peptide link.

    Parameters
    ----------
    directory : Path
        New query output directory.
    evidence : Mapping[str, PeptideMappingEvidence]
        Canonical evidence restricted to the current residual peptide population.
    workflow : str
        Workflow-local population identifier.

    Returns
    -------
    dict
        Query sequences, peptide associations and explicit missing-origin counts.
        A peptide without an original remains available to framework inference.
    """
    associations = defaultdict(set)
    peptides = []
    for peptide, item in sorted(evidence.items()):
        originals = set(item.original_predictions)
        if any(re.fullmatch(r"[A-Z]+", original) is None for original in originals):
            raise ValueError(f"Original predictions must be literal ordered sequences for {peptide}")
        for original in originals:
            associations[original.replace("L", "I")].add((peptide, original))
        peptides.append(
            {
                "peptide": peptide,
                "original_count": len(originals),
                "query_count": len({original.replace("L", "I") for original in originals}),
                "exclusion_reason": None if originals else "no_original_prediction",
            }
        )
    directory.mkdir(parents=True, exist_ok=False)
    query_map, queries = {}, []
    with (directory / "queries.fasta").open("x") as fasta, (directory / "query_map.tsv").open("x") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("query_id", "peptide", "original_prediction"))
        for sequence, entries in sorted(associations.items()):
            query_id = "q" + hashlib.sha256(sequence.encode()).hexdigest()[:16]
            if query_id in query_map:
                raise ValueError(f"Predicted-query identifier collision: {query_id}")
            query_map[query_id] = {"peptides": sorted({peptide for peptide, _ in entries}), "length": len(sequence)}
            queries.append({"query_id": query_id, "sequence": sequence})
            fasta.write(f">{query_id}\n{sequence}\n")
            writer.writerows((query_id, peptide, original) for peptide, original in sorted(entries))
    plan = {
        "workflow": workflow,
        "policy": "complete_original_predicted_order",
        "normalization": "L_to_I",
        "residual_peptide_count": len(evidence),
        "eligible_peptide_count": sum(row["query_count"] > 0 for row in peptides),
        "query_count": len(queries),
        "association_count": sum(len(entries) for entries in associations.values()),
        "peptides": peptides,
        "queries": queries,
        "query_map": query_map,
        "outputs": ["queries.fasta", "query_map.tsv"],
    }
    write_json_atomic(plan, directory / "query_plan.json")
    return plan
