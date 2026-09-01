from pathlib import Path

import pandas as pd

from experiments.plasma.fasta_match import QuerySet
from experiments.plasma.partial_origins import (
    anchor_bag_presence,
    assign_relaxed_origins,
    mapping_summary,
    query_patterns,
)


def test_anchor_bag_mapping_requires_resolved_offsets_and_bag_composition(tmp_path: Path) -> None:
    peptide = "MASTERKDEFGH"
    pattern = "MASTER[KDE]FGH"
    queries = QuerySet(peptides={peptide}, bags={peptide: pattern}, modified={})
    peptide_patterns, pattern_peptides = query_patterns(queries)
    wrong_bag = tmp_path / "wrong.fasta"
    wrong_bag.write_text(">wrong\nXXMASTERQQQFGHXX\n>collapsed\nXXMASTERFGHXX\n")
    matching_bag = tmp_path / "matching.fasta"
    matching_bag.write_text(">matching\nXXMASTEREDKFGHXX\n")

    assert peptide_patterns == {peptide: pattern}
    assert anchor_bag_presence(pattern_peptides, [wrong_bag]) == set()
    assert anchor_bag_presence(pattern_peptides, [matching_bag]) == {peptide}


def test_relaxed_origins_use_cds_priority_and_leave_strict_assignments_unchanged() -> None:
    origins = pd.DataFrame(
        [
            {"peptide": "STRICTCDS", "origin": "CDS", "sharing": "shared_reference"},
            {"peptide": "BOTHMATCH", "origin": "unassigned", "sharing": "none"},
            {"peptide": "IGONLYPEP", "origin": "unassigned", "sharing": "none"},
            {"peptide": "NOHITPEPT", "origin": "unassigned", "sharing": "none"},
        ]
    )
    patterns = {peptide: peptide for peptide in origins["peptide"]}

    assigned = assign_relaxed_origins(origins, patterns, {"BOTHMATCH"}, {"BOTHMATCH", "IGONLYPEP"})
    by_peptide = assigned.set_index("peptide")

    assert by_peptide.loc["STRICTCDS", ["relaxed_origin", "mapping"]].tolist() == ["CDS", "strict"]
    assert by_peptide.loc["BOTHMATCH", ["relaxed_origin", "mapping"]].tolist() == ["CDS", "partial"]
    assert by_peptide.loc["IGONLYPEP", ["relaxed_origin", "mapping"]].tolist() == ["IG", "partial"]
    assert by_peptide.loc["NOHITPEPT", ["relaxed_origin", "mapping"]].tolist() == ["unassigned", "unassigned"]

    summary = mapping_summary(assigned, inputs={"origins": "fixture"})
    assert summary["partial_evidence"] == {"CDS": 1, "IG": 2, "both": 1, "CDS_only": 0, "IG_only": 1}
    assert summary["partial_assignment"] == {"CDS": 1, "IG": 1, "unassigned": 1}
    assert summary["relation"] == "anchor-bag composition at fixed offsets"
    assert summary["relaxed_origins"] == {"CDS": 2, "IG": 1, "unassigned": 1}
