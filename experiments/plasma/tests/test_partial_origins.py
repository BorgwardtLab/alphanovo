from pathlib import Path

import pandas as pd

from experiments.plasma.fasta_match import QuerySet
from experiments.plasma.partial_origins import (
    assign_relaxed_origins,
    mapping_summary,
    query_patterns,
    wildcard_presence,
)


def test_wildcard_mapping_requires_resolved_offsets_but_ignores_bag_contents(tmp_path: Path) -> None:
    peptide = "MASTERKDEFGH"
    pattern = "MASTER[KDE]FGH"
    queries = QuerySet(peptides={peptide}, bags={peptide: pattern}, modified={})
    peptide_patterns, pattern_peptides = query_patterns(queries)
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(">match\nXXMASTERQQQFGHXX\n>collapsed\nXXMASTERFGHXX\n")

    matches = wildcard_presence(pattern_peptides, [fasta])

    assert peptide_patterns == {peptide: pattern}
    assert matches == {peptide}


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
    assert summary["relaxed_origins"] == {"CDS": 2, "IG": 1, "unassigned": 1}
