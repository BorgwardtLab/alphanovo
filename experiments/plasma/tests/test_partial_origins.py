from pathlib import Path

import pandas as pd

from experiments.plasma.fasta_match import QuerySet
from experiments.plasma.partial_origins import (
    ExpandedPresence,
    assign_relaxed_origins,
    expanded_presence,
    mapping_summary,
    query_patterns,
)


def test_expanded_mapping_requires_resolved_offsets_and_bag_composition(tmp_path: Path) -> None:
    peptide = "MASTERKDEFGH"
    pattern = "MASTER[KDE]FGH"
    queries = QuerySet(peptides={peptide}, bags={peptide: pattern}, modified={})
    peptide_patterns, _ = query_patterns(queries)
    wrong_bag = tmp_path / "wrong.fasta"
    wrong_bag.write_text(">wrong\nXXMASTERQQQFGHXX\n>collapsed\nXXMASTERFGHXX\n")
    matching_bag = tmp_path / "matching.fasta"
    matching_bag.write_text(">matching\nXXMASTEREDKFGHXX\n")

    assert peptide_patterns == {peptide: pattern}
    assert expanded_presence(queries, [wrong_bag]).found == set()
    assert expanded_presence(queries, [matching_bag]).anchor_bag == {peptide}


def test_expanded_mapping_includes_full_mass_equivalent_variants(tmp_path: Path) -> None:
    peptide = "AAAANAAAA"
    queries = QuerySet(peptides={peptide}, bags={}, modified={})
    fasta = tmp_path / "mass.fasta"
    fasta.write_text(">mass-equivalent\nKAAAAGGAAAAR\n")

    assert expanded_presence(queries, [fasta]).mass_equivalent == {peptide}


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

    cds = ExpandedPresence(exact={"BOTHMATCH"}, anchor_bag=set(), mass_equivalent=set())
    ig = ExpandedPresence(exact=set(), anchor_bag={"BOTHMATCH"}, mass_equivalent={"IGONLYPEP"})
    assigned = assign_relaxed_origins(origins, patterns, cds, ig)
    by_peptide = assigned.set_index("peptide")

    assert by_peptide.loc["STRICTCDS", ["relaxed_origin", "mapping"]].tolist() == ["CDS", "strict"]
    assert by_peptide.loc["BOTHMATCH", ["relaxed_origin", "mapping"]].tolist() == ["CDS", "partial"]
    assert by_peptide.loc["IGONLYPEP", ["relaxed_origin", "mapping"]].tolist() == ["IG", "partial"]
    assert by_peptide.loc["NOHITPEPT", ["relaxed_origin", "mapping"]].tolist() == ["unassigned", "unassigned"]

    summary = mapping_summary(assigned, inputs={"origins": "fixture"})
    assert summary["partial_evidence"] == {"CDS": 1, "IG": 2, "both": 1, "CDS_only": 0, "IG_only": 1}
    assert summary["partial_assignment"] == {"CDS": 1, "IG": 1, "unassigned": 1}
    assert summary["relation"] == "exact + anchor-bag composition + full mass-equivalent expansion"
    assert summary["evidence_by_layer"] == {
        "CDS": {"exact": 1, "anchor_bag": 0, "mass_equivalent": 0},
        "IG": {"exact": 0, "anchor_bag": 1, "mass_equivalent": 1},
    }
    assert summary["relaxed_origins"] == {"CDS": 2, "IG": 1, "unassigned": 1}
