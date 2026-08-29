"""Germline comparison uses the matched repertoire sequence or unresolved-region pattern."""

import importlib
from pathlib import Path

import pandas as pd

stage06 = importlib.import_module("06_compare_germline")


def test_germline_evidence_is_read_from_the_published_record_parquet(tmp_path: Path) -> None:
    records = pd.DataFrame(
        [
            {
                "sequence_id": "r1",
                "sequence_alignment_aa": "AAAPEPTIDEZZ",
                "germline_alignment_aa": "AAAPEPTVDEZZ",
                "v_call": "IGHV1",
                "j_call": "IGHJ1",
            },
            {
                "sequence_id": "r2",
                "sequence_alignment_aa": "OTHER",
                "germline_alignment_aa": "OTHER",
                "v_call": "IGHV2",
                "j_call": "IGHJ2",
            },
        ]
    )
    records.to_parquet(tmp_path / "Ind1.ig.records.parquet", index=False)

    evidence = stage06.extract_germline(tmp_path, 1, {"r1"})

    assert evidence == {"r1": ("AAAPEPTIDEZZ", "AAAPEPTVDEZZ", "IGHV1", "IGHJ1")}


def test_mass_equivalent_germline_placement_uses_the_matched_sequence() -> None:
    records = [("AAAPEPTGGKZZ", "AAAPEPTGGKZZ", "IGHV1", "IGHJ1")]

    result = stage06.nearest_germline("PEPTGGK", "mass_equivalent", records)

    assert result["min_subs"] == 0
    assert result["n_scored"] == 1


def test_unresolved_region_germline_placement_uses_its_witness() -> None:
    records = [("AAAMASTEREDKFZZ", "AAAMASTEREDKFZZ", "IGHV1", "IGHJ1")]

    result = stage06.nearest_germline("MASTER[KDE]F", "anchor_bag", records)

    assert result["min_subs"] == 0
    assert result["n_scored"] == 1


def test_record_limit_selects_the_same_group_heads_before_airr_scanning() -> None:
    matches = pd.DataFrame(
        [
            {"individual": 1, "peptide": "A", "sequence_id": "a1"},
            {"individual": 1, "peptide": "B", "sequence_id": "b1"},
            {"individual": 1, "peptide": "A", "sequence_id": "a2"},
            {"individual": 2, "peptide": "A", "sequence_id": "c1"},
            {"individual": 1, "peptide": "B", "sequence_id": "b2"},
            {"individual": 1, "peptide": "A", "sequence_id": "a3"},
            {"individual": 2, "peptide": "A", "sequence_id": "c2"},
            {"individual": 2, "peptide": "A", "sequence_id": "c3"},
        ]
    )
    legacy_indices = {
        index
        for _, donor_rows in matches.groupby("individual")
        for _, peptide_rows in donor_rows.groupby("peptide")
        for index in peptide_rows.head(2).index
    }

    selected = stage06.limit_match_records(matches, 2)

    assert set(selected.index) == legacy_indices
    assert selected["sequence_id"].tolist() == ["a1", "b1", "a2", "c1", "b2", "c2"]
