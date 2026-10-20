"""Bacterial source exclusions use all retained taxa and retain reversed controls."""

import pandas as pd
import pytest

from experiments.dark_immunopeptidome.source_screen import _bacterial_evidence, _bacterial_matches


@pytest.fixture
def retained_hits(tmp_path):
    query_map = tmp_path / "query_map.tsv"
    pd.DataFrame(
        {
            "qseqid": ["q0", "q1", "qr"],
            "accession": ["group1"] * 3,
            "direction": ["forward", "forward", "reverse"],
            "depth": [0, 1, 0],
            "sequence": ["AAWERGDIDA", "AAWERDGIDA", "ADIDGREWAA"],
        }
    ).to_csv(query_map, sep="\t", index=False)
    metadata = tmp_path / "taxonomy.tsv"
    pd.DataFrame({"Genome": ["MGYG1", "MGYG2"], "Lineage": ["g__Acinetobacter", "g__Phyllobacterium"]}).to_csv(
        metadata, sep="\t", index=False
    )
    chunk = tmp_path / "chunk.tsv"
    return query_map, metadata, chunk


@pytest.mark.parametrize("subjects", ["MGYG1_1,MGYG2_2", "MGYG2_2,MGYG1_1"])
def test_source_matches_survive_nonexcluded_first_subject(retained_hits, subjects):
    query_map, metadata, chunk = retained_hits
    chunk.write_text(f"q0\t0\t2\t{subjects}\n")
    matches, unmapped = _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"})
    assert not unmapped
    assert [(r["protein"], r["min_substitutions"]) for r in matches] == [("MGYG2_2", 0)]


def test_mass_equivalent_source_survives_exact_other_taxon_and_reverse_is_separate(retained_hits):
    query_map, metadata, chunk = retained_hits
    chunk.write_text("q0\t0\t1\tMGYG1_1\nq1\t0\t1\tMGYG2_2\nqr\t0\t1\tMGYG2_3\n")
    matches, unmapped = _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"})
    assert not unmapped
    assert {(r["direction"], r["min_substitutions"], r["protein"]) for r in matches} == {
        ("forward", 1, "MGYG2_2"),
        ("reverse", 0, "MGYG2_3"),
    }
    evidence = _bacterial_evidence(matches)
    assert len(evidence) == 1
    assert evidence[0]["match_type"] == "mass_equivalent"
    assert evidence[0]["min_substitutions"] == 1
    assert evidence[0]["protein_examples"] == "MGYG2_2"


def test_ordinary_sequence_mismatch_is_not_mass_equivalence(retained_hits):
    query_map, metadata, chunk = retained_hits
    chunk.write_text("q0\t1\t1\tMGYG2_2\n")
    assert _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"}) == ([], set())


def test_missing_query_coverage_fails(retained_hits):
    query_map, metadata, chunk = retained_hits
    with pytest.raises(ValueError, match="source-screen population"):
        _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA", "group2": "OTHER"})


def test_unknown_taxonomy_is_recorded_without_hiding_known_source(retained_hits):
    query_map, metadata, chunk = retained_hits
    chunk.write_text("q0\t0\t2\tUNKNOWN_1,MGYG2_2\n")
    matches, unmapped = _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"})
    assert unmapped == {"UNKNOWN"}
    assert [row["protein"] for row in matches] == ["MGYG2_2"]
