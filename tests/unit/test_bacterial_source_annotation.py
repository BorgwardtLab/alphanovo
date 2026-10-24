"""Bacterial source exclusions use all retained taxa and retain reversed controls."""

import pandas as pd
import pytest
import yaml

from experiments.dark_immunopeptidome.source_screen import _bacterial_evidence, _bacterial_matches, main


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
def test_source_matches_survive_nonexcluded_first_subject(retained_hits, subjects, source_genera):
    query_map, metadata, chunk = retained_hits
    chunk.write_text(f"q0\t0\t2\t{subjects}\n")
    matches, unmapped = _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"}, source_genera)
    assert not unmapped
    assert [(r["protein"], r["min_substitutions"]) for r in matches] == [("MGYG2_2", 0)]


def test_mass_equivalent_source_survives_exact_other_taxon_and_reverse_is_separate(retained_hits, source_genera):
    query_map, metadata, chunk = retained_hits
    chunk.write_text("q0\t0\t1\tMGYG1_1\nq1\t0\t1\tMGYG2_2\nqr\t0\t1\tMGYG2_3\n")
    matches, unmapped = _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"}, source_genera)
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


def test_ordinary_sequence_mismatch_is_not_mass_equivalence(retained_hits, source_genera):
    query_map, metadata, chunk = retained_hits
    chunk.write_text("q0\t1\t1\tMGYG2_2\n")
    assert _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"}, source_genera) == ([], set())


def test_missing_query_coverage_fails(retained_hits, source_genera):
    query_map, metadata, chunk = retained_hits
    with pytest.raises(ValueError, match="source-screen population"):
        _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA", "group2": "OTHER"}, source_genera)


def test_unknown_taxonomy_is_recorded_without_hiding_known_source(retained_hits, source_genera):
    query_map, metadata, chunk = retained_hits
    chunk.write_text("q0\t0\t2\tUNKNOWN_1,MGYG2_2\n")
    matches, unmapped = _bacterial_matches(query_map, [chunk], metadata, {"group1": "AAWERGDIDA"}, source_genera)
    assert unmapped == {"UNKNOWN"}
    assert [row["protein"] for row in matches] == ["MGYG2_2"]


def test_source_delivery_preserves_strings_missing_values_order_and_all_subjects(tmp_path, source_genera):
    package, analysis, blast = (tmp_path / name for name in ("package", "analysis", "blast"))
    package.mkdir()
    analysis.mkdir()
    (blast / "queries").mkdir(parents=True)
    (blast / "reduced/uhgp100").mkdir(parents=True)
    groups = pd.DataFrame(
        {
            "accession": ["g2", "g1"],
            "sequence": ["VVVV", "AAAA"],
            "class": ["novel", "novel"],
            "n_plates_confirmed": ["1", "2"],
            "evidence": ["NA", ""],
            "code": ["001", "002"],
        }
    )
    groups.to_csv(package / "appended_groups.csv", index=False)
    queries = pd.DataFrame(
        {
            "qseqid": ["q2", "q1", "r2", "r1"],
            "accession": ["g2", "g1", "g2", "g1"],
            "sequence": ["VVVV", "AAAA", "VVVV", "AAAA"],
            "direction": ["forward", "forward", "reverse", "reverse"],
            "depth": [0, 0, 0, 0],
        }
    )
    queries.to_csv(blast / "queries/query_map.tsv", sep="\t", index=False)
    queries.loc[queries.direction.eq("forward")].to_csv(analysis / "per_peptide.tsv", sep="\t", index=False)
    queries.assign(constructs="", bovine_proteome="").to_csv(
        analysis / "reference_gap_per_group.tsv", sep="\t", index=False
    )
    (blast / "reduced/uhgp100/hits.tsv").write_text("q1\t0\t2\tMGYG1_1,MGYG1_2\n")
    taxonomy = tmp_path / "taxonomy.tsv"
    pd.DataFrame({"Genome": ["MGYG1"], "Lineage": ["g__Phyllobacterium"]}).to_csv(taxonomy, sep="\t", index=False)
    (tmp_path / "layout.yaml").write_text("{}\n")
    config = tmp_path / "figures.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "layout": "layout.yaml",
                "source_screen": {
                    "inputs": {
                        "package": "package",
                        "analysis": "analysis",
                        "blast_root": "blast",
                        "uhgp_metadata": "taxonomy.tsv",
                    },
                    "outputs": {"directory": "out"},
                    "settings": {"genera": source_genera},
                },
            }
        )
    )
    main(config)
    delivered = pd.read_csv(tmp_path / "out/appended_groups.csv", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(delivered[groups.columns], groups)
    assert delivered.source_matches.tolist() == ["", "Phyllobacterium / Rhizobiales"]
    evidence = pd.read_csv(tmp_path / "out/source_matches.csv", keep_default_na=False)
    assert evidence.protein_examples.tolist() == ["MGYG1_1;MGYG1_2"]
    assert pd.read_csv(tmp_path / "out/candidate_shortlist.csv").accession.tolist() == ["g2"]
