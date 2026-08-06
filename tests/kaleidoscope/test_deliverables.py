import json

import pandas as pd

import kaleidoscope.deliverables as deliverables_module
from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import Block, CoordinateMap
from kaleidoscope.deliverables import (
    PROVENANCE_COLUMNS,
    add_mapping_ids,
    annotate_psm_locations,
    build_provenance_table,
    build_psm_mapping_links,
    cast_provenance_schema,
    cast_psm_mapping_schema,
    category_public_personal,
    category_summary,
    mapping_location_summary,
    mapping_summary,
    peptide_candidates,
)
from kaleidoscope.orf import Orf, OrfLocus
from kaleidoscope.search import Hit


def _hit(pattern, orf, aa_start, match_len, resolved_seq):
    return Hit(
        pattern=pattern,
        query_sequence=pattern.replace("[", "").replace("]", ""),
        orf=orf,
        aa_start=aa_start,
        match_len=match_len,
        resolved_seq=resolved_seq,
        match_mode="resolved_sequence",
    )


def _base_psm_results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spec_idx": [0, 1, 2, 3],
            "Sequence": ["A", "A", "B", "C"],
            "Score": [0.9, -0.8, 0.5, 0.2],
            "has_target": [True, True, True, False],
            "competition_state": ["target", "target_decoy_collision", "target", "unmapped"],
            "calibration_valid": [True, False, False, False],
            "accepted": [True, False, False, False],
            "Q": [0.01, float("nan"), float("nan"), float("nan")],
            "primary_origin": ["CDS", "CDS", "IG", pd.NA],
            "compatible_origins": ['["CDS"]', '["CDS"]', '["IG"]', "[]"],
            "precursor_origins": ['["CDS"]', '["CDS"]', '["IG"]', "[]"],
            "fragment_unresolved_origins": ['["CDS"]', "[]", '["IG"]', "[]"],
            "variant_dependent": [False, False, False, False],
            "variant_compatible": [False, False, False, False],
        }
    )


_PROVENANCE_DEFAULTS = {
    "sample": "s",
    "peptide": "PEPTIDE",
    "pattern": "PEPTIDE",
    "query_sequence": "PEPTIDE",
    "resolved_seq": "PEPTIDE",
    "match_mode": "resolved_sequence",
    "length": 7,
    "max_source_score": 0.7,
    "locus_type": "genome",
    "allele_path": "reference",
    "source_record_id": "r1",
    "source_locus": "genome",
    "source_sequence_hash": "h1",
    "source_start": 0,
    "source_end": 21,
    "chrom": "1",
    "start": 0,
    "end": 21,
    "segments": "[]",
    "strand": "+",
    "frame": 0,
    "category": "CDS",
    "variant_ids": "",
    "variant_display_ids": "[]",
    "variant_supported": False,
}


def _identified_provenance(rows: list[dict[str, object]]) -> pd.DataFrame:
    filled = [{**_PROVENANCE_DEFAULTS, **row} for row in rows]
    provenance = cast_provenance_schema(pd.DataFrame(filled, columns=PROVENANCE_COLUMNS))
    provenance.insert(0, "physical_locus_id", [row["physical_locus_id"] for row in filled])
    provenance.insert(0, "mapping_id", [row["mapping_id"] for row in filled])
    return provenance.astype({"mapping_id": "string", "physical_locus_id": "string"})


def test_provenance_fans_out_rows_and_uses_explicit_max_source_score(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(gtf_path))
    coordinate_map = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, coordinate_map, is_decoy=False)
    hits = [
        _hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE"),
        _hit("PEP[TI]DE", Orf("ZPEPTIDEW", 0, locus), 1, 7, "PEPTIDE"),
    ]

    table = build_provenance_table(
        {"PEP[TI]DE": hits},
        {("PEP[TI]DE", "PEPTIDE"): 0.7},
        gtf,
        {"1": "A" * 90},
        sample="d",
    )

    assert len(table) == 2
    assert set(table["resolved_seq"]) == {"PEPTIDE"}
    assert (table["max_source_score"] == 0.7).all()
    assert "score" not in table


def test_add_mapping_ids_collapses_track_representations_only_at_physical_id(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    coordinate_map = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, coordinate_map, is_decoy=False)
    hit = _hit("PEPTIDE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE")
    table = build_provenance_table(
        {"PEPTIDE": [hit]},
        {("PEPTIDE", "PEPTIDE"): 0.7},
        GtfIndex.from_file(str(gtf_path)),
        {"1": "A" * 90},
        sample="d",
    )
    transcript = table.assign(locus_type="transcript")

    identified = add_mapping_ids(pd.concat([table, transcript], ignore_index=True))

    assert len(set(identified["mapping_id"])) == 2
    assert len(set(identified["physical_locus_id"])) == 1


def test_add_mapping_ids_distinguishes_frame_evidence(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    coordinate_map = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, coordinate_map, is_decoy=False)
    hit = _hit("PEPTIDE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE")
    table = build_provenance_table(
        {"PEPTIDE": [hit]},
        {("PEPTIDE", "PEPTIDE"): 0.7},
        GtfIndex.from_file(str(gtf_path)),
        {"1": "A" * 90},
        sample="d",
    )

    identified = add_mapping_ids(pd.concat([table, table.assign(frame=1)], ignore_index=True))

    assert len(set(identified["mapping_id"])) == 2
    assert len(set(identified["physical_locus_id"])) == 1


def test_mapping_links_keep_all_locations_without_copying_q_values(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    coordinate_map = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, coordinate_map, is_decoy=False)
    hit = _hit("PEPTIDE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE")
    provenance = add_mapping_ids(
        build_provenance_table(
            {"PEPTIDE": [hit]},
            {("PEPTIDE", "PEPTIDE"): 0.7},
            GtfIndex.from_file(str(gtf_path)),
            {"1": "A" * 90},
            sample="d",
        )
    )
    compatible = pd.DataFrame(
        {
            "spec_idx": [7],
            "Pattern": ["PEPTIDE"],
            "Sequence": ["PEPTIDE"],
            "resolved_seq": ["PEPTIDE"],
            "category": ["intronic"],
            "is_decoy": [False],
            "locus_type": ["genome"],
            "allele_path": ["reference"],
        }
    )

    links = build_psm_mapping_links(compatible, provenance)

    assert links.to_dict("records") == [
        {
            "spec_idx": 7,
            "mapping_id": provenance.loc[0, "mapping_id"],
            "physical_locus_id": provenance.loc[0, "physical_locus_id"],
        }
    ]
    assert {"Q", "accepted"}.isdisjoint(links.columns)


def test_annotate_psm_locations_emits_primary_only_for_unique_physical_locus():
    psm_results = pd.DataFrame(
        {
            "spec_idx": [0, 1],
            "primary_origin": ["CDS", "CDS"],
        }
    )
    provenance = pd.DataFrame(
        {
            "mapping_id": ["m1", "m2", "m3"],
            "category": ["CDS", "CDS", "CDS"],
            "locus_type": ["genome"] * 3,
            "variant_supported": [True, False, True],
        }
    )
    links = pd.DataFrame(
        {
            "spec_idx": [0, 1, 1],
            "mapping_id": ["m1", "m2", "m3"],
            "physical_locus_id": ["l1", "l2", "l3"],
        }
    )

    result = annotate_psm_locations(psm_results, links, provenance).set_index("spec_idx")

    assert result.loc[0, "primary_physical_locus_id"] == "l1"
    assert bool(result.loc[0, "variant_dependent"])
    assert pd.isna(result.loc[1, "primary_physical_locus_id"])
    assert bool(result.loc[1, "locus_ambiguous"])
    assert bool(result.loc[1, "variant_compatible"])
    assert not bool(result.loc[1, "variant_dependent"])


def test_variant_dependent_sees_a_reference_explanation_in_another_category():
    """A peptide the reference already explains is not variant-dependent, whatever the category.

    CDS outranks intronic, so the preferred origin is CDS and its only locus needs a variant.
    The intronic locus explains the same peptide with no variant at all, so the claim "every
    explanation needs a variant" is false. Scoping the check to the preferred origin alone made
    3 of 9 variant-dependent spectra wrong across the 8 published MPNST samples.
    """
    psm_results = pd.DataFrame({"spec_idx": [0], "primary_origin": ["CDS"]})
    provenance = pd.DataFrame(
        {
            "mapping_id": ["m1", "m2"],
            "category": ["CDS", "intronic"],
            "locus_type": ["genome", "genome"],
            "variant_supported": [True, False],
        }
    )
    links = pd.DataFrame(
        {
            "spec_idx": [0, 0],
            "mapping_id": ["m1", "m2"],
            "physical_locus_id": ["l1", "l2"],
        }
    )

    result = annotate_psm_locations(psm_results, links, provenance).set_index("spec_idx")

    assert not bool(result.loc[0, "variant_dependent"])
    # The preferred origin does carry variant evidence, so compatible keeps its own scope.
    assert bool(result.loc[0, "variant_compatible"])


def _fan_out_case() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    provenance = _identified_provenance(
        [
            {"mapping_id": "m1", "physical_locus_id": "l1"},
            {"mapping_id": "m2", "physical_locus_id": "l2"},
            {
                "mapping_id": "m3",
                "physical_locus_id": "l3",
                "pattern": "OTHER",
                "query_sequence": "OTHER",
                "resolved_seq": "OTHER",
            },
            {"mapping_id": "m4", "physical_locus_id": "l4", "allele_path": "alternate"},
        ]
    )
    compatible = pd.DataFrame(
        {
            "spec_idx": [5, 5, 6, 7],
            "Pattern": ["PEPTIDE", "OTHER", "PEPTIDE", "PEPTIDE"],
            "Sequence": ["PEPTIDE", "OTHER", "PEPTIDE", "PEPTIDE"],
            "resolved_seq": ["PEPTIDE", "OTHER", "PEPTIDE", "PEPTIDE"],
            "category": ["CDS", "CDS", "CDS", "CDS"],
            "locus_type": ["genome", "genome", "genome", "genome"],
            "allele_path": ["reference", "reference", "reference", "reference"],
            "is_decoy": [False, False, False, True],
        }
    )
    expected = cast_psm_mapping_schema(
        pd.DataFrame(
            {
                "spec_idx": [5, 5, 5, 6, 6],
                "mapping_id": ["m1", "m2", "m3", "m1", "m2"],
                "physical_locus_id": ["l1", "l2", "l3", "l1", "l2"],
            }
        )
    )
    return compatible, provenance, expected


def test_mapping_links_fan_out_to_every_provenance_row_in_provenance_order():
    compatible, provenance, expected = _fan_out_case()

    pd.testing.assert_frame_equal(build_psm_mapping_links(compatible, provenance), expected)


def test_mapping_links_survive_repacking_the_join_key_before_it_can_overflow(monkeypatch):
    monkeypatch.setattr(deliverables_module, "_PACKED_KEY_SPAN", 32)
    compatible, provenance, expected = _fan_out_case()

    pd.testing.assert_frame_equal(build_psm_mapping_links(compatible, provenance), expected)


def test_annotate_psm_locations_summarizes_many_one_and_no_mappings_with_a_missing_locus():
    provenance = _identified_provenance(
        [
            {"mapping_id": "m1", "physical_locus_id": "l1", "variant_supported": True},
            {"mapping_id": "m2", "physical_locus_id": "l1", "locus_type": "transcript"},
            {
                "mapping_id": "m3",
                "physical_locus_id": "l2",
                "category": "IG",
                "locus_type": "airr",
                "variant_supported": True,
            },
            {"mapping_id": "m4", "physical_locus_id": "l3", "variant_supported": True},
        ]
    )
    links = cast_psm_mapping_schema(
        pd.DataFrame(
            {
                "spec_idx": [0, 0, 0, 1, 2, 4],
                "mapping_id": ["m1", "m2", "m4", "m3", "m1", "m4"],
                "physical_locus_id": ["l1", "l1", "l3", "l2", pd.NA, "l3"],
            }
        )
    )
    psm_results = pd.DataFrame(
        {
            "spec_idx": [0, 1, 2, 3, 4],
            "primary_origin": pd.array(["CDS", "IG", "CDS", "CDS", pd.NA], dtype="string"),
        }
    )

    result = annotate_psm_locations(psm_results, links, provenance)

    pd.testing.assert_frame_equal(
        result,
        pd.DataFrame(
            {
                "spec_idx": [0, 1, 2, 3, 4],
                "primary_origin": pd.array(["CDS", "IG", "CDS", "CDS", pd.NA], dtype="string"),
                "n_target_mappings": [3, 1, 1, 0, 1],
                "n_target_physical_loci": [2, 1, 0, 0, 1],
                "n_primary_mappings": [3, 1, 1, 0, 0],
                "n_primary_physical_loci": [2, 1, 0, 0, 0],
                "primary_physical_locus_id": pd.array([pd.NA, "l2", pd.NA, pd.NA, pd.NA], dtype="string"),
                "locus_ambiguous": [True, False, False, False, False],
                "variant_compatible": [True, False, True, False, False],
                "variant_dependent": [False, False, True, False, False],
            }
        ),
    )


def test_mapping_summary_counts_spectrum_states_without_score_gate():
    summary = mapping_summary(_base_psm_results(), raw_n=6, rank0_n=5, q_cutoff=0.01)
    counts = dict(zip(summary["metric"], summary["count"], strict=True))

    assert counts["input_prediction_rows"] == 6
    assert counts["rank0_psms"] == 5
    assert counts["length_valid_psms"] == 4
    assert counts["mapped_psms_before_fdr"] == 3
    assert counts["target_decoy_collision_psms"] == 1
    assert counts["calibration_failed_psms"] == 1
    assert counts["accepted_psms_after_fdr"] == 1
    assert counts["accepted_peptides_after_fdr"] == 1


def test_mapping_location_summary_separates_mappings_loci_and_spectrum_links():
    psm_results = _base_psm_results()
    links = pd.DataFrame(
        {
            "spec_idx": [0, 0, 1],
            "mapping_id": ["m1", "m2", "m1"],
            "physical_locus_id": ["l1", "l1", "l1"],
        }
    )
    provenance = pd.DataFrame(
        {
            "mapping_id": ["m1", "m2", "m3"],
            "physical_locus_id": ["l1", "l1", "l2"],
        }
    )

    summary = mapping_location_summary(psm_results, links, provenance, q_cutoff=0.01)
    counts = dict(zip(summary["metric"], summary["count"], strict=True))

    assert counts == {
        "target_mappings_before_fdr": 3,
        "physical_loci_before_fdr": 2,
        "psm_mapping_links_before_fdr": 3,
        "target_mappings_after_fdr": 2,
        "physical_loci_after_fdr": 1,
        "psm_mapping_links_after_fdr": 2,
    }


def test_category_tables_use_accepted_psm_state():
    psm_results = _base_psm_results()
    psm_results.loc[0, ["variant_dependent", "variant_compatible"]] = True
    links = pd.DataFrame({"spec_idx": [0], "mapping_id": ["m1"], "physical_locus_id": ["l1"]})
    provenance = pd.DataFrame({"mapping_id": ["m1"], "category": ["CDS"], "variant_supported": [True]})

    split = category_public_personal(psm_results).set_index("category")
    summary = category_summary(psm_results, links, provenance)

    assert split.loc["CDS", "n_spectra"] == 1
    assert split.loc["CDS", "variant_dependent_spectra"] == 1
    assert summary.to_dict("records") == [{"category": "CDS", "variant_supported": True, "count": 1}]


def test_peptide_candidates_use_only_accepted_psms_for_reported_origin():
    psm_results = _base_psm_results()
    psm_results.loc[1, ["primary_origin", "compatible_origins"]] = ["IG", '["IG"]']
    candidates = peptide_candidates(psm_results).set_index("peptide")

    assert (candidates.loc["A", "n_spectra"], candidates.loc["A", "max_score"]) == (2, 0.9)
    assert bool(candidates.loc["A", "mapped"])
    assert bool(candidates.loc["A", "accepted"])
    assert candidates.loc["A", "origin"] == "CDS"
    assert json.loads(candidates.loc["A", "compatible_origins"]) == ["CDS", "IG"]
    assert not bool(candidates.loc["C", "mapped"])
    assert pd.isna(candidates.loc["C", "origin"])


def test_genomic_provenance_does_not_infer_ig_from_gtf(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text(
        '1\ts\tgene\t1\t30\t.\t+\t.\tgene_biotype "IG_C_gene";\n'
        '1\ts\tCDS\t1\t30\t.\t+\t0\ttranscript_id "tx"; gene_biotype "IG_C_gene";\n'
    )
    coordinate_map = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, coordinate_map, is_decoy=False)
    hit = _hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE")

    table = build_provenance_table(
        {"PEP[TI]DE": [hit]},
        {("PEP[TI]DE", "PEPTIDE"): 0.7},
        GtfIndex.from_file(str(gtf_path)),
        {"1": "A" * 120},
        sample="sample-a",
    )

    assert table.loc[0, "category"] == "CDS"


def test_provenance_table_empty_keeps_schema():
    coordinate_map = CoordinateMap("1", [Block(0, 30, "1", 0, "match", None)])
    decoy = OrfLocus("genome", "+", 0, 30, coordinate_map, is_decoy=True)
    table = build_provenance_table(
        {"MK": [_hit("MK", Orf("MK", 0, decoy), 0, 2, "MK")]},
        {("MK", "MK"): 0.5},
        GtfIndex(),
        {},
        sample="d",
    )

    assert table.empty
    assert {"sample", "peptide", "pattern", "resolved_seq", "category", "variant_supported"} <= set(table.columns)


def test_build_provenance_table_resolved_seq_is_il_canonical(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    coordinate_map = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, coordinate_map, is_decoy=False)
    hits = [_hit("PEPTLDE", Orf("XPEPTLDEY", 0, locus), 1, 7, "PEPTLDE")]

    table = build_provenance_table(
        {"PEPTLDE": hits},
        {("PEPTLDE", "PEPTLDE"): 0.8},
        GtfIndex.from_file(str(gtf_path)),
        {"1": "A" * 90},
        sample="d",
    )

    assert table.iloc[0]["resolved_seq"] == "PEPTIDE"


def test_reference_mitochondrial_provenance_is_not_variant_supported():
    coordinate_map = CoordinateMap("MT", [Block(0, 6, "MT", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 6, coordinate_map, is_decoy=False)
    hit = _hit("MW", Orf("MW", 0, locus), 0, 2, "MW")

    table = build_provenance_table(
        {"MW": [hit]},
        {("MW", "MW"): 0.8},
        GtfIndex(),
        {"MT": "ATATGA"},
        sample="sample-a",
    )

    assert table.loc[0, "allele_path"] == "reference"
    assert not table.loc[0, "variant_supported"]


def test_provenance_emits_half_open_multipart_segments(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text('1\ts\tgene\t1\t20\t.\t+\t.\tgene_biotype "protein_coding";\n')
    coordinate_map = CoordinateMap(
        "1",
        [
            Block(0, 3, "1", 0, "match", None),
            Block(3, 3, "1", 10, "match", None),
        ],
    )
    hit = _hit("MA", Orf("MA", 0, OrfLocus("transcript", "+", 0, 6, coordinate_map)), 0, 2, "MA")

    table = build_provenance_table(
        {"MA": [hit]},
        {("MA", "MA"): 0.8},
        GtfIndex.from_file(str(gtf_path)),
        {"1": "A" * 20},
        sample="sample-a",
    )

    assert (table.loc[0, "start"], table.loc[0, "end"]) == (0, 13)
    assert json.loads(table.loc[0, "segments"]) == [
        {"chrom": "1", "start": 0, "end": 3},
        {"chrom": "1", "start": 10, "end": 13},
    ]


def test_insertion_start_uses_event_coordinate_for_annotation_and_segments(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text(
        '1\ts\tgene\t7\t20\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\tCDS\t7\t20\t.\t+\t0\ttranscript_id "tx"; gene_biotype "protein_coding";\n'
    )
    coordinate_map = CoordinateMap(
        "1",
        [
            Block(0, 3, "1", 6, "ins", "v1"),
            Block(3, 3, "1", 6, "match", None),
        ],
    )
    hit = _hit("MA", Orf("MA", 0, OrfLocus("genome", "+", 0, 6, coordinate_map)), 0, 2, "MA")

    table = build_provenance_table(
        {"MA": [hit]},
        {("MA", "MA"): 0.8},
        GtfIndex.from_file(str(gtf_path)),
        {"1": "A" * 20},
        sample="sample-a",
    )

    assert table.loc[0, "category"] == "CDS"
    assert json.loads(table.loc[0, "segments"]) == [
        {"chrom": "1", "start": 6, "end": 6},
        {"chrom": "1", "start": 6, "end": 9},
    ]
    assert table.loc[0, "allele_path"] == "alternate"


def test_provenance_uses_hit_query_sequence_and_pair_score():
    coordinate_map = CoordinateMap("1", [Block(0, 21, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 21, coordinate_map)
    hit = Hit(
        pattern="PEP[TI]DE",
        query_sequence="PEPITDE",
        orf=Orf("PEPTIDE", 0, locus),
        aa_start=0,
        match_len=7,
        resolved_seq="PEPTIDE",
        match_mode="bag_resolved",
    )

    table = build_provenance_table(
        {hit.pattern: [hit]},
        {(hit.pattern, hit.query_sequence): 0.73},
        GtfIndex(),
        {"1": "A" * 21},
        sample="sample-a",
    )

    assert table.loc[0, "peptide"] == "PEPITDE"
    assert table.loc[0, "max_source_score"] == 0.73
    assert table.loc[0, "match_mode"] == "bag_resolved"


def test_collapse_match_modes_preserves_both_evidence_paths():
    table = pd.DataFrame(
        {
            "pattern": ["P[N]K", "P[N]K", "OTHER"],
            "query_sequence": ["PNK", "PNK", "OTHER"],
            "resolved_seq": ["PNK", "PNK", "OTHER"],
            "match_mode": ["resolved_sequence", "bag_resolved", "resolved_sequence"],
        }
    )

    collapsed = deliverables_module.collapse_match_modes(table).set_index("pattern")

    assert collapsed.loc["P[N]K", "match_mode"] == "both"
    assert collapsed.loc["OTHER", "match_mode"] == "resolved_sequence"


def test_location_counts_come_only_from_accepted_spectra():
    """Published locus and mapping counts must not inherit anything from rejected spectra.

    Error control is per spectrum, so these collapsed counts inherit the PSM error rate only if
    every link they count belongs to an accepted spectrum. A rejected spectrum's mappings leaking
    in would break that inheritance silently: no exception, just a larger number.
    """
    psm_results = _base_psm_results()
    psm_mappings = pd.DataFrame(
        {
            "spec_idx": [0, 0, 1, 2, 3],
            "mapping_id": ["m0", "m1", "m2", "m3", "m4"],
            "physical_locus_id": ["l0", "l1", "l2", "l3", "l4"],
        }
    )
    provenance = pd.DataFrame(
        {
            "mapping_id": ["m0", "m1", "m2", "m3", "m4"],
            "physical_locus_id": ["l0", "l1", "l2", "l3", "l4"],
        }
    )

    summary = mapping_location_summary(psm_results, psm_mappings, provenance, q_cutoff=0.01).set_index("metric")[
        "count"
    ]

    # Only spec_idx 0 is accepted, and it carries exactly two mappings at two distinct loci.
    assert summary["target_mappings_after_fdr"] == 2
    assert summary["physical_loci_after_fdr"] == 2
    assert summary["psm_mapping_links_after_fdr"] == 2
    # The before-FDR counts see everything, so the pair together proves the filter is doing work.
    assert summary["target_mappings_before_fdr"] == 5
    assert summary["physical_loci_before_fdr"] == 5
