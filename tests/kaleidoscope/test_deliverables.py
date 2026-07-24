import json

import pandas as pd

import kaleidoscope.deliverables as deliverables_module
from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import Block, CoordinateMap
from kaleidoscope.deliverables import (
    build_provenance_table,
    category_public_personal,
    category_summary,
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


def test_category_summary_counts():
    table = pd.DataFrame(
        {
            "peptide": ["A", "B", "C"],
            "category": ["CDS", "CDS", "intronic"],
            "variant_supported": [False, True, False],
        }
    )
    summ = category_summary(table)
    cds = summ[summ["category"] == "CDS"]
    assert int(cds["count"].sum()) == 2


def test_provenance_fans_out_one_row_per_locus(tmp_path):
    # one pattern, two target loci (same resolved_seq at two positions) -> two rows, copied score
    g = tmp_path / "g.gtf"
    g.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(g))
    cm = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, cm, is_decoy=False)
    hits = [
        _hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE"),
        _hit("PEP[TI]DE", Orf("ZPEPTIDEW", 0, locus), 1, 7, "PEPTIDE"),
    ]
    # ref must cover the resolved coords: _variant_supported reads ref[chrom][pos]
    t = build_provenance_table({"PEP[TI]DE": hits}, {("PEP[TI]DE", "PEPTIDE"): 0.7}, gtf, {"1": "A" * 90}, sample="d")
    assert len(t) == 2
    assert set(t["resolved_seq"]) == {"PEPTIDE"}
    assert (t["score"] == 0.7).all()
    assert (t["peptide"] == "PEPTIDE").all()
    assert (t["pattern"] == "PEP[TI]DE").all()


def test_genomic_provenance_does_not_infer_ig_from_gtf(tmp_path):
    g = tmp_path / "g.gtf"
    g.write_text(
        '1\ts\tgene\t1\t30\t.\t+\t.\tgene_biotype "IG_C_gene";\n1\ts\tCDS\t1\t30\t.\t+\t0\tgene_biotype "IG_C_gene";\n'
    )
    gtf = GtfIndex.from_file(str(g))
    coordinate_map = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, coordinate_map, is_decoy=False)
    hit = _hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE")
    table = build_provenance_table(
        {"PEP[TI]DE": [hit]},
        {("PEP[TI]DE", "PEPTIDE"): 0.7},
        gtf,
        {"1": "A" * 120},
        sample="sample-a",
    )
    assert table.loc[0, "category"] == "CDS"


def test_provenance_table_empty_keeps_schema():
    cm = CoordinateMap("1", [Block(0, 30, "1", 0, "match", None)])
    by_pat = {"MK": [_hit("MK", Orf("MK", 0, OrfLocus("genome", "+", 0, 30, cm, is_decoy=True)), 0, 2, "MK")]}
    t = build_provenance_table(by_pat, {("MK", "MK"): 0.5}, GtfIndex(), {}, sample="d")
    assert len(t) == 0
    assert {"sample", "peptide", "pattern", "resolved_seq", "match_mode", "category", "variant_supported"} <= set(
        t.columns
    )


def test_mapping_summary_reports_raw_counts_before_and_after_fdr():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B", "C"], "Score": [0.9, 0.8, 0.5, 0.2]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A", "B"],
            "category": ["IG", "IG", "intronic"],
            "Q_realization": [0.001, 0.001, 0.5],
            "accepted": [True, True, False],
            "variant_ids": ["", "", ""],
            "locus_type": ["airr", "airr", "genome"],
            "score": [0.9, 0.9, 0.5],
        }
    )

    summary = mapping_summary(psms, prov, raw_n=6, q_cutoff=0.01)
    counts = dict(zip(summary["metric"], summary["count"], strict=True))

    assert counts == {
        "input_psms": 6,
        "length_valid_psms": 4,
        "score_passing_psms": 4,
        "mapped_psms_before_fdr": 3,
        "accepted_psms_after_fdr": 2,
        "length_valid_peptides": 3,
        "score_passing_peptides": 3,
        "mapped_peptides_before_fdr": 2,
        "accepted_peptides_after_fdr": 1,
        "mapping_rows_before_fdr": 3,
        "mapping_rows_after_fdr": 2,
    }


def test_mapping_summary_uses_q_value_from_assigned_origin():
    psms = pd.DataFrame({"Sequence": ["A"], "Score": [0.9]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A"],
            "category": ["IG", "intronic"],
            "Q_realization": [0.5, 0.001],
            "accepted": [False, True],
            "variant_ids": ["", ""],
            "locus_type": ["airr", "genome"],
            "score": [0.9, 0.9],
        }
    )

    summary = mapping_summary(psms, prov, raw_n=1, q_cutoff=0.01)
    counts = summary.set_index("metric")["count"]

    assert counts["mapped_psms_before_fdr"] == 1
    assert counts["accepted_psms_after_fdr"] == 0


def test_mapping_summary_applies_score_gate_before_fdr_counts():
    psms = pd.DataFrame({"Sequence": ["A", "B", "C", "D"], "Score": [0.95, 0.5, 0.95, 0.95]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "B", "C"],
            "category": ["CDS", "CDS", "CDS"],
            "Q_realization": [0.001, 0.001, 0.5],
            "accepted": [True, False, False],
            "variant_ids": ["", "", ""],
            "locus_type": ["genome", "genome", "genome"],
            "score": [0.95, 0.5, 0.95],
        }
    )

    summary = mapping_summary(psms, prov, raw_n=5, q_cutoff=0.01, min_score=0.9)
    counts = summary.set_index("metric")["count"]

    assert counts["score_passing_psms"] == 3
    assert counts["mapped_psms_before_fdr"] == 2
    assert counts["accepted_psms_after_fdr"] == 1


def _split_fixture():
    # Cp public (no variant), Cv personal (variant), Cm mixed (canonical + variant), Up public
    # 3'UTR, and Ix assigned from AIRR.
    psms = pd.DataFrame({"Sequence": ["Cp"] * 3 + ["Cv"] * 2 + ["Cm"] * 2 + ["Up"] + ["Ix"] * 4, "Score": 0.9})
    prov = pd.DataFrame(
        {
            "peptide": ["Cp", "Cv", "Cm", "Cm", "Up", "Ix"],
            "category": ["CDS", "CDS", "CDS", "CDS", "3'UTR", "IG"],
            "Q_realization": [0.001] * 6,
            "variant_ids": ["", "rs1", "rs3", "", "", ""],
            "locus_type": ["genome", "genome", "genome", "genome", "genome", "airr"],
        }
    )
    return psms, prov


def test_category_public_personal_reports_all_personal_category():
    psms = pd.DataFrame({"Sequence": ["Pv", "Pv", "Pv"], "Score": 0.9})
    prov = pd.DataFrame(
        {
            "peptide": ["Pv"],
            "category": ["intronic"],
            "Q_realization": [0.001],
            "variant_ids": ["rs9"],
            "locus_type": ["genome"],
        }
    )

    table = category_public_personal(psms, prov, q_cutoff=0.01).set_index("category")

    assert table.loc["intronic", "n_spectra"] == 3
    assert table.loc["intronic", "personal_strict_spectra"] == 3
    assert table.loc["intronic", "personal_inclusive_spectra"] == 3


def test_category_public_personal_table_reports_both_definitions():
    psms, prov = _split_fixture()
    tab = category_public_personal(psms, prov, q_cutoff=0.01).set_index("category")
    cds = tab.loc["CDS"]
    assert (cds.n_spectra, cds.n_peptides) == (7, 3)  # Cp3 + Cv2 + Cm2
    # strict: only Cv has every realization variant-carrying (Cm has a canonical realization)
    assert (cds.personal_strict_spectra, cds.personal_strict_peptides) == (2, 1)
    # inclusive: Cv + Cm (Cm has one variant realization) -> 3x more
    assert (cds.personal_inclusive_spectra, cds.personal_inclusive_peptides) == (4, 2)
    utr = tab.loc["3'UTR"]
    assert (utr.n_spectra, utr.personal_strict_spectra, utr.personal_inclusive_spectra) == (1, 0, 0)  # all-public
    ig = tab.loc["IG"]
    assert (ig.n_spectra, ig.personal_strict_spectra, ig.personal_inclusive_spectra) == (4, 0, 0)


def test_category_public_personal_applies_score_floor_to_spectra_and_peptides():
    psms, prov = _split_fixture()
    psms["Score"] = [
        0.95,
        0.80,
        0.70,  # Cp: one passing spectrum
        0.89,
        0.88,  # Cv: no passing spectra, so the peptide disappears
        0.99,
        0.20,  # Cm: one passing spectrum
        0.10,  # Up: no passing spectra
        0.99,
        0.20,
        0.10,
        0.10,  # Ix: one passing spectrum
    ]

    tab = category_public_personal(psms, prov, q_cutoff=0.01, min_score=0.9).set_index("category")

    assert set(tab.index) == {"CDS", "IG"}
    cds = tab.loc["CDS"]
    assert (cds.n_spectra, cds.n_peptides) == (2, 2)
    assert (cds.personal_strict_spectra, cds.personal_strict_peptides) == (0, 0)
    assert (cds.personal_inclusive_spectra, cds.personal_inclusive_peptides) == (1, 1)
    assert (tab.loc["IG", "n_spectra"], tab.loc["IG", "n_peptides"]) == (1, 1)


def test_mapping_summary_counts_only_the_passing_pattern():
    psms = pd.DataFrame(
        {
            "Sequence": ["A", "A", "A"],
            "Pattern": ["low-score", "accepted", "rejected"],
            "Score": [0.5, 0.95, 0.95],
        }
    )
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A", "A"],
            "pattern": ["low-score", "accepted", "rejected"],
            "category": ["CDS", "CDS", "IG"],
            "Q_realization": [0.001, 0.001, 0.5],
            "accepted": [False, True, False],
            "variant_ids": ["", "", ""],
            "locus_type": ["airr", "airr", "airr"],
            "score": [0.5, 0.95, 0.95],
        }
    )

    summary = mapping_summary(psms, prov, raw_n=3, q_cutoff=0.01, min_score=0.9).set_index("metric")

    assert summary.loc["mapped_psms_before_fdr", "count"] == 2
    assert summary.loc["accepted_psms_after_fdr", "count"] == 1
    assert summary.loc["accepted_peptides_after_fdr", "count"] == 1


def test_peptide_candidates_include_unmapped_predictions():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B"], "Score": [0.9, 0.8, 0.7]})
    prov = pd.DataFrame(
        {
            "peptide": ["A"],
            "Q_realization": [0.001],
            "accepted": [True],
            "category": ["IG"],
        }
    )
    candidates = peptide_candidates(psms, prov).set_index("peptide")
    assert (candidates.loc["A", "n_spectra"], candidates.loc["A", "max_score"]) == (2, 0.9)
    assert bool(candidates.loc["A", "mapped"])
    assert bool(candidates.loc["A", "accepted"])
    assert candidates.loc["A", "origin"] == "IG"
    assert candidates.loc["A", "min_q_realization"] == 0.001
    assert not bool(candidates.loc["B", "mapped"])
    assert not bool(candidates.loc["B", "accepted"])
    assert pd.isna(candidates.loc["B", "origin"])
    assert pd.isna(candidates.loc["B", "min_q_realization"])


def test_peptide_candidates_use_status_from_assigned_origin():
    psms = pd.DataFrame({"Sequence": ["A"], "Score": [0.9]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A"],
            "category": ["IG", "intronic"],
            "Q_realization": [0.5, 0.001],
            "accepted": [False, True],
        }
    )
    candidate = peptide_candidates(psms, prov).iloc[0]
    assert candidate["origin"] == "IG"
    assert candidate["min_q_realization"] == 0.5
    assert not bool(candidate["accepted"])


def test_build_provenance_table_resolved_seq_il_canonical(tmp_path):
    # resolved_seq must be I/L-canonical so it is a stable Q_realization join key consistent with
    # parallel._reduce which also stores normalize_il(h.resolved_seq).
    g = tmp_path / "g.gtf"
    g.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(g))
    cm = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, cm, is_decoy=False)
    # resolved_seq contains "L" — provenance row must store the I/L-normalized form ("I")
    hits = [_hit("PEPTLDE", Orf("XPEPTLDEY", 0, locus), 1, 7, "PEPTLDE")]
    t = build_provenance_table({"PEPTLDE": hits}, {("PEPTLDE", "PEPTLDE"): 0.8}, gtf, {"1": "A" * 90}, sample="d")
    assert len(t) == 1
    assert t.iloc[0]["resolved_seq"] == "PEPTIDE"


def test_provenance_emits_half_open_multipart_segments(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text('1\ts\tgene\t1\t20\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(gtf_path))
    coordinate_map = CoordinateMap(
        "1",
        [
            Block(0, 3, "1", 0, "match", None),
            Block(3, 3, "1", 10, "match", None),
        ],
    )
    hit = _hit("MA", Orf("MA", 0, OrfLocus("transcript", "+", 0, 6, coordinate_map)), 0, 2, "MA")

    table = build_provenance_table({"MA": [hit]}, {("MA", "MA"): 0.8}, gtf, {"1": "A" * 20}, sample="sample-a")

    assert table.loc[0, "start"] == 0
    assert table.loc[0, "end"] == 13
    assert json.loads(table.loc[0, "segments"]) == [
        {"chrom": "1", "start": 0, "end": 3},
        {"chrom": "1", "start": 10, "end": 13},
    ]
    assert table.loc[0, "allele_path"] == "reference"


def test_insertion_start_uses_event_coordinate_for_annotation_and_segments(tmp_path):
    gtf_path = tmp_path / "g.gtf"
    gtf_path.write_text(
        '1\ts\tgene\t7\t20\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\tCDS\t7\t20\t.\t+\t0\tgene_biotype "protein_coding";\n'
    )
    gtf = GtfIndex.from_file(str(gtf_path))
    coordinate_map = CoordinateMap(
        "1",
        [
            Block(0, 3, "1", 6, "ins", "v1"),
            Block(3, 3, "1", 6, "match", None),
        ],
    )
    hit = _hit("MA", Orf("MA", 0, OrfLocus("genome", "+", 0, 6, coordinate_map)), 0, 2, "MA")

    table = build_provenance_table({"MA": [hit]}, {("MA", "MA"): 0.8}, gtf, {"1": "A" * 20}, sample="sample-a")

    assert table.loc[0, "category"] == "CDS"
    assert table.loc[0, "start"] == 6
    assert table.loc[0, "end"] == 9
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
    assert table.loc[0, "score"] == 0.73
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
