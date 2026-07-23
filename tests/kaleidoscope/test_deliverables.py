import json

import pandas as pd

from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import Block, CoordinateMap
from kaleidoscope.deliverables import (
    build_provenance_table,
    category_public_personal,
    category_summary,
    cohort_funnel_edges,
    collapse_single_class_forks,
    ig_peptide_counts,
    peptide_candidates,
    sankey_figure,
    spectrum_funnel_edges,
)
from kaleidoscope.orf import Orf, OrfLocus
from kaleidoscope.search import Hit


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
        Hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE", False),
        Hit("PEP[TI]DE", Orf("ZPEPTIDEW", 0, locus), 1, 7, "PEPTIDE", False),
    ]
    # ref must cover the resolved coords: _variant_supported reads ref[chrom][pos]
    t = build_provenance_table(
        {"PEP[TI]DE": hits}, {"PEP[TI]DE": 0.7}, {"PEP[TI]DE": "PEPTIDE"}, gtf, {"1": "A" * 90}, sample="d"
    )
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
    hit = Hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus), 1, 7, "PEPTIDE", False)
    table = build_provenance_table(
        {"PEP[TI]DE": [hit]},
        {"PEP[TI]DE": 0.7},
        {"PEP[TI]DE": "PEPTIDE"},
        gtf,
        {"1": "A" * 120},
        sample="sample-a",
    )
    assert table.loc[0, "category"] == "CDS"


def test_provenance_table_empty_keeps_schema():
    cm = CoordinateMap("1", [Block(0, 30, "1", 0, "match", None)])
    by_pat = {"MK": [Hit("MK", Orf("MK", 0, OrfLocus("genome", "+", 0, 30, cm, is_decoy=True)), 0, 2, "MK", False)]}
    t = build_provenance_table(by_pat, {"MK": 0.5}, {"MK": "MK"}, GtfIndex(), {}, sample="d")
    assert len(t) == 0
    assert {"sample", "peptide", "pattern", "resolved_seq", "order_unverified", "category", "variant_supported"} <= set(
        t.columns
    )


def test_spectrum_funnel_handles_fanned_out_provenance():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B", "C"], "Score": [0.9, 0.8, 0.5, 0.2]})
    # A appears twice (two loci); the funnel must not crash and must count A's two spectra once
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A", "B"],
            "category": ["IG", "IG", "intronic"],
            "Q_realization": [0.001, 0.001, 0.5],
            "variant_ids": ["", "", ""],
            "locus_type": ["airr", "airr", "genome"],
        }
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=6, q_cutoff=0.01, min_len=7, max_len=40)}
    lp = "length pass (7-40 aa)"  # cutoff baked into the length-gate node label
    assert edges[("acquired", lp)] == 4
    assert edges[("acquired", "length filtered")] == 2
    assert edges[(lp, "unmapped")] == 1  # C is unmapped
    assert edges[(lp, "mapped")] == 3  # A's two spectra + B all mapped
    assert edges[("mapped", "accepted")] == 2  # A's two spectra pass FDR
    assert edges[("mapped", "FDR filtered")] == 1  # B mapped but Q>0.01
    assert edges[("accepted", "IG")] == 2  # A is AIRR-assigned and flows from accepted


def test_funnel_uses_q_value_from_assigned_origin():
    psms = pd.DataFrame({"Sequence": ["A"], "Score": [0.9]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A"],
            "category": ["IG", "intronic"],
            "Q_realization": [0.5, 0.001],
            "variant_ids": ["", ""],
            "locus_type": ["airr", "genome"],
        }
    )
    edges = {
        (source, target): count
        for source, target, count in spectrum_funnel_edges(psms, prov, raw_n=1, q_cutoff=0.01, min_len=1, max_len=40)
    }
    assert edges[("mapped", "FDR filtered")] == 1
    assert ("accepted", "IG") not in edges


def test_spectrum_funnel_score_gate_after_length():
    # the score gate is a QC step right after length: length pass -> {score pass, low score}; only
    # score-passing spectra flow to map/FDR. accepted = score>=0.9 AND FDR-pass.
    # A: 0.95, maps, FDR-pass -> accepted. B: 0.5, maps -> dropped at score gate (low score).
    # C: 0.95, maps, FDR-fail -> FDR filtered. D: 0.95, unmapped.
    psms = pd.DataFrame({"Sequence": ["A", "B", "C", "D"], "Score": [0.95, 0.5, 0.95, 0.95]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "B", "C"],  # D absent -> unmapped
            "category": ["CDS", "CDS", "CDS"],
            "Q_realization": [0.001, 0.001, 0.5],
            "variant_ids": ["", "", ""],
            "locus_type": ["genome", "genome", "genome"],
        }
    )
    edges = {
        (s, t): c
        for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=5, q_cutoff=0.01, min_len=1, max_len=40, min_score=0.9)
    }
    lp, sp = "length pass (1-40 aa)", "score pass (>=0.9)"
    assert edges[(lp, sp)] == 3 and edges[(lp, "low score (<0.9)")] == 1  # 4 = 3 score-pass + 1 (B)
    assert edges[(sp, "mapped")] == 2 and edges[(sp, "unmapped")] == 1  # A,C map; D unmapped (B dropped earlier)
    assert ("length pass (1-40 aa)", "mapped") not in edges  # map flows from score-pass, not length-pass
    assert edges[("mapped", "accepted")] == 1  # A only
    assert edges[("mapped", "FDR filtered")] == 1  # C
    assert edges[("accepted", "CDS")] == 1


def test_spectrum_funnel_no_score_gate_by_default():
    psms = pd.DataFrame({"Sequence": ["A", "B"], "Score": [0.95, 0.2]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "B"],
            "category": ["CDS", "CDS"],
            "Q_realization": [0.001, 0.001],
            "variant_ids": ["", ""],
            "locus_type": ["genome", "genome"],
        }
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=2, q_cutoff=0.01, min_len=1, max_len=40)}
    assert ("length pass (1-40 aa)", "mapped") in edges  # no score gate when min_score=0 (default)
    assert not any(("score" in t or "low score" in t) for _, t in edges)
    assert edges[("mapped", "accepted")] == 2  # both accepted on FDR alone (score ignored)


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


def test_spectrum_funnel_splits_non_ig_public_personal():
    psms, prov = _split_fixture()
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=12, q_cutoff=0.01, min_len=1, max_len=40)}
    assert edges[("accepted", "CDS")] == 7  # Cp3 + Cv2 + Cm2
    assert edges[("accepted", "IG")] == 4
    assert edges[("accepted", "3'UTR")] == 1
    assert edges[("CDS", "CDS public")] == 5  # Cp3 + Cm2 (Cm has a canonical realization -> public)
    assert edges[("CDS", "CDS personal")] == 2  # Cv only
    # forks are fully partitioned (both edges always emitted), so each category is conserved
    assert edges[("CDS", "CDS public")] + edges[("CDS", "CDS personal")] == edges[("accepted", "CDS")]
    assert (
        edges[("3'UTR", "3'UTR public")] == 1 and edges[("3'UTR", "3'UTR personal")] == 0
    )  # all-public, but partitioned
    assert ("IG", "IG public") not in edges and ("IG", "IG personal") not in edges


def test_collapse_single_class_forks_for_display():
    edges = [
        ("accepted", "CDS", 9),
        ("CDS", "CDS public", 7),
        ("CDS", "CDS personal", 2),
        ("accepted", "ncRNA", 4),
        ("ncRNA", "ncRNA public", 4),
        ("ncRNA", "ncRNA personal", 0),
        ("IG", "shared peptides", 5),  # IG sharing fork is left untouched
    ]
    out = {(s, t) for s, t, _ in collapse_single_class_forks(edges)}
    assert ("CDS", "CDS public") in out and ("CDS", "CDS personal") in out  # both classes -> keep fork
    assert ("ncRNA", "ncRNA public") not in out and ("ncRNA", "ncRNA personal") not in out  # all-public -> leaf
    assert ("accepted", "ncRNA") in out  # leaf still carries the total
    assert ("IG", "shared peptides") in out


def test_spectrum_funnel_all_personal_category_partitioned():
    # a category where every peptide is variant-supported stays a single leaf after display-collapse,
    # but is still fully partitioned (public 0 / personal N) in the raw edges and the table.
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
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=3, q_cutoff=0.01, min_len=1, max_len=40)}
    assert edges[("intronic", "intronic personal")] == 3 and edges[("intronic", "intronic public")] == 0
    tab = category_public_personal(psms, prov, q_cutoff=0.01).set_index("category")
    assert tab.loc["intronic", "n_spectra"] == 3
    assert tab.loc["intronic", "personal_strict_spectra"] == 3  # all variant -> personal under both defs
    assert tab.loc["intronic", "personal_inclusive_spectra"] == 3


def test_cohort_funnel_non_ig_fork_conserves_across_samples():
    # sample A forks CDS (public 3 / personal 2); sample B has CDS all-public (public 4 / personal 0).
    # Per-sample edges are fully partitioned, so the cohort sum conserves.
    fa = pd.DataFrame(
        {"source": ["accepted", "CDS", "CDS"], "target": ["CDS", "CDS public", "CDS personal"], "count": [5, 3, 2]}
    )
    fb = pd.DataFrame(
        {"source": ["accepted", "CDS", "CDS"], "target": ["CDS", "CDS public", "CDS personal"], "count": [4, 4, 0]}
    )
    edges = {(s, t): c for s, t, c in cohort_funnel_edges([fa, fb], [])}
    assert edges[("accepted", "CDS")] == 9
    assert edges[("CDS", "CDS public")] == 7 and edges[("CDS", "CDS personal")] == 2
    assert edges[("CDS", "CDS public")] + edges[("CDS", "CDS personal")] == edges[("accepted", "CDS")]  # no loss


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


def test_outputs_require_score_and_q_to_pass_on_the_same_pattern():
    psms = pd.DataFrame(
        {
            "Sequence": ["A", "A"],
            "Pattern": ["low-score", "high-score"],
            "Score": [0.5, 0.95],
        }
    )
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A"],
            "pattern": ["low-score", "high-score"],
            "category": ["IG", "IG"],
            "Q_realization": [0.001, 0.5],
            "variant_ids": ["", ""],
            "locus_type": ["airr", "airr"],
        }
    )

    edges = {
        (source, target): count
        for source, target, count in spectrum_funnel_edges(
            psms,
            prov,
            raw_n=2,
            q_cutoff=0.01,
            min_len=1,
            max_len=40,
            min_score=0.9,
        )
    }
    assert edges[("mapped", "accepted")] == 0
    assert edges[("mapped", "FDR filtered")] == 1
    assert category_public_personal(psms, prov, q_cutoff=0.01, min_score=0.9).empty
    assert ig_peptide_counts(psms, prov, q_cutoff=0.01, min_score=0.9).empty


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


def test_ig_counts_dedup_fanned_out_peptide():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B"], "Score": [0.9, 0.8, 0.5]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A", "B"],
            "category": ["IG", "IG", "intronic"],
            "Q_realization": [0.001, 0.001, 0.5],
            "variant_ids": ["", "", ""],
            "locus_type": ["airr", "airr", "genome"],
        }
    )
    out = ig_peptide_counts(psms, prov, q_cutoff=0.01)
    assert dict(zip(out["peptide"], out["n_spectra"], strict=True)) == {"A": 2}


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


def test_cohort_funnel_edges_splits_shared_and_sample_exclusive():
    # Each sample's accepted->IG edge must equal that sample's IG table. The sub-level purely
    # re-splits the funnel total: sample 0 = P3+X2 = 5, sample 1 = P1+Y3 = 4.
    f1 = pd.DataFrame(
        {
            "source": ["acquired", "length pass", "accepted"],
            "target": ["length pass", "accepted", "IG"],
            "count": [10, 5, 5],
        }
    )
    f2 = pd.DataFrame(
        {
            "source": ["acquired", "length pass", "accepted"],
            "target": ["length pass", "accepted", "IG"],
            "count": [10, 4, 4],
        }
    )
    ig1 = pd.DataFrame({"peptide": ["P", "X"], "n_spectra": [3, 2]})  # P shared, X sample-exclusive
    ig2 = pd.DataFrame({"peptide": ["P", "Y"], "n_spectra": [1, 3]})  # P shared, Y sample-exclusive
    edges = {}
    for s, t, c in cohort_funnel_edges([f1, f2], [ig1, ig2]):
        edges[s, t] = c
    assert edges[("accepted", "IG")] == 9
    assert edges[("IG", "shared peptides")] == 4  # P: 3 + 1 (in >=2 samples)
    assert edges[("IG", "sample-exclusive peptides")] == 5  # X (2) + Y (3), single-sample
    assert edges[("acquired", "length pass")] == 20  # non-IG edges summed across samples


def test_cohort_funnel_edges_ig_mismatch_fails_loud():
    """The IG sub-level must re-split the funnel total; divergence raises."""
    f = pd.DataFrame({"source": ["acquired", "accepted"], "target": ["accepted", "IG"], "count": [10, 5]})
    ig = pd.DataFrame({"peptide": ["P"], "n_spectra": [3]})  # 3 != funnel IG total 5
    import pytest

    with pytest.raises(ValueError, match="IG spectra mismatch"):
        cohort_funnel_edges([f], [ig])


def test_sankey_figure_honours_font_and_size_tunables():
    edges = [("acquired", "length pass", 4), ("length pass", "search hit", 2)]
    fig = sankey_figure(edges, font_size=20, width=900, height=500)
    assert fig.layout.width == 900 and fig.layout.height == 500  # stage spacing scales with width
    assert fig.layout.annotations and all(a.font.size == 20 for a in fig.layout.annotations)  # font honoured
    assert fig.layout.margin.r == round(150 * 20 / 12)  # right margin scales up with font so labels fit
    # responsive by default (no fixed size)
    default = sankey_figure(edges)
    assert default.layout.width is None and default.layout.height is None


def test_build_provenance_table_resolved_seq_il_canonical(tmp_path):
    # resolved_seq must be I/L-canonical so it is a stable Q_realization join key consistent with
    # parallel._reduce which also stores normalize_il(h.resolved_seq).
    g = tmp_path / "g.gtf"
    g.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(g))
    cm = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus = OrfLocus("genome", "+", 0, 90, cm, is_decoy=False)
    # resolved_seq contains "L" — provenance row must store the I/L-normalized form ("I")
    hits = [Hit("PEPTLDE", Orf("XPEPTLDEY", 0, locus), 1, 7, "PEPTLDE", False)]
    t = build_provenance_table(
        {"PEPTLDE": hits}, {"PEPTLDE": 0.8}, {"PEPTLDE": "PEPTLDE"}, gtf, {"1": "A" * 90}, sample="d"
    )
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
    hit = Hit("MA", Orf("MA", 0, OrfLocus("transcript", "+", 0, 6, coordinate_map)), 0, 2, "MA", False)

    table = build_provenance_table({"MA": [hit]}, {"MA": 0.8}, {"MA": "MA"}, gtf, {"1": "A" * 20}, sample="sample-a")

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
    hit = Hit("MA", Orf("MA", 0, OrfLocus("genome", "+", 0, 6, coordinate_map)), 0, 2, "MA", False)

    table = build_provenance_table({"MA": [hit]}, {"MA": 0.8}, {"MA": "MA"}, gtf, {"1": "A" * 20}, sample="sample-a")

    assert table.loc[0, "category"] == "CDS"
    assert table.loc[0, "start"] == 6
    assert table.loc[0, "end"] == 9
    assert json.loads(table.loc[0, "segments"]) == [
        {"chrom": "1", "start": 6, "end": 6},
        {"chrom": "1", "start": 6, "end": 9},
    ]
    assert table.loc[0, "allele_path"] == "alternate"
