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


def test_provenance_maps_ig_broadcast(tmp_path):
    # One pattern, two target hits: hit 1 inside an IG gene, hit 2 inside a protein_coding gene.
    # Both rows must carry maps_ig=True AND maps_nonig=True after the second-pass broadcast.
    # Without the broadcast the first hit (IG) would have maps_nonig=False.
    g = tmp_path / "g.gtf"
    g.write_text(
        '1\ts\tgene\t1\t30\t.\t+\t.\tgene_biotype "IG_C_gene";\n'
        '1\ts\tCDS\t1\t30\t.\t+\t0\tgene_biotype "IG_C_gene";\n'
        '1\ts\tgene\t31\t90\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\tCDS\t31\t90\t.\t+\t0\tgene_biotype "protein_coding";\n'
    )
    gtf = GtfIndex.from_file(str(g))

    # Hit 1: ref_offset=0 → first genomic ref pos = 0 + 1*3 = 3 (inside IG [0,30))
    cm_ig = CoordinateMap("1", [Block(0, 90, "1", 0, "match", None)])
    locus_ig = OrfLocus("genome", "+", 0, 90, cm_ig, is_decoy=False)

    # Hit 2: ref_offset=60 → first genomic ref pos = 60 + 1*3 = 63 (inside protein_coding [30,90))
    cm_pc = CoordinateMap("1", [Block(0, 90, "1", 60, "match", None)])
    locus_pc = OrfLocus("genome", "+", 0, 90, cm_pc, is_decoy=False)

    # Verify placement before asserting
    first_ig = locus_ig.resolve(1, 7)[0]
    assert gtf.is_ig(first_ig.chrom, first_ig.pos, "+"), f"hit 1 not IG: pos={first_ig.pos}"
    first_pc = locus_pc.resolve(1, 7)[0]
    assert not gtf.is_ig(first_pc.chrom, first_pc.pos, "+"), f"hit 2 unexpectedly IG: pos={first_pc.pos}"

    hits = [
        Hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus_ig), 1, 7, "PEPTIDE", False),
        Hit("PEP[TI]DE", Orf("XPEPTIDEY", 0, locus_pc), 1, 7, "PEPTIDE", False),
    ]
    t = build_provenance_table(
        {"PEP[TI]DE": hits}, {"PEP[TI]DE": 0.7}, {"PEP[TI]DE": "PEPTIDE"}, gtf, {"1": "A" * 120}, sample="d"
    )
    assert len(t) == 2
    assert bool(t["maps_ig"].all()), "maps_ig broadcast failed: not all rows carry maps_ig=True"
    assert bool(t["maps_nonig"].all()), "maps_nonig broadcast failed: not all rows carry maps_nonig=True"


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
            "category": ["CDS", "intronic", "intronic"],
            "Q_realization": [0.001, 0.001, 0.5],
            "ig_exclusive": [True, True, False],
            "variant_ids": ["", "", ""],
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
    assert edges[("accepted", "IG")] == 2  # A is IG-exclusive and flows from accepted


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
            "ig_exclusive": [False, False, False],
            "variant_ids": ["", "", ""],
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
            "ig_exclusive": [False, False],
            "variant_ids": ["", ""],
        }
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=2, q_cutoff=0.01, min_len=1, max_len=40)}
    assert ("length pass (1-40 aa)", "mapped") in edges  # no score gate when min_score=0 (default)
    assert not any(("score" in t or "low score" in t) for _, t in edges)
    assert edges[("mapped", "accepted")] == 2  # both accepted on FDR alone (score ignored)


def _split_fixture():
    # Cp public (no variant), Cv personal (variant), Cm mixed (one canonical + one variant -> public),
    # Up is public 3'UTR; Ix is IG-exclusive and must not fork into public/personal.
    psms = pd.DataFrame({"Sequence": ["Cp"] * 3 + ["Cv"] * 2 + ["Cm"] * 2 + ["Up"] + ["Ix"] * 4, "Score": 0.9})
    prov = pd.DataFrame(
        {
            "peptide": ["Cp", "Cv", "Cm", "Cm", "Up", "Ix"],
            "category": ["CDS", "CDS", "CDS", "CDS", "3'UTR", "CDS"],
            "Q_realization": [0.001] * 6,
            "ig_exclusive": [False, False, False, False, False, True],
            "variant_ids": ["", "rs1", "rs3", "", "", "rs2"],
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
            "ig_exclusive": [False],
            "variant_ids": ["rs9"],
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
    assert (ig.n_spectra, ig.personal_strict_spectra, ig.personal_inclusive_spectra) == (
        4,
        4,
        4,
    )  # canonical/variant axis


def test_peptide_candidates_include_unmapped_predictions():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B"], "Score": [0.9, 0.8, 0.7]})
    prov = pd.DataFrame(
        {
            "peptide": ["A"],
            "Q_realization": [0.001],
            "accepted": [True],
            "ig_exclusive": [True],
        }
    )
    candidates = peptide_candidates(psms, prov).set_index("peptide")
    assert (candidates.loc["A", "n_spectra"], candidates.loc["A", "max_score"]) == (2, 0.9)
    assert bool(candidates.loc["A", "mapped"])
    assert bool(candidates.loc["A", "accepted"])
    assert bool(candidates.loc["A", "ig_exclusive"])
    assert candidates.loc["A", "min_q_realization"] == 0.001
    assert not bool(candidates.loc["B", "mapped"])
    assert not bool(candidates.loc["B", "accepted"])
    assert not bool(candidates.loc["B", "ig_exclusive"])
    assert pd.isna(candidates.loc["B", "min_q_realization"])


def test_ig_counts_dedup_fanned_out_peptide():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B"], "Score": [0.9, 0.8, 0.5]})
    prov = pd.DataFrame(
        {"peptide": ["A", "A", "B"], "ig_exclusive": [True, True, False], "Q_realization": [0.001, 0.001, 0.5]}
    )
    out = ig_peptide_counts(psms, prov, q_cutoff=0.01)
    assert dict(zip(out["peptide"], out["n_spectra"], strict=True)) == {"A": 2}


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
