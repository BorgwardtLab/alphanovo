import pandas as pd

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap
from alphanovo.proteogenomics.deliverables import (
    bcr_peptide_counts,
    build_provenance_table,
    category_public_personal,
    category_summary,
    cohort_funnel_edges,
    collapse_single_class_forks,
    sankey_figure,
    sankey_funnel,
    spectrum_funnel_edges,
)
from alphanovo.proteogenomics.orf import Orf, OrfLocus
from alphanovo.proteogenomics.search import Hit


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
        {"PEP[TI]DE": hits}, {"PEP[TI]DE": 0.7}, {"PEP[TI]DE": "PEPTIDE"}, gtf, {"1": "A" * 90}, donor="d"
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
        {"PEP[TI]DE": hits}, {"PEP[TI]DE": 0.7}, {"PEP[TI]DE": "PEPTIDE"}, gtf, {"1": "A" * 120}, donor="d"
    )
    assert len(t) == 2
    assert bool(t["maps_ig"].all()), "maps_ig broadcast failed: not all rows carry maps_ig=True"
    assert bool(t["maps_nonig"].all()), "maps_nonig broadcast failed: not all rows carry maps_nonig=True"


def test_provenance_table_empty_keeps_schema():
    cm = CoordinateMap("1", [Block(0, 30, "1", 0, "match", None)])
    by_pat = {"MK": [Hit("MK", Orf("MK", 0, OrfLocus("genome", "+", 0, 30, cm, is_decoy=True)), 0, 2, "MK", False)]}
    t = build_provenance_table(by_pat, {"MK": 0.5}, {"MK": "MK"}, GtfIndex(), {}, donor="d")
    assert len(t) == 0
    assert {"peptide", "pattern", "resolved_seq", "order_unverified", "category", "variant_supported"} <= set(t.columns)


def test_spectrum_funnel_handles_fanned_out_provenance():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B", "C"], "Score": [0.9, 0.8, 0.5, 0.2]})
    # A appears twice (two loci); the funnel must not crash and must count A's two spectra once
    prov = pd.DataFrame(
        {
            "peptide": ["A", "A", "B"],
            "category": ["CDS", "intronic", "intronic"],
            "Q_realization": [0.001, 0.001, 0.5],
            "bcr_unique": [True, True, False],
            "variant_ids": ["", "", ""],
            "sv_id": ["", "", ""],
        }
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=6, q_cutoff=0.01, min_len=7, max_len=40)}
    lp = "length pass (7-40 aa)"  # cutoff baked into the length-gate node label
    assert edges[("acquired", lp)] == 4
    assert edges[("acquired", "length filtered")] == 2
    assert edges[(lp, "unmapped")] == 1  # C is unmapped
    assert edges[(lp, "mapped")] == 3  # A's two spectra + B all mapped
    assert edges[("mapped", "search pass")] == 3  # 0-filtering search placeholder: all mapped pass
    assert edges[("mapped", "search filtered")] == 0  # no search engine wired in yet
    assert edges[("search pass", "accepted")] == 2  # A's two spectra pass FDR (FDR is after search)
    assert edges[("search pass", "FDR filtered")] == 1  # B mapped but Q>0.01
    assert edges[("accepted", "BCR")] == 2  # A is bcr_unique, flows from accepted


def test_spectrum_funnel_score_gate_after_length():
    # the score gate is a QC step right after length: length pass -> {score pass, low score}; only
    # score-passing spectra flow to map/search/FDR. accepted = score>=0.9 AND FDR-pass.
    # A: 0.95, maps, FDR-pass -> accepted. B: 0.5, maps -> dropped at score gate (low score).
    # C: 0.95, maps, FDR-fail -> FDR filtered. D: 0.95, unmapped.
    psms = pd.DataFrame({"Sequence": ["A", "B", "C", "D"], "Score": [0.95, 0.5, 0.95, 0.95]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "B", "C"],  # D absent -> unmapped
            "category": ["CDS", "CDS", "CDS"],
            "Q_realization": [0.001, 0.001, 0.5],
            "bcr_unique": [False, False, False],
            "variant_ids": ["", "", ""],
            "sv_id": ["", "", ""],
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
    assert edges[("search pass", "accepted")] == 1  # A only
    assert edges[("search pass", "FDR filtered")] == 1  # C
    assert edges[("accepted", "CDS")] == 1


def test_spectrum_funnel_no_score_gate_by_default():
    psms = pd.DataFrame({"Sequence": ["A", "B"], "Score": [0.95, 0.2]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "B"],
            "category": ["CDS", "CDS"],
            "Q_realization": [0.001, 0.001],
            "bcr_unique": [False, False],
            "variant_ids": ["", ""],
            "sv_id": ["", ""],
        }
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=2, q_cutoff=0.01, min_len=1, max_len=40)}
    assert ("length pass (1-40 aa)", "mapped") in edges  # no score gate when min_score=0 (default)
    assert not any(("score" in t or "low score" in t) for _, t in edges)
    assert edges[("search pass", "accepted")] == 2  # both accepted on FDR alone (score ignored)


def test_spectrum_funnel_search_pass_mask_filters():
    """The search-validation hook drops masked-out spectra before the FDR stage."""
    psms = pd.DataFrame({"Sequence": ["A", "A", "B"], "Score": [0.9, 0.8, 0.95]})
    prov = pd.DataFrame(
        {
            "peptide": ["A", "B"],
            "category": ["CDS", "CDS"],
            "Q_realization": [0.001, 0.001],  # both would pass FDR if they reached it
            "bcr_unique": [False, False],
            "variant_ids": ["", ""],
            "sv_id": ["", ""],
        }
    )
    # fail search for B's spectrum only (index 2); A's two spectra survive
    search_pass = pd.Series([True, True, False], index=psms.index)
    edges = {
        (s, t): c
        for s, t, c in spectrum_funnel_edges(
            psms, prov, raw_n=3, q_cutoff=0.01, min_len=1, max_len=40, search_pass=search_pass
        )
    }
    assert edges[("mapped", "search pass")] == 2  # A x2 survive search
    assert edges[("mapped", "search filtered")] == 1  # B dropped at search
    assert edges[("search pass", "accepted")] == 2  # only searched spectra reach (and pass) FDR
    assert ("search pass", "FDR filtered") in edges and edges[("search pass", "FDR filtered")] == 0
    # the search mask must propagate all the way to origins: B (search-filtered) must not appear, so
    # CDS = A's 2 spectra only, even though B would otherwise clear FDR (Q=0.001).
    assert edges[("accepted", "CDS")] == 2


def _split_fixture():
    # Cp public (no variant), Cv personal (variant), Cm mixed (one canonical + one variant -> public),
    # Up public 3'UTR, Bx is BCR (variant) and must NOT fork into public/personal.
    psms = pd.DataFrame({"Sequence": ["Cp"] * 3 + ["Cv"] * 2 + ["Cm"] * 2 + ["Up"] + ["Bx"] * 4, "Score": 0.9})
    prov = pd.DataFrame(
        {
            "peptide": ["Cp", "Cv", "Cm", "Cm", "Up", "Bx"],
            "category": ["CDS", "CDS", "CDS", "CDS", "3'UTR", "CDS"],
            "Q_realization": [0.001] * 6,
            "bcr_unique": [False, False, False, False, False, True],
            "variant_ids": ["", "rs1", "rs3", "", "", "rs2"],
            "sv_id": ["", "", "", "", "", ""],
        }
    )
    return psms, prov


def test_spectrum_funnel_splits_nonbcr_public_personal():
    psms, prov = _split_fixture()
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=12, q_cutoff=0.01, min_len=1, max_len=40)}
    assert edges[("accepted", "CDS")] == 7  # Cp3 + Cv2 + Cm2
    assert edges[("accepted", "BCR")] == 4
    assert edges[("accepted", "3'UTR")] == 1
    assert edges[("CDS", "CDS public")] == 5  # Cp3 + Cm2 (Cm has a canonical realization -> public)
    assert edges[("CDS", "CDS personal")] == 2  # Cv only
    # forks are fully partitioned (both edges always emitted), so each category is conserved
    assert edges[("CDS", "CDS public")] + edges[("CDS", "CDS personal")] == edges[("accepted", "CDS")]
    assert (
        edges[("3'UTR", "3'UTR public")] == 1 and edges[("3'UTR", "3'UTR personal")] == 0
    )  # all-public, but partitioned
    assert ("BCR", "BCR public") not in edges and ("BCR", "BCR personal") not in edges  # BCR not re-forked


def test_collapse_single_class_forks_for_display():
    edges = [
        ("accepted", "CDS", 9),
        ("CDS", "CDS public", 7),
        ("CDS", "CDS personal", 2),
        ("accepted", "ncRNA", 4),
        ("ncRNA", "ncRNA public", 4),
        ("ncRNA", "ncRNA personal", 0),
        ("BCR", "public clones", 5),  # clones fork is left untouched
    ]
    out = {(s, t) for s, t, _ in collapse_single_class_forks(edges)}
    assert ("CDS", "CDS public") in out and ("CDS", "CDS personal") in out  # both classes -> keep fork
    assert ("ncRNA", "ncRNA public") not in out and ("ncRNA", "ncRNA personal") not in out  # all-public -> leaf
    assert ("accepted", "ncRNA") in out  # leaf still carries the total
    assert ("BCR", "public clones") in out  # BCR clones unaffected


def test_spectrum_funnel_all_personal_category_partitioned():
    # a category where every peptide is variant-supported stays a single leaf after display-collapse,
    # but is still fully partitioned (public 0 / personal N) in the raw edges and the table.
    psms = pd.DataFrame({"Sequence": ["Pv", "Pv", "Pv"], "Score": 0.9})
    prov = pd.DataFrame(
        {
            "peptide": ["Pv"],
            "category": ["intronic"],
            "Q_realization": [0.001],
            "bcr_unique": [False],
            "variant_ids": ["rs9"],
            "sv_id": [""],
        }
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=3, q_cutoff=0.01, min_len=1, max_len=40)}
    assert edges[("intronic", "intronic personal")] == 3 and edges[("intronic", "intronic public")] == 0
    tab = category_public_personal(psms, prov, q_cutoff=0.01).set_index("category")
    assert tab.loc["intronic", "n_spectra"] == 3
    assert tab.loc["intronic", "personal_strict_spectra"] == 3  # all variant -> personal under both defs
    assert tab.loc["intronic", "personal_inclusive_spectra"] == 3


def test_cohort_funnel_nonbcr_fork_conserves_across_donors():
    # donorA forks CDS (public 3 / personal 2); donorB has CDS all-public (public 4 / personal 0).
    # Per-donor edges are fully partitioned (as spectrum_funnel_edges emits), so the cohort sum conserves.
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
    bcr = tab.loc["BCR"]
    assert (bcr.n_spectra, bcr.personal_strict_spectra, bcr.personal_inclusive_spectra) == (
        4,
        4,
        4,
    )  # canonical/variant axis


def test_bcr_counts_dedup_fanned_out_peptide():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B"], "Score": [0.9, 0.8, 0.5]})
    prov = pd.DataFrame(
        {"peptide": ["A", "A", "B"], "bcr_unique": [True, True, False], "Q_realization": [0.001, 0.001, 0.5]}
    )
    out = bcr_peptide_counts(psms, prov, q_cutoff=0.01)
    assert dict(zip(out["peptide"], out["n_spectra"], strict=True)) == {"A": 2}


def test_cohort_funnel_edges_splits_public_private():
    # each donor's funnel accepted->BCR must equal that donor's bcr-table spectra (the sub-level is a
    # pure re-split of the funnel BCR total): donor0 = P3+X2 = 5, donor1 = P1+Y3 = 4.
    f1 = pd.DataFrame(
        {
            "source": ["acquired", "length pass", "accepted"],
            "target": ["length pass", "accepted", "BCR"],
            "count": [10, 5, 5],
        }
    )
    f2 = pd.DataFrame(
        {
            "source": ["acquired", "length pass", "accepted"],
            "target": ["length pass", "accepted", "BCR"],
            "count": [10, 4, 4],
        }
    )
    b1 = pd.DataFrame({"peptide": ["P", "X"], "n_spectra": [3, 2]})  # P shared, X private
    b2 = pd.DataFrame({"peptide": ["P", "Y"], "n_spectra": [1, 3]})  # P shared, Y private
    edges = {}
    for s, t, c in cohort_funnel_edges([f1, f2], [b1, b2]):
        edges[s, t] = c
    assert edges[("accepted", "BCR")] == 9  # BCR sub-level node: public + private == funnel BCR total
    assert edges[("BCR", "public clones")] == 4  # P: 3 + 1 (in >=2 donors)
    assert edges[("BCR", "private clones")] == 5  # X (2) + Y (3), single-donor
    assert edges[("acquired", "length pass")] == 20  # non-BCR edges summed across donors


def test_cohort_funnel_edges_bcr_mismatch_fails_loud():
    """The BCR sub-level must be a re-split of the funnel total; divergence raises, not silently rewrites."""
    f = pd.DataFrame({"source": ["acquired", "accepted"], "target": ["accepted", "BCR"], "count": [10, 5]})
    bcr = pd.DataFrame({"peptide": ["P"], "n_spectra": [3]})  # 3 != funnel BCR total 5
    import pytest

    with pytest.raises(ValueError, match="BCR spectra mismatch"):
        cohort_funnel_edges([f], [bcr])


def test_sankey_figure_honours_font_and_size_tunables():
    edges = [("acquired", "length pass", 4), ("length pass", "search hit", 2)]
    fig = sankey_figure(edges, font_size=20, width=900, height=500)
    assert fig.layout.width == 900 and fig.layout.height == 500  # stage spacing scales with width
    assert fig.layout.annotations and all(a.font.size == 20 for a in fig.layout.annotations)  # font honoured
    assert fig.layout.margin.r == round(150 * 20 / 12)  # right margin scales up with font so labels fit
    # responsive by default (no fixed size)
    default = sankey_figure(edges)
    assert default.layout.width is None and default.layout.height is None


def test_sankey_funnel_writes_html(tmp_path):
    out = tmp_path / "f.html"
    sankey_funnel(
        [("acquired", "length pass", 4), ("length pass", "search hit", 2), ("length pass", "drop", 0)], str(out)
    )
    assert out.exists() and out.stat().st_size > 0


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
        {"PEPTLDE": hits}, {"PEPTLDE": 0.8}, {"PEPTLDE": "PEPTLDE"}, gtf, {"1": "A" * 90}, donor="d"
    )
    assert len(t) == 1
    assert t.iloc[0]["resolved_seq"] == "PEPTIDE"


def test_bnd_fusion_span_stays_on_one_chromosome(tmp_path):
    g = tmp_path / "g.gtf"
    g.write_text('1\ts\tgene\t1\t10\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(g))
    # per-base junction map: first 3 nt on chrom 1 (100..102), last 3 on chrom 2 (50..52)
    blocks = [Block(i, 1, "1" if i < 3 else "2", (100 + i) if i < 3 else (50 + i - 3), "match", None) for i in range(6)]
    cmap = CoordinateMap("1", blocks)
    locus = OrfLocus("junction", "+", 0, 6, cmap, is_decoy=False, extra={"sv_id": "BND0", "svtype": "BND"})
    by_pep = {"MK": [Hit("MK", Orf("MK", 0, locus), 0, 2, "MK", False)]}
    table = build_provenance_table(by_pep, {"MK": 0.5}, {"MK": "MK"}, gtf, {}, donor="d")
    row = table.iloc[0]
    assert row["chrom"] == "1"
    # start/end form a real interval on chrom 1 only (100..102), not min/max across both chromosomes
    assert row["start"] == 100 and row["end"] == 102
