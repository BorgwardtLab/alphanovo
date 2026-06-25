import pandas as pd

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap
from alphanovo.proteogenomics.deliverables import (
    bcr_peptide_counts,
    build_provenance_table,
    category_summary,
    cohort_funnel_edges,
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
        }
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=6, q_cutoff=0.01)}
    assert edges[("acquired", "length pass")] == 4
    assert edges[("acquired", "length filtered")] == 2
    assert edges[("length pass", "unmapped")] == 1  # C is unmapped
    assert edges[("length pass", "search hit")] == 3  # A's two spectra + B all mapped
    assert edges[("search hit", "accepted")] == 2  # A's two spectra pass FDR (FDR is after search)
    assert edges[("search hit", "FDR filtered")] == 1  # B mapped but Q>0.01
    assert edges[("accepted", "BCR")] == 2  # A is bcr_unique, flows from accepted


def test_bcr_counts_dedup_fanned_out_peptide():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B"], "Score": [0.9, 0.8, 0.5]})
    prov = pd.DataFrame(
        {"peptide": ["A", "A", "B"], "bcr_unique": [True, True, False], "Q_realization": [0.001, 0.001, 0.5]}
    )
    out = bcr_peptide_counts(psms, prov, q_cutoff=0.01)
    assert dict(zip(out["peptide"], out["n_spectra"], strict=True)) == {"A": 2}


def test_cohort_funnel_edges_splits_public_private():
    f = pd.DataFrame(
        {
            "source": ["acquired", "length pass", "accepted"],
            "target": ["length pass", "accepted", "BCR"],
            "count": [10, 5, 5],
        }
    )
    b1 = pd.DataFrame({"peptide": ["P", "X"], "n_spectra": [3, 2]})  # P shared, X private
    b2 = pd.DataFrame({"peptide": ["P", "Y"], "n_spectra": [1, 3]})  # P shared, Y private
    edges = {}
    for s, t, c in cohort_funnel_edges([f, f], [b1, b2]):
        edges[s, t] = c
    assert edges[("accepted", "BCR public")] == 4  # P: 3 + 1 (in >=2 donors)
    assert edges[("accepted", "BCR private")] == 5  # X (2) + Y (3), single-donor
    assert ("accepted", "BCR") not in edges  # the merged BCR edge is replaced by the split
    assert edges[("acquired", "length pass")] == 20  # non-BCR edges summed across donors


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
