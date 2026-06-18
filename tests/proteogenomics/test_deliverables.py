import pandas as pd

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap
from alphanovo.proteogenomics.deliverables import (
    build_provenance_table,
    category_summary,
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


def test_provenance_table_empty_keeps_schema():
    # a peptide that matches only decoys is dropped; the table must still carry its columns
    cm = CoordinateMap("1", [Block(0, 30, "1", 0, "match", None)])
    by_pep = {"MK": [Hit("MK", Orf("MK", 0, OrfLocus("genome", "+", 0, 30, cm, is_decoy=True)), 0)]}
    t = build_provenance_table(by_pep, {"MK": 0.5}, GtfIndex(), {}, donor="d")
    assert len(t) == 0
    assert {"peptide", "category", "variant_supported"} <= set(t.columns)


def test_spectrum_funnel_edges_counts():
    psms = pd.DataFrame({"Sequence": ["A", "A", "B", "C"], "Score": [0.9, 0.8, 0.5, 0.2]})
    prov = pd.DataFrame(
        {"peptide": ["A", "B"], "category": ["CDS", "intronic"], "Q": [0.001, 0.5], "bcr_unique": [True, False]}
    )
    edges = {(s, t): c for s, t, c in spectrum_funnel_edges(psms, prov, raw_n=6, q_cutoff=0.01)}
    assert edges[("acquired", "QC pass")] == 4
    assert edges[("acquired", "QC filtered")] == 2
    assert edges[("QC pass", "search hit")] == 2  # A's two spectra, Q<=0.01
    assert edges[("QC pass", "unmapped")] == 1  # C
    assert edges[("QC pass", "FDR filtered")] == 1  # B, Q>0.01
    assert edges[("search hit", "BCR")] == 2  # A is bcr_unique -> BCR origin


def test_sankey_funnel_writes_html(tmp_path):
    out = tmp_path / "f.html"
    sankey_funnel([("acquired", "QC pass", 4), ("QC pass", "search hit", 2), ("QC pass", "drop", 0)], str(out))
    assert out.exists() and out.stat().st_size > 0


def test_bnd_fusion_span_stays_on_one_chromosome(tmp_path):
    g = tmp_path / "g.gtf"
    g.write_text('1\ts\tgene\t1\t10\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(g))
    # per-base junction map: first 3 nt on chrom 1 (100..102), last 3 on chrom 2 (50..52)
    blocks = [Block(i, 1, "1" if i < 3 else "2", (100 + i) if i < 3 else (50 + i - 3), "match", None) for i in range(6)]
    cmap = CoordinateMap("1", blocks)
    locus = OrfLocus("junction", "+", 0, 6, cmap, is_decoy=False, extra={"sv_id": "BND0", "svtype": "BND"})
    by_pep = {"MK": [Hit("MK", Orf("MK", 0, locus), 0)]}
    table = build_provenance_table(by_pep, {"MK": 0.5}, gtf, {}, donor="d")
    row = table.iloc[0]
    assert row["chrom"] == "1"
    # start/end form a real interval on chrom 1 only (100..102), not min/max across both chromosomes
    assert row["start"] == 100 and row["end"] == 102
