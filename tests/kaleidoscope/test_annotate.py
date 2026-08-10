import random
from pathlib import Path

import pytest

from kaleidoscope.annotate import (
    CATEGORY_PRIORITY,
    CATEGORY_RANK,
    GtfIndex,
    _Feat,
    _IntervalIndex,
    collapse_priority,
    ordered_origins_json,
)
from kaleidoscope.coordinate_map import RefPos

GTF = str(Path(__file__).parent / "test_data" / "toy_features.gtf")


def write_gtf(tmp_path):
    p = tmp_path / "f.gtf"
    p.write_text(
        '1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t1\t30\t.\t+\t.\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t10\t20\t.\t+\t0\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\tgene\t200\t300\t.\t+\t.\tgene_biotype "lincRNA";\n'
        '1\ts\texon\t200\t300\t.\t+\t.\ttranscript_id "tx2"; gene_biotype "lincRNA";\n'
    )
    return str(p)


def test_cds_category(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    assert idx.categorize("1", 14, "+") == "CDS"  # inside CDS 9..20 (0-based)


def test_utr_inside_exon_outside_cds(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    assert idx.categorize("1", 2, "+") == "5'UTR"  # exon, before CDS start


def test_intronic(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    assert idx.categorize("1", 50, "+") == "intronic"  # in gene, not in exon


def test_ncrna(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    assert idx.categorize("1", 210, "+") == "ncRNA"


def test_intergenic(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    assert idx.categorize("1", 500, "+") == "intergenic"


def test_antisense(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    assert idx.categorize("1", 14, "-") == "antisense"


def test_off_frame_cds(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    # CDS starts at 0-based 9, frame 0 -> in-frame codon starts at 9, 12, 15, ...
    assert idx.categorize("1", 12, "+", codon_start=12) == "CDS"
    assert idx.categorize("1", 14, "+", codon_start=14) == "off-frame-CDS"


def test_utr_is_per_gene_not_chromosome_wide(tmp_path):
    p = tmp_path / "g.gtf"
    p.write_text(
        '1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t1\t100\t.\t+\t.\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t10\t20\t.\t+\t0\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\tgene\t200\t300\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t200\t300\t.\t+\t.\ttranscript_id "tx2"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t250\t260\t.\t+\t0\ttranscript_id "tx2"; gene_biotype "protein_coding";\n'
    )
    idx = GtfIndex.from_file(str(p))
    # pos 210 is gene B's 5'UTR; a chromosome-wide min(CDS.start) would wrongly call it 3'UTR
    assert idx.categorize("1", 210, "+") == "5'UTR"


def test_utr_per_transcript_ignores_noncoding_tightest_gene(tmp_path):
    p = tmp_path / "t.gtf"
    p.write_text(
        '1\ts\tgene\t1\t1000\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t1\t1000\t.\t+\t.\ttranscript_id "txC"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t500\t600\t.\t+\t0\ttranscript_id "txC"; gene_biotype "protein_coding";\n'
        '1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "lincRNA";\n'
        '1\ts\texon\t1\t100\t.\t+\t.\ttranscript_id "txL"; gene_biotype "lincRNA";\n'
    )
    idx = GtfIndex.from_file(str(p))
    # pos 49 is txC's 5'UTR (before CDS at 0-based 499); the short lincRNA must not flip it to 3'UTR
    assert idx.categorize("1", 49, "+") == "5'UTR"


def test_utr_per_transcript_ignores_nested_gene_cds(tmp_path):
    p = tmp_path / "n.gtf"
    p.write_text(
        '1\ts\tgene\t1\t5000\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t1\t5000\t.\t+\t.\ttranscript_id "txO"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t2001\t3000\t.\t+\t0\ttranscript_id "txO"; gene_biotype "protein_coding";\n'
        '1\ts\tgene\t101\t900\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t101\t900\t.\t+\t.\ttranscript_id "txN"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t201\t800\t.\t+\t0\ttranscript_id "txN"; gene_biotype "protein_coding";\n'
    )
    idx = GtfIndex.from_file(str(p))
    # pos 1500 is txO's 5'UTR (before txO CDS at 0-based 2000); the nested gene's CDS must not contaminate
    assert idx.categorize("1", 1500, "+") == "5'UTR"


def test_utr_in_envelope_alt_exon_uses_own_transcript(tmp_path):
    p = tmp_path / "a.gtf"
    p.write_text(
        '1\ts\tgene\t1\t6000\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t1001\t1400\t.\t+\t.\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\texon\t1701\t2000\t.\t+\t.\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t1001\t1400\t.\t+\t0\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t1701\t2000\t.\t+\t0\ttranscript_id "tx1"; gene_biotype "protein_coding";\n'
        '1\ts\texon\t1501\t1600\t.\t+\t.\ttranscript_id "tx2"; gene_biotype "protein_coding";\n'
        '1\ts\texon\t5001\t5100\t.\t+\t.\ttranscript_id "tx2"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t5001\t5100\t.\t+\t0\ttranscript_id "tx2"; gene_biotype "protein_coding";\n'
    )
    idx = GtfIndex.from_file(str(p))
    # pos 1549 sits inside tx1's CDS envelope but is tx2's 5'UTR exon -> per-transcript must win
    assert idx.categorize("1", 1549, "+") == "5'UTR"


def test_utr_falls_back_to_the_gene_cds_extent_for_a_transcript_without_cds(tmp_path):
    p = tmp_path / "retained.gtf"
    p.write_text(
        '1\ts\tgene\t1\t2000\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t100\t200\t.\t+\t.\ttranscript_id "coding"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t100\t200\t.\t+\t0\ttranscript_id "coding"; gene_biotype "protein_coding";\n'
        '1\ts\texon\t400\t500\t.\t+\t.\ttranscript_id "coding"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t400\t500\t.\t+\t0\ttranscript_id "coding"; gene_biotype "protein_coding";\n'
        '1\ts\texon\t20\t80\t.\t+\t.\ttranscript_id "retained"; gene_biotype "protein_coding";\n'
        '1\ts\texon\t250\t350\t.\t+\t.\ttranscript_id "retained"; gene_biotype "protein_coding";\n'
        '1\ts\texon\t700\t800\t.\t+\t.\ttranscript_id "retained"; gene_biotype "protein_coding";\n'
    )
    idx = GtfIndex.from_file(str(p))

    # "retained" carries no CDS, so the per-transcript extent is unavailable and the gene's own
    # coding extent (99..500 half-open) decides the side.
    assert idx.categorize("1", 50, "+") == "5'UTR"
    assert idx.categorize("1", 750, "+") == "3'UTR"
    # Inside the gene's coding extent but in no coding exon: no side is determined, so the
    # 3'UTR default stands.
    assert idx.categorize("1", 300, "+") == "3'UTR"


def test_gtf_index_rejects_transcript_ids_reused_across_strands(tmp_path):
    path = tmp_path / "mixed.gtf"
    path.write_text(
        '1\ts\texon\t1\t30\t.\t+\t.\ttranscript_id "tx"; gene_biotype "protein_coding";\n'
        '1\ts\tCDS\t1\t30\t.\t-\t0\ttranscript_id "tx"; gene_biotype "protein_coding";\n'
    )

    with pytest.raises(ValueError, match="multiple contigs or strands"):
        GtfIndex.from_file(str(path))


def test_path_is_cds_only_when_every_translated_codon_is_cds(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    coding = [RefPos("1", position, None, False) for position in range(12, 18)]
    mixed = coding[:3] + [RefPos("1", position, None, False) for position in range(3, 6)]

    assert idx.categorize_path(coding, "+") == "CDS"
    assert idx.categorize_path(mixed, "+") == "5'UTR"


def test_interval_index_finds_long_feature_before_expired_nested_features(tmp_path):
    path = tmp_path / "nested.gtf"
    path.write_text(
        '1\ttest\tgene\t1\t1000\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ttest\tgene\t101\t150\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ttest\tgene\t301\t350\t.\t+\t.\tgene_biotype "protein_coding";\n'
    )
    idx = GtfIndex.from_file(str(path))

    assert idx.categorize("1", 900, "+") == "intronic"


def test_interval_index_preserves_boundaries_strands_duplicates_and_order(tmp_path):
    path = tmp_path / "intervals.gtf"
    path.write_text(
        '1\ttest\texon\t1\t100\t.\t+\t.\ttranscript_id "long"; gene_biotype "protein_coding";\n'
        '1\ttest\texon\t11\t40\t.\t+\t.\ttranscript_id "mid"; gene_biotype "protein_coding";\n'
        '1\ttest\texon\t21\t30\t.\t-\t.\ttranscript_id "minus"; gene_biotype "protein_coding";\n'
        '1\ttest\texon\t21\t30\t.\t+\t.\ttranscript_id "same-a"; gene_biotype "protein_coding";\n'
        '1\ttest\texon\t21\t30\t.\t+\t.\ttranscript_id "same-b"; gene_biotype "protein_coding";\n'
        '1\ttest\texon\t21\t30\t.\t+\t.\ttranscript_id "same-b"; gene_biotype "protein_coding";\n'
    )
    idx = GtfIndex.from_file(str(path))
    stranded_index = idx._exon_indexes["1"]
    # Only the gene index is built unstranded, so an either-strand query needs an index built for one.
    unstranded_index = _IntervalIndex.build(idx.exons["1"], unstranded=True)

    assert [feature.transcript_id for feature in idx.exons["1"]] == [
        "long",
        "mid",
        "minus",
        "same-a",
        "same-b",
        "same-b",
    ]
    all_hits = unstranded_index.overlaps(20, None)
    assert [feature.transcript_id for feature in all_hits] == [
        "same-b",
        "same-b",
        "same-a",
        "minus",
        "mid",
        "long",
    ]
    assert all_hits[0] is not all_hits[1]
    assert [feature.transcript_id for feature in stranded_index.overlaps(20, "+")] == [
        "same-b",
        "same-b",
        "same-a",
        "mid",
        "long",
    ]
    assert [feature.transcript_id for feature in stranded_index.overlaps(20, "-")] == ["minus"]
    assert [feature.transcript_id for feature in unstranded_index.overlaps(30, None)] == ["mid", "long"]
    assert unstranded_index.overlaps(100, None) == []


def test_stranded_index_refuses_an_either_strand_query(tmp_path):
    path = tmp_path / "stranded.gtf"
    path.write_text('1\ttest\texon\t1\t100\t.\t+\t.\ttranscript_id "t"; gene_biotype "protein_coding";\n')
    idx = GtfIndex.from_file(str(path))

    assert idx._exon_indexes["1"].all_features is None
    with pytest.raises(AssertionError, match="unstranded=True"):
        idx._exon_indexes["1"].overlaps(20, None)


def test_range_query_returns_the_point_query_list_element_for_element():
    """A span query filtered per position must reproduce each point query exactly, order included.

    `categorize_path` replaces one tree descent per nucleotide with one per hit, so this is the
    property the whole optimisation rests on. Compare by object identity, never by category: a
    reordered feature list leaves most categories unchanged, then diverges on the hits where
    `_utr_category` reads the first coding transcript among the exon hits, or where
    CATEGORY_PRIORITY has to pick between two categories a hit spans.
    """
    rng = random.Random(4)
    features = [
        _Feat(start, start + rng.choice((1, 3, 40, 900)), rng.choice(("+", "-")), True)
        for start in (rng.randrange(0, 4_000) for _ in range(400))
    ]
    features.sort(key=lambda feature: feature.start)
    index = _IntervalIndex.build(features, unstranded=True)

    covered = 0
    for span_start in range(0, 4_000, 13):
        for strand in ("+", "-", None):
            window = index.overlaps_range(span_start, span_start + 35, strand)
            for pos in range(span_start, span_start + 36):
                point = index.overlaps(pos, strand)
                filtered = [feature for feature in window if feature.start <= pos < feature.end]
                assert [id(feature) for feature in point] == [id(feature) for feature in filtered]
                covered += len(point)
    # Duplicate starts, nesting and long features are all in the sample, so the comparison is not vacuous.
    assert covered > 10_000


def test_a_prefetched_window_categorizes_a_position_exactly_as_a_lone_lookup_does(tmp_path):
    idx = GtfIndex.from_file(write_gtf(tmp_path))
    window = idx._span_window("1", 0, 319, "+")

    # -1 is an unmapped position, which is categorised without consulting the window at all.
    for pos in range(-1, 320):
        position = RefPos("1", pos, None, False)
        assert idx.categorize_locus(position, "+", window) == idx.categorize_locus(position, "+")


def test_path_fallback_categorizes_each_position_once(monkeypatch):
    idx = GtfIndex()
    positions = [RefPos("1", pos, None, False) for pos in range(3)]
    categories = {0: "CDS", 1: "intronic", 2: "intergenic"}
    calls = []

    def categorize_locus(position, strand, window=None):
        calls.append((position, strand))
        return categories[position.pos]

    monkeypatch.setattr(idx, "categorize_locus", categorize_locus)

    assert idx.categorize_path(positions, "+") == "intronic"
    assert calls == [(position, "+") for position in positions]


def test_collapse_priority():
    assert collapse_priority(["intronic", "IG", "CDS"]) == "CDS"
    assert collapse_priority(["intronic", "IG"]) == "IG"
    assert collapse_priority(["intergenic", "antisense"]) == "intergenic"


def test_category_rank_follows_the_published_priority_order():
    assert [CATEGORY_RANK[category] for category in CATEGORY_PRIORITY] == list(range(len(CATEGORY_PRIORITY)))


def test_ordered_origins_json_sorts_by_priority_then_alphabetically():
    assert ordered_origins_json({"antisense", "CDS", "intronic"}) == '["CDS", "intronic", "antisense"]'
    # Every published origin column is compared as a string, so the encoding must not depend on set order.
    assert ordered_origins_json(frozenset({"intronic", "CDS"})) == ordered_origins_json(["CDS", "intronic"])
    assert ordered_origins_json([]) == "[]"


def test_ordered_origins_json_puts_an_unknown_category_last():
    assert ordered_origins_json({"zebra", "apple", "antisense"}) == '["antisense", "apple", "zebra"]'


@pytest.mark.parametrize(
    ("feature", "phase", "attributes", "error"),
    [
        ("CDS", ".", 'transcript_id "tx";', "invalid phase"),
        ("CDS", "0", 'gene_biotype "protein_coding";', "no transcript_id"),
        ("exon", ".", 'gene_biotype "protein_coding";', "no transcript_id"),
    ],
)
def test_gtf_index_rejects_incomplete_transcript_features(tmp_path, feature, phase, attributes, error):
    gtf = tmp_path / "invalid.gtf"
    gtf.write_text(f"1\ttest\t{feature}\t1\t3\t.\t+\t{phase}\t{attributes}\n")

    with pytest.raises(ValueError, match=error):
        GtfIndex.from_file(str(gtf))
