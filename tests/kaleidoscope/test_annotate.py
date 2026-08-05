from pathlib import Path

import pytest

from kaleidoscope.annotate import GtfIndex, collapse_priority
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
    interval_index = idx._exon_indexes["1"]

    assert [feature.transcript_id for feature in idx.exons["1"]] == [
        "long",
        "mid",
        "minus",
        "same-a",
        "same-b",
        "same-b",
    ]
    all_hits = idx._overlaps(interval_index, 20, None)
    assert [feature.transcript_id for feature in all_hits] == [
        "same-b",
        "same-b",
        "same-a",
        "minus",
        "mid",
        "long",
    ]
    assert all_hits[0] is not all_hits[1]
    assert [feature.transcript_id for feature in idx._overlaps(interval_index, 20, "+")] == [
        "same-b",
        "same-b",
        "same-a",
        "mid",
        "long",
    ]
    assert [feature.transcript_id for feature in idx._overlaps(interval_index, 20, "-")] == ["minus"]
    assert [feature.transcript_id for feature in idx._overlaps(interval_index, 30, None)] == ["mid", "long"]
    assert idx._overlaps(interval_index, 100, None) == []


def test_path_fallback_categorizes_each_position_once(monkeypatch):
    idx = GtfIndex()
    positions = [RefPos("1", pos, None, False) for pos in range(3)]
    categories = {0: "CDS", 1: "intronic", 2: "intergenic"}
    calls = []

    def categorize_locus(position, strand):
        calls.append((position, strand))
        return categories[position.pos]

    monkeypatch.setattr(idx, "categorize_locus", categorize_locus)

    assert idx.categorize_path(positions, "+") == "intronic"
    assert calls == [(position, "+") for position in positions]


def test_collapse_priority():
    assert collapse_priority(["intronic", "IG", "CDS"]) == "CDS"
    assert collapse_priority(["intronic", "IG"]) == "IG"
    assert collapse_priority(["intergenic", "antisense"]) == "intergenic"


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
