from pathlib import Path

from alphanovo.proteogenomics.annotate import GtfIndex, collapse_priority

GTF = str(Path(__file__).parents[1] / "test_data" / "proteogenomics" / "toy_features.gtf")


def write_gtf(tmp_path):
    p = tmp_path / "f.gtf"
    p.write_text(
        '1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t1\t30\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\tCDS\t10\t20\t.\t+\t0\tgene_biotype "protein_coding";\n'
        '1\ts\tgene\t200\t300\t.\t+\t.\tgene_biotype "lincRNA";\n'
        '1\ts\texon\t200\t300\t.\t+\t.\tgene_biotype "lincRNA";\n'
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
        '1\ts\texon\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\tCDS\t10\t20\t.\t+\t0\tgene_biotype "protein_coding";\n'
        '1\ts\tgene\t200\t300\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\texon\t200\t300\t.\t+\t.\tgene_biotype "protein_coding";\n'
        '1\ts\tCDS\t250\t260\t.\t+\t0\tgene_biotype "protein_coding";\n'
    )
    idx = GtfIndex.from_file(str(p))
    # pos 210 is gene B's 5'UTR; a chromosome-wide min(CDS.start) would wrongly call it 3'UTR
    assert idx.categorize("1", 210, "+") == "5'UTR"


def test_collapse_priority():
    assert collapse_priority(["intronic", "CDS", "intergenic"]) == "CDS"
    assert collapse_priority(["intergenic", "antisense"]) == "intergenic"
