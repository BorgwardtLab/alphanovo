from pathlib import Path

from alphanovo.proteogenomics.coordinate_map import build_personalized_chromosome
from alphanovo.proteogenomics.transcriptome import build_transcript_orfs, read_exons
from alphanovo.proteogenomics.variants import SmallVariant

GTF = str(Path(__file__).parents[1] / "test_data" / "proteogenomics" / "toy.gtf")


def test_read_exons():
    ex = read_exons(GTF)
    assert len(ex["tx1"]) == 2
    assert (ex["tx1"][0].start, ex["tx1"][0].end) == (0, 6)


def test_spliced_orf_crosses_exon_junction_to_genome():
    # genome: exon1 = ATG GCT (0..6), intron (6..12), exon2 = TGT AAA (12..18)
    chrom = "ATGGCT" + "NNNNNN" + "TGTAAA"
    seq, m = build_personalized_chromosome("1", chrom, [])
    orfs = build_transcript_orfs(read_exons(GTF), {"1": (seq, m)}, min_len=3)
    tx = next(o for o in orfs if o.locus.extra["genomic_strand"] == "+" and o.seq.startswith("MAC"))
    # residue index 2 (TGT=C) is the first residue fully inside exon2 -> genome pos 12,13,14
    rp = tx.locus.resolve(2, 1)
    assert [r.pos for r in rp] == [12, 13, 14]


def test_minus_strand_transcript_keeps_gpos_aligned():
    from alphanovo.proteogenomics.transcriptome import Exon

    # exonA = genome [0,3) "AAA", exonB = genome [6,9) "GGG", minus strand.
    # transcript (5'->3') = revcomp("AAA"+"GGG") = "CCCTTT"; its 5' end is the high-coord end.
    seq, m = build_personalized_chromosome("1", "AAATTTGGG", [])
    exons = {"txm": [Exon("txm", "1", 0, 3, "-"), Exon("txm", "1", 6, 9, "-")]}
    orfs = build_transcript_orfs(exons, {"1": (seq, m)}, min_len=2)
    tx = next(o for o in orfs if o.locus.extra["genomic_strand"] == "-" and o.locus.frame == 0)
    rp = tx.locus.resolve(0, 1)
    assert [r.pos for r in rp] == [8, 7, 6]  # descending genome coords, index-aligned to tx_seq


def test_intronic_indel_does_not_corrupt_exon2_resolution():
    # exon1 ATGGCT [0,6), intron [6,12), exon2 TGTAAA [12,18). An insertion inside the intron
    # shifts exon2's personalized positions; resolve must still report exon2 REFERENCE coords.
    chrom = "ATGGCT" + "NNNNNN" + "TGTAAA"
    seq, m = build_personalized_chromosome("1", chrom, [SmallVariant("1", 8, "", "AAA", "ins1")])
    orfs = build_transcript_orfs(read_exons(GTF), {"1": (seq, m)}, min_len=3)
    tx = next(o for o in orfs if o.locus.extra["genomic_strand"] == "+" and o.seq.startswith("MAC"))
    rp = tx.locus.resolve(2, 1)  # residue 2 (TGT) is the first residue inside exon2 -> ref 12,13,14
    assert [r.pos for r in rp] == [12, 13, 14]
