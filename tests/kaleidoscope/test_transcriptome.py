from pathlib import Path

import pytest

from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import build_personalized_chromosome, overlapping_variant_ids
from kaleidoscope.transcriptome import (
    Exon,
    build_transcript_orfs,
    exons_from_index,
    validate_exons_against_reference,
)
from kaleidoscope.variants import SmallVariant

GTF = str(Path(__file__).parent / "test_data" / "toy.gtf")


def _exons(path: str) -> dict[str, list[Exon]]:
    return exons_from_index(GtfIndex.from_file(path))


def test_exons_are_grouped_by_transcript_and_start_ordered():
    ex = _exons(GTF)
    assert len(ex["tx1"]) == 2
    assert (ex["tx1"][0].start, ex["tx1"][0].end) == (0, 6)
    assert [exon.start for exon in ex["tx1"]] == sorted(exon.start for exon in ex["tx1"])


def test_exon_grouping_rejects_transcript_ids_reused_across_contigs(tmp_path):
    gtf = tmp_path / "mixed.gtf"
    gtf.write_text(
        '1\ttest\texon\t1\t3\t.\t+\t.\ttranscript_id "tx";\n2\ttest\texon\t1\t3\t.\t+\t.\ttranscript_id "tx";\n'
    )

    with pytest.raises(ValueError, match="multiple contigs or strands"):
        _exons(str(gtf))


def test_exon_grouping_rejects_missing_transcript_id(tmp_path):
    gtf = tmp_path / "missing.gtf"
    gtf.write_text('1\ttest\texon\t1\t3\t.\t+\t.\tgene_biotype "protein_coding";\n')

    with pytest.raises(ValueError, match="no transcript_id"):
        _exons(str(gtf))


def test_exon_reference_validation_rejects_zero_overlap_and_out_of_bounds():
    with pytest.raises(ValueError, match="no exon contigs"):
        validate_exons_against_reference({"tx": [Exon("2", 0, 3, "+")]}, {"1": "AAA"})
    with pytest.raises(ValueError, match="exceeds reference contig length"):
        validate_exons_against_reference({"tx": [Exon("1", 0, 4, "+")]}, {"1": "AAA"})


def test_spliced_orf_crosses_exon_junction_to_genome():
    # genome: exon1 = ATG GCT (0..6), intron (6..12), exon2 = TGT AAA (12..18)
    chrom = "ATGGCT" + "NNNNNN" + "TGTAAA"
    seq, m = build_personalized_chromosome("1", chrom, [])
    orfs = build_transcript_orfs(_exons(GTF), {"1": (seq, m)}, min_len=3)
    tx = next(o for o in orfs if o.locus.genomic_strand == "+" and o.seq.startswith("MAC"))
    # residue index 2 (TGT=C) is the first residue fully inside exon2 -> genome pos 12,13,14
    rp = tx.locus.resolve(2, 1)
    assert [r.pos for r in rp] == [12, 13, 14]


def test_minus_strand_transcript_keeps_gpos_aligned():

    # exonA = genome [0,3) "AAA", exonB = genome [6,9) "GGG", minus strand.
    # transcript (5'->3') = revcomp("AAA"+"GGG") = "CCCTTT"; its 5' end is the high-coord end.
    seq, m = build_personalized_chromosome("1", "AAATTTGGG", [])
    exons = {"txm": [Exon("1", 0, 3, "-"), Exon("1", 6, 9, "-")]}
    orfs = build_transcript_orfs(exons, {"1": (seq, m)}, min_len=2)
    tx = next(o for o in orfs if o.locus.genomic_strand == "-" and o.locus.frame == 0)
    rp = tx.locus.resolve(0, 1)
    assert [r.pos for r in rp] == [8, 7, 6]  # descending genome coords, index-aligned to tx_seq


def test_intronic_indel_does_not_corrupt_exon2_resolution():
    # exon1 ATGGCT [0,6), intron [6,12), exon2 TGTAAA [12,18). An insertion inside the intron
    # shifts exon2's personalized positions; resolve must still report exon2 REFERENCE coords.
    chrom = "ATGGCT" + "NNNNNN" + "TGTAAA"
    seq, m = build_personalized_chromosome("1", chrom, [SmallVariant(8, "", "AAA", "ins1")])
    orfs = build_transcript_orfs(_exons(GTF), {"1": (seq, m)}, min_len=3)
    tx = next(o for o in orfs if o.locus.genomic_strand == "+" and o.seq.startswith("MAC"))
    rp = tx.locus.resolve(2, 1)  # residue 2 (TGT) is the first residue inside exon2 -> ref 12,13,14
    assert [r.pos for r in rp] == [12, 13, 14]


def test_exonic_insertion_is_retained_in_transcript():
    chrom = "ATGGCT" + "NNNNNN" + "TGTAAA"
    seq, coordinate_map = build_personalized_chromosome("1", chrom, [SmallVariant(15, "", "GCT", "ins-exon")])

    orfs = build_transcript_orfs(_exons(GTF), {"1": (seq, coordinate_map)}, min_len=5)

    target = next(orf for orf in orfs if not orf.locus.is_decoy and orf.seq.startswith("MACAK"))
    inserted_codon = target.locus.resolve(3, 1)
    assert [pos.pos for pos in inserted_codon] == [15, 15, 15]
    assert all(pos.is_inserted for pos in inserted_codon)


def test_delins_deleting_exonic_bases_marks_spanning_transcript_path():
    chrom = "GCT" * 10 + "CCC" + "GCT" * 10 + "TAA"
    exons = {"tx": [Exon("1", 0, 30, "+"), Exon("1", 33, len(chrom), "+")]}
    variant = SmallVariant(30, chrom[30:34], "T", "delins")
    sequence, coordinate_map = build_personalized_chromosome("1", chrom, [variant])

    orfs = build_transcript_orfs(exons, {"1": (sequence, coordinate_map)}, min_len=4)
    spanning_paths = []
    for orf in orfs:
        for aa_start in range(len(orf.seq) - 3):
            path = orf.locus.resolve(orf.aa_offset + aa_start, 4)
            reference_positions = [ref_pos.pos for ref_pos in path if not ref_pos.is_inserted]
            if min(reference_positions) < 30 and max(reference_positions) >= 34:
                spanning_paths.append(path)

    assert spanning_paths
    assert all(overlapping_variant_ids(path) == ["delins"] for path in spanning_paths)


def test_transcript_orfs_include_reversed_sequence_decoys():
    chrom = "ATGGCT" + "NNNNNN" + "TGTAAA"
    seq, coordinate_map = build_personalized_chromosome("1", chrom, [])

    orfs = build_transcript_orfs(_exons(GTF), {"1": (seq, coordinate_map)}, min_len=2, include_decoys=True)

    assert any(not orf.locus.is_decoy for orf in orfs)
    assert any(orf.locus.is_decoy for orf in orfs)
