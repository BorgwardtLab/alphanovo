from alphanovo.proteogenomics.coordinate_map import build_personalized_chromosome
from alphanovo.proteogenomics.orf import six_frame_orfs


def test_forward_orf_resolves_to_reference():
    # ATG GCT TGT  = M A C  on the + strand, frame 0
    ref = "ATGGCTTGT"
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs("1", seq, m, min_len=3)
    fwd = next(o for o in orfs if o.locus.strand == "+" and o.seq.startswith("MAC"))
    refpos = fwd.locus.resolve(0, 1)  # first codon -> ref 0,1,2
    assert [r.pos for r in refpos] == [0, 1, 2]
    assert all(r.chrom == "1" for r in refpos)


def test_reverse_strand_resolves_descending():
    ref = "ATGGCTTGT"  # revcomp = ACAAGCCAT
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs("1", seq, m, min_len=2)
    rev = next(o for o in orfs if o.locus.strand == "-")
    # first nucleotide of the minus-strand frame maps to the 3' end of the reference
    first = rev.locus.resolve(0, 1)[0]
    assert first.pos == len(ref) - 1


def test_decoy_flag_propagates():
    ref = "ATGGCTTGT"
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs("1", seq, m, min_len=2, is_decoy=True)
    assert all(o.locus.is_decoy for o in orfs)
