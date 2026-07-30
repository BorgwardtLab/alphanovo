from kaleidoscope.coordinate_map import CoordinateView, build_personalized_chromosome
from kaleidoscope.orf import six_frame_orfs


def test_forward_orf_resolves_to_reference():
    # ATG GCT TGT  = M A C  on the + strand, frame 0
    ref = "ATGGCTTGT"
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs(seq, m, min_len=3)
    fwd = next(o for o in orfs if o.locus.strand == "+" and o.seq.startswith("MAC"))
    refpos = fwd.locus.resolve(0, 1)  # first codon -> ref 0,1,2
    assert [r.pos for r in refpos] == [0, 1, 2]
    assert all(r.chrom == "1" for r in refpos)


def test_reverse_strand_resolves_descending():
    ref = "ATGGCTTGT"  # revcomp = ACAAGCCAT
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs(seq, m, min_len=2)
    rev = next(o for o in orfs if o.locus.strand == "-")
    # first nucleotide of the minus-strand frame maps to the 3' end of the reference
    first = rev.locus.resolve(0, 1)[0]
    assert first.pos == len(ref) - 1


def test_decoy_flag_propagates():
    ref = "ATGGCTTGT"
    seq, m = build_personalized_chromosome("1", ref, [])
    orfs = six_frame_orfs(seq, m, min_len=2, is_decoy=True)
    assert all(o.locus.is_decoy for o in orfs)


def test_mitochondrial_orfs_use_the_vertebrate_code():
    ref = "ATATGATAA"
    seq, coordinate_map = build_personalized_chromosome("MT", ref, [])

    orfs = six_frame_orfs(seq, coordinate_map, min_len=2, mitochondrial=True)

    assert any(orf.locus.strand == "+" and orf.seq == "MW" for orf in orfs)


def test_window_frames_are_reported_on_the_full_sequence_axis():
    ref = "AATGGCTTGTAAA"
    seq, coordinate_map = build_personalized_chromosome("1", ref, [])
    start = 1
    view = CoordinateView(coordinate_map, start=start, length=len(seq) - start)

    orfs = six_frame_orfs(
        seq[start:],
        view,
        min_len=1,
        axis_start=start,
        axis_length=len(seq),
    )

    assert all(
        orf.locus.frame
        == (
            (start + orf.locus.local_frame) % 3
            if orf.locus.strand == "+"
            else (len(seq) - start - len(seq[start:]) + orf.locus.local_frame) % 3
        )
        for orf in orfs
    )
