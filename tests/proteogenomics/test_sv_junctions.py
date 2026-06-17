from pathlib import Path

from alphanovo.proteogenomics.sv_junctions import (
    StructuralVariant,
    build_junction_orfs,
    read_manta_svs,
)

VCF = str(Path(__file__).parents[1] / "test_data" / "proteogenomics" / "toy.manta.vcf")


def test_pass_only():
    svs = read_manta_svs(VCF)
    assert {s.sv_id for s in svs} == {"DEL0", "BND0", "BND1", "DUP0", "INS0"}


def test_del_has_end():
    d = next(s for s in read_manta_svs(VCF) if s.sv_id == "DEL0")
    assert d.svtype == "DEL" and d.pos == 9 and d.end == 19


def test_bnd_mate_parsed():
    b = next(s for s in read_manta_svs(VCF) if s.sv_id == "BND0")
    assert b.mate_chrom == "2" and b.mate_pos == 49


def test_del_junction_spans_breakpoint():
    ref = {"1": "AAAAAAAAAA" + "GGGGGGGGGG" + "CCCCCCCCCC" + "TTTTTTTTTT"}  # 40 bp
    svs = [s for s in read_manta_svs(VCF) if s.sv_id == "DEL0"]
    orfs = build_junction_orfs(svs, ref, window=6, min_len=2)
    assert orfs, "expected a junction ORF"
    assert all(o.locus.track == "junction" for o in orfs)
    assert any(o.locus.extra["sv_id"] == "DEL0" for o in orfs)


def test_bnd_junction_uses_two_chromosomes():
    ref = {"1": "ACGT" * 30, "2": "TGCA" * 30}
    svs = [s for s in read_manta_svs(VCF) if s.sv_id == "BND0"]
    orfs = build_junction_orfs(svs, ref, window=6, min_len=2)
    extra = orfs[0].locus.extra
    # C]2:50] is the t]p] orientation: local left flank on chr1, reverse-complemented mate window on chr2
    assert extra["left"][0] == "1" and extra["right"][0] == "2"


def test_dup_builds_tandem_junction():
    ref = {"1": "ACGT" * 60}  # 240 bp covers POS 101 / END 120
    svs = [s for s in read_manta_svs(VCF) if s.sv_id == "DUP0"]
    orfs = build_junction_orfs(svs, ref, window=6, min_len=2)
    assert orfs and all(o.locus.extra["svtype"] == "DUP" for o in orfs)


def test_ins_injects_svinsseq():
    ref = {"1": "ACGT" * 60}
    svs = [s for s in read_manta_svs(VCF) if s.sv_id == "INS0"]
    assert svs[0].ins_seq == "TTTTTT"
    orfs = build_junction_orfs(svs, ref, window=6, min_len=2)
    assert orfs and all(o.locus.extra["svtype"] == "INS" for o in orfs)


def test_ins_without_svinsseq_is_skipped():
    ref = {"1": "ACGT" * 60}
    sv = StructuralVariant("1", 200, "INSx", "INS", 200, "<INS>", None, None, ins_seq=None)
    assert build_junction_orfs([sv], ref, window=6, min_len=2) == []


def test_dup_second_copy_starts_at_pos_plus_one():
    from alphanovo.proteogenomics.sv_junctions import _junction_parts

    # pos0=100, end0=119: duplicated span is [101,119]; second copy must start at 101 (pos+1).
    sv = StructuralVariant("1", 100, "DUP0", "DUP", 119, "<DUP>", None, None)
    (_lseq, left_pos), (_rseq, right_pos) = _junction_parts(sv, {"1": "ACGT" * 40}, 6)
    assert right_pos[0] == ("1", 101)  # not ("1", 100)
    assert left_pos[-1] == ("1", 119)  # first copy ends at the duplicated span's end
