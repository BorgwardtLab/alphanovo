from pathlib import Path

from alphanovo.proteogenomics.variants import SmallVariant, read_small_variants

VCF = str(Path(__file__).parents[1] / "test_data" / "proteogenomics" / "toy.mutect2.vcf")


def test_pass_filter_only():
    var = read_small_variants(VCF)
    ids = {v.vid for vs in var.values() for v in vs}
    assert "rs_fail" not in ids


def test_snv_is_zero_based_and_trimmed():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_snv")
    assert v == SmallVariant("1", 3, "A", "G", "rs_snv")


def test_insertion_trimmed_to_inserted_bases():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_ins")
    # anchor at POS 7 (0-based 6) kept; inserted "TT" after it
    assert v == SmallVariant("1", 7, "", "TT", "rs_ins")


def test_deletion_trimmed_to_deleted_bases():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_del")
    # anchor G kept at 0-based 9; deleted "AA" at 10,11
    assert v == SmallVariant("1", 10, "AA", "", "rs_del")


def test_multiallelic_takes_first_alt():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_multi")
    assert v.alt == "C"


def test_sorted_by_pos():
    positions = [v.pos for v in read_small_variants(VCF)["1"]]
    assert positions == sorted(positions)
