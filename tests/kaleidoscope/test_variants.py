import gzip
from pathlib import Path

import pytest

from kaleidoscope.variants import SmallVariant, read_small_variants

VCF = str(Path(__file__).parent / "test_data" / "toy.mutect2.vcf")


def test_pass_filter_only():
    var = read_small_variants(VCF)
    ids = {v.vid for vs in var.values() for v in vs}
    assert "rs_fail" not in ids


def test_snv_is_zero_based_and_trimmed():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_snv")
    assert v == SmallVariant(3, "A", "G", "rs_snv")


def test_insertion_trimmed_to_inserted_bases():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_ins")
    # anchor at POS 7 (0-based 6) kept; inserted "TT" after it
    assert v == SmallVariant(7, "", "TT", "rs_ins")


def test_deletion_trimmed_to_deleted_bases():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_del")
    # anchor G kept at 0-based 9; deleted "AA" at 10,11
    assert v == SmallVariant(10, "AA", "", "rs_del")


def test_multiallelic_takes_first_alt():
    v = next(v for v in read_small_variants(VCF)["1"] if v.vid == "rs_multi")
    assert v.alt == "C"


def test_sorted_by_pos():
    positions = [v.pos for v in read_small_variants(VCF)["1"]]
    assert positions == sorted(positions)


def test_compressed_vcf_suffix_is_rejected(tmp_path):
    vcf = tmp_path / "calls.vcf.gz"
    vcf.write_bytes(b"")

    with pytest.raises(ValueError, match=r"uncompressed \.vcf"):
        read_small_variants(str(vcf))


def test_gzip_payload_with_vcf_suffix_is_rejected(tmp_path):
    vcf = tmp_path / "calls.vcf"
    with gzip.open(vcf, "wt") as fh:
        fh.write("##fileformat=VCFv4.2\n")

    with pytest.raises(ValueError, match="must be uncompressed"):
        read_small_variants(str(vcf))
