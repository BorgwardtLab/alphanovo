import gzip
from pathlib import Path

import pytest

from kaleidoscope.variants import SmallVariant, read_small_variants, variant_sort_key

VCF = str(Path(__file__).parent / "test_data" / "toy.mutect2.vcf")


def test_pass_filter_only():
    var = read_small_variants(VCF)
    ids = {v.display_id for vs in var.values() for v in vs}
    assert "rs_fail" not in ids


def test_snv_is_zero_based_and_trimmed():
    v = next(v for v in read_small_variants(VCF)["1"] if v.display_id == "rs_snv")
    assert (v.pos, v.ref, v.alt) == (3, "A", "G")
    assert v.event_id != v.display_id


def test_insertion_trimmed_to_inserted_bases():
    v = next(v for v in read_small_variants(VCF)["1"] if v.display_id == "rs_ins")
    # anchor at POS 7 (0-based 6) kept; inserted "TT" after it
    assert (v.pos, v.ref, v.alt) == (7, "", "TT")


def test_deletion_trimmed_to_deleted_bases():
    v = next(v for v in read_small_variants(VCF)["1"] if v.display_id == "rs_del")
    # anchor G kept at 0-based 9; deleted "AA" at 10,11
    assert (v.pos, v.ref, v.alt) == (10, "AA", "")


def test_mnv_is_fully_minimized_before_event_identity(tmp_path):
    vcf = tmp_path / "calls.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t10\tmnv\tAAC\tAAG\t.\tPASS\t.\n"
    )

    variant = read_small_variants(str(vcf))["1"][0]

    assert (variant.pos, variant.ref, variant.alt) == (11, "C", "G")


@pytest.mark.parametrize(
    ("ref", "alt"),
    [("A", "C,T"), ("A", "<DEL>"), ("A", "*"), ("A", "A[2:3["), ("N", "A")],
)
def test_unsupported_alleles_are_rejected(tmp_path, ref, alt):
    vcf = tmp_path / "calls.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"1\t2\tbad_alt\t{ref}\t{alt}\t.\tPASS\t.\n"
    )

    with pytest.raises(ValueError, match=r"bad_alt at 1:2"):
        read_small_variants(str(vcf))


def test_event_ids_are_stable_across_vcf_row_order(tmp_path):
    header = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    records = [
        "1\t2\tfirst\tA\tC\t.\tPASS\t.\n",
        "1\t4\tsecond\tG\tT\t.\tPASS\t.\n",
    ]
    first = tmp_path / "first.vcf"
    second = tmp_path / "second.vcf"
    first.write_text(header + "".join(records))
    second.write_text(header + "".join(reversed(records)))

    first_ids = {
        (variant.pos, variant.ref, variant.alt): variant.event_id for variant in read_small_variants(str(first))["1"]
    }
    second_ids = {
        (variant.pos, variant.ref, variant.alt): variant.event_id for variant in read_small_variants(str(second))["1"]
    }

    assert first_ids == second_ids


def test_missing_vcf_id_gets_coordinate_display_id(tmp_path):
    vcf = tmp_path / "calls.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t2\t.\tA\tC\t.\tPASS\t.\n")

    variant = read_small_variants(str(vcf))["1"][0]

    assert variant.display_id == "1:2:A>C"
    assert variant.event_id != variant.display_id


def test_duplicate_normalized_variant_alleles_are_rejected(tmp_path):
    vcf = tmp_path / "calls.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "1\t2\tfirst\tA\tC\t.\tPASS\t.\n"
        "1\t2\tsecond\tA\tC\t.\tPASS\t.\n"
    )

    with pytest.raises(ValueError, match="duplicate normalized variant allele"):
        read_small_variants(str(vcf))


def test_sorted_by_pos():
    positions = [v.pos for v in read_small_variants(VCF)["1"]]
    assert positions == sorted(positions)


def test_structural_sort_orders_insertions_then_longest_reference_span():
    variants = [
        SmallVariant(4, "A", "T", "snv"),
        SmallVariant(4, "", "C", "insertion"),
        SmallVariant(4, "AAA", "", "deletion"),
    ]

    assert [variant.event_id for variant in sorted(variants, key=variant_sort_key)] == [
        "insertion",
        "deletion",
        "snv",
    ]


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
