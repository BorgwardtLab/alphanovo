from collections import Counter

import pytest

import kaleidoscope.variant_preparation as preparation_module
from kaleidoscope.variant_preparation import (
    _germline_candidate_passes,
    _validate_source,
    prepare_variants,
)
from kaleidoscope.variants import read_small_variants


def _prepare(
    *,
    sample: str,
    somatic,
    germline,
    reference: dict[str, str],
    output,
):
    return prepare_variants(
        sample,
        somatic,
        germline,
        reference,
        output,
        somatic_name=somatic.name,
        germline_candidate_name=germline.name if germline is not None else None,
        input_identities={
            "somatic_vcf": {"sha256": "a" * 64},
            "germline_candidate_vcf": ({"sha256": "b" * 64} if germline is not None else None),
        },
    )


def test_contig_alias_resolution_is_memoized_per_raw_vcf_name(tmp_path, monkeypatch):
    source = tmp_path / "sample-a.somatic.vcf"
    source.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t2\t.\tC\tT\t.\tPASS\t.\n"
        "chr1\t3\t.\tG\tA\t.\tPASS\t.\n"
    )
    resolved: list[str] = []
    original = preparation_module._reference_chromosome

    def resolving_once(chrom, reference):
        resolved.append(chrom)
        return original(chrom, reference)

    monkeypatch.setattr(preparation_module, "_reference_chromosome", resolving_once)
    preparation_module._add_source(
        source,
        preparation_module._SOMATIC,
        {"1": "ACGT"},
        {},
        Counter(),
    )

    assert resolved == ["chr1"]


def test_builds_reference_validated_combined_pass_vcf(tmp_path):
    somatic = tmp_path / "sample-a.somatic.vcf"
    somatic.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t2\t.\tC\tT\t.\tPASS\t.\n"
    )
    germline = tmp_path / "sample-a.germline.vcf"
    strong_info = "DP=20;TLOD=20;MBQ=35,35;MMQ=60,60;MPOS=20"
    germline.write_text(
        "##fileformat=VCFv4.2\n"
        "##tumor_sample=sample-a\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample-a\n"
        f"chr1\t2\t.\tC\tT\t.\t.\t{strong_info}\tGT:AD:AF:DP:SB\t0/1:10,10:0.5:20:5,5,5,5\n"
        f"chr1\t3\t.\tG\tA\t.\t.\t{strong_info}\tGT:AD:AF:DP:SB\t0/1:10,10:0.5:20:5,5,5,5\n"
        f"chr1\t4\t.\tT\tC\t.\t.\t{strong_info}\tGT:AD:AF:DP:SB\t0/1:2,2:0.5:4:1,1,1,1\n"
    )
    output = tmp_path / "combined.vcf"

    summary = _prepare(
        sample="sample-a",
        somatic=somatic,
        germline=germline,
        reference={"1": "ACGTACGT"},
        output=output,
    )

    variants = read_small_variants(str(output))["1"]
    assert {(variant.pos, variant.ref, variant.alt) for variant in variants} == {
        (1, "C", "T"),
        (2, "G", "A"),
    }
    assert "SRC=both" in output.read_text()
    assert "SRC=germline_candidate" in output.read_text()
    assert summary["sample"] == "sample-a"
    assert summary["source_sample_identity"]["germline_candidate"]["sample_columns"] == ["sample-a"]
    assert summary["counts"]["combined_unique_alleles"] == 2
    assert summary["counts"]["germline_candidate_depth_filter"] == 1
    assert summary["germline_candidate_contract"]["interpretation"].endswith("not confirmed germline")
    assert summary["prepared_vcf"]["size"] == output.stat().st_size
    assert len(summary["prepared_vcf"]["sha256"]) == 64


def test_somatic_source_accepts_generic_tumor_headers_but_not_another_sample(tmp_path):
    source = tmp_path / "sample-a.normalized.vcf"
    source.write_text(
        "##fileformat=VCFv4.2\n##tumor_sample=Tumor\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTumor\n"
    )

    identity = _validate_source(
        source,
        "sample-a",
        source_name=source.name,
        require_header_sample=False,
    )
    assert identity["tumor_sample_headers"] == ["Tumor"]
    assert identity["sample_columns"] == ["Tumor"]

    source.write_text(
        "##fileformat=VCFv4.2\n"
        "##tumor_sample=sample-b\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample-b\n"
    )
    with pytest.raises(ValueError, match="does not identify sample"):
        _validate_source(
            source,
            "sample-a",
            source_name=source.name,
            require_header_sample=False,
        )


def test_rejects_truncated_variant_source(tmp_path):
    source = tmp_path / "sample-a.normalized.vcf"
    source.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t2\t.\tC\tT\t.\tPASS\t.")

    with pytest.raises(ValueError, match="truncated"):
        _validate_source(
            source,
            "sample-a",
            source_name=source.name,
            require_header_sample=False,
        )


@pytest.mark.parametrize(
    ("info", "sample_value"),
    [
        ("DP=20;TLOD=NaN;MBQ=35,35;MMQ=60,60;MPOS=20", "0/1:10,10:0.5:20:5,5,5,5"),
        ("DP=20;TLOD=20;MBQ=35,Inf;MMQ=60,60;MPOS=20", "0/1:10,10:0.5:20:5,5,5,5"),
        ("DP=20;TLOD=20;MBQ=35,35;MMQ=60,60;MPOS=20", "0/1:10,10:NaN:20:5,5,5,5"),
    ],
)
def test_germline_candidate_filter_rejects_nonfinite_metrics(info, sample_value):
    fields = [
        "1",
        "2",
        ".",
        "C",
        "T",
        ".",
        ".",
        info,
        "GT:AD:AF:DP:SB",
        sample_value,
    ]
    counts = Counter()

    assert not _germline_candidate_passes(fields, counts)
    assert counts["germline_candidate_unparseable"] == 1


def _germline_candidate_fields(
    *,
    depth=20,
    allele_depths=(10, 10),
    allele_fraction=0.5,
    tumor_log_odds=20,
    strand_counts=(5, 5, 5, 5),
    median_base_qualities=(35, 35),
    median_mapping_qualities=(60, 60),
    median_position=20,
    tandem_repeat=False,
):
    info = (
        f"DP={depth};TLOD={tumor_log_odds};"
        f"MBQ={median_base_qualities[0]},{median_base_qualities[1]};"
        f"MMQ={median_mapping_qualities[0]},{median_mapping_qualities[1]};"
        f"MPOS={median_position}"
    )
    if tandem_repeat:
        info += ";STR"
    sample_value = (
        f"0/1:{allele_depths[0]},{allele_depths[1]}:{allele_fraction}:{depth}:"
        f"{','.join(str(value) for value in strand_counts)}"
    )
    return ["1", "2", ".", "C", "T", ".", ".", info, "GT:AD:AF:DP:SB", sample_value]


@pytest.mark.parametrize(
    ("overrides", "expected_result", "expected_counter"),
    [
        ({"depth": 9}, False, "germline_candidate_depth_filter"),
        ({"allele_depths": (10, 4)}, False, "germline_candidate_depth_filter"),
        ({"tumor_log_odds": 9.99}, False, "germline_candidate_likelihood_filter"),
        ({"strand_counts": (5, 5, 0, 1)}, False, "germline_candidate_strand_filter"),
        ({"median_base_qualities": (35, 29.99)}, False, "germline_candidate_quality_filter"),
        ({"median_mapping_qualities": (60, 29.99)}, False, "germline_candidate_quality_filter"),
        ({"median_position": 9.99}, False, "germline_candidate_quality_filter"),
        ({"allele_fraction": 0.299}, False, "germline_candidate_balance_filter"),
        ({"allele_depths": (4, 10)}, False, "germline_candidate_balance_filter"),
        (
            {"allele_fraction": 0.899, "allele_depths": (1, 10)},
            False,
            "germline_candidate_balance_filter",
        ),
        (
            {"allele_fraction": 0.9, "allele_depths": (2, 10)},
            False,
            "germline_candidate_balance_filter",
        ),
        ({"tandem_repeat": True}, False, "germline_candidate_tandem_repeat_filter"),
        (
            {
                "depth": 10,
                "allele_depths": (5, 5),
                "allele_fraction": 0.3,
                "tumor_log_odds": 10,
                "strand_counts": (5, 5, 1, 1),
                "median_base_qualities": (35, 30),
                "median_mapping_qualities": (60, 30),
                "median_position": 10,
            },
            True,
            "germline_candidate_heterozygous",
        ),
        (
            {"depth": 11, "allele_depths": (1, 10), "allele_fraction": 0.9},
            True,
            "germline_candidate_homozygous_alt",
        ),
    ],
)
def test_germline_candidate_filter_boundaries(overrides, expected_result, expected_counter):
    counts = Counter()

    assert _germline_candidate_passes(_germline_candidate_fields(**overrides), counts) is expected_result
    assert counts == Counter({expected_counter: 1})


@pytest.mark.parametrize(("reference_contig", "vcf_contig"), [("chr1", "chr1"), ("MT", "chrM")])
def test_preparation_reconciles_contigs_against_reference(tmp_path, reference_contig, vcf_contig):
    somatic = tmp_path / "sample-a.somatic.vcf"
    somatic.write_text(
        f"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n{vcf_contig}\t2\t.\tC\tT\t.\tPASS\t.\n"
    )
    output = tmp_path / "combined.vcf"

    _prepare(
        sample="sample-a",
        somatic=somatic,
        germline=None,
        reference={reference_contig: "ACGT"},
        output=output,
    )

    assert set(read_small_variants(str(output))) == {reference_contig}
