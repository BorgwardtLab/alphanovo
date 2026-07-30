import json
import threading
from collections import Counter
from pathlib import Path

import pytest

import experiments.kaleidoscope.prepare_combined_vcf as prepare_module
from experiments.kaleidoscope.prepare_combined_vcf import main
from kaleidoscope.cli import variant_preparation_identity
from kaleidoscope.variants import read_small_variants


def test_builds_reference_validated_combined_pass_vcf(tmp_path):
    reference = tmp_path / "ref.fa"
    reference.write_text(">1\nACGTACGT\n")
    somatic = tmp_path / "somatic" / "sample-a.vcf"
    somatic.parent.mkdir()
    somatic.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nchr1\t2\t.\tC\tT\t.\tPASS\t.\n"
    )
    germline = tmp_path / "germline" / "sample-a.vcf"
    germline.parent.mkdir()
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
    summary = tmp_path / "combined.json"

    main(
        sample="sample-a",
        somatic_vcf=somatic,
        out_vcf=output,
        ref_fasta=reference,
        germline_vcf=germline,
        summary_json=summary,
    )

    variants = read_small_variants(str(output))["1"]
    assert {(variant.pos, variant.ref, variant.alt) for variant in variants} == {
        (1, "C", "T"),
        (2, "G", "A"),
    }
    output_text = output.read_text()
    assert "SRC=both" in output_text
    assert "SRC=germline_candidate" in output_text
    audit = json.loads(summary.read_text())
    assert audit["version"] == 3
    assert audit["output_vcf_identity"]["size"] == output.stat().st_size
    assert audit["inputs"]["somatic_vcf"]["sha256"]
    assert output.is_symlink()
    assert summary.is_symlink()
    assert output.resolve().parent == summary.resolve().parent
    assert Path(audit["output_vcf"]) == output.resolve()
    assert audit["source_sample_identity"]["germline_candidate"]["sample_columns"] == ["sample-a"]
    assert audit["counts"]["combined_unique_alleles"] == 2
    assert audit["counts"]["germline_candidate_depth_filter"] == 1
    assert audit["germline_candidate_contract"]["interpretation"].endswith("not confirmed germline")
    identity = variant_preparation_identity(summary, output, reference, "sample-a")
    assert identity["validation"]["sample"] == "sample-a"
    with pytest.raises(ValueError, match="expected variant sample"):
        variant_preparation_identity(summary, output, reference, "different-sample")


def test_somatic_source_accepts_generic_tumor_headers_but_not_another_sample(tmp_path):
    source = tmp_path / "sample-a.normalized.vcf"
    source.write_text(
        "##fileformat=VCFv4.2\n##tumor_sample=Tumor\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTumor\n"
    )

    identity = prepare_module._validate_source_sample(
        source,
        "sample-a",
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
        prepare_module._validate_source_sample(
            source,
            "sample-a",
            require_header_sample=False,
        )


def test_rejects_truncated_variant_source(tmp_path):
    source = tmp_path / "sample-a.normalized.vcf"
    source.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t2\t.\tC\tT\t.\tPASS\t.")

    with pytest.raises(ValueError, match="truncated"):
        prepare_module._validate_source_sample(
            source,
            "sample-a",
            require_header_sample=False,
        )


def test_failed_preparation_never_publishes_completion_marker(tmp_path, monkeypatch):
    reference = tmp_path / "ref.fa"
    reference.write_text(">1\nACGT\n")
    somatic = tmp_path / "sample-a.vcf"
    somatic.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t2\t.\tC\tT\t.\tPASS\t.\n"
    )
    output = tmp_path / "combined.vcf"
    output.write_text("previous complete VCF\n")
    summary = tmp_path / "combined.json"
    summary.write_text("previous completion marker\n")

    def fail_vcf_write(path, *_args):
        path.write_text("partial VCF\n")
        raise RuntimeError("simulated VCF writer failure")

    monkeypatch.setattr(prepare_module, "_write_vcf", fail_vcf_write)
    with pytest.raises(RuntimeError, match="simulated VCF writer failure"):
        main(
            sample="sample-a",
            somatic_vcf=somatic,
            out_vcf=output,
            ref_fasta=reference,
            germline_vcf=None,
            summary_json=summary,
        )

    assert output.read_text() == "previous complete VCF\n"
    assert summary.read_text() == "previous completion marker\n"


def test_rejects_output_alias_before_modifying_source(tmp_path):
    reference = tmp_path / "ref.fa"
    reference.write_text(">1\nACGT\n")
    somatic = tmp_path / "sample-a.vcf"
    original = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    somatic.write_text(original)

    with pytest.raises(ValueError, match="must not alias"):
        main(
            sample="sample-a",
            somatic_vcf=somatic,
            out_vcf=tmp_path / "combined.vcf",
            ref_fasta=reference,
            germline_vcf=None,
            summary_json=somatic,
        )

    assert somatic.read_text() == original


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

    assert not prepare_module._germline_candidate_passes(fields, counts)
    assert counts["germline_candidate_unparseable"] == 1


@pytest.mark.parametrize(("reference_contig", "vcf_contig"), [("chr1", "chr1"), ("MT", "chrM")])
def test_preparation_reconciles_contigs_against_reference(tmp_path, reference_contig, vcf_contig):
    reference = tmp_path / "ref.fa"
    reference.write_text(f">{reference_contig}\nACGT\n")
    somatic = tmp_path / "sample-a.vcf"
    somatic.write_text(
        f"##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n{vcf_contig}\t2\t.\tC\tT\t.\tPASS\t.\n"
    )
    output = tmp_path / "combined.vcf"

    main(
        sample="sample-a",
        somatic_vcf=somatic,
        out_vcf=output,
        ref_fasta=reference,
        germline_vcf=None,
        summary_json=None,
    )

    assert set(read_small_variants(str(output))) == {reference_contig}


def test_preparation_reader_sees_one_generation_during_pointer_switch(tmp_path, monkeypatch):
    reference = tmp_path / "ref.fa"
    reference.write_text(">1\nACGTACGT\n")
    somatic = tmp_path / "sample-a.vcf"
    somatic.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t2\t.\tC\tT\t.\tPASS\t.\n"
    )
    output = tmp_path / "combined.vcf"
    summary = tmp_path / "combined.preparation.json"
    main(
        sample="sample-a",
        somatic_vcf=somatic,
        out_vcf=output,
        ref_fasta=reference,
        germline_vcf=None,
        summary_json=summary,
    )
    variant_preparation_identity(summary, output, reference, "sample-a")
    somatic.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t3\t.\tG\tA\t.\tPASS\t.\n"
    )

    switched = threading.Event()
    release = threading.Event()
    original_point_current = prepare_module._point_current

    def pause_after_switch(root, generation):
        original_point_current(root, generation)
        switched.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(prepare_module, "_point_current", pause_after_switch)
    failure = []

    def publish():
        try:
            main(
                sample="sample-a",
                somatic_vcf=somatic,
                out_vcf=output,
                ref_fasta=reference,
                germline_vcf=None,
                summary_json=summary,
            )
        except BaseException as error:  # noqa: BLE001
            failure.append(error)

    publisher = threading.Thread(target=publish)
    publisher.start()
    assert switched.wait(timeout=5)
    try:
        variant_preparation_identity(summary, output, reference, "sample-a")
    finally:
        release.set()
        publisher.join(timeout=5)

    assert not publisher.is_alive()
    assert not failure
    variant_preparation_identity(summary, output, reference, "sample-a")


def test_preparation_publication_repairs_one_missing_managed_link(tmp_path):
    reference = tmp_path / "ref.fa"
    reference.write_text(">1\nACGTACGT\n")
    somatic = tmp_path / "sample-a.vcf"
    somatic.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t2\t.\tC\tT\t.\tPASS\t.\n"
    )
    output = tmp_path / "combined.vcf"
    summary = tmp_path / "combined.preparation.json"
    arguments = {
        "sample": "sample-a",
        "somatic_vcf": somatic,
        "out_vcf": output,
        "ref_fasta": reference,
        "germline_vcf": None,
        "summary_json": summary,
    }
    main(**arguments)
    summary_bytes = summary.read_bytes()
    summary.unlink()
    summary.write_bytes(summary_bytes)

    main(**arguments)

    assert output.is_symlink()
    assert summary.is_symlink()
    variant_preparation_identity(summary, output, reference, "sample-a")
