from pathlib import Path

import pandas as pd
import pytest
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import FeatureLocation, SeqFeature
from Bio.SeqRecord import SeqRecord
from typer.testing import CliRunner

from experiments.plasma.personal_proteome_panel.vcf_to_fasta import (
    app,
    build_mutated_records,
    create_mutation,
    index_fasta_headers,
    pick_header,
    prepare_variant_table,
)


@pytest.mark.parametrize(
    ("change", "expected", "position"),
    [
        ("NM_TEST.1:c.4G>T", "ATGTCTTAA", 4),
        ("c.4_6delGCT", "ATGTAA", 4),
        ("c.3_4insAAA", "ATGAAAGCTTAA", 3),
        ("c.4_6delGCTinsAAA", "ATGAAATAA", 4),
        ("c.4_6dupGCT", "ATGGCTGCTTAA", 4),
        ("c.4_6inv", "ATGAGCTAA", 4),
    ],
)
def test_create_mutation_supports_hgvs_coding_changes(change: str, expected: str, position: int) -> None:
    mutated, observed_position = create_mutation("ATGGCTTAA", change)

    assert str(mutated) == expected
    assert observed_position == position


@pytest.mark.parametrize(
    "change",
    [
        "c.4A>T",
        "c.4_6delAAA",
        "c.4_6delAAAinsCCC",
        "c.4_6dupAAA",
        "c.4_6invAAA",
    ],
)
def test_create_mutation_rejects_hgvs_reference_mismatch(change: str) -> None:
    with pytest.raises(ValueError, match="HGVS/reference mismatch"):
        create_mutation("ATGGCTTAA", change)


def _maf_row(**overrides: str) -> dict[str, str]:
    row = {
        "Hugo_Symbol": "TEST",
        "RefSeq": "NM_TEST.1",
        "SWISSPROT": "P00001",
        "TREMBL": "",
        "HGVSc": "NM_TEST.1:c.4G>T",
        "HGVSp": "p.Ala2Ser",
        "HGVSp_Short": "p.A2S",
        "Consequence": "missense_variant",
        "AF": "0.0001",
    }
    row.update(overrides)
    return row


def _write_maf(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text("#version 2.4\n" + pd.DataFrame(rows).to_csv(sep="\t", index=False), encoding="utf-8")


def test_prepare_variant_table_filters_consequences_intronic_hgvs_and_population_frequency(tmp_path: Path) -> None:
    maf = tmp_path / "input.maf"
    _write_maf(
        maf,
        [
            _maf_row(),
            _maf_row(Hugo_Symbol="SYN", RefSeq="NM_SYN.1", Consequence="synonymous_variant"),
            _maf_row(Hugo_Symbol="INTRON", RefSeq="NM_INTRON.1", HGVSc="NM_INTRON.1:c.4+1G>T"),
            _maf_row(Hugo_Symbol="COMMON", RefSeq="NM_COMMON.1", AF="0.01"),
        ],
    )

    variants = prepare_variant_table(str(maf), max_pop_af=0.001)

    assert variants["Gene Name"].tolist() == ["TEST"]
    assert variants["Mut Gene"].tolist() == [["NM_TEST.1:c.4G>T"]]


def _record() -> SeqRecord:
    record = SeqRecord(Seq("ATGGCTTAA"), id="NM_TEST.1", name="NM_TEST", description="test transcript")
    record.annotations["molecule_type"] = "DNA"
    record.features = [
        SeqFeature(FeatureLocation(0, 9), type="gene"),
        SeqFeature(FeatureLocation(0, 9), type="CDS"),
    ]
    return record


def test_headers_and_translation_produce_uniprot_style_mutated_record(tmp_path: Path) -> None:
    headers = tmp_path / "headers.fasta"
    headers.write_text(
        ">sp|P00001|TEST_HUMAN Test protein OS=Homo sapiens OX=9606 GN=TEST PE=1 SV=1\n"
        ">sp|P00002|OTHER_HUMAN Other protein OS=Homo sapiens OX=9606 GN=OTHER PE=1 SV=1\n"
        ">tr|A00001|ALT_HUMAN Alternate protein OS=Homo sapiens OX=9606 GN=ALT PE=4 SV=1\n",
        encoding="utf-8",
    )
    by_accession, swissprot_by_gene, trembl_by_gene = index_fasta_headers(str(headers))
    variants = pd.DataFrame(
        {
            "Gene Name": ["TEST"],
            "Gene ID": ["NM_TEST.1"],
            "Swissprot ID": ["P00001"],
            "Trembl ID": [""],
            "Mut Gene": [["NM_TEST.1:c.4G>T"]],
            "Mut Prot": [["p.Ala2Ser"]],
            "Mut Prot Short": [["A2S"]],
            "Mut Type": [["missense_variant"]],
        }
    )

    output = build_mutated_records({"NM_TEST.1": _record()}, variants, by_accession, swissprot_by_gene, trembl_by_gene)

    assert pick_header("P00001", "TEST", by_accession, swissprot_by_gene, trembl_by_gene) == by_accession["P00001"]
    assert output[0].id == "sp|P00001_A2S|TEST_HUMAN"
    assert output[0].description == "Test protein p.Ala2Ser OS=Homo sapiens OX=9606 GN=TEST PE=1 SV=1"
    assert str(output[0].seq) == "MS"


def test_tiny_cli_output_is_frozen(tmp_path: Path) -> None:
    maf = tmp_path / "input.maf"
    headers = tmp_path / "headers.fasta"
    cache = tmp_path / "cache"
    output = tmp_path / "mutated.fasta"
    _write_maf(maf, [_maf_row()])
    headers.write_text(
        ">sp|P00001|TEST_HUMAN Test protein OS=Homo sapiens OX=9606 GN=TEST PE=1 SV=1\n",
        encoding="utf-8",
    )
    genbank_dir = cache / "genbank"
    genbank_dir.mkdir(parents=True)
    SeqIO.write(_record(), genbank_dir / "NM_TEST.1.gb", "genbank")
    (cache / "attempted_ids.txt").write_text("NM_TEST.1\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "--input-file",
            str(maf),
            "--output-file",
            str(output),
            "--headers",
            str(headers),
            "--cache-dir",
            str(cache),
            "--email",
            "tests@example.org",
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.read_text(encoding="utf-8") == (
        ">sp|P00001_A2S|TEST_HUMAN Test protein p.Ala2Ser OS=Homo sapiens OX=9606 GN=TEST PE=1 SV=1\nMS\n"
    )
