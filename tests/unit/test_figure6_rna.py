"""Numerical RNA selection, averaging and exclusion rules."""

import numpy as np
import pandas as pd
import pytest

from experiments.dark_immunopeptidome import rna


@pytest.fixture
def reference(tmp_path):
    records = [
        ("gene", f'gene_id "ENSG000{i}.2"; gene_name "{name}"; gene_type "protein_coding";')
        for i, name in enumerate(("AMBIG", "AMBIG", "ZERO", "ABSENT", "OTHER"), 1)
    ]
    records += [
        ("transcript", 'gene_id "ENSG0001.2"; transcript_id "ENST0001.3";'),
        ("CDS", 'gene_id "ENSG0001.2"; protein_id "ENSP0001.4";'),
    ]
    path = tmp_path / "genes.gtf"
    path.write_text("".join(f"chr1\tGENCODE\t{feature}\t1\t9\t.\t+\t.\t{attrs}\n" for feature, attrs in records))
    return rna.read_gene_reference(path)


@pytest.fixture
def cpm():
    samples = tuple(f"sample_{i}" for i in range(12))
    table = pd.DataFrame({sample: [12 if i == 0 else 0, i + 1, 0, 100] for i, sample in enumerate(samples)})
    return table.assign(gene_id=["ENSG0001.2", "ENSG0002.2", "ENSG0003.2", "ENSG0005.2"]), samples


@pytest.fixture
def accepted():
    return pd.DataFrame(
        {
            "peptide": ["CANON", "OVERLAP", "ZERO", "ABSENT", "MISSING", "UNKNOWN"],
            "population": ["Canonical", *("Noncanonical",) * 5],
        }
    )


@pytest.fixture
def candidates(accepted):
    tokens = {
        "CANON": ["AMBIG"],
        "OVERLAP": ["ENST0001.99", "ENSG0001.2"],
        "ZERO": ["ZERO"],
        "ABSENT": ["ABSENT"],
        "UNKNOWN": ["UNRECORDED"],
    }
    rows = [(p, pop, token) for p, pop in accepted.itertuples(index=False, name=None) for token in tokens.get(p, [])]
    return pd.DataFrame(rows, columns=["peptide", "population", "gene_token"]).assign(
        source="DIA reference", accession="source", source_accession="source", source_cds=True
    )


def test_means_groups_and_exclusions(cpm, reference, accepted, candidates):
    table, samples = cpm
    result = rna.compare_genes(table, samples, reference, accepted, candidates)
    means = result.gene_means.set_index("gene_id")
    assert means.mean_cpm.tolist() == [1, 6.5, 0, 100]
    pd.testing.assert_frame_equal(means.loc[:, samples].reset_index(drop=True), table.loc[:, samples])
    values = result.values  # noqa: PD011
    assert values.loc[values.group.eq("Canonical"), "gene_id"].tolist() == ["ENSG0001", "ENSG0002"]
    assert values.loc[values.group.eq("Noncanonical"), "gene_id"].tolist() == ["ENSG0001"]
    assert not values.duplicated(["group", "gene_id"]).any()
    assert result.peptide_audit.reason.tolist() == [
        "included",
        "included",
        "zero_expression",
        "missing_rna",
        "no_supported_assignment",
        "unresolved_gene",
    ]
    groups = result.group_audit.set_index("group")
    assert groups.loc["Noncanonical", ["excluded_zero_genes", "missing_rna_genes", "plotted_genes"]].tolist() == [
        1,
        1,
        1,
    ]
    empty = rna.compare_genes(table, samples, reference, accepted, candidates.iloc[:0])
    assert empty.peptide_audit.reason.eq("no_supported_assignment").all()


@pytest.mark.parametrize("value", [np.nan, np.inf, -1])
def test_invalid_cpm_cannot_change_the_denominator(cpm, reference, value):
    table, samples = cpm
    table[samples[0]] = table[samples[0]].astype(float)
    table.loc[0, samples[0]] = value
    with pytest.raises(ValueError, match="nonnegative and finite"):
        rna.gene_means(table, samples, reference)


def test_duplicate_genes_cannot_be_counted_twice(cpm, reference):
    table, samples = cpm
    duplicate = table.iloc[[0]].assign(gene_id="ENSG0001.7")
    with pytest.raises(ValueError, match="duplicate stable gene IDs"):
        rna.gene_means(pd.concat([table, duplicate]), samples, reference)


def test_samples_align_without_imputation(tmp_path, cpm):
    table, samples = cpm
    for sample in samples:
        table.loc[::-1, ["gene_id", sample]].rename(columns={sample: "CPM"}).to_csv(
            tmp_path / f"{sample}.genes.CPM.tsv", sep="\t", index=False
        )
    combined, _, paths = rna.read_cpm(tmp_path)
    pd.testing.assert_frame_equal(
        combined.set_index("gene_id").sort_index().loc[:, samples], table.set_index("gene_id")
    )
    pd.read_csv(paths[0], sep="\t").iloc[:-1].to_csv(paths[0], sep="\t", index=False)
    with pytest.raises(AssertionError, match="gene population differs"):
        rna.read_cpm(tmp_path)


def test_all_identifier_aliases_and_header_candidates_survive(tmp_path, reference):
    assert reference.resolve("ENSP0001.99") == reference.resolve("ENST0001") == {"ENSG0001"}
    assert reference.resolve("AMBIG") == {"ENSG0001", "ENSG0002"}
    assert rna.stable_identifier("ENSG0001.2_PAR_Y") == "ENSG0001_PAR_Y"
    assert rna.stable_identifier("AC009237.14") == "AC009237.14"
    path = tmp_path / "source.fasta"
    path.write_text(">sp|P12345|record ENSG0001.2 ENST0002.3 GN=AMBIG TA=ENST0003.4,ENST0004.5\nPEPTIDE\n")
    assert {row["gene_token"] for row in rna._header_rows(path, {"P12345"})} == {
        "ENSG0001.2",
        "ENST0002.3",
        "AMBIG",
        "ENST0003.4",
        "ENST0004.5",
    }


def test_accepted_sources_respect_wells_pep_and_il(tmp_path):
    matrix = pd.DataFrame(
        {
            "peptide": ["AIIPEPTIDE"],
            "population": ["Canonical"],
            **{well: [well == "C11"] for well in rna.mpnst_dia.WELLS},
        }
    )
    report = pd.DataFrame(
        {
            "Run": ["HumanP1_1_C11", "HumanP1_1_C12", "HumanP1_2_C11"],
            "Protein.Ids": ["P12345", "P99999", "P54321"],
            "Stripped.Sequence": ["AILPEPTIDE"] * 3,
            "PEP": [0.001, 0.001, 0.1],
        }
    )
    path = tmp_path / "report.parquet"
    report.to_parquet(path, index=False)
    assert rna.accepted_report(matrix, path)["Protein.Ids"].tolist() == ["P12345"]


def test_manifest_and_cds_sources_preserve_all_genes_and_population(cpm, reference):
    report = pd.DataFrame(
        {
            "peptide": ["QUERY", "NONCAN"],
            "population": "Noncanonical",
            "Protein.Ids": ["alphanovo_nc_1", "ENSP0001"],
            "Stripped.Sequence": ["QUERY", "NONCAN"],
        }
    )
    manifest = {
        "alphanovo_nc_1": {"class": "noncanonical", "matched_protein": "a", "noncanonical_proteins": ["a", "b"]}
    }
    records = {
        key: [{"gene_token": token, "canonical_cds": cds}]
        for key, token, cds in [("a", "ENSG0001", False), ("b", "ENSG0002", False), ("ENSP0001", "ENSG0001", True)]
    }
    candidates = pd.DataFrame(rna._report_candidates(report, manifest, records))
    assert candidates.loc[candidates.peptide.eq("QUERY"), "gene_token"].tolist() == ["ENSG0001", "ENSG0002"]
    result = rna.compare_genes(*cpm, reference, report[["peptide", "population"]], candidates)
    values = result.values  # noqa: PD011
    assert values.loc[values.group.eq("Noncanonical"), "gene_id"].tolist() == ["ENSG0001", "ENSG0002"]
    assert candidates.loc[candidates.peptide.eq("NONCAN"), "source_cds"].all()


def test_recorded_snv_retains_transcript_when_gene_is_empty(accepted):
    hits = pd.DataFrame(columns=["peptide", "gene", "orf_spelling", "substitutions", "orf"])
    variants = pd.DataFrame(
        {
            "peptide": ["OVERLAP"],
            "gene": [""],
            "model": ["ENST0001.2_1_chr1:1-9:+"],
            "matched_spelling": ["MATCHED"],
            "substitutions": [1],
            "detected_in_line": [True],
            "source": ["nuORFdb"],
        }
    )
    assert {row["gene_token"] for row in rna._recorded_hit_candidates(accepted, hits, variants)} == {"", "ENST0001.2"}
