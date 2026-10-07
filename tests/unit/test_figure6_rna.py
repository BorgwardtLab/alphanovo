"""Gene-level RNA averaging and frozen peptide-source coverage for Figure 6."""

import numpy as np
import pandas as pd
import pytest

from experiments.dark_immunopeptidome import rna


@pytest.fixture
def reference(tmp_path):
    table = pd.DataFrame(
        {
            "gene_id": ["ENSG0001.2", "ENSG0002.3", "ENSG0003.1", "ENSG0004.1", "ENSG0005.1"],
            "gene_name": ["AMBIG", "AMBIG", "ZERO", "ABSENT", "OTHER"],
            "transcript_id": ["ENST0001.2", "ENST0002.3", "ENST0003.1", "ENST0004.1", "ENST0005.1"],
            "gene_type": ["protein_coding"] * 5,
        }
    )
    path = tmp_path / "gencode.v42.genes.tsv"
    table.to_csv(path, sep="\t", index=False)
    return rna.read_gene_reference(path)


@pytest.fixture
def cpm():
    samples = tuple(f"sample_{i}" for i in range(12))
    table = pd.DataFrame({"gene_id": ["ENSG0001.2", "ENSG0002.3", "ENSG0003.1", "ENSG0005.1"]})
    for i, sample in enumerate(samples):
        table[sample] = [12 if i == 0 else 0, i + 1, 0, 100]
    return table, samples


@pytest.fixture
def accepted():
    return pd.DataFrame(
        {
            "peptide": ["CANON", "NCOVERLAP", "NCZERO", "NCABSENT", "NCMISSING", "NCUNKNOWN"],
            "population": ["Canonical", *("Noncanonical",) * 5],
        }
    )


@pytest.fixture
def candidates():
    rows = [
        ("CANON", "Canonical", "AMBIG", "exact", "0", "CANON"),
        ("NCOVERLAP", "Noncanonical", "ENST0001.99", "mass_equiv", "2", "MATCHED"),
        ("NCOVERLAP", "Noncanonical", "ENSG0001.2", "anchor_bag", "", "MATCHED"),
        ("NCZERO", "Noncanonical", "ZERO", "exact", "0", "NCZERO"),
        ("NCABSENT", "Noncanonical", "ABSENT", "exact", "0", "NCABSENT"),
        ("NCUNKNOWN", "Noncanonical", "UNRECORDED", "exact", "0", "NCUNKNOWN"),
    ]
    records = []
    for peptide, population, gene, relation, substitutions, spelling in rows:
        records.append(
            {
                "peptide": peptide,
                "population": population,
                "source": "frozen_assignment",
                "accession": "source",
                "source_accession": "source",
                "reported_spelling": peptide,
                "matched_spelling": spelling,
                "relation": relation,
                "substitutions": substitutions,
                "gene_token": gene,
                "source_record": "record",
                "bag_pattern": "[AB]" if relation == "anchor_bag" else "",
                "emitted_spelling": "",
                "predicted_spelling": "",
                "accepted_wells": "",
                "supported": True,
                "support_reason": "",
                "source_transcript_ids": gene if gene.startswith("ENST") else "",
                "source_cds": population == "Canonical",
            }
        )
    return pd.DataFrame(records)


def test_gene_mean_uses_all_samples_and_preserves_cpm(cpm, reference):
    table, samples = cpm
    result = rna.gene_means(table, samples, reference).set_index("gene_id")
    assert result.loc["ENSG0001", "mean_cpm"] == 1
    assert result.loc["ENSG0002", "mean_cpm"] == 6.5
    assert not result.loc["ENSG0003", "expressed"]
    assert result.sample_count.eq(12).all()
    assert result.loc["ENSG0001", "positive_sample_count"] == 1
    assert result.loc["ENSG0002", "positive_sample_count"] == 12
    pd.testing.assert_frame_equal(result.loc[:, samples].reset_index(drop=True), table.loc[:, samples])


def test_identifier_versions_and_ambiguity_are_preserved(reference):
    assert reference.resolve("ENST0001.99") == {"ENSG0001"}
    assert reference.resolve("AMBIG") == {"ENSG0001", "ENSG0002"}
    assert reference.resolve("missing") == frozenset()
    assert rna.stable_identifier("ENSG0001.2_PAR_Y") == "ENSG0001_PAR_Y"
    assert rna.stable_identifier("AC009237.14") == "AC009237.14"


def test_groups_deduplicate_genes_and_allow_overlap(cpm, reference, accepted, candidates):
    table, samples = cpm
    comparison = rna.compare_genes(table, samples, reference, accepted, candidates)
    values = comparison.values  # noqa: PD011
    canonical = values.loc[values.group.eq("Canonical")]
    noncanonical = values.loc[values.group.eq("Noncanonical")]
    assert set(canonical.gene_id) == {"ENSG0001", "ENSG0002"}
    assert noncanonical.gene_id.tolist() == ["ENSG0001"]
    assert comparison.summary["overlap_genes"] == 1
    assert not values.duplicated(["group", "gene_id"]).any()
    relations = comparison.associations.loc[comparison.associations.peptide.eq("NCOVERLAP")]
    assert relations.relation.tolist() == ["mass_equiv", "anchor_bag"]
    assert relations.substitutions.tolist() == ["2", ""]
    assert relations.matched_spelling.tolist() == ["MATCHED", "MATCHED"]


def test_audit_explains_missing_assignments_rna_and_zero_filtering(cpm, reference, accepted, candidates):
    table, samples = cpm
    comparison = rna.compare_genes(table, samples, reference, accepted, candidates)
    audit = comparison.peptide_audit.set_index("peptide")
    assert audit.loc["NCMISSING", "reason"] == "no_supported_assignment"
    assert audit.loc["NCUNKNOWN", "reason"] == "unresolved_gene"
    assert audit.loc["NCABSENT", "reason"] == "missing_rna"
    assert audit.loc["NCZERO", "reason"] == "zero_expression"
    assert audit.loc["NCZERO", "zero_expression_genes"] == 1
    assert audit.loc["NCOVERLAP", "included"]
    groups = comparison.group_audit.set_index("group")
    assert groups.loc["All expressed", "excluded_zero_genes"] == 1
    assert groups.loc["Noncanonical", "excluded_zero_genes"] == 1
    assert groups.loc["Noncanonical", "missing_rna_genes"] == 1
    coverage = {row["population"]: row for row in comparison.summary["coverage"]}
    assert coverage["Noncanonical"]["accepted_peptides"] == 5
    assert coverage["Noncanonical"]["gene_mapped_peptides"] == 3
    assert coverage["Noncanonical"]["unmapped_peptides"] == 2


@pytest.mark.parametrize("value", [np.nan, np.inf, -1])
def test_invalid_cpm_never_changes_the_averaging_denominator(cpm, reference, value):
    table, samples = cpm
    table[samples[0]] = table[samples[0]].astype(float)
    table.loc[0, samples[0]] = value
    with pytest.raises(ValueError, match="nonnegative and finite"):
        rna.gene_means(table, samples, reference)


def test_duplicate_gene_ids_are_not_aggregated(cpm, reference):
    table, samples = cpm
    duplicate = table.iloc[[0]].copy()
    duplicate["gene_id"] = "ENSG0001.7"
    with pytest.raises(ValueError, match="duplicate stable gene IDs"):
        rna.gene_means(pd.concat([table, duplicate], ignore_index=True), samples, reference)


def test_supplied_samples_align_by_gene_without_imputation(tmp_path, cpm):
    table, samples = cpm
    for sample in samples:
        supplied = table.loc[:, ["gene_id", sample]].rename(columns={sample: "CPM"})
        supplied.iloc[::-1].to_csv(tmp_path / f"{sample}.genes.CPM.tsv", sep="\t", index=False)
    combined, returned_samples, paths = rna.read_cpm(tmp_path)
    assert len(paths) == 12
    assert set(returned_samples) == set(samples)
    pd.testing.assert_frame_equal(
        combined.set_index("gene_id").sort_index().loc[:, samples], table.set_index("gene_id")
    )
    supplied = pd.read_csv(paths[0], sep="\t").iloc[:-1]
    supplied.to_csv(paths[0], sep="\t", index=False)
    with pytest.raises(AssertionError, match="gene population differs"):
        rna.read_cpm(tmp_path)


def test_no_source_assignments_remain_visible(cpm, reference, accepted, candidates):
    table, samples = cpm
    comparison = rna.compare_genes(table, samples, reference, accepted, candidates.iloc[:0])
    assert comparison.peptide_audit.unmapped.all()
    assert comparison.peptide_audit.reason.eq("no_supported_assignment").all()
    values = comparison.values  # noqa: PD011
    assert set(values.group) == {"All expressed"}


def test_wrong_sample_count_fails(cpm, reference):
    table, samples = cpm
    with pytest.raises(AssertionError, match="Expected 12 samples"):
        rna.gene_means(table, samples[:3], reference)


def test_gtf_gene_transcript_and_protein_aliases_are_all_resolved(tmp_path):
    path = tmp_path / "gencode.v42.gtf"
    rows = [
        ("gene", 'gene_id "ENSG0001.2"; gene_name "AMBIG"; gene_type "protein_coding";'),
        ("transcript", 'gene_id "ENSG0001.2"; gene_name "AMBIG"; transcript_id "ENST0001.3";'),
        ("CDS", 'gene_id "ENSG0001.2"; gene_name "AMBIG"; transcript_id "ENST0001.3"; protein_id "ENSP0001.4";'),
        ("gene", 'gene_id "ENSG0002.1"; gene_name "AMBIG"; gene_type "protein_coding";'),
    ]
    path.write_text("".join(f"chr1\tGENCODE\t{feature}\t1\t9\t.\t+\t.\t{attrs}\n" for feature, attrs in rows))
    reference = rna.read_gene_reference(path)
    assert reference.resolve("ENSP0001.99") == {"ENSG0001"}
    assert reference.resolve("ENST0001") == {"ENSG0001"}
    assert reference.resolve("AMBIG") == {"ENSG0001", "ENSG0002"}


def test_header_gene_candidates_do_not_collapse_to_first_identifier(tmp_path):
    path = tmp_path / "source.fasta"
    header = "sp|P12345|record ENSG0001.2 ENST0002.3 GN=AMBIG TA=ENST0003.4,ENST0004.5"
    path.write_text(f">{header}\nPEPTIDE\n")
    records = rna._header_rows(path, {"P12345"})
    assert {record["gene_token"] for record in records} == {
        "ENSG0001.2",
        "ENST0002.3",
        "AMBIG",
        "ENST0003.4",
        "ENST0004.5",
    }
    assert all(record["source_header"] == header for record in records)
    assert all(record["source_sha256"] == rna._digest(path) for record in records)
    assert all(record["canonical_cds"] for record in records)


def test_manifest_emitted_sequence_is_not_claimed_as_recovered_source_spelling():
    report = pd.DataFrame(
        {
            "peptide": ["QUERY", "MISSING", "CDSONLY"],
            "population": ["Noncanonical", "Canonical", "Noncanonical"],
            "Protein.Ids": ["a|alphanovo_nc_1|alphanovo_nc_1", "P12345", "ENSP0001"],
            "Stripped.Sequence": ["QUERY", "MISSING", "CDSONLY"],
            "well": ["C11"] * 3,
        }
    )
    manifest = {
        "alphanovo_nc_1": {
            "class": "noncanonical",
            "sequence": "EMITTED",
            "predicted_sequence": "PREDICTED",
            "matched_protein": "source_a",
            "noncanonical_proteins": ["source_a", "source_b"],
            "noncanonical_layer": "anchor_bag",
            "bag_pattern": "[AB]",
        }
    }
    records = {
        "source_a": [{"gene_token": "GENEA", "source_header": "source_a GN=GENEA", "canonical_cds": False}],
        "source_b": [{"gene_token": "GENEB", "source_header": "source_b GN=GENEB", "canonical_cds": False}],
        "ENSP0001": [{"gene_token": "GENEC", "source_header": "ENSP0001 GN=GENEC", "canonical_cds": True}],
    }
    candidates = pd.DataFrame(rna._report_candidates(report, manifest, records))
    extension = candidates.loc[candidates.source.eq("extension manifest")]
    assert set(extension.gene_token) == {"GENEA", "GENEB"}
    assert extension.matched_spelling.eq("").all()
    assert extension.substitutions.eq("").all()
    assert extension.emitted_spelling.eq("EMITTED").all()
    assert extension.predicted_spelling.eq("PREDICTED").all()
    assert extension.relation.eq("anchor_bag").all()
    assert candidates.loc[candidates.peptide.eq("MISSING"), "support_reason"].tolist() == ["missing_source_header"]
    assert candidates.loc[candidates.peptide.eq("CDSONLY"), "supported"].all()
    assert candidates.loc[candidates.peptide.eq("CDSONLY"), "source_cds"].all()


def test_accepted_report_relations_respect_frozen_wells_and_recorded_acceptance(tmp_path):
    matrix = pd.DataFrame({"peptide": ["AIIPEPTIDE"], "population": ["Canonical"]})
    for well in rna.mpnst_dia.WELLS:
        matrix[well] = well == "C11"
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
    selected = rna.accepted_report(matrix, path)
    assert selected["Protein.Ids"].tolist() == ["P12345"]
    assert selected["Stripped.Sequence"].tolist() == ["AILPEPTIDE"]
    assert selected.well.tolist() == ["C11"]


def test_transcript_diagnostic_never_uses_gene_cpm_as_specific_isoform_evidence(cpm, reference, accepted, candidates):
    table, samples = cpm
    comparison = rna.compare_genes(table, samples, reference, accepted, candidates)
    audit = comparison.transcript_diagnostic.set_index("peptide")
    assert audit.loc["NCOVERLAP", "source_transcript_ids"] == "ENST0001.99"
    assert audit.loc["NCOVERLAP", "status"] == "transcript_assigned_expression_unavailable"
    assert audit.loc["NCZERO", "status"] == "no_specific_transcript_assignment"
    assert audit.transcript_RNA_detected.eq("unknown").all()
    assert not audit.gene_RNA_used_as_isoform_evidence.any()


def test_any_explicitly_unsupported_candidate_does_not_enter_group(cpm, reference, accepted, candidates):
    table, samples = cpm
    candidates.loc[candidates.peptide.eq("NCOVERLAP"), "supported"] = False
    comparison = rna.compare_genes(table, samples, reference, accepted, candidates)
    values = comparison.values  # noqa: PD011
    assert not values.group.eq("Noncanonical").any()
    assert comparison.peptide_audit.set_index("peptide").loc["NCOVERLAP", "reason"] == "no_supported_assignment"


def test_gene_diagnostic_counts_observed_samples_and_keeps_unknowns(cpm, reference, accepted, candidates):
    table, samples = cpm
    comparison = rna.compare_genes(table, samples, reference, accepted, candidates)
    audit = comparison.gene_diagnostic.set_index("peptide")
    assert audit.loc["NCOVERLAP", "RNA_status"] == "source_gene_RNA_detected"
    assert audit.loc["NCOVERLAP", "positive_RNA_sample_count"] == 1
    assert audit.loc["NCZERO", "RNA_status"] == "source_gene_RNA_not_detected"
    assert audit.loc["NCZERO", "positive_RNA_sample_count"] == 0
    assert audit.loc["NCMISSING", "RNA_status"] == "no_supported_source_assignment"
    assert pd.isna(audit.loc["NCMISSING", "positive_RNA_sample_count"])
    assert audit.loc["NCABSENT", "RNA_status"] == "source_gene_missing_RNA_measurement"
    pairs = comparison.source_gene_values.set_index(["peptide", "gene_id"])
    assert pairs.loc[("NCOVERLAP", "ENSG0001"), "positive_sample_count"] == 1


def test_recorded_snv_model_keeps_explicit_transcript_when_gene_column_is_empty(accepted, candidates):
    hits = pd.DataFrame(columns=["peptide", "gene", "orf_spelling", "substitutions", "orf"])
    variants = pd.DataFrame(
        {
            "peptide": ["NCOVERLAP"],
            "gene": [""],
            "model": ["ENST0001.2_1_chr1:1-9:+"],
            "matched_spelling": ["MATCHED"],
            "substitutions": [1],
            "detected_in_line": [True],
            "source": ["nuORFdb"],
        }
    )
    rows = rna._recorded_hit_candidates(accepted, hits, variants)
    assert {row["gene_token"] for row in rows} == {"", "ENST0001.2"}
    assert all(row["source_transcript_ids"] == "ENST0001.2" for row in rows)
    assert all(row["matched_spelling"] == "MATCHED" for row in rows)
    assert all(row["substitutions"] == "1" for row in rows)


def test_frozen_noncanonical_cds_candidate_preserves_source_genes(cpm, reference):
    table, samples = cpm
    matrix = pd.DataFrame({"peptide": ["NONCAN"], "population": ["Noncanonical"]})
    report = matrix.assign(**{"Stripped.Sequence": "NONCAN", "Protein.Ids": "ENSP0001", "well": "C11"})
    records = {
        "ENSP0001": [
            {
                "gene_token": "ENSG0001.2",
                "source_header": "ENSP0001 ENSG0001.2 ENST0001.2 GN=AMBIG",
                "canonical_cds": True,
            }
        ]
    }
    candidates = pd.DataFrame(rna._report_candidates(report, {}, records))
    comparison = rna.compare_genes(table, samples, reference, matrix, candidates)
    values = comparison.values  # noqa: PD011
    assert values.loc[values.group.eq("Noncanonical"), "gene_id"].tolist() == ["ENSG0001"]
    assert comparison.peptide_audit.included.all()
    assert comparison.associations.source_cds.all()
    assert matrix.population.eq("Noncanonical").all()
