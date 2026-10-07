"""Tests for sequence lineage and rejection of mismatched audit inputs."""

import csv
import json

import pandas as pd
import pytest

from experiments.dark_immunopeptidome.screening_audit import export_audit, reject_source_output


@pytest.fixture
def audit_inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    entries = {
        "alphanovo_1": {
            "class": "noncanonical",
            "sequence": "AGILK",
            "predicted_sequence": "GAIIK",
            "samples": ["C7"],
            "noncanonical_layer": "anchor_bag",
            "bag_pattern": "[GA]ILK",
            "n_bagged_spectra": 1,
            "n_spectra": 2,
        },
        "alphanovo_2": {
            "class": "novel",
            "sequence": "PEPTIDEK",
            "predicted_sequence": "PEPTIDEK",
            "samples": ["D2"],
            "noncanonical_layer": None,
            "bag_pattern": None,
            "n_bagged_spectra": 0,
            "n_spectra": 1,
        },
    }
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps(entries))
    fasta = source / "searched.fasta"
    fasta.write_text(">ref protein\nREFERENCE\n>a|alphanovo_1|alphanovo_1 samples=C7\nAGILK\n>alphanovo_2\nPEPTIDEK\n")
    detections = source / "detections.csv"
    detections.write_text(
        "peptide,population,origin,category\nAGIIK,Noncanonical,alphanovo,Other reference\n"
        "PEPTIDEK,Source match,alphanovo,Novel\nTID,Noncanonical,folded,Other reference\n"
    )
    return manifest, fasta, detections


def test_keeps_original_bag_and_separates_source_exclusions(audit_inputs, tmp_path):
    result = export_audit(*audit_inputs, tmp_path / "audit", candidate_table=None)
    assert result["classes"] == {"noncanonical": 1, "novel": 1}
    assert result["records_with_bag_evidence"] == 1
    assert result["detections"]["population_origin_counts"]["accepted_appended_intact"] == 2
    assert result["detections"]["population_origin_counts"]["Source match:alphanovo"] == 1
    with (tmp_path / "audit/selected_candidate_lineage.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["original"] == "GAIIK"
    assert rows[0]["emitted"] == "AGIIK"
    assert rows[0]["bag_pattern"] == "[GA]ILK"
    assert "screening exclusions" in result["missing_evidence"][0]


def test_fasta_disagreement_fails_before_writing(audit_inputs, tmp_path):
    audit_inputs[1].write_text(">alphanovo_1\nGAIIK\n>alphanovo_2\nPEPTIDEK\n")
    with pytest.raises(ValueError, match="identities disagree"):
        export_audit(*audit_inputs, tmp_path / "audit", candidate_table=None)
    assert not (tmp_path / "audit").exists()


def test_later_generation_is_never_relabelled_as_manuscript(audit_inputs, tmp_path):
    table = tmp_path / "source/candidates.parquet"
    pd.DataFrame(
        [
            {
                "sample": "C7",
                "spec_idx": 0,
                "peptide": "GAIIK",
                "penalised": False,
                "spectrum_verdict": "explained_noncanonical",
                "appended_sequence": "AGILK",
                "participates": True,
            },
            {
                "sample": "D2",
                "spec_idx": 0,
                "peptide": "DIFFERK",
                "penalised": True,
                "spectrum_verdict": "unexplained",
                "appended_sequence": "DIFFERK",
                "participates": True,
            },
            {
                "sample": "A1",
                "spec_idx": 0,
                "peptide": "PEPTIDEK",
                "penalised": False,
                "spectrum_verdict": "unexplained",
                "appended_sequence": "PEPTIDEK",
                "participates": True,
            },
        ]
    ).to_parquet(table)
    result = export_audit(*audit_inputs, tmp_path / "audit", candidate_table=table)
    comparison = result["later_generation_comparison"]
    assert comparison["participating_spectra"] == 2
    assert comparison["manuscript_only_sequences"] == ["PEPTIDEK"]
    assert comparison["later_only_sequences"] == ["DIFFERK"]
    assert comparison["can_replace_manuscript_screening_counts"] is False


def test_rejects_shared_input_alias_and_source_directory(audit_inputs, tmp_path):
    with pytest.raises(ValueError, match="input directory"):
        reject_source_output(tmp_path / "source/audit", list(audit_inputs))
    alias = tmp_path / "shared"
    alias.symlink_to("/fs/pool/pool-mann-projects", target_is_directory=True)
    with pytest.raises(ValueError, match="read-only"):
        reject_source_output(alias / "audit", [])
