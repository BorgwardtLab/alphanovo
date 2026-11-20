import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from Bio.SeqIO.FastaIO import SimpleFastaParser
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.plasma.ig_annotation import match_and_number_airr
from experiments.plasma.provenance import assign_canonical, mmseqs_search, run_cascade
from experiments.plasma.provenance import search_residual_mmseqs as native_mmseqs


@pytest.fixture
def configured_pipeline(tmp_path):
    report = tmp_path / "report.parquet"
    observations = pd.DataFrame(
        {
            "Stripped.Sequence": ["ACDEFGHIK", "ACDEFGHIK", "PEPTIDE", "LMNPQRSTV"] + ["AVLPYTFVK"] * 3,
            "Protein.Ids": ["P123;entrap_1", "P123", "P123", "P123"] + ["entrap_1"] * 3,
            "Q.Value": [0.001] * 7,
            "Global.Q.Value": [0.99] * 7,
            "PEP": [0.001, 0.002, 0.001, 0.5, 0.001, 0.002, 0.5],
        }
    ).assign(Run="plasma_Ind1_A1", **{"Precursor.Id": "precursor"})
    all_donors = pd.concat(
        [observations.iloc[[0]].assign(Run=f"plasma_{donor}_A1") for donor in match_and_number_airr.DONORS[1:]]
    )
    pd.concat([observations, all_donors], ignore_index=True).to_parquet(report)
    for name in ("reference.fasta", "ncbi.fasta", "frameworks.tsv", "mmseqs"):
        (tmp_path / name).write_text("")
    targets = tmp_path / "targets"
    targets.mkdir()
    (targets / "searched_panel.fasta").write_text(">P123\nACDEFGHIK\n>a|entrap_1|entrap_1\nAVLPYTFVK\n")
    for field in ("sequence_aa", "sequence_alignment_aa"):
        directory = tmp_path / "airr" / field / "current"
        directory.mkdir(parents=True)
        for donor in match_and_number_airr.DONORS:
            (directory / f"{donor}.ig.fasta").write_text(">IGH_read locus=IGH copies=2\nACDEFGHIKASPVYLGTR\n")
    path = tmp_path / "analysis.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "workspace": str(tmp_path),
                "projection": {
                    "report_path": str(report),
                    "output_dir": "${workspace}/canonical",
                    "source": "uniprot",
                    "project": "cohort",
                    "q_value_max": 0.01,
                    "pep_value_max": 0.01,
                    "min_peptide_length": 9,
                    "workers": 1,
                    "prediction_evidence": {
                        "prediction_dir": "${workspace}/predictions",
                        "prediction_pattern": "*_predictions.csv",
                        "fasta_path": str(targets / "searched_panel.fasta"),
                        "score_min": 0.9,
                        "mass_equiv_max_substitutions": 2,
                    },
                },
                "provenance": {
                    "stage1_dir": "${projection.output_dir}",
                    "output_dir": "${workspace}/cascade",
                    "reference_fasta": "${workspace}/reference.fasta",
                    "ncbi_fasta": "${workspace}/ncbi.fasta",
                    "airr_directories": {
                        field: f"${{workspace}}/airr/{field}/current"
                        for field in ("sequence_aa", "sequence_alignment_aa")
                    },
                    "airr_matching_dir": "${workspace}/matching",
                    "framework_pairs": "${workspace}/frameworks.tsv",
                    "ncbi_framework": None,
                    "workers": 1,
                    "threads": 1,
                    "framework_workers": 1,
                    "min_total_framework_overlap": 5,
                    "min_overlap_per_bridge_side": 2,
                    "mmseqs": "${workspace}/mmseqs",
                    "mmseqs_database": "${workspace}/target",
                    "mmseqs_accepted_hits": None,
                    "mmseqs_target_scratch_dir": None,
                    "mmseqs_query_policy": "complete_original_predicted_order",
                    "mmseqs_acceptance": native_mmseqs.acceptance_policy(),
                    "mmseqs_target_memory_gib": 1,
                    "memory_limit": "1G",
                    "scratch_dir": "${workspace}",
                },
            }
        ),
        path,
    )
    return path


def _run_pipeline(path: Path) -> None:
    runner = CliRunner()
    for app, args in (
        (assign_canonical.app, []),
        (match_and_number_airr.app, ["match", "--workers", "1"]),
        (run_cascade.app, []),
    ):
        result = runner.invoke(app, [*args, "--config-path", str(path)])
        assert result.exit_code == 0, (result.output, result.exception)


def test_configured_pipeline_preserves_accepted_population_and_empty_residual(configured_pipeline):
    _run_pipeline(configured_pipeline)
    output = configured_pipeline.parent / "cascade"
    assignments = pd.read_csv(output / "peptide_provenance.tsv", sep="\t")
    assert assignments.to_dict("records") == [
        {"workflow": "uniprot", "peptide": "ACDEFGHIK", "provenance": "canonical"}
    ]
    assert pd.read_csv(output / "residual.tsv", sep="\t").empty
    metadata = json.loads((output / "manifest.json").read_text())
    assert metadata["categories"] == {"canonical": 1}
    assert metadata["peptide_count"] == 1
    stage = configured_pipeline.parent / "canonical"
    manifest = json.loads((stage / "01_provenance_manifest.json").read_text())
    assert manifest["entrapment_controls"]["excluded_accepted_observations"] == 2
    assert manifest["entrapment_controls"]["excluded_unique_literal_peptides"] == 1
    assert manifest["fasta_path"] == str(configured_pipeline.parent / "targets/searched_panel.fasta")
    excluded = pd.read_csv(stage / "01_excluded_control_observations.tsv", sep="\t")
    assert excluded["Stripped.Sequence"].tolist() == ["AVLPYTFVK"] * 2
    assert excluded["PEP"].tolist() == [0.001, 0.002]


@pytest.fixture
def framework_and_alignment_pipeline(configured_pipeline):
    config = OmegaConf.load(configured_pipeline)
    peptides = ("ACDEFGHIKQ", "ACDEFGHIKR")
    originals = tuple(f"M{peptide}G" for peptide in (*peptides, "ASPVYLGTR"))
    fasta = Path(config.projection.prediction_evidence.fasta_path)
    with fasta.open("a") as handle:
        for index, original in enumerate(originals, 1):
            handle.write(f">a|alphanovo_{index}|alphanovo_{index}\n{original}\n")
    predictions = Path(config.projection.prediction_evidence.prediction_dir)
    predictions.mkdir()
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": originals,
            "score": [0.99] * 3,
            "sequence_with_bags": ["MACDEF[GHIK]QG", "MACDEF[GHIK]RG", originals[-1]],
        }
    ).to_csv(predictions / "sample_predictions.csv", index=False)
    report = Path(config.projection.report_path)
    frame = pd.read_parquet(report)
    targets = pd.DataFrame(
        {
            "Stripped.Sequence": [*peptides, "ASPVYLGTR"],
            "Protein.Ids": ["alphanovo_1", "alphanovo_2", "alphanovo_3"],
            "Q.Value": 0.001,
            "Global.Q.Value": 0.99,
            "PEP": 0.001,
            "Run": "plasma_Ind1_A1",
            "Precursor.Id": "precursor",
        }
    )
    pd.concat([frame, targets], ignore_index=True).to_parquet(report)
    pd.DataFrame(
        [
            {
                "locus": "IGH",
                "cdr": "CDR1",
                "left_framework_region": "FWR1",
                "right_framework_region": "FWR2",
                "left_sequence_aa": "ACDEF",
                "right_sequence_aa": "WW",
                "read_count": 1,
                "donor_count": 1,
                "donors": "Ind1",
            }
        ]
    ).to_csv(config.provenance.framework_pairs, sep="\t", index=False)
    OmegaConf.save(config, configured_pipeline)
    return configured_pipeline, peptides


@pytest.mark.parametrize("alignment_hit", [True, False])
def test_mmseqs_precedes_possible_ig_framework_support(framework_and_alignment_pipeline, monkeypatch, alignment_hit):
    path, peptides = framework_and_alignment_pipeline

    def run_search(command, **_kwargs):
        with Path(command[2]).open() as handle:
            queries = dict(SimpleFastaParser(handle))
        assert set(queries.values()) == {f"M{peptide}G" for peptide in peptides}
        with Path(command[4]).open("w") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            for query, sequence in queries.items():
                length = len(sequence)
                passing = alignment_hit and sequence == f"M{peptides[0]}G"
                target = sequence if passing else "W" + sequence[1:]
                writer.writerow(
                    [
                        query,
                        "hit",
                        length if passing else length - 1,
                        length,
                        length,
                        length,
                        1,
                        length,
                        1,
                        length,
                        5000,
                        30,
                        sequence,
                        target,
                        "uniref90|hit TaxID=9606",
                    ]
                )

    monkeypatch.setattr(mmseqs_search.subprocess, "run", run_search)
    _run_pipeline(path)
    output = path.parent / "cascade"
    assignments = pd.read_csv(output / "peptide_provenance.tsv", sep="\t").set_index("peptide").provenance.to_dict()
    assert assignments == {
        "ACDEFGHIK": "canonical",
        peptides[0]: "uniref90" if alignment_hit else "inferred_airr",
        peptides[1]: "inferred_airr",
        "ASPVYLGTR": "airr",
    }
    matching = pd.read_csv(path.parent / "matching/airr_support.tsv", sep="\t")
    assert set(matching.peptide) == {"ACDEFGHIK", "ASPVYLGTR"}
    assert set(matching.sequence_field) == {"sequence_aa", "sequence_alignment_aa"}
    assert set(matching.airr_donor) == set(match_and_number_airr.DONORS)
    framework_input = pd.read_csv(output / "inferred_airr/input.tsv", sep="\t").peptide.tolist()
    assert framework_input == list(peptides[1:] if alignment_hit else peptides)
    assert framework_input == pd.read_csv(output / "mmseqs/residual.tsv", sep="\t").peptide.tolist()
    assert pd.read_csv(output / "residual.tsv", sep="\t").empty

    config = OmegaConf.load(path)
    config.provenance.mmseqs_accepted_hits = str(output / "mmseqs/accepted_hits.tsv.gz")
    config.provenance.output_dir = str(path.parent / "replayed")
    Path(config.provenance.mmseqs).unlink()
    OmegaConf.save(config, path)
    monkeypatch.setattr(mmseqs_search.subprocess, "run", lambda *a, **kw: pytest.fail("Replay launched MMseqs"))
    result = CliRunner().invoke(run_cascade.app, ["--config-path", str(path)])
    assert result.exit_code == 0, (result.output, result.exception)
    replay = Path(config.provenance.output_dir)
    assert (replay / "mmseqs/accepted_hits.tsv.gz").samefile(config.provenance.mmseqs_accepted_hits)
    for name in ("mmseqs/memberships.tsv", "mmseqs/residual.tsv", "peptide_provenance.tsv"):
        assert (replay / name).read_bytes() == (output / name).read_bytes()


@pytest.mark.parametrize(("score_min", "score"), [(0.9, 0.99), (None, -0.1)])
def test_projection_uses_configured_retained_fasta_without_control_or_dropped_parents(
    configured_pipeline, score_min, score
):
    config = OmegaConf.load(configured_pipeline)
    config.projection.prediction_evidence.score_min = score_min
    OmegaConf.save(config, configured_pipeline)
    fasta = Path(config.projection.prediction_evidence.fasta_path)
    with fasta.open("a") as handle:
        handle.write(">a|alphanovo_1|alphanovo_1\nALVPFTYVK\n>pir||MALFORMED\nALVPFTYVKACDEFGHIK\n")
    predictions = Path(config.projection.prediction_evidence.prediction_dir)
    predictions.mkdir()
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["ALVPFTYVK", "ALVPFTYVKAAA"],
            "score": [score, score],
            "sequence_with_bags": ["ALVPF[TY]VK", "ALVP[FTY]VKAAA"],
        }
    ).to_csv(predictions / "sample_predictions.csv", index=False)
    report = Path(config.projection.report_path)
    frame = pd.read_parquet(report)
    target = pd.DataFrame(
        {
            "Stripped.Sequence": ["ALVPFTYVK", "ALVPFTYVK", "ACDEFGHIK"],
            "Protein.Ids": ["entrap_1;alphanovo_1", "", " ; "],
            "Q.Value": [0.001] * 3,
            "Global.Q.Value": [0.99] * 3,
            "PEP": [0.001] * 3,
        }
    )
    pd.concat([frame, target], ignore_index=True).to_parquet(report)
    result = CliRunner().invoke(assign_canonical.app, ["--config-path", str(configured_pipeline)])
    assert result.exit_code == 0, result.output
    stage = Path(config.projection.output_dir)
    evidence = pd.read_csv(stage / "01_peptide_mapping_evidence.tsv", sep="\t")
    assert evidence.peptide.tolist() == ["ALVPFTYVK"]
    row = evidence.iloc[0]
    assert json.loads(row.alpha_representatives) == ["AIVPFTYVK"]
    assert json.loads(row.original_predictions) == ["AIVPFTYVK"]
    assert json.loads(row.parent_prediction_links) == {"AIVPFTYVK": ["AIVPFTYVK"]}
    assignments = pd.read_csv(stage / "01_canonical_assignments.tsv", sep="\t", keep_default_na=False)
    target_assignment = assignments.set_index("peptide").loc["ALVPFTYVK"]
    assert target_assignment.canonical_protein_ids == ""
    assert target_assignment.alphanovo_protein_ids == "alphanovo_1"
    assert target_assignment.provenance == "noncanonical"
    assert target_assignment.recovered_protein_ids == "pir||MALFORMED"
    canonical_assignment = assignments.set_index("peptide").loc["ACDEFGHIK"]
    assert canonical_assignment.provenance == "canonical"
    assert canonical_assignment.recovered_protein_ids == "pir||MALFORMED"
    assert canonical_assignment.canonical_protein_ids == "P123"


def test_direct_report_accumulation_does_not_make_controls_reference():
    frame = pd.DataFrame(
        {
            "Stripped.Sequence": ["AVLPYTFVK", "ALVPFTYVK", "ACDEFGHIK", "LMNPQRSTV"],
            "Protein.Ids": ["entrap_1", "entrap_1;alphanovo_1", "ENTRAP_2;P123", "entrap_3;CONT_1"],
        }
    )
    evidence, controls = assign_canonical._expanded_report_evidence(frame, Path("report.parquet"))
    assert controls["Stripped.Sequence"].tolist() == ["AVLPYTFVK"]
    assert set(evidence) == {"ALVPFTYVK", "ACDEFGHIK", "LMNPQRSTV"}
    assert evidence["ALVPFTYVK"].alphanovo_ids == {"alphanovo_1"}
    assert not evidence["ALVPFTYVK"].expanded_source_ids
    assert evidence["ACDEFGHIK"].expanded_source_ids == {"P123"}
    assert evidence["LMNPQRSTV"].expanded_contaminant_ids == {"CONT_1"}
    assert not evidence["LMNPQRSTV"].expanded_source_ids
