import csv
import gzip
import json
from pathlib import Path
from shutil import copyfile

import pandas as pd
import pytest
from omegaconf import OmegaConf
from pyprojroot import here

pytest.importorskip("anarcii", reason="Install the plasma extra to number antibody regions")

from alphanovo.cli import dia_search, search
from alphanovo.utils.io import read_fasta_records
from experiments.plasma.ig_annotation import match_and_number_airr
from experiments.plasma.provenance import assign_canonical, mmseqs, run_cascade
from experiments.plasma.provenance.airr_inputs import DONORS
from experiments.plasma.provenance.provenance_common import load_config
from scripts.dia_search.peptide_inputs import FORM_COLUMNS

VARIANT_PEPTIDE = "WVTYISLLFLFSSAYSR"


@pytest.mark.parametrize("name", ["dda_selection", "analysis"])
def test_load_renamed_profile_and_resolved_config(tmp_path, name):
    source = here() / "experiments/plasma"
    group = tmp_path / "cohort"
    group.mkdir()
    for dependency in ("roots.yaml", "prediction_inputs.yaml", "lab_cohort.yaml"):
        copyfile(source / dependency, group / dependency)
    original = source / f"{name}.yaml"
    profile = group / "replicate.yaml"
    copyfile(original, profile)
    settings = load_config(profile)
    assert settings == load_config(original)

    saved = tmp_path / "resolved.yaml"
    OmegaConf.save(OmegaConf.create(settings), saved)
    assert load_config(saved, "paths") == settings["paths"]


def test_reference_search_restarts_from_the_reference_fasta_alone(tmp_path, hydra_config):
    fasta = tmp_path / "reference.fasta"
    config = hydra_config(
        config_name="dia_search",
        overrides=["+plasma=analysis", f"paths.extended_fasta={fasta}", f"paths.output_dir={tmp_path / 'search'}"],
    )
    first = search.select_steps(config, dia_search.DIA_SEARCH_STEPS)[0]
    assert dia_search._restart_inputs(config, first) == (("extended FASTA", fasta),)


@pytest.fixture
def configured_pipeline(tmp_path, hydra_config):
    report = tmp_path / "report.parquet"
    observations = pd.DataFrame(
        {
            "Stripped.Sequence": ["ACDEFGHIK", "ACDEFGHIK", "PEPTIDE", "LMNPQRSTV"] + ["AVLPYTFVK"] * 3,
            "Protein.Ids": ["P123;entrap_1", "P123", "P123", "P123"] + ["entrap_1"] * 3,
            "Q.Value": [0.001] * 7,
            "Global.Q.Value": [0.99] * 7,
            "PEP": [0.001, 0.002, 0.001, 0.5, 0.001, 0.002, 0.5],
        }
    ).assign(Run="plasma_Ind1_A1", Decoy=0, **{"Precursor.Id": "precursor"})
    all_donors = pd.concat([observations.iloc[[0]].assign(Run=f"plasma_{donor}_A1") for donor in DONORS[1:]])
    pd.concat([observations, all_donors], ignore_index=True).to_parquet(report)
    for name in ("reference.fasta", "ncbi.fasta", "frameworks.tsv", "mmseqs"):
        (tmp_path / name).write_text("")
    (tmp_path / "humsavar.txt").write_text("ALB P02768 VAR_000001 p.Phe6Tyr LB/B rs72552709 -\n")
    pd.DataFrame(columns=[*FORM_COLUMNS, "in_digest"]).to_csv(tmp_path / "reference_forms.tsv", sep="\t", index=False)
    targets = tmp_path / "targets"
    targets.mkdir()
    (targets / "searched_panel.fasta").write_text(">P123\nACDEFGHIK\n>a|entrap_1|entrap_1\nAVLPYTFVK\n")
    for field in ("sequence_aa", "sequence_alignment_aa"):
        directory = tmp_path / "airr" / field
        directory.mkdir(parents=True)
        for donor in DONORS:
            (directory / f"{donor}.ig.fasta").write_text(">IGH_read locus=IGH copies=2\nACDEFGHIKASPVYLGTR\n")
    path = tmp_path / "analysis.yaml"
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "+plasma=analysis",
            f"workflow.output_root={tmp_path}",
            f"projection.report_path={report}",
            f"projection.prediction_evidence.prediction_dir={tmp_path / 'predictions'}",
            f"projection.prediction_evidence.fasta_path={targets / 'searched_panel.fasta'}",
            f"bcr.fasta.root={tmp_path / 'airr'}",
            f"references.ncbi.fasta={tmp_path / 'ncbi.fasta'}",
            f"references.uniprot.humsavar={tmp_path / 'humsavar.txt'}",
            f"projection.library_reference_forms={tmp_path / 'reference_forms.tsv'}",
            f"workflow.framework_pairs={tmp_path / 'frameworks.tsv'}",
            f"workflow.mmseqs={tmp_path / 'mmseqs'}",
            f"workflow.mmseqs_database={tmp_path / 'target'}",
            f"provenance.scratch_dir={tmp_path}",
            "provenance.mmseqs_target_scratch_dir=null",
            "provenance.ncbi_framework=null",
            "projection.workers=1",
            "provenance.workers=1",
            "provenance.framework_workers=1",
            "provenance.threads=1",
            "workflow.stages.airr_match.cpus_per_task=1",
        ],
    )
    OmegaConf.save(config, path)
    return path


def _run_pipeline(path: Path) -> None:
    for stage in (assign_canonical.run, match_and_number_airr.match, run_cascade.run):
        stage(load_config(path))


def test_configured_pipeline_preserves_accepted_population_and_empty_residual(configured_pipeline):
    _run_pipeline(configured_pipeline)
    output = configured_pipeline.parent / "cascade"
    assignments = pd.read_csv(output / "peptide_provenance.tsv", sep="\t")
    assert assignments.to_dict("records") == [{"peptide": "ACDEFGHIK", "provenance": "canonical"}]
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
    peptides = ("ACDEFGHIKM", "ACDEFGHIKR")
    originals = tuple(f"M{peptide}G" for peptide in (*peptides, "ASPVYLGTR", VARIANT_PEPTIDE))
    fasta = Path(config.projection.prediction_evidence.fasta_path)
    with fasta.open("a") as handle:
        handle.write(">sp|P02768|ALBU_HUMAN Albumin OS=Homo sapiens OX=9606 GN=ALB PE=1 SV=2\nMKWVTFISLLFLFSSAYSR\n")
        for index, original in enumerate(originals, 1):
            handle.write(f">a|alphanovo_{index}|alphanovo_{index}\n{original}\n")
    predictions = Path(config.projection.prediction_evidence.prediction_dir)
    predictions.mkdir()
    pd.DataFrame(
        {
            "peptide_prediction_detokenized": originals,
            "peptide_prediction_detokenized_unmodified": originals,
            "uncalibrated_score": [0.99] * 4,
            "raw_name": ["plasma_Ind1_A1"] * 4,
            "sequence_with_bags": ["MACDEF[GHIK]MG", "MACDEF[GHIK]RG", *originals[2:]],
        }
    ).to_csv(predictions / "sample_predictions.csv", index=False)
    report = Path(config.projection.report_path)
    frame = pd.read_parquet(report)
    targets = pd.DataFrame(
        {
            "Stripped.Sequence": [*peptides, "ASPVYLGTR", VARIANT_PEPTIDE],
            "Protein.Ids": ["alphanovo_1", "alphanovo_2", "alphanovo_3", "alphanovo_4"],
            "Q.Value": 0.001,
            "Global.Q.Value": 0.99,
            "PEP": 0.001,
            "Decoy": 0,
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
                "left_framework_region": "FR1",
                "right_framework_region": "FR2",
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
        queries = dict(read_fasta_records(command[2]))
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

    monkeypatch.setattr(mmseqs.subprocess, "run", run_search)
    _run_pipeline(path)
    output = path.parent / "cascade"
    assignments = pd.read_csv(output / "peptide_provenance.tsv", sep="\t").set_index("peptide").provenance.to_dict()
    assert assignments == {
        "ACDEFGHIK": "canonical",
        peptides[0]: "uniref90" if alignment_hit else "inferred_airr",
        peptides[1]: "inferred_airr",
        "ASPVYLGTR": "airr",
        VARIANT_PEPTIDE: "variant_isoform",
    }
    variants = pd.read_csv(output / "variant_isoform/peptides.tsv", sep="\t")
    assert variants[["peptide", "relation", "gene", "position", "dbsnp"]].to_dict("records") == [
        {"peptide": VARIANT_PEPTIDE, "relation": "variant", "gene": "ALB", "position": 6, "dbsnp": "rs72552709"}
    ]
    matching = pd.read_csv(path.parent / "airr/matching/airr_support.tsv", sep="\t")
    assert set(matching.peptide) == {"ACDEFGHIK", "ASPVYLGTR"}
    assert set(matching.sequence_field) == {"sequence_aa", "sequence_alignment_aa"}
    assert set(matching.airr_donor) == set(DONORS)
    framework_input = pd.read_csv(output / "inferred_airr/input.tsv", sep="\t").peptide.tolist()
    assert framework_input == list(peptides[1:] if alignment_hit else peptides)
    assert framework_input == pd.read_csv(output / "mmseqs/residual.tsv", sep="\t").peptide.tolist()
    assert pd.read_csv(output / "residual.tsv", sep="\t").empty

    accepted = output / "mmseqs/accepted_hits.tsv.gz"
    archive = path.parent / "archived_accepted_hits.tsv.gz"
    with gzip.open(accepted, "rt") as source, gzip.open(archive, "wt") as target:
        reader = csv.DictReader(source, delimiter="\t")
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(reader)
        # An archive from before an added stage holds queries of peptides that stage now assigns.
        writer.writerow(dict.fromkeys(reader.fieldnames, "1") | {"query": "qstale", "theader": "ncbi|stale"})
    config = OmegaConf.load(path)
    config.provenance.mmseqs_accepted_hits = str(archive)
    config.provenance.output_dir = str(path.parent / "replayed")
    Path(config.provenance.mmseqs).unlink()
    OmegaConf.save(config, path)
    monkeypatch.setattr(mmseqs.subprocess, "run", lambda *a, **kw: pytest.fail("Replay launched MMseqs"))
    run_cascade.run(load_config(path))
    replay = Path(config.provenance.output_dir)
    with gzip.open(replay / "mmseqs/accepted_hits.tsv.gz", "rt") as replayed, gzip.open(accepted, "rt") as searched:
        assert replayed.read() == searched.read()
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
            "peptide_prediction_detokenized": ["ALVPFTYVK", "ALVPFTYVKAAA"],
            "peptide_prediction_detokenized_unmodified": ["ALVPFTYVK", "ALVPFTYVKAAA"],
            "uncalibrated_score": [score, score],
            "calibrated_score": [score, score],
            "raw_name": ["plasma_Ind1_A1"] * 2,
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
            "Decoy": [0] * 3,
        }
    )
    pd.concat([frame, target], ignore_index=True).to_parquet(report)
    assign_canonical.run(load_config(configured_pipeline))
    stage = Path(config.projection.output_dir)
    evidence = pd.read_csv(stage / "01_peptide_mapping_evidence.tsv", sep="\t")
    assert evidence.peptide.tolist() == ["ALVPFTYVK"]
    row = evidence.iloc[0]
    assert json.loads(row.alpha_representatives) == ["AIVPFTYVK"]
    assert json.loads(row.prediction_donors) == ["Ind1"]
    # A legacy NCBI record without an accession matches both peptides but assigns neither.
    summary = pd.read_csv(stage / "01_canonical_summary.tsv", sep="\t", keep_default_na=False).set_index("peptide")
    assert summary.loc["ALVPFTYVK", "provenance"] == "unassigned"
    assert summary.loc["ACDEFGHIK", ["provenance", "canonical_sources"]].tolist() == ["canonical", "uniprot"]
