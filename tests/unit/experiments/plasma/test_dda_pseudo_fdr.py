"""Plasma acquisition pairing and per-acquisition score selection."""

import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.cli import search
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.fasta_mapping import parse_fasta
from experiments.plasma import dda_pseudo_fdr


@pytest.fixture
def plasma_config(tmp_path):
    predictions, spectra, scratch = tmp_path / "predictions", tmp_path / "spectra", tmp_path / "scratch"
    predictions.mkdir()
    spectra.mkdir()
    scratch.mkdir()
    for name, scores in {"run.a": [0.97, 0.9, 0.99], "run.b": [0.99, 0.9, 0.85]}.items():
        sequences = ["PEPTIDEK", "LLLLLLLLK", "AAAAAAAAR"]
        pd.DataFrame(
            {
                "spec_idx": [1, 2, 3],
                "uncalibrated_score": scores,
                "calibrated_score": scores,
                "prec_mz": [500.0, 501.0, 502.0],
                "beam_rank": 0,
                "peptide_prediction_detokenized": sequences,
                "peptide_prediction_detokenized_unmodified": sequences,
                "sequence_with_bags": sequences,
            }
        ).to_csv(predictions / f"{name}_predictions.csv", index=False)
        (spectra / f"{name}.mzML").touch()
    reference = tmp_path / "reference.fasta"
    reference.write_text(">sp|REF|REFERENCE\nPEPTIDEK\n")
    executable = tmp_path / "bin/java"
    executable.parent.mkdir()
    executable.touch()
    workflow = tmp_path / "template.workflow"
    workflow.write_text("database.decoy-tag=rev_\nmsfragger.run-msfragger=true\n")
    config = OmegaConf.create(
        {
            "predictions": {"directory": str(predictions), "pattern": "*_predictions.csv"},
            "plasma": {
                "acquisition_dir": str(spectra),
            },
            "paths": {
                "output_dir": str(tmp_path / "output"),
                "reference_fastas": [str(reference)],
                "dda_files": [],
                "scratch_root": str(scratch),
            },
            "acquisitions": {},
            "tools": {"fragpipe": str(executable), "java_home": str(tmp_path)},
            "msfragger": {
                "workflow_template": str(workflow),
                "workflow_overrides": {},
                "database_slices": 1,
                "experiment": "plasma",
            },
            "selection": {
                "predicted_error": 0.05,
                "filtering": "group",
                "mass_equiv_max_substitutions": 2,
                "options": {"score_min": None},
            },
            "workflow": {
                "only_stage": None,
                "executor": {"folder": str(tmp_path / "logs")},
                "stages": {stage.value: {"cpus_per_task": 1} for stage in dda_pseudo_fdr.Stage},
            },
        }
    )
    path = tmp_path / "plasma.yaml"
    OmegaConf.save(config, path)
    return path, config


@pytest.mark.parametrize("missing_spectrum", [False, True])
def test_prepare_pairs_predictions_with_exact_acquisitions(plasma_config, missing_spectrum):
    path, config = plasma_config
    missing = Path(config.plasma.acquisition_dir) / "run.b.mzML"
    output = Path(config.paths.output_dir)
    if missing_spectrum:
        missing.unlink()
        with pytest.raises(FileNotFoundError, match=r"run\.b\.mzML"):
            dda_pseudo_fdr.prepare(path)
        assert not output.exists()
    else:
        dda_pseudo_fdr.prepare(path)
        prepared = OmegaConf.load(output / "config.yaml")
        assert set(prepared.acquisitions) == {"run.a", "run.b"}
        assert [Path(item).stem for item in prepared.paths.dda_files] == list(prepared.acquisitions)
        assert parse_fasta(output / "reference.fasta") == {"sp|REF|REFERENCE": "PEPTIDEK"}
        assert not (output / "reference").exists()


def test_selection_uses_each_acquisition_cutoff_in_extended_fasta(plasma_config):
    path, config = plasma_config
    dda_pseudo_fdr.prepare(path)
    output = Path(config.paths.output_dir)
    for name in ("run.a", "run.b"):
        reports = output / "reference" / name / "search"
        reports.mkdir(parents=True)
        pd.DataFrame(
            [
                (f"{name}.{scan}.{scan}.2", "PEPTIDEK", "", 499.0 + scan, 0.999, "sp|REF|REFERENCE", "")
                for scan in (1, 2)
            ],
            columns=[
                "Spectrum",
                "Peptide",
                "Assigned Modifications",
                "Observed M/Z",
                "Probability",
                "Protein",
                "Mapped Proteins",
            ],
        ).to_csv(reports / "psm.tsv", sep="\t", index=False)
    prepared = OmegaConf.load(output / "config.yaml")
    dda_pseudo_fdr._select(prepared)
    accepted = pd.read_csv(output / "selection/accepted_predictions.csv")
    assert list(zip(accepted.raw_name, accepted.spec_idx, strict=True)) == [("run.a", 1), ("run.a", 3), ("run.b", 1)]
    thresholds = pd.read_csv(output / "selection/thresholds.csv", index_col="group")
    assert thresholds.loc[["run.a", "run.b"], "threshold"].tolist() == pytest.approx([0.9, 0.99])
    assert not (output / "selection/extended.fasta").exists()
    dda_pseudo_fdr._extend(prepared)
    entries = parse_fasta(output / "selection/extended.fasta")
    assert set(entries.values()) == {"PEPTIDEK", "AAAAAAAAR"}
    assert json.loads((output / "selection/fasta_stats.json").read_text())["appended"] == 1
    pd.testing.assert_frame_equal(accepted, pd.read_csv(output / "selection/accepted_predictions.csv"))
    pd.testing.assert_frame_equal(thresholds, pd.read_csv(output / "selection/thresholds.csv", index_col="group"))


@pytest.mark.parametrize(
    ("sequence", "reason"),
    [
        ("PEPTIDEK", None),
        ("PEPUOIDEK", "non_residue_sequence"),
        ("NAN", None),
        ("  peptidek  ", None),
        ("<mask>PEPTIDEK", "non_residue_sequence"),
        (None, "missing_sequence"),
        ("", "missing_sequence"),
        ("  ", "empty_sequence"),
    ],
)
def test_fasta_candidates_preserve_rows_and_exclude_non_residues(tmp_path, sequence, reason):
    accepted = tmp_path / "accepted_predictions.csv"
    pd.DataFrame({"spec_idx": [1], PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: [sequence], "calibrated_score": [0.8]}).to_csv(
        accepted, index=False
    )
    expected = pd.read_csv(accepted, keep_default_na=False, na_values=[""])
    candidates = pd.read_csv(dda_pseudo_fdr._prepare_fasta_candidates(tmp_path), keep_default_na=False, na_values=[""])
    exclusions = pd.read_csv(tmp_path / "invalid_prediction_exclusions.csv", keep_default_na=False, na_values=[""])
    if reason is None:
        pd.testing.assert_frame_equal(candidates, expected)
        assert exclusions.empty
    else:
        assert candidates.empty
        assert exclusions.exclusion_reason.tolist() == [reason]
        pd.testing.assert_frame_equal(exclusions.drop(columns="exclusion_reason"), expected)


def test_searches_submit_one_task_per_acquisition(plasma_config, monkeypatch):
    path, _ = plasma_config
    dda_pseudo_fdr.prepare(path)
    executors = [Mock() for _ in dda_pseudo_fdr.Stage]
    for index, executor in enumerate(executors, 100):
        executor.map_array.return_value = [Mock(job_id=f"{index}_0"), Mock(job_id=f"{index}_1")]
        executor.submit.return_value = Mock(job_id=str(index))
    monkeypatch.setattr(search.submitit, "AutoExecutor", Mock(side_effect=executors))
    dda_pseudo_fdr.submit(path, dda_pseudo_fdr.Stage.REFERENCE)
    for executor, database in ((executors[0], "reference"), (executors[3], "extended")):
        function, configs, databases, acquisitions = executor.map_array.call_args.args
        assert function is dda_pseudo_fdr._search
        assert len(configs) == 2
        assert set(databases) == {database}
        assert tuple(acquisitions) == ("run.a", "run.b")
    for index, executor in enumerate(executors[1:], 100):
        executor.update_parameters.assert_any_call(slurm_dependency=f"afterok:{index}")


@pytest.mark.parametrize(("database", "fasta"), [("reference", "reference.fasta"), ("extended", "extended.fasta")])
def test_searches_use_their_database_and_scratch(plasma_config, monkeypatch, database, fasta):
    path, config = plasma_config
    dda_pseudo_fdr.prepare(path)
    root = Path(config.paths.output_dir)
    (root / "selection").mkdir()
    (root / "selection/extended.fasta").write_text(
        (root / "reference.fasta").read_text() + ">a|alphanovo_1\nVVVVVVVVK\n"
    )
    search_job = Mock()
    monkeypatch.setattr(dda_pseudo_fdr.dda_search, "run_dda_search", search_job)
    dda_pseudo_fdr._search(OmegaConf.load(root / "config.yaml"), database, "run.a")
    prepared = search_job.call_args.args[0]
    assert search_job.call_args.kwargs["scratch_root"] == Path(config.paths.scratch_root)
    assert Path(prepared.paths.output_dir) == root / f"{database}/run.a/search"
    searched = parse_fasta(prepared.paths.target_decoy_fasta).values()
    assert "PEPTIDEK" in searched
    assert ("VVVVVVVVK" in searched) == (fasta == "extended.fasta")
    manifest = Path(prepared.paths.fragpipe_manifest).read_text().split("\t")
    assert manifest[0] == str(Path(config.plasma.acquisition_dir) / "run.a.mzML")
