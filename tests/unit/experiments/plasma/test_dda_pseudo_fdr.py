"""Plasma acquisition pairing and per-acquisition score selection."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import cloudpickle
import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.fasta_mapping import parse_fasta
from experiments.plasma import dda_pseudo_fdr


@pytest.fixture
def plasma_config(tmp_path):
    predictions, spectra, scratch = tmp_path / "predictions", tmp_path / "spectra", tmp_path / "scratch"
    predictions.mkdir()
    spectra.mkdir()
    scratch.mkdir()
    for name, scores in {"run.a": [0.8, 0.7, 0.85], "run.b": [0.95, 0.8, 0.9]}.items():
        sequences = ["PEPTIDEK", "LLLLLLLLK", "AAAAAAAAR"]
        pd.DataFrame(
            {
                "spec_idx": [1, 2, 3],
                "score": scores,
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
            "plasma": {
                "prediction_dir": str(predictions),
                "prediction_pattern": "*_predictions.csv",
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
                "fdr": 0.05,
                "filtering": "group",
                "mass_equiv_max_substitutions": 2,
                "options": {"score_min": None},
            },
            "workflow": {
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
    dda_pseudo_fdr.execute(prepared, dda_pseudo_fdr.Stage.SELECTION)
    accepted = pd.read_csv(output / "selection/accepted_predictions.csv")
    assert list(zip(accepted.raw_name, accepted.spec_idx, strict=True)) == [("run.a", 1), ("run.a", 3), ("run.b", 1)]
    thresholds = pd.read_csv(output / "selection/thresholds.csv", index_col="group")
    assert thresholds.loc[["run.a", "run.b"], "threshold"].tolist() == pytest.approx([0.8, 0.95])
    assert not (output / "selection/extended.fasta").exists()
    dda_pseudo_fdr.execute(prepared, dda_pseudo_fdr.Stage.FASTA)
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
    pd.DataFrame({"spec_idx": [1], PREDICTION_COLUMN_PEPTIDE_UNMODIFIED: [sequence], "score": [0.8]}).to_csv(
        accepted, index=False
    )
    original = accepted.read_bytes()
    expected = pd.read_csv(accepted, keep_default_na=False, na_values=[""])
    candidates = pd.read_csv(dda_pseudo_fdr._prepare_fasta_candidates(tmp_path), keep_default_na=False, na_values=[""])
    exclusions = pd.read_csv(tmp_path / "invalid_prediction_exclusions.csv", keep_default_na=False, na_values=[""])
    assert accepted.read_bytes() == original
    if reason is None:
        pd.testing.assert_frame_equal(candidates, expected)
        assert exclusions.empty
    else:
        assert candidates.empty
        assert exclusions.exclusion_reason.tolist() == [reason]
        pd.testing.assert_frame_equal(exclusions.drop(columns="exclusion_reason"), expected)


def test_search_arrays_preserve_stage_dependencies(plasma_config, monkeypatch):
    path, _ = plasma_config
    dda_pseudo_fdr.prepare(path)
    executors = [Mock() for _ in dda_pseudo_fdr.Stage]
    for number, executor in enumerate(executors, 100):
        executor.map_array.return_value = [Mock(job_id=f"{number}_{index}") for index in range(2)]
        executor.submit.return_value = Mock(job_id=str(number))
    factory = Mock(side_effect=executors)
    monkeypatch.setattr(dda_pseudo_fdr.submitit, "AutoExecutor", factory)
    dda_pseudo_fdr.submit(path, dda_pseudo_fdr.Stage.REFERENCE)
    executors[0].update_parameters.assert_any_call(slurm_array_parallelism=2)
    assert executors[0].map_array.call_args.args[-1] == ["run.a", "run.b"]
    executors[0].submit.assert_not_called()
    for index in (1, 2):
        executors[index].submit.assert_called_once()
        executors[index].map_array.assert_not_called()
    for index, executor in enumerate(executors[1:], 100):
        executor.update_parameters.assert_any_call(slurm_dependency=f"afterok:{index}")


def test_module_entrypoint_serializes_fasta_job(plasma_config, monkeypatch):
    path, _ = plasma_config
    dda_pseudo_fdr.prepare(path)

    def serialize(function, *args):
        restored_function, restored_args = cloudpickle.loads(cloudpickle.dumps((function, args)))
        assert restored_function is dda_pseudo_fdr.execute
        assert restored_args[1] is dda_pseudo_fdr.Stage.FASTA
        return Mock(job_id="100")

    executor = Mock()
    executor.submit.side_effect = serialize
    monkeypatch.setattr(dda_pseudo_fdr.submitit, "AutoExecutor", Mock(return_value=executor))
    monkeypatch.setattr(
        sys, "argv", [dda_pseudo_fdr.__file__, "submit", "--config", str(path), "--from-stage", "fasta"]
    )
    with (
        pytest.warns(RuntimeWarning, match="found in sys.modules"),
        pytest.raises(SystemExit) as exit_info,
    ):
        runpy.run_module(dda_pseudo_fdr.__name__, run_name="__main__", alter_sys=True)
    assert exit_info.value.code == 0
    executor.submit.assert_called_once()


@pytest.mark.parametrize("failed", [False, True])
def test_search_retains_scratch_outputs_on_success_and_failure(plasma_config, monkeypatch, failed):
    path, config = plasma_config
    dda_pseudo_fdr.prepare(path)
    output = Path(config.paths.output_dir)
    scratch = Path(config.paths.scratch_root)

    def search(prepared, *, scratch_root):
        directory = Path(prepared.paths.output_dir)
        assert directory.is_relative_to(scratch)
        assert scratch_root == directory.parent
        database = Path(prepared.paths.target_decoy_fasta)
        assert database.is_relative_to(scratch)
        assert "PEPTIDEK" in parse_fasta(database).values()
        directory.mkdir()
        (directory / "fragpipe.log").write_text("search output\n")
        if failed:
            raise RuntimeError("engine failure")
        completed = {
            "inputs": {"target_decoy_fasta": str(database)},
            "outputs": {"log": str(directory / "fragpipe.log")},
        }
        (directory / "COMPLETE.json").write_text(json.dumps(completed))
        return completed

    monkeypatch.setattr(dda_pseudo_fdr.dda_search, "run_dda_search", search)
    prepared = OmegaConf.load(output / "config.yaml")
    if failed:
        with pytest.raises(RuntimeError, match="engine failure"):
            dda_pseudo_fdr._search(prepared, "run.a")
    else:
        dda_pseudo_fdr._search(prepared, "run.a")
    retained = output / "reference/run.a"
    assert (retained / "search/fragpipe.log").read_text() == "search output\n"
    assert (retained / "search/COMPLETE.json").exists() is not failed
    assert not list(scratch.iterdir())
    recorded = OmegaConf.load(retained / "search.yaml")
    assert recorded.source_fasta == str(output / "reference.fasta")
    assert recorded.source_acquisition == str(Path(config.plasma.acquisition_dir) / "run.a.mzML")
    if not failed:
        completed = json.loads((retained / "search/COMPLETE.json").read_text())
        assert Path(completed["inputs"]["target_decoy_fasta"]).is_file()
        assert Path(completed["outputs"]["log"]).is_file()
