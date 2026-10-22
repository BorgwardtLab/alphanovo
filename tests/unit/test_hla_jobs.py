import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.immunopeptidomics.shared import jobs


def test_evaluation_uses_the_frozen_cohort_and_saved_alphabet(monkeypatch):
    registry = SimpleNamespace(write_shared_rawbases=Mock(return_value="declared_runs.txt"))
    evaluator = SimpleNamespace(evaluate_model=Mock())
    modules = {f"{jobs.SHARED}.deleak": registry, f"{jobs.SHARED}.eval_model": evaluator}
    monkeypatch.setattr(jobs, "importlib", SimpleNamespace(import_module=modules.__getitem__))

    result = CliRunner().invoke(
        jobs.app,
        [
            "evaluate",
            "hla",
            "predictions",
            "gt.parquet",
            "output",
            "--cohort",
            "cohort.json",
            "--alphabet-contract",
            "alphabet.json",
        ],
    )

    assert result.exit_code == 0, result.exception
    registry.write_shared_rawbases.assert_called_once_with("hla")
    evaluator.evaluate_model.assert_called_once_with(
        "predictions", "gt.parquet", "output", "declared_runs.txt", "cohort.json", "alphabet.json"
    )


@pytest.mark.parametrize("mode", ["ppm", "window"])
def test_inference_validates_curated_input_and_propagates_failure(tmp_path, monkeypatch, mode):
    source = tmp_path / "run.hdf"
    source.write_bytes(b"hdf")
    commands = []

    def run(argv, *, check):
        assert check
        commands.append(argv)
        if "scripts/inference.py" in argv:
            raise subprocess.CalledProcessError(1, argv)

    validator = Mock()
    monkeypatch.setattr(jobs, "validate_hdf", validator)
    monkeypatch.setattr(jobs.subprocess, "run", run)
    result = CliRunner().invoke(
        jobs.app,
        [
            "inference",
            str(source),
            "model.ckpt",
            str(tmp_path / "predictions"),
            "--",
            "data.dataset_type=in_memory",
            f"inference.precursor_match_mode={mode}",
        ],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, subprocess.CalledProcessError)
    validator.assert_called_once_with(source, precursor_match_mode=mode)
    assert len(commands) == 1
    assert f"inference.peak_path={source}" in commands[0]
    assert "data.dataset_type=in_memory" in commands[0]
    assert source.read_bytes() == b"hdf"


def test_inference_tasks_use_only_configured_curated_hdfs(tmp_path, monkeypatch):
    supplied = tmp_path / "supplied.hdf"
    unrelated = tmp_path / "unrelated.hdf"
    supplied.touch()
    unrelated.touch()
    registry = SimpleNamespace(BENCHMARKS={"hla": SimpleNamespace(inference_inputs={"alphanovo": [str(supplied)]})})
    monkeypatch.setattr(jobs, "importlib", SimpleNamespace(import_module=lambda _: registry))
    options = OmegaConf.create({"dataset": "hla", "checkpoint": "model.ckpt", "output": "predictions", "extra": []})

    tasks = jobs.inference_tasks(options, ["inference.precursor_match_mode=window"], tmp_path)

    assert len(tasks) == 1
    assert str(supplied) in tasks[0].argv
    assert str(unrelated) not in tasks[0].argv
    assert tasks[0].argv[-1] == "inference.precursor_match_mode=window"
