import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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


def test_failed_inference_cleans_its_private_staging_directory(tmp_path, monkeypatch):
    source = tmp_path / "run.hdf"
    source.write_bytes(b"hdf")
    commands = []

    def run(argv, *, check):
        assert check
        commands.append(argv)
        if "scripts/inference.py" in argv:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(jobs.subprocess, "run", run)
    result = CliRunner().invoke(
        jobs.app,
        ["inference", str(source), "model.ckpt", str(tmp_path / "predictions"), "--", "data.dataset_type=in_memory"],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, subprocess.CalledProcessError)
    staged = Path(commands[0][-1])
    assert f"inference.peak_path={staged}" in commands[1]
    assert "data.dataset_type=in_memory" in commands[1]
    assert not staged.parent.exists()
