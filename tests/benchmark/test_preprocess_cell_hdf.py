"""CPU submission for labelled MGF-to-HDF reference conversion."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from experiments.benchmark import preprocess_cell_hdf as preprocess

runner = CliRunner()


@pytest.fixture
def conversion_paths(tmp_path):
    mgf_dir = tmp_path / "species mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Apis-mellifera.mgf").write_text("BEGIN IONS\nEND IONS\n")
    return mgf_dir, tmp_path / "species hdf", tmp_path / "logs"


@pytest.fixture
def executor(monkeypatch):
    executor = MagicMock()
    executor.submit.return_value = SimpleNamespace(job_id="123")
    factory = MagicMock(return_value=executor)
    monkeypatch.setattr(preprocess, "submitit_executor", factory)
    return factory, executor


def test_dry_run_uses_cpu_config_and_exact_converter_command(conversion_paths, executor):
    mgf_dir, hdf_dir, log_dir = conversion_paths

    result = runner.invoke(
        preprocess.app,
        [*map(str, conversion_paths), "--override", "compute.submitit.partition=cpu", "--dry-run"],
    )

    assert result.exit_code == 0, result.exception
    payload = json.loads(result.output)
    parameters = payload["parameters"]
    assert parameters["partition"] == "cpu"
    assert parameters["cpus_per_task"] == 1
    assert parameters["mem_gb"] == 48
    assert parameters["timeout_min"] == 480
    assert parameters["nodes"] == parameters["tasks_per_node"] == 1
    assert not parameters["gpus_per_node"]
    assert not parameters["gres"]
    assert parameters["submitit_folder"] == str(log_dir / "%j")
    assert payload["commands"] == [
        {
            "argv": [
                sys.executable,
                "-m",
                "experiments.benchmark.preprocess",
                "nine-species",
                str(mgf_dir),
                str(hdf_dir),
                "--skip-existing",
            ],
            "cwd": str(preprocess.REPOSITORY_ROOT),
        }
    ]
    executor[0].assert_not_called()
    assert not log_dir.exists()
    assert not hdf_dir.exists()


def test_submission_uses_resource_overrides_and_preserves_runtime(conversion_paths, executor):
    result = runner.invoke(
        preprocess.app,
        [
            *map(str, conversion_paths),
            "--override",
            "compute.submitit.partition=selected-cpu",
            "--override",
            "compute.submitit.cpus_per_task=2",
            "--override",
            "compute.submitit.mem_gb=24",
            "--override",
            "compute.submitit.timeout_min=60",
        ],
    )

    assert result.exit_code == 0, result.exception
    factory, submitted = executor
    (launcher,) = factory.call_args.args
    assert launcher.partition == "selected-cpu"
    assert launcher.cpus_per_task == 2
    assert launcher.mem_gb == 24
    assert launcher.timeout_min == 60
    assert launcher.max_num_timeout == 0
    assert launcher.additional_parameters["no-requeue"]
    assert factory.call_args.kwargs == {"python": Path(sys.executable)}
    (command,) = submitted.submit.call_args.args
    assert command.index == 0
    assert command.cwd == preprocess.REPOSITORY_ROOT
    assert command.argv == [
        sys.executable,
        "-m",
        "experiments.benchmark.preprocess",
        "nine-species",
        str(conversion_paths[0]),
        str(conversion_paths[1]),
        "--skip-existing",
    ]
    assert "Submitted MGF conversion job: 123" in result.output


def test_partition_is_required_before_submission(conversion_paths, executor):
    result = runner.invoke(preprocess.app, list(map(str, conversion_paths)))

    assert result.exit_code != 0
    assert "compute.submitit.partition" in result.output
    executor[0].assert_not_called()


def test_empty_mgf_directory_never_submits(conversion_paths, executor):
    mgf_dir, _hdf_dir, _log_dir = conversion_paths
    (mgf_dir / "Apis-mellifera.mgf").unlink()

    result = runner.invoke(
        preprocess.app, [*map(str, conversion_paths), "--override", "compute.submitit.partition=cpu"]
    )

    assert result.exit_code != 0
    assert "no .mgf files found" in result.output
    executor[0].assert_not_called()


@pytest.mark.parametrize("override", ["compute.submitit.nodes=2", "compute.submitit.tasks_per_node=2"])
def test_duplicate_conversion_tasks_are_rejected(conversion_paths, executor, override):
    result = runner.invoke(
        preprocess.app,
        [
            *map(str, conversion_paths),
            "--override",
            "compute.submitit.partition=cpu",
            "--override",
            override,
        ],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, AssertionError)
    assert "conversion must run once" in str(result.exception)
    executor[0].assert_not_called()
