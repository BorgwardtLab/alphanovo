"""SLURM requests of the Figure 5 stages."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.metaproteomics_explorations import metaproteome_workflow as workflow

STAGE_RESOURCES = {
    "report": {"cpus": 3, "memory_gb": 5, "timeout_minutes": 7},
    "render": {"cpus": 11, "memory_gb": 13, "timeout_minutes": 17},
}


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "metaproteome.yaml"
    config = {
        "output_root": str(tmp_path / "run"),
        "resources": {"native_threads": 1, "stages": STAGE_RESOURCES},
        "slurm": {"partition": "test", "threads_per_core": 2, "account": None},
    }
    OmegaConf.save(OmegaConf.create(config), path)
    return path


@pytest.fixture
def sbatch_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls = []

    def record(arguments: list[str], **_: object) -> SimpleNamespace:
        calls.append(arguments)
        return SimpleNamespace(stdout="42\n")

    monkeypatch.setattr(workflow.subprocess, "run", record)
    return calls


@pytest.mark.parametrize("stage", list(STAGE_RESOURCES))
def test_submit_requests_the_resources_of_its_stage(config_path, sbatch_calls, stage):
    result = CliRunner().invoke(workflow.app, ["submit", "--config", str(config_path), "--stage", stage])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "42"
    resources = STAGE_RESOURCES[stage]
    (arguments,) = sbatch_calls
    assert f"--cpus-per-task={resources['cpus']}" in arguments
    assert f"--mem={resources['memory_gb']}G" in arguments
    assert f"--time={resources['timeout_minutes']}" in arguments


def test_submit_rejects_all_stages_in_one_job(config_path, sbatch_calls):
    result = CliRunner().invoke(workflow.app, ["submit", "--config", str(config_path), "--stage", "all"])

    assert result.exit_code != 0
    assert sbatch_calls == []
