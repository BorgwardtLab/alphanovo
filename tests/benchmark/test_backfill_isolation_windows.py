import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from experiments.benchmark import backfill_isolation_windows as backfill

runner = CliRunner()


@pytest.fixture
def prepared_rawiso(tmp_path):
    rawiso = tmp_path / "prepared rawiso"
    python = rawiso / ".pixi/envs/default/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    (rawiso / "backfill_five_species_cell.py").write_text("raise RuntimeError('must not execute')")
    (rawiso / "iso_extract.py").touch()
    return rawiso


@pytest.fixture
def executor(monkeypatch):
    executor = MagicMock()
    executor.submit.side_effect = [SimpleNamespace(job_id="123_0"), SimpleNamespace(job_id="123_1")]
    factory = MagicMock(return_value=executor)
    monkeypatch.setattr(backfill, "submitit_executor", factory)
    return factory, executor


def test_dry_run_uses_cpu_config_and_exact_prepared_environment_command(prepared_rawiso, tmp_path, executor):
    log_dir = tmp_path / "logs"
    result = runner.invoke(
        backfill.app,
        [str(prepared_rawiso), str(log_dir), "--override", "compute.submitit.partition=cpu", "--dry-run"],
    )
    assert result.exit_code == 0, result.exception
    payload = json.loads(result.output)
    parameters = payload["parameters"]
    assert parameters["partition"] == "cpu"
    assert parameters["cpus_per_task"] == 8
    assert parameters["mem_gb"] == 64
    assert parameters["timeout_min"] == 120
    assert parameters["array_parallelism"] == 4
    assert not parameters["gpus_per_node"]
    assert parameters["submitit_folder"] == str(log_dir / "%j")
    assert [command["argv"][-1] for command in payload["commands"]] == [
        "Chromera_Velia",
        "Monodelphis_domestica",
        "N_crassa",
        "Oryzias_latipes",
        "Phaeodactylum_tricornutum",
    ]
    assert all(
        command["argv"][:2] == [str(prepared_rawiso / ".pixi/envs/default/bin/python"), "backfill_five_species_cell.py"]
        and command["cwd"] == str(prepared_rawiso)
        for command in payload["commands"]
    )
    executor[0].assert_not_called()
    assert not log_dir.exists()


def test_submission_reuses_launcher_config_and_fans_out_selected_species(prepared_rawiso, tmp_path, executor):
    result = runner.invoke(
        backfill.app,
        [
            str(prepared_rawiso),
            str(tmp_path / "logs"),
            "--override",
            "compute.submitit.partition=selected-cpu",
            "--override",
            "compute.submitit.cpus_per_task=3",
            "--override",
            "compute.submitit.mem_gb=12",
            "--override",
            "species=[Monodelphis_domestica,N_crassa]",
        ],
    )
    assert result.exit_code == 0, result.exception
    factory, submitted = executor
    (launcher,) = factory.call_args.args
    assert launcher.partition == "selected-cpu"
    assert launcher.cpus_per_task == 3
    assert launcher.mem_gb == 12
    assert launcher.additional_parameters["no-requeue"]
    assert launcher.max_num_timeout == 0
    commands = [call.args[0] for call in submitted.submit.call_args_list]
    assert [command.index for command in commands] == [0, 1]
    assert [command.argv[-1] for command in commands] == ["Monodelphis_domestica", "N_crassa"]
    assert all(command.cwd == prepared_rawiso for command in commands)
    assert "123_0, 123_1" in result.output


def test_partition_is_required_before_any_submission(prepared_rawiso, tmp_path, executor):
    result = runner.invoke(backfill.app, [str(prepared_rawiso), str(tmp_path / "logs")])
    assert result.exit_code != 0
    assert "compute.submitit.partition" in result.output
    executor[0].assert_not_called()


@pytest.mark.parametrize("species", ["[]", "[N_crassa,N_crassa]", "[null]"])
def test_invalid_species_selection_never_submits(prepared_rawiso, tmp_path, executor, species):
    result = runner.invoke(
        backfill.app,
        [
            str(prepared_rawiso),
            str(tmp_path / "logs"),
            "--override",
            "compute.submitit.partition=cpu",
            "--override",
            f"species={species}",
        ],
    )
    assert result.exit_code != 0
    assert "species" in result.output
    executor[0].assert_not_called()


@pytest.mark.parametrize(
    "missing", [".pixi/envs/default/bin/python", "backfill_five_species_cell.py", "iso_extract.py"]
)
def test_missing_prepared_inputs_never_submit(prepared_rawiso, tmp_path, executor, missing):
    (prepared_rawiso / missing).unlink()
    result = runner.invoke(
        backfill.app,
        [str(prepared_rawiso), str(tmp_path / "logs"), "--override", "compute.submitit.partition=cpu"],
    )
    assert result.exit_code != 0
    assert "prepared AlphaRaw environment lacks" in result.output
    executor[0].assert_not_called()
