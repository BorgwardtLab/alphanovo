"""Verify the literal per-rank Singularity training command."""

from typer.testing import CliRunner

from experiments.mn5 import train


def test_training_enters_container_once_per_slurm_rank(tmp_path, monkeypatch):
    project = tmp_path / "source"
    runtime = tmp_path / "runtime"
    project.mkdir()
    runtime.mkdir()
    (runtime / "metaptcm").mkdir()
    container = runtime / "python.sif"
    container.touch()
    venv = runtime / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").touch()
    monkeypatch.setattr(train, "PROJECT", project)
    monkeypatch.setattr(train, "configure_logging", lambda path: None)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_PROCID", "5")
    overrides = ["training.max_epochs=2", "logs.wandb.name=run with spaces"]
    calls = []
    monkeypatch.setattr(train.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))

    result = CliRunner().invoke(
        train.app,
        [
            "--container",
            str(container),
            "--venv",
            str(venv),
            "--data-root",
            str(runtime / "metaptcm"),
            "--checkpoint-root",
            str(runtime / "checkpoints"),
            "--",
            *overrides,
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[:4] == ["singularity", "exec", "--nv", "--bind"]
    assert "srun" not in command
    assert str(venv / "bin/python") in command
    assert command[-len(overrides) :] == overrides
    assert f"training.checkpoint.model_save_folder_path={runtime / 'checkpoints/123'}" in command
    assert (runtime / "checkpoints/123").is_dir()
    assert kwargs["env"]["SLURM_PROCID"] == "5"
    assert kwargs["cwd"] == project
