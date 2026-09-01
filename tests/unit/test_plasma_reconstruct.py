import subprocess
from pathlib import Path

import pytest

from experiments.plasma.panels import reconstruct


def test_reconstruction_commands_cover_current_partial_ring_and_figure_room(tmp_path: Path) -> None:
    commands = reconstruct.reconstruction_commands(tmp_path / "bundle", tmp_path / "output")
    text = "\n".join(" ".join(command) for command in commands)

    assert len(commands) <= reconstruct.COMMAND_COUNT_MAX
    assert "partial-origins-pie" in text
    assert "experiments.plasma.panels.figure4" in text
    assert "experiments.plasma.panels.figure_room" in text
    assert "outer_ring_visualizations" not in text
    assert "johannes_rederived_visualizations" not in text
    assert "results/figure_room/panel_science.json" in text
    assert "--bundle-root" in text


def test_reconstruction_cleans_staging_after_command_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    output = tmp_path / "output"

    def fail(_command: tuple[str, ...], *, check: bool, timeout: int) -> None:
        assert check is True
        assert timeout == reconstruct.COMMAND_TIMEOUT_SECONDS
        raise subprocess.CalledProcessError(1, _command)

    monkeypatch.setattr(reconstruct.subprocess, "run", fail)

    with pytest.raises(subprocess.CalledProcessError):
        reconstruct.render(bundle, output, reconstruct.COMMAND_TIMEOUT_SECONDS)

    assert not output.exists()
    assert not (tmp_path / ".output.tmp").exists()


def test_reconstruction_atomically_publishes_after_all_commands_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    output = tmp_path / "output"
    commands = (("python", "first"), ("python", "second"))
    observed = []
    monkeypatch.setattr(reconstruct, "reconstruction_commands", lambda _bundle, _output: commands)

    def succeed(command: tuple[str, ...], *, check: bool, timeout: int) -> None:
        assert check is True
        assert timeout == 123
        observed.append(command)

    monkeypatch.setattr(reconstruct.subprocess, "run", succeed)

    reconstruct.render(bundle, output, 123)

    assert observed == list(commands)
    assert output.is_dir()
    assert not (tmp_path / ".output.tmp").exists()


def test_reconstruction_rejects_missing_inputs_and_existing_destinations(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    output = tmp_path / "output"
    with pytest.raises(FileNotFoundError, match="bundle not found"):
        reconstruct.render(bundle, output, 123)

    bundle.mkdir()
    output.mkdir()
    with pytest.raises(FileExistsError, match="overwrite"):
        reconstruct.render(bundle, output, 123)

    output.rmdir()
    (tmp_path / ".output.tmp").mkdir()
    with pytest.raises(FileExistsError, match="stale reconstruction staging"):
        reconstruct.render(bundle, output, 123)
