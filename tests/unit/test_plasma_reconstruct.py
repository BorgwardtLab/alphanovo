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
        reconstruct.render(bundle, output)

    assert not output.exists()
    assert not list(tmp_path.glob(".output.*.tmp"))
