"""Fixtures for benchmark scheduling tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from submitit.core import utils as submitit_utils
from submitit.slurm.slurm import SlurmExecutor


@pytest.fixture
def submitit_scheduler(monkeypatch):
    state = SimpleNamespace(scripts=[], error=None, before_submit=None)

    def submit(command):
        assert command.command[0] == "sbatch"
        if state.before_submit is not None:
            state.before_submit()
        state.scripts.append(Path(command.command[1]).read_text())
        if state.error is not None:
            raise state.error
        return "Submitted batch job 123"

    monkeypatch.setattr(SlurmExecutor, "affinity", classmethod(lambda cls: 2))
    monkeypatch.setattr(submitit_utils.CommandFunction, "__call__", submit)
    return state
