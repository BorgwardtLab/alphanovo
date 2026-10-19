"""Verify the separate pytest lanes used by cluster test jobs."""

from types import SimpleNamespace

import pytest

from tests import run_cluster


@pytest.mark.parametrize(("statuses", "expected"), [([1, 0], 1), ([0, 2], 2)])
def test_both_lanes_run_with_isolated_slurm_environment(monkeypatch, statuses, expected):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    for key in run_cluster.SLURM_LAUNCH_VARIABLES:
        monkeypatch.setenv(key, "123")
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=statuses[len(calls) - 1])

    monkeypatch.setattr(run_cluster.subprocess, "run", run)

    assert run_cluster.run_tests(8) == expected
    assert len(calls) == 2
    assert calls[0][0][4:] == ["-n", "3", "--dist", "loadfile", "./tests/", "./alphanovo/"]
    assert calls[1][0][4:] == ["-n", "0", "-m", "ddp", "./tests/"]
    for _, kwargs in calls:
        environment = kwargs["env"]
        assert not any(key in environment for key in run_cluster.SLURM_LAUNCH_VARIABLES)
        assert environment["CUDA_VISIBLE_DEVICES"] == "0,1"
        assert kwargs["cwd"] == run_cluster.ROOT
