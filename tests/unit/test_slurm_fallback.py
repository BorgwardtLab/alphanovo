"""Exercise access fallback decisions without a scheduler or Submitit jobs."""

import subprocess
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from alphanovo.utils import slurm_fallback


@pytest.fixture
def resources():
    return OmegaConf.create({"slurm_partition": "p.hpcl94c", "tasks_per_node": 1, "cpus_per_task": 6, "mem_gb": 160})


@pytest.fixture
def preflight(monkeypatch):
    preflight = Mock()
    monkeypatch.setattr(slurm_fallback, "_preflight", preflight)
    return preflight


@pytest.mark.parametrize("gpu", [False, True])
def test_access_rejection_changes_only_fallback_resources(resources, preflight, tmp_path, gpu):
    if gpu:
        resources.update(slurm_partition="p.hpcl91,p.hpcl94g", slurm_gres="gpu:h100:2", gpus_per_node=2)
    original = OmegaConf.to_container(resources)
    executor = Mock(folder=tmp_path)
    preflight.side_effect = [
        subprocess.CompletedProcess([], 1, "", "Access denied to partition"),
        subprocess.CompletedProcess([], 0, "", ""),
    ]

    slurm_fallback.apply_submission_fallback(executor, resources)

    expected = {**original, "slurm_partition": "p.hpcl93"}
    if gpu:
        expected["slurm_gres"] = "gpu:l40s:2"
    executor.update_parameters.assert_called_once_with(**expected)
    assert resources == original
    assert preflight.call_count == 2
    assert "Access denied" in (tmp_path / "submission.log").read_text()


@pytest.mark.parametrize(
    ("code", "diagnostic", "keep_primary"),
    [
        (0, "Job will run tomorrow", True),
        (1, "Requested nodes are busy", True),
        (1, "Job is held by user", True),
        (1, "Job dependency is not satisfied", True),
        (1, "Slurm controller temporarily unavailable", False),
        (1, "Job violates accounting/QOS policy", False),
    ],
)
def test_queue_delays_and_unknown_errors_do_not_trigger_fallback(resources, preflight, code, diagnostic, keep_primary):
    preflight.return_value = subprocess.CompletedProcess([], code, "", diagnostic)
    executor = Mock()

    if keep_primary:
        slurm_fallback.apply_submission_fallback(executor, resources)
    else:
        with pytest.raises(RuntimeError, match="primary request"):
            slurm_fallback.apply_submission_fallback(executor, resources)

    executor.update_parameters.assert_not_called()


@pytest.mark.parametrize("failure", ["rejected", "timeout"])
def test_failed_preflight_stops_submission(resources, preflight, tmp_path, failure):
    if failure == "timeout":
        preflight.side_effect = subprocess.TimeoutExpired(["sbatch", "--test-only"], 30)
        error = subprocess.TimeoutExpired
    else:
        preflight.return_value = subprocess.CompletedProcess([], 1, "", "Invalid partition")
        error = RuntimeError

    with pytest.raises(error):
        slurm_fallback.apply_submission_fallback(Mock(folder=tmp_path), resources)


@pytest.mark.parametrize(
    ("partition", "gres", "expected"),
    [("p.hpcl94c", None, "p.hpcl93"), ("gpu1", "gpu:h100:2", None), ("p.hpcl91", "gpu:1g.10gb:2", None)],
)
def test_preview_reports_only_eligible_fallbacks(resources, partition, gres, expected):
    resources.update(slurm_partition=partition, slurm_gres=gres)

    assert slurm_fallback.fallback_preview(resources)["partition"] == expected
