"""Verify access-based resource fallback without scheduling real jobs."""

import subprocess
import sys

import pytest
from hydra_plugins.hydra_submitit_launcher.config import SlurmQueueConf
from omegaconf import OmegaConf

from alphanovo.utils import slurm_fallback
from alphanovo.utils.slurm_fallback import submission_executor
from alphanovo.utils.submitit import SlurmCommand


@pytest.fixture
def fallback_launcher(tmp_path):
    def build(partition="p.hpcl94c", gres=None):
        configuration = {
            "name": "fallback-test",
            "partition": partition,
            "cpus_per_task": 6,
            "mem_gb": 160,
            "timeout_min": 47,
            "nodes": 2,
            "tasks_per_node": 1,
            "submitit_folder": str(tmp_path / "%j"),
        }
        if gres is not None:
            configuration.update(gpus_per_node=2, gpus_per_task=2, gres=gres)
        return OmegaConf.merge(OmegaConf.structured(SlurmQueueConf), configuration)

    return build


@pytest.mark.parametrize(
    ("partition", "gres", "diagnostic"),
    [
        ("p.hpcl94c", None, "Access denied to partition\nJob is held by user"),
        ("p.hpcl91,p.hpcl94g", "gpu:h100:2", "Requested node configuration is not available"),
    ],
)
def test_explicit_access_rejection_selects_one_validated_fallback(
    fallback_launcher,
    submitit_scheduler,
    tmp_path,
    capsys,
    partition,
    gres,
    diagnostic,
):
    launcher = fallback_launcher(partition, gres)
    submitit_scheduler.preflight_results = [(1, "", diagnostic), (0, "", "")]

    executor = submission_executor(launcher, ("456",), dependency_type="afterany")
    executor.submit(SlurmCommand([sys.executable, "-c", "pass"], tmp_path, 0))

    assert len(submitit_scheduler.preflights) == 2
    assert len(submitit_scheduler.scripts) == 1
    assert f"#SBATCH --partition={partition}" in submitit_scheduler.preflights[0]
    script = submitit_scheduler.scripts[0]
    assert "#SBATCH --partition=p.hpcl93" in script
    for preserved in (
        "--cpus-per-task=6",
        "--mem=160GB",
        "--time=47",
        "--nodes=2",
        "--ntasks-per-node=1",
        "--dependency=afterany:456",
    ):
        assert f"#SBATCH {preserved}" in script
    if gres:
        assert "#SBATCH --gres=gpu:l40s:2" in script
        assert "#SBATCH --gpus-per-node=2" in script
        assert "#SBATCH --gpus-per-task=2" in script
        assert "gpu:h100" not in script
    else:
        assert "#SBATCH --gres=" not in script
    assert launcher.partition == partition
    assert "Trying configured fallback" in capsys.readouterr().out
    log = (tmp_path / "submission.log").read_text()
    assert diagnostic in log
    assert "p.hpcl93" in log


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
def test_queue_delays_and_unknown_errors_do_not_trigger_fallback(
    fallback_launcher, submitit_scheduler, code, diagnostic, keep_primary
):
    submitit_scheduler.preflight_results = [(code, "", diagnostic)]
    if not keep_primary:
        with pytest.raises(RuntimeError, match="primary request"):
            submission_executor(fallback_launcher())
    else:
        executor = submission_executor(fallback_launcher())
        assert executor.parameters["partition"] == "p.hpcl94c"
    assert len(submitit_scheduler.preflights) == 1
    assert not submitit_scheduler.scripts


@pytest.mark.parametrize("failure", ["rejected", "timeout"])
def test_preflight_failures_never_submit_or_retry_real_jobs(fallback_launcher, submitit_scheduler, failure):
    if failure == "timeout":
        submitit_scheduler.preflight_results = [subprocess.TimeoutExpired(["sbatch", "--test-only"], 30)]
        error = subprocess.TimeoutExpired
    else:
        submitit_scheduler.preflight_results = [
            (1, "", "Invalid partition"),
            (1, "", "Requested node configuration is not available"),
        ]
        error = RuntimeError

    with pytest.raises(error):
        submission_executor(fallback_launcher())

    assert len(submitit_scheduler.preflights) == (1 if failure == "timeout" else 2)
    assert not submitit_scheduler.scripts


@pytest.mark.parametrize(
    ("partition", "gres"),
    [
        ("p.hpcl93", None),
        ("gpu1", "gpu:h100:2"),
        ("p.hpcl91", "gpu:1g.10gb:2"),
    ],
)
def test_other_sites_and_mig_requests_do_not_use_hyde_fallback(fallback_launcher, submitit_scheduler, partition, gres):
    executor = submission_executor(fallback_launcher(partition, gres))

    assert executor.parameters["partition"] == partition
    assert not submitit_scheduler.preflights


def test_shared_policy_edit_changes_preview_and_executor_without_recipe_changes(
    fallback_launcher,
    submitit_scheduler,
    tmp_path,
    monkeypatch,
):
    policy = OmegaConf.load(slurm_fallback.POLICY_PATH)
    policy.rules[0].fallback_partition = "p.custom"
    path = tmp_path / "policy.yaml"
    OmegaConf.save(policy, path)
    monkeypatch.setattr(slurm_fallback, "POLICY_PATH", path)
    launcher = fallback_launcher()

    preview = slurm_fallback.fallback_preview(launcher)

    assert preview["partition"] == "p.custom"
    assert preview["policy"] == str(path)
    assert not submitit_scheduler.preflights
    submitit_scheduler.preflight_results = [(1, "", "Invalid partition"), (0, "", "")]
    executor = submission_executor(launcher)
    assert executor.parameters["partition"] == "p.custom"
