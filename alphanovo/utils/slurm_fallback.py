"""Select a configured fallback only after a scheduler validation rejects access or resources."""

import re
import subprocess
import sys
from pathlib import Path

import submitit
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from submitit.core.utils import JobPaths

POLICY_PATH = Path(__file__).resolve().parents[2] / "config/compute/submission_fallbacks.yaml"


def _gpu_request(resources: DictConfig) -> tuple[str | None, int]:
    additional = resources.get("slurm_additional_parameters", {})
    gres = additional.get("gres", resources.get("slurm_gres"))
    if gres is not None:
        match = re.fullmatch(r"gpu(?::([^:,]+))?:(\d+)", gres)
        if match is not None:
            return match.group(1), int(match.group(2))
    count = resources.get("gpus_per_node")
    if count is None:
        count = (resources.get("slurm_gpus_per_task") or 0) * resources.tasks_per_node
    return None, count


def _fallback_candidate(resources: DictConfig) -> tuple[DictConfig | None, DictConfig]:
    policy = OmegaConf.load(POLICY_PATH)
    assert isinstance(policy, DictConfig)
    additional = resources.get("slurm_additional_parameters", {})
    partition = additional.get("partition", resources.get("slurm_partition"))
    partitions = set(partition.split(",")) if partition is not None else set()
    if not partitions:
        return None, policy
    gpu_type, gpu_count = _gpu_request(resources)
    for rule in policy.rules:
        if not partitions.issubset(set(rule.partitions)):
            continue
        if rule.accelerator == "cpu" and gpu_count:
            continue
        if rule.accelerator == "h100" and (not gpu_count or gpu_type not in {None, "h100"}):
            continue
        candidate = OmegaConf.create(OmegaConf.to_container(resources, resolve=True))
        assert isinstance(candidate, DictConfig)
        candidate.slurm_partition = rule.fallback_partition
        candidate.get("slurm_additional_parameters", {}).pop("partition", None)
        if rule.accelerator == "h100":
            candidate.slurm_gres = f"gpu:{rule.fallback_gpu_type}:{gpu_count}"
            candidate.get("slurm_additional_parameters", {}).pop("gres", None)
        return candidate, policy
    return None, policy


def fallback_preview(resources: DictConfig) -> dict[str, str | None]:
    """Describe the shared access fallback without contacting Slurm.

    Parameters
    ----------
    resources : DictConfig
        Native Submitit job parameters.

    Returns
    -------
    dict
        Policy location and eligible fallback partition and GPU request.
    """
    candidate, _ = _fallback_candidate(resources)
    return {
        "policy": str(POLICY_PATH),
        "condition": "access_or_unsupported_only",
        "partition": candidate.slurm_partition if candidate is not None else None,
        "gres": candidate.get("slurm_gres") if candidate is not None else None,
    }


def _preflight(executor: submitit.AutoExecutor) -> subprocess.CompletedProcess[str]:
    script = executor._executor._make_submission_file_text(command="true", uid="preflight")
    return subprocess.run(
        ["sbatch", "--test-only"],  # noqa: S607 - use the same scheduler command on PATH as Submitit
        input=script,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )


def apply_submission_fallback(
    executor: submitit.AutoExecutor,
    resources: DictConfig,
) -> None:
    """Preflight resources and apply a configured access fallback to the executor.

    Parameters
    ----------
    executor : submitit.AutoExecutor
        Executor configured for the primary hardware request.
    resources : DictConfig
        Native Submitit job parameters for the primary request.
    """
    candidate, policy = _fallback_candidate(resources)
    if candidate is None:
        return
    primary = _preflight(executor)
    if primary.returncode == 0:
        return
    diagnostic = "\n".join(part.strip() for part in (primary.stderr, primary.stdout) if part.strip())
    if not any(re.search(pattern, diagnostic, re.IGNORECASE) for pattern in policy.rejection_patterns):
        if any(re.search(pattern, diagnostic, re.IGNORECASE) for pattern in policy.queue_patterns):
            return
        raise RuntimeError(f"Slurm preflight rejected the primary request: {diagnostic}")
    executor.update_parameters(**OmegaConf.to_container(candidate, resolve=True))
    log_path = JobPaths.get_first_id_independent_folder(executor.folder) / "submission.log"
    sinks = (logger.add(sys.stdout), logger.add(log_path))
    try:
        logger.warning(
            "Slurm rejected {}: {}. Trying configured fallback {} (GRES {}) with the same allocation.",
            resources.slurm_partition,
            diagnostic,
            candidate.slurm_partition,
            candidate.get("slurm_gres"),
        )
    finally:
        for sink in sinks:
            logger.remove(sink)
    checked = _preflight(executor)
    if checked.returncode:
        raise RuntimeError(
            f"Slurm preflight rejected the configured fallback: {checked.stderr.strip()} {checked.stdout.strip()}"
        )
