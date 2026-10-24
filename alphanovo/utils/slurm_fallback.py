"""Select a configured fallback only after a scheduler validation rejects access or resources."""

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import submitit
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from submitit.core.utils import JobPaths

from alphanovo.utils.submitit import submitit_executor

POLICY_PATH = Path(__file__).resolve().parents[2] / "config/compute/submission_fallbacks.yaml"


def submission_executor(
    launcher: DictConfig,
    dependencies: tuple[str, ...] = (),
    *,
    python: Path | None = None,
    dependency_type: str = "afterok",
) -> submitit.AutoExecutor:
    """Construct a shared executor and apply the configured access-fallback policy.

    Parameters
    ----------
    launcher : DictConfig
        Primary Hydra Submitit launcher configuration.
    dependencies : tuple[str, ...]
        Upstream jobs governed by ``dependency_type``.
    python : Path or None
        Explicit runtime interpreter.
    dependency_type : str
        Upstream completion condition, either ``afterok`` or ``afterany``.

    Returns
    -------
    submitit.AutoExecutor
        Primary executor or a validated configured fallback.
    """
    executor = submitit_executor(launcher, dependencies, python=python, dependency_type=dependency_type)
    return select_submission_executor(
        executor,
        launcher,
        lambda candidate: submitit_executor(candidate, dependencies, python=python, dependency_type=dependency_type),
    )


def _gpu_request(launcher: DictConfig) -> tuple[str | None, int]:
    additional = launcher.get("additional_parameters", {})
    gres = additional.get("gres", launcher.get("gres"))
    if gres is not None:
        match = re.fullmatch(r"gpu(?::([^:,]+))?:(\d+)", gres)
        if match is not None:
            return match.group(1), int(match.group(2))
    count = launcher.get("gpus_per_node")
    if count is None:
        count = (launcher.get("gpus_per_task") or 0) * launcher.tasks_per_node
    return None, count


def _fallback_candidate(launcher: DictConfig) -> tuple[DictConfig | None, DictConfig]:
    policy = OmegaConf.load(POLICY_PATH)
    assert isinstance(policy, DictConfig)
    additional = launcher.get("additional_parameters", {})
    partition = additional.get("partition", launcher.get("partition"))
    partitions = set(partition.split(",")) if partition is not None else set()
    gpu_type, gpu_count = _gpu_request(launcher)
    for rule in policy.rules:
        if not partitions or not partitions.issubset(set(rule.partitions)):
            continue
        if rule.accelerator == "cpu" and gpu_count:
            continue
        if rule.accelerator == "h100" and (not gpu_count or gpu_type not in {None, "h100"}):
            continue
        candidate = OmegaConf.create(OmegaConf.to_container(launcher, resolve=True))
        assert isinstance(candidate, DictConfig)
        candidate.partition = rule.fallback_partition
        candidate.additional_parameters.pop("partition", None)
        if rule.accelerator == "h100":
            candidate.gres = f"gpu:{rule.fallback_gpu_type}:{gpu_count}"
            candidate.additional_parameters.pop("gres", None)
        return candidate, policy
    return None, policy


def fallback_preview(launcher: DictConfig) -> dict[str, str | None]:
    """Describe the shared access fallback without contacting Slurm.

    Parameters
    ----------
    launcher : DictConfig
        Resolved Slurm launcher configuration.

    Returns
    -------
    dict
        Policy location and eligible fallback partition and GPU request.
    """
    candidate, _ = _fallback_candidate(launcher)
    return {
        "policy": str(POLICY_PATH),
        "condition": "access_or_unsupported_only",
        "partition": candidate.partition if candidate is not None else None,
        "gres": candidate.get("gres") if candidate is not None else None,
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


def select_submission_executor(
    executor: submitit.AutoExecutor,
    launcher: DictConfig,
    build_executor: Callable[[DictConfig], submitit.AutoExecutor],
) -> submitit.AutoExecutor:
    """Preflight eligible resources and select one configured access fallback.

    Parameters
    ----------
    executor : submitit.AutoExecutor
        Executor configured for the primary hardware request.
    launcher : DictConfig
        Resolved primary launcher configuration.
    build_executor : callable
        Construct an executor for the selected fallback without submitting jobs.

    Returns
    -------
    submitit.AutoExecutor
        The primary executor, or a preflight-validated fallback executor.
    """
    candidate, policy = _fallback_candidate(launcher)
    if candidate is None:
        return executor
    primary = _preflight(executor)
    if primary.returncode == 0:
        return executor
    diagnostic = "\n".join(part.strip() for part in (primary.stderr, primary.stdout) if part.strip())
    if not any(re.search(pattern, diagnostic, re.IGNORECASE) for pattern in policy.rejection_patterns):
        if any(re.search(pattern, diagnostic, re.IGNORECASE) for pattern in policy.queue_patterns):
            return executor
        raise RuntimeError(f"Slurm preflight rejected the primary request: {diagnostic}")
    fallback = build_executor(candidate)
    log_path = JobPaths.get_first_id_independent_folder(executor.folder) / "submission.log"
    sinks = (logger.add(sys.stdout), logger.add(log_path))
    try:
        logger.warning(
            "Slurm rejected {}: {}. Trying configured fallback {} (GRES {}) with the same allocation.",
            launcher.partition,
            diagnostic,
            candidate.partition,
            candidate.get("gres"),
        )
    finally:
        for sink in sinks:
            logger.remove(sink)
    checked = _preflight(fallback)
    if checked.returncode:
        raise RuntimeError(
            f"Slurm preflight rejected the configured fallback: {checked.stderr.strip()} {checked.stdout.strip()}"
        )
    return fallback
