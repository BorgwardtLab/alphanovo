"""Construct a Submitit executor from a Hydra launcher configuration."""

import re
import shlex
from pathlib import Path

import submitit
from hydra_plugins.hydra_submitit_launcher.config import BaseQueueConf
from omegaconf import DictConfig, OmegaConf


def submitit_executor(
    launcher: DictConfig,
    dependencies: tuple[str, ...] = (),
    *,
    python: Path | None = None,
    dependency_type: str = "afterok",
) -> submitit.AutoExecutor:
    """Translate a Hydra launcher to a Slurm executor.

    Parameters
    ----------
    launcher : DictConfig
        Hydra Submitit launcher configuration.
    dependencies : tuple[str, ...]
        Upstream Slurm jobs governed by ``dependency_type``.
    python : Path or None
        Explicit runtime interpreter, preserving its virtual environment path.
    dependency_type : str
        Dependency condition, either ``afterok`` or ``afterany``.

    Returns
    -------
    submitit.AutoExecutor
        Configured Slurm executor.

    Notes
    -----
    Executor setup and resource-key translation are adapted from Hydra's
    ``BaseSubmititLauncher.launch`` (hydra-submitit-launcher 1.2.0;
    Facebook, Inc. and affiliates; MIT):
    https://github.com/facebookresearch/hydra/blob/66c3b37bffde8a0b00258d032505eef7b5720fd4/plugins/hydra_submitit_launcher/hydra_plugins/hydra_submitit_launcher/submitit_launcher.py#L97-L118
    """
    if dependency_type not in {"afterok", "afterany"}:
        raise ValueError("dependency_type must be afterok or afterany")
    if any(re.fullmatch(r"\d+(?:_\d+)?", job_id) is None for job_id in dependencies):
        raise ValueError("dependencies must be Slurm job IDs")
    configuration = OmegaConf.to_container(launcher, resolve=True)
    if not isinstance(configuration, dict):
        raise TypeError("A launcher config must be a mapping.")
    parameters = {key: value for key, value in configuration.items() if key != "_target_" and value is not None}
    executor_options = {"slurm_python": shlex.quote(str(python))} if python is not None else {}
    executor = submitit.AutoExecutor(
        cluster="slurm",
        folder=str(parameters.pop("submitit_folder")),
        slurm_max_num_timeout=int(parameters.pop("max_num_timeout")),
        **executor_options,
    )
    parameters_base = set(OmegaConf.structured(BaseQueueConf).keys())
    parameters_translated = {
        key if key in parameters_base else f"slurm_{key}": value for key, value in parameters.items()
    }
    if dependencies:
        parameters_translated["slurm_dependency"] = f"{dependency_type}:{':'.join(dependencies)}"
    executor.update_parameters(**parameters_translated)
    return executor
