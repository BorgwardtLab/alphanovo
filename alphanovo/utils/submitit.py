"""Shared Hydra launcher translation and explicit Slurm command execution."""

import os
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import submitit
from hydra_plugins.hydra_submitit_launcher.config import BaseQueueConf
from omegaconf import DictConfig, OmegaConf


def submitit_executor(
    launcher: DictConfig,
    dependencies: tuple[str, ...] = (),
    *,
    python: Path | None = None,
) -> submitit.AutoExecutor:
    """Translate a Hydra launcher to a Slurm executor.

    Parameters
    ----------
    launcher : DictConfig
        Hydra Submitit launcher configuration.
    dependencies : tuple[str, ...]
        Slurm jobs which must complete successfully first.
    python : Path or None
        Explicit runtime interpreter, preserving its virtual environment path.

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
    raw = OmegaConf.to_container(launcher, resolve=True)
    if not isinstance(raw, dict):
        raise TypeError("A launcher config must be a mapping.")
    params = {key: value for key, value in raw.items() if key != "_target_" and value is not None}
    options = {"slurm_python": shlex.quote(str(python))} if python is not None else {}
    executor = submitit.AutoExecutor(
        cluster="slurm",
        folder=str(params.pop("submitit_folder")),
        slurm_max_num_timeout=int(params.pop("max_num_timeout")),
        **options,
    )
    base_params = set(OmegaConf.structured(BaseQueueConf).keys())
    translated = {key if key in base_params else f"slurm_{key}": value for key, value in params.items()}
    if dependencies:
        translated["slurm_dependency"] = f"afterok:{':'.join(dependencies)}"
    executor.update_parameters(**translated)
    return executor


@dataclass
class SlurmCommand:
    """Execute literal argv from its source root without automatic resubmission.

    Parameters
    ----------
    argv : list[str]
        Command tokens, including an explicit interpreter when running Python.
    cwd : Path
        Selected source root and Python import path.
    index : int
        Local array index, mapped by the existing dispatch ledger.
    environment : dict[str, str]
        Additional runtime environment values.
    """

    argv: list[str]
    cwd: Path
    index: int
    environment: dict[str, str] = field(default_factory=dict)

    def __call__(self) -> None:
        """Run the command, giving singleton jobs explicit local index zero."""
        environment = {**os.environ, **self.environment}
        observed = environment.get("SLURM_ARRAY_TASK_ID")
        if observed is not None and observed != str(self.index):
            raise ValueError("submitted command index differs from its Slurm array task")
        if "SLURM_ARRAY_JOB_ID" not in environment:
            if self.index != 0:
                raise ValueError("a singleton Slurm submission requires local index zero")
            environment["SLURM_ARRAY_JOB_ID"] = environment["SLURM_JOB_ID"]
        environment.update(
            SLURM_ARRAY_TASK_ID=str(self.index),
            PYTHONPATH=str(self.cwd),
            PYTHONDONTWRITEBYTECODE="1",
            UV_NO_SYNC="1",
        )
        environment.pop("UV_PROJECT_ENVIRONMENT", None)
        subprocess.run(self.argv, cwd=self.cwd, env=environment, check=True)  # noqa: S603 - literal argv, no shell

    def checkpoint(self) -> None:
        """Decline Submitit's timeout and early-preemption resubmission paths."""
