"""Custom OmegaConf resolvers for the Hydra configs.

The tracking IDs stay consistent across job restarts (using SLURM_JOB_ID when
available), and the experiments search path is absolute. Import this module before
Hydra composes or resolves the config to guarantee the resolvers are registered.
"""

import os
import uuid
from pathlib import Path

from omegaconf import OmegaConf


def experiments_searchpath() -> list[str]:
    """Return the experiment configs of a source checkout as a Hydra search path.

    The path is absolute, so experiment overrides such as ``+plasma=inference`` compose from any working
    directory. An installed package has no ``experiments/``, so its configs compose from the package alone.

    Returns
    -------
    list of str
        ``["file://<checkout>/experiments"]`` in a source checkout, else an empty list.

    Example
    -------
    >>> from alphanovo.utils.resolvers import experiments_searchpath
    >>> all(path.endswith("/experiments") for path in experiments_searchpath())
    True
    """
    checkout = Path(__file__).resolve().parents[2]
    experiments = checkout / "experiments"
    if (checkout / "pyproject.toml").is_file() and experiments.is_dir():
        return [f"file://{experiments}"]
    return []


def _generate_wandb_id() -> str:
    """Generate a W&B run ID, reusing the SLURM job ID when available."""
    return os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4())


def _generate_comet_key() -> str:
    """Generate a Comet experiment key, reusing the SLURM job ID when available."""
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        return slurm_job_id.zfill(32)[:50]
    return uuid.uuid4().hex


if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver("wandb_id", _generate_wandb_id)

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver("comet_key", _generate_comet_key)

if not OmegaConf.has_resolver("experiments_searchpath"):
    OmegaConf.register_new_resolver("experiments_searchpath", experiments_searchpath)
