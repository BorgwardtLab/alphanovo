"""Custom OmegaConf resolvers for experiment tracking IDs.

These ensure consistent IDs across job restarts (using SLURM_JOB_ID when
available). Import this module before Hydra resolves the config to guarantee
the resolvers are registered.
"""

import os
import uuid

from omegaconf import OmegaConf


def _generate_wandb_id() -> str:
    """Generate a W&B run ID, reusing the SLURM job ID when available."""
    return os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4())


def _generate_stonks_id() -> str:
    """Generate a stonks run ID, reusing the SLURM job ID when available."""
    return os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4())


def _generate_comet_key() -> str:
    """Generate a Comet experiment key, reusing the SLURM job ID when available."""
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        return slurm_job_id.zfill(32)[:50]
    return uuid.uuid4().hex


if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver("wandb_id", _generate_wandb_id)

if not OmegaConf.has_resolver("stonks_id"):
    OmegaConf.register_new_resolver("stonks_id", _generate_stonks_id)

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver("comet_key", _generate_comet_key)
