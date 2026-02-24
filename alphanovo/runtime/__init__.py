"""Runtime package for training and inference."""

import os
import uuid

from omegaconf import OmegaConf


def _generate_wandb_id() -> str:
    """Generate a W&B run ID, reusing the SLURM job ID when available."""
    return os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4())


def _generate_comet_key() -> str:
    """Generate a Comet experiment key, reusing the SLURM job ID when available."""
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        return slurm_job_id.zfill(32)[:50]
    return uuid.uuid4().hex


# Register custom OmegaConf resolvers for experiment tracking IDs.
# These ensure consistent IDs across job restarts (using SLURM_JOB_ID when
# available).  Registering here guarantees the resolvers exist whenever the
# runtime package is imported, regardless of the entry-point script.
if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver("wandb_id", _generate_wandb_id)

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver("comet_key", _generate_comet_key)

from alphanovo.runtime.controller import ModelController  # noqa: E402

__all__ = ["ModelController"]
