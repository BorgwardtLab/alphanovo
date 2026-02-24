"""Runtime package for training and inference."""

import os
import uuid

from omegaconf import OmegaConf

# Register custom OmegaConf resolvers for experiment tracking IDs.
# These ensure consistent IDs across job restarts (using SLURM_JOB_ID when
# available).  Registering here guarantees the resolvers exist whenever the
# runtime package is imported, regardless of the entry-point script.
if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver(
        "wandb_id",
        lambda: os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4()),
    )

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver(
        "comet_key",
        lambda: os.environ.get("SLURM_JOB_ID", "").zfill(32)[:50]
        if os.environ.get("SLURM_JOB_ID")
        else uuid.uuid4().hex,
    )

from alphanovo.runtime.controller import ModelController

__all__ = ["ModelController"]
