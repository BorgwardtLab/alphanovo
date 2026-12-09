"""Hydra callbacks for launched jobs."""

from typing import Any

from hydra.core.utils import JobReturn, JobStatus
from hydra.experimental.callback import Callback
from loguru import logger
from omegaconf import DictConfig


class ExitOnJobFailure(Callback):
    """Exit nonzero when a Hydra job raises.

    Hydra stores a job's exception in its ``JobReturn`` without a traceback, so
    Submitit reports the SLURM job as completed and ``afterok``/``aftercorr``
    dependencies start. Hydra does not catch ``SystemExit`` from callbacks.
    """

    def on_job_end(self, config: DictConfig, job_return: JobReturn, **kwargs: Any) -> None:
        if job_return.status != JobStatus.FAILED:
            return
        # A failed JobReturn holds the job's exception in this dataclass field.
        error = job_return._return_value
        logger.opt(exception=error).error(f"Hydra job {config.hydra.job.name} failed")
        raise SystemExit(1) from error
