import pytest
from hydra.core.utils import JobReturn, JobStatus
from omegaconf import OmegaConf

from alphanovo.utils.hydra_callbacks import ExitOnJobFailure


@pytest.mark.parametrize(
    ("status", "return_value", "exits"),
    [(JobStatus.FAILED, ValueError("broken variant"), True), (JobStatus.COMPLETED, None, False)],
)
def test_exit_on_job_failure(status, return_value, exits):
    config = OmegaConf.create({"hydra": {"job": {"name": "train"}}})
    job_return = JobReturn(status=status, _return_value=return_value)

    if exits:
        with pytest.raises(SystemExit) as raised:
            ExitOnJobFailure().on_job_end(config=config, job_return=job_return)
        assert raised.value.code == 1
        assert raised.value.__cause__ is return_value
    else:
        ExitOnJobFailure().on_job_end(config=config, job_return=job_return)
