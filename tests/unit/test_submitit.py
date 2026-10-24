import shlex
from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from alphanovo.utils import submitit as shared_submitit
from alphanovo.utils.submitit import submitit_executor


@pytest.fixture
def launcher(tmp_path):
    return OmegaConf.create(
        {
            "submitit_folder": str(tmp_path / "%j"),
            "max_num_timeout": 0,
            "timeout_min": 30,
            "partition": "example-cpu",
            "cpus_per_task": 4,
            "gpus_per_node": None,
        }
    )


def test_executor_preserves_runtime_and_explicit_dependency_condition(launcher, monkeypatch):
    executor = Mock()
    constructor = Mock(return_value=executor)
    monkeypatch.setattr(shared_submitit.submitit, "AutoExecutor", constructor)

    interpreter = Path("/runtime with spaces/bin/python")

    assert submitit_executor(launcher, ("123", "456_2"), python=interpreter, dependency_type="afterany") is executor

    constructor.assert_called_once_with(
        cluster="slurm",
        folder=launcher.submitit_folder,
        slurm_max_num_timeout=0,
        slurm_python=shlex.quote(str(interpreter)),
    )
    executor.update_parameters.assert_called_once_with(
        timeout_min=30,
        cpus_per_task=4,
        slurm_partition="example-cpu",
        slurm_dependency="afterany:123:456_2",
    )


@pytest.mark.parametrize("dependency", ["", "123:456", "123; exit", "12_"])
def test_invalid_dependencies_fail_before_executor_creation(launcher, monkeypatch, dependency):
    constructor = Mock()
    monkeypatch.setattr(shared_submitit.submitit, "AutoExecutor", constructor)

    with pytest.raises(ValueError, match="Slurm job IDs"):
        submitit_executor(launcher, (dependency,))

    constructor.assert_not_called()


def test_invalid_dependency_condition_is_rejected(launcher):
    with pytest.raises(ValueError, match="dependency_type"):
        submitit_executor(launcher, dependency_type="afterfail")
