import json
import shlex
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from submitit.core.job_environment import SignalHandler
from submitit.core.utils import DelayedSubmission, UncompletedJobError

from alphanovo.utils import submitit as shared_submitit
from alphanovo.utils.submitit import SlurmCommand, submitit_executor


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


@pytest.mark.parametrize(("array", "argument"), [(False, ""), (True, "literal argument with spaces and $(text)")])
def test_literal_command_runs_in_selected_source_with_explicit_task_mapping(tmp_path, monkeypatch, array, argument):
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/wrong/environment")
    index = 3 if array else 0
    if array:
        monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "123")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    else:
        monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    code = "import json,os,sys; from pathlib import Path; Path('result.json').write_text(json.dumps({'cwd':os.getcwd(),'environment':dict(os.environ),'argument':sys.argv[1]}))"

    SlurmCommand([sys.executable, "-c", code, argument], tmp_path, index)()

    result = json.loads((tmp_path / "result.json").read_text())
    assert result["cwd"] == str(tmp_path)
    assert result["environment"]["SLURM_ARRAY_JOB_ID"] == ("123" if array else "456")
    assert result["environment"]["SLURM_ARRAY_TASK_ID"] == str(index)
    assert result["environment"]["PYTHONPATH"] == str(tmp_path)
    assert "UV_PROJECT_ENVIRONMENT" not in result["environment"]
    assert result["argument"] == argument


def test_wrong_array_index_never_runs_command(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "5")
    with pytest.raises(ValueError, match="index"):
        SlurmCommand([sys.executable, "-c", "raise RuntimeError('must not execute')"], tmp_path, 0)()


@pytest.mark.parametrize("timed_out", [False, True])
def test_submitit_preemption_and_timeout_never_requeue(tmp_path, monkeypatch, timed_out):
    command = SlurmCommand([sys.executable, "-c", "pass"], tmp_path, 0)
    delayed = DelayedSubmission(command)
    delayed.set_timeout(60, 0)
    environment = SimpleNamespace(global_rank=0, _requeue=Mock())
    handler = SignalHandler(environment, SimpleNamespace(submitted_pickle=tmp_path / "job.pkl"), delayed)
    monkeypatch.setattr(handler, "has_timed_out", lambda: timed_out)

    with pytest.raises(UncompletedJobError, match="not requeued"):
        handler.checkpoint_and_try_requeue(signal.SIGUSR2)

    environment._requeue.assert_not_called()
    assert not (tmp_path / "job.pkl").exists()
