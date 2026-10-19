import json
import signal
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from submitit.core.job_environment import SignalHandler
from submitit.core.utils import DelayedSubmission, UncompletedJobError

from alphanovo.utils.submitit import SlurmCommand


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
