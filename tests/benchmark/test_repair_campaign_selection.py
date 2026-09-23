import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from experiments.benchmark import repair_campaign as campaign
from experiments.benchmark.artifacts import file_identity

runner = CliRunner()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


@pytest.fixture
def planned(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "123")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    plan = tmp_path / "campaign/waves/recovery/plan.json"
    root = plan.parents[2]
    tasks = []
    for index in range(2):
        output = plan.parent / "predictions" / f"{index}.csv"
        tasks.append(
            {
                "index": index,
                "model": "Casanovo",
                "group": "benchmark",
                "unavailable": None,
                "environment": {"TMPDIR": str(plan.parent / "work" / str(index))},
                "unset_environment": [],
                "inputs": [],
                "checkpoints": [],
                "metadata": [],
                "native_evidence": {"config": {}},
                "output": str(output),
                "native_output": str(output),
                "command": [sys.executable, "-c", "raise SystemExit(7)"],
            }
        )
    _write(
        plan,
        {
            "campaign": str(root),
            "smoke": False,
            "ledger": str(root / "ledger.json"),
            "source": {"root": str(tmp_path), "revision": "fixture"},
            "tasks": tasks,
        },
    )
    selection = root / "selections/access recovery.json"
    _write(
        selection,
        {
            "schema_version": 2,
            "campaign": str(root),
            "plans": [file_identity(plan)],
            "selected_tasks": [{"plan": str(plan), "task_index": 1}],
        },
    )
    return plan, selection


def _bind(plan: Path, selection: Path | None, *, indices: list[int] | None = None) -> Path:
    ledger = Path(_read(plan)["ledger"])
    _write(
        ledger,
        {
            "schema_version": 1,
            "jobs": [
                {
                    "job_id": "123",
                    "plan": str(plan),
                    "plan_identity": file_identity(plan),
                    "indices": indices if indices is not None else [1],
                    "native_selection": file_identity(selection) if selection is not None else None,
                    "terminal": False,
                }
            ],
        },
    )
    return ledger


def _dispatch(plan: Path, selection: Path | None):
    args = ["dispatch", "--plan", str(plan), "--array-index", "0"]
    if selection is not None:
        args.extend(["--native-selection", str(selection)])
    return runner.invoke(campaign.app, args)


@pytest.mark.parametrize("operation", ["dispatch", "submit"])
def test_full_plan_requires_explicit_selection(planned, operation):
    plan, selection = planned
    _bind(plan, selection)
    fixed = plan.parents[2] / "native_selection.json"
    fixed.write_bytes(selection.read_bytes())
    args = [operation, "--plan", str(plan)]
    if operation == "dispatch":
        args.extend(["--array-index", "0"])
    result = runner.invoke(campaign.app, args)
    assert isinstance(result.exception, ValueError)
    assert "--native-selection" in str(result.exception)
    assert not (plan.parent / "task_status").exists()
    assert not (plan.parent / "array-1.sbatch").exists()


@pytest.mark.parametrize("fault", ["campaign", "plan", "task"])
def test_dispatch_rejects_selection_membership_mismatch(planned, fault):
    plan, selection = planned
    payload = _read(selection)
    if fault == "campaign":
        payload["campaign"] = str(plan.parent / "other-campaign")
    elif fault == "plan":
        payload["plans"] = []
    else:
        payload["selected_tasks"] = [{"plan": str(plan), "task_index": 0}]
    _write(selection, payload)
    _bind(plan, selection)
    result = _dispatch(plan, selection)
    assert isinstance(result.exception, ValueError)
    assert "membership" in str(result.exception)
    assert not (plan.parent / "task_status").exists()


@pytest.mark.parametrize("fault", ["missing-binding", "different-path"])
def test_dispatch_requires_exact_submission_selection_binding(planned, fault):
    plan, selection = planned
    ledger = _bind(plan, selection)
    if fault == "missing-binding":
        payload = _read(ledger)
        del payload["jobs"][0]["native_selection"]
        _write(ledger, payload)
    else:
        other = selection.with_name("other.json")
        other.write_bytes(selection.read_bytes())
        selection = other
    result = _dispatch(plan, selection)
    assert isinstance(result.exception, ValueError)
    assert "ledger binding" in str(result.exception)
    assert not (plan.parent / "task_status").exists()


def test_full_dispatch_records_successor_start_and_never_overwrites_failure(planned):
    plan, selection = planned
    _bind(plan, selection)
    fixed = plan.parents[2] / "native_selection.json"
    fixed.write_text("historical selection is not read or edited")
    result = _dispatch(plan, selection)
    assert isinstance(result.exception, subprocess.CalledProcessError)
    assert result.exception.returncode == 7
    started = plan.parent / "task_status/1.started.json"
    assert _read(started)["native_selection"] == file_identity(selection)
    assert _read(plan.parent / "task_status/1.json")["state"] == "unavailable"
    assert not Path(_read(plan)["tasks"][1]["output"]).exists()
    assert fixed.read_text() == "historical selection is not read or edited"
    original_start = started.read_bytes()
    result = _dispatch(plan, selection)
    assert isinstance(result.exception, FileExistsError)
    assert started.read_bytes() == original_start


@pytest.mark.parametrize("produces_output", [False, True])
def test_dispatch_requires_actual_output_for_success(planned, *, produces_output):
    plan, selection = planned
    payload = _read(plan)
    task = payload["tasks"][1]
    task["command"] = [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('prediction\\n')"
        if produces_output
        else "pass",
        task["output"],
    ]
    _write(plan, payload)
    _bind(plan, selection)

    result = _dispatch(plan, selection)

    outcome = _read(plan.parent / "task_status/1.json")
    if produces_output:
        assert result.exit_code == 0, result.output
        assert outcome["state"] == "completed"
        assert Path(task["output"]).read_text() == "prediction\n"
    else:
        assert isinstance(result.exception, FileNotFoundError)
        assert outcome["state"] == "unavailable"


@pytest.mark.parametrize("operation", ["dispatch", "submit"])
def test_smoke_rejects_native_selection(planned, operation):
    plan, selection = planned
    payload = _read(plan)
    payload["smoke"] = True
    _write(plan, payload)
    _bind(plan, None, indices=[0])
    args = [operation, "--plan", str(plan), "--native-selection", str(selection)]
    if operation == "dispatch":
        args.extend(["--array-index", "0"])
    result = runner.invoke(campaign.app, args)
    assert isinstance(result.exception, ValueError)
    assert "smoke" in str(result.exception)
    assert not (plan.parent / "task_status").exists()


@pytest.mark.parametrize("smoke", [False, True])
def test_submit_binds_selection_and_generated_command_dispatches_only_selected_tasks(planned, monkeypatch, smoke):
    plan, selection = planned
    if smoke:
        payload = _read(plan)
        payload["smoke"] = True
        _write(plan, payload)
        selection = None
    ledger = Path(_read(plan)["ledger"])

    def scheduler(argv, **kwargs):
        if argv[0] == "squeue":
            return ""
        assert argv[0] == "sbatch"
        row = _read(ledger)["jobs"][0]
        assert row["state"] == "submitting"
        assert row["native_selection"] == (file_identity(selection) if selection is not None else None)
        return "123"

    def release(argv, **kwargs):
        assert argv == ["scontrol", "release", "123"]
        assert _read(ledger)["jobs"][0]["job_id"] == "123"

    args = ["submit", "--plan", str(plan)]
    if selection is not None:
        args.extend(["--native-selection", str(selection)])
    with monkeypatch.context() as scheduler_patch:
        scheduler_patch.setattr(campaign, "_run", scheduler)
        scheduler_patch.setattr(campaign.subprocess, "run", release)
        result = runner.invoke(campaign.app, args)
    assert result.exit_code == 0, result.exception
    row = _read(ledger)["jobs"][0]
    assert row["indices"] == ([0, 1] if smoke else [1])
    index = row["indices"][0]
    script = (plan.parent / f"array-{index}.sbatch").read_text()
    launch = shlex.split(script.splitlines()[-1].replace("$SLURM_ARRAY_TASK_ID", "0"))
    result = runner.invoke(campaign.app, launch[launch.index("dispatch") :])
    assert isinstance(result.exception, subprocess.CalledProcessError)
    assert result.exception.returncode == 7
    started = _read(plan.parent / f"task_status/{index}.started.json")
    if smoke:
        assert "native_selection" not in started
    else:
        assert started["native_selection"] == file_identity(selection)
        assert not (plan.parent / "task_status/0.started.json").exists()
