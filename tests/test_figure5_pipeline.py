import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from submitit import Job, SlurmExecutor
from submitit.core import utils as submitit_utils
from submitit.core.job_environment import SignalHandler
from submitit.core.utils import DelayedSubmission, JobPaths, UncompletedJobError
from submitit.slurm import slurm as submitit_slurm

from experiments.metaproteomics_explorations import figure5_pipeline as pipeline


def _fixture_source(manifest: Path, modules: dict[str, str]) -> Path:
    source = manifest.parent / "source"
    source.mkdir(parents=True)
    repository = Path(pipeline.__file__).resolve().parents[2]
    files = []
    for name in {name.split(".")[0] for name in modules} - {"experiments"}:
        relative = f"{name}/__init__.py"
        path = source / relative
        path.parent.mkdir(parents=True)
        path.write_text("")
        files.append({"relative": relative, "snapshot": pipeline._identity(path)})
    for name in ("figure5_pipeline.py", "artifact_paths.py", "file_relations.py"):
        relative = f"experiments/metaproteomics_explorations/{name}"
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / relative, path)
        files.append({"relative": relative, "snapshot": pipeline._identity(path)})
    for name, text in modules.items():
        relative = name.replace(".", "/") + ".py"
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        files.append({"relative": relative, "snapshot": pipeline._identity(path)})
    (source / ".venv").symlink_to(Path(sys.executable).parents[1], target_is_directory=True)
    manifest.write_text(json.dumps({"status": "complete", "source": str(source), "files": files}))
    return source


_FIXTURE_CLI = "import typer\napp = typer.Typer()\n@app.callback()\ndef run():\n    pass\n"


@pytest.fixture
def stage_plan(tmp_path: Path) -> Path:
    manifest = tmp_path / "SOURCE.json"
    _fixture_source(manifest, dict.fromkeys(("example.reducer", "example.reporter", "example.renderer"), _FIXTURE_CLI))
    resource = pipeline.Resources(4, 32, 2)
    stages = [
        pipeline.Stage("reduce", ("-m", "example.reducer"), ("report", "pool"), resource, ("result.json",)),
        pipeline.Stage("report", ("-m", "example.reporter"), ("completed",), resource, ("report.json",)),
    ]
    path = tmp_path / "PLAN.json"
    path.write_text(
        json.dumps(
            {
                "source_manifest": pipeline._identity(manifest),
                "placement": asdict(pipeline.Placement(pipeline.PARTITION, ())),
                "logs": str(tmp_path / "logs"),
                "external_dependencies": {"completed": None, "pool": "6032044"},
                "stages": [asdict(stage) for stage in stages],
            }
        )
    )
    return path


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    commands = []
    allocations = {}

    class FakeSlurmExecutor(SlurmExecutor):
        @classmethod
        def affinity(cls) -> int:
            return 2

        def _submit_command(self, command: str) -> Job:
            number = 1 + sum(row[0] == "submitit" for row in commands)
            job = self.job_class(folder=self.folder, job_id=f"700000{number}", tasks=[0])
            job.paths.folder.mkdir(parents=True, exist_ok=True)
            job.paths.submission_file.write_text(self._make_submission_file_text(command, str(number)))
            allocations[f"700000{number}"] = dict(self.parameters)
            invocation = ["submitit"]
            if "dependency" in self.parameters:
                invocation.append(f"--dependency={self.parameters['dependency']}")
            commands.append([*invocation, str(job.paths.submission_file)])
            return job

    def execute(argv, **kwargs):
        commands.append(argv)
        assert argv[:3] == ["scontrol", "show", "job"]
        base, _, task = argv[3].partition("_")
        parameters = allocations[base]
        cpus = parameters["cpus_per_task"]
        hours, minutes = divmod(parameters["time"], 60)
        suffix = ""
        if "map_count" in parameters:
            assert kwargs["env"]["SLURM_BITSTR_LEN"] == "0"
            selection = task or f"0-{parameters['map_count'] - 1}"
            suffix = f" ArrayJobId={base} ArrayTaskId={selection}%{parameters['array_parallelism']}"
        return subprocess.CompletedProcess(
            argv,
            0,
            f"Partition=p.hpcl94c Account=b_borgwardt NumNodes=1 NumCPUs={2 * cpus} CPUs/Task={cpus} "
            f"MinMemoryNode={parameters['mem']} TimeLimit={hours:02}:{minutes:02}:00 "
            f"ReqTRES=cpu={2 * cpus},mem={parameters['mem']},node=1 ReqNodeList=(null){suffix}",
            "",
        )

    monkeypatch.setattr(pipeline.submitit, "SlurmExecutor", FakeSlurmExecutor)
    monkeypatch.setattr(submitit_slurm, "SlurmExecutor", FakeSlurmExecutor)

    def reject_scheduler(*args, **kwargs):
        pytest.fail("Real scheduler commands are forbidden in this test")

    monkeypatch.setattr(submitit_utils.CommandFunction, "__call__", reject_scheduler)
    monkeypatch.setattr(pipeline, "_execute", execute)
    return commands


def test_submission_orders_dependencies_and_omits_expired_completed_jobs(stage_plan: Path, scheduler) -> None:
    receipt = pipeline.submit_plan(stage_plan)
    submissions = [command for command in scheduler if command[0] == "submitit"]
    assert receipt["status"] == "submitted"
    assert list(receipt["jobs"]) == ["report", "reduce"]
    assert not any(argument.startswith("--dependency") for argument in submissions[0])
    assert "--dependency=afterok:6032044:7000001" in submissions[1]
    assert receipt["jobs"]["reduce"]["effective_allocation"]["fields"]["TimeLimit"] == "02:00:00"
    pipeline.submit_plan(stage_plan)
    assert sum(command[0] == "submitit" for command in scheduler) == 2


def test_submitit_payload_binds_the_exact_frozen_stage_and_package_overlay(stage_plan: Path, scheduler) -> None:
    plan = json.loads(stage_plan.read_text())
    plan["stages"][1]["packages"] = ["pypdf==6.19.0"]
    stage_plan.write_text(json.dumps(plan))
    receipt = pipeline.submit_plan(stage_plan)
    submitted = receipt["jobs"]["report"]
    payload = DelayedSubmission.load(Path(submitted["submitted_pickle"]["path"]))
    assert isinstance(payload.function, pipeline.StageCommand)
    assert payload.function.source == stage_plan.parent / "source"
    assert payload.function.command == (
        "uv",
        "run",
        "--no-sync",
        "--with",
        "pypdf==6.19.0",
        "python",
        "-m",
        "experiments.metaproteomics_explorations.figure5_pipeline",
        "run-stage",
        "--plan",
        str(stage_plan),
        "--stage",
        "report",
    )
    assert list(payload.function.command) == submitted["command"]
    assert payload._timeout_min == 120
    assert payload._timeout_countdown == 0
    pipeline._validate_identity(submitted["script"])
    pipeline._validate_identity(submitted["submitted_pickle"])


@pytest.fixture
def assessment_plan(tmp_path: Path) -> Path:
    manifest = tmp_path / "SOURCE.json"
    module = "experiments.metaproteomics_explorations.figure5_assessments"
    _fixture_source(manifest, {module: _FIXTURE_CLI, "example.reducer": _FIXTURE_CLI})
    resource = pipeline.Resources(4, 32, 2)

    def stage(name: str, batch: int, needs: tuple[str, ...]) -> pipeline.Stage:
        return pipeline.Stage(
            name,
            (
                "-m",
                module,
                "execute",
                "--plan",
                str(tmp_path / "ASSESSMENTS.json"),
                "--batch",
                str(batch),
                "--scratch",
                "{scratch}",
            ),
            needs,
            resource,
            (str(tmp_path / f"{name}.json"),),
        )

    profile = "reinjection-assess-batch-profile"
    stages = [stage(profile, 0, ("completed",))]
    stages.extend(stage(f"reinjection-assess-batch-{index:04}", index, (profile, "pool")) for index in range(1, 4))
    names = tuple(row.name for row in stages[1:])
    stages.append(pipeline.Stage("merge", ("-m", "example.reducer"), names, resource, ("merged.json",)))
    path = tmp_path / "PLAN.json"
    path.write_text(
        json.dumps(
            {
                "run_root": str(tmp_path / "run"),
                "source_manifest": pipeline._identity(manifest),
                "placement": asdict(pipeline.Placement(pipeline.PARTITION, ())),
                "logs": str(tmp_path / "logs"),
                "external_dependencies": {"completed": None, "pool": "6032044"},
                "external_certificates": {
                    "completed": str(tmp_path / "completed.json"),
                    "pool": str(tmp_path / "pool.json"),
                },
                "stages": [asdict(row) for row in stages],
            }
        )
    )
    return path


@pytest.mark.parametrize("cap", [None, 2, 8])
def test_native_assessment_array_serialization_dependencies_and_log_paths(assessment_plan, scheduler, cap):
    plan = json.loads(assessment_plan.read_text())
    if cap is not None:
        plan["array_parallelism"] = cap
        assessment_plan.write_text(json.dumps(plan))
    receipt = pipeline.submit_plan(assessment_plan)
    jobs = receipt["jobs"]
    names = [f"reinjection-assess-batch-{index:04}" for index in range(1, 4)]
    expected_cap = min(cap or 3, 3)
    assert len([command for command in scheduler if command[0] == "submitit"]) == 3
    assert jobs["reinjection-assess-batch-profile"]["job_id"] == "7000001"
    assert jobs["merge"]["dependencies"] == ["7000002_0", "7000002_1", "7000002_2"]
    array = receipt["arrays"][names[0]]
    assert array["stages"] == names
    assert array["parallelism"] == expected_cap
    assert array["effective_array"]["task_indexes"] == [0, 1, 2]
    script_paths = {jobs[name]["script"]["path"] for name in names}
    assert len(script_paths) == 1
    script = Path(script_paths.pop()).read_text()
    assert f"#SBATCH --array=0-2%{expected_cap}" in script
    assert "#SBATCH --dependency=afterok:6032044:7000001" in script
    assert "#SBATCH --no-requeue" in script
    assert "%A_%a_0_log.out" in script
    assert "#SBATCH --array" not in Path(jobs["reinjection-assess-batch-profile"]["script"]["path"]).read_text()
    for index, name in enumerate(names):
        submitted = jobs[name]
        assert submitted["job_id"] == f"7000002_{index}"
        assert submitted["dependencies"] == ["6032044", "7000001"]
        payload = DelayedSubmission.load(Path(submitted["submitted_pickle"]["path"]))
        assert isinstance(payload.function, pipeline.ArrayStageRunner)
        assert len(payload.args) == 1
        assert isinstance(payload.args[0], pipeline.StageCommand)
        assert list(payload.args[0].command) == submitted["command"]
        assert payload.args[0].source == assessment_plan.parent / "source"
        assert payload._timeout_countdown == 0
        assert payload._timeout_min == 120
        paths = JobPaths(assessment_plan.parent / "logs" / names[0] / "%A", submitted["job_id"])
        assert paths.submission_file == Path(submitted["script"]["path"])
        assert paths.submitted_pickle == Path(submitted["submitted_pickle"]["path"])
        assert paths.stdout.name == f"7000002_{index}_0_log.out"
    pipeline.submit_plan(assessment_plan)
    assert len([command for command in scheduler if command[0] == "submitit"]) == 3


def test_all_array_tasks_are_durably_bound_before_any_allocation_read_and_resume(
    assessment_plan, scheduler, monkeypatch
):
    execute = pipeline._execute
    reads = []

    def first_failure(argv, **kwargs):
        if argv[3].startswith("7000002"):
            receipt = json.loads((assessment_plan.parent / "SUBMITTED.json").read_text())
            group = receipt["arrays"]["reinjection-assess-batch-0001"]
            assert group["job_ids"] == ["7000002_0", "7000002_1", "7000002_2"]
            for task in group["returned_tasks"]:
                pipeline._validate_identity(task["script"])
                pipeline._validate_identity(task["submitted_pickle"])
            for name in group["stages"]:
                for label in ("script", "submitted_pickle"):
                    pipeline._validate_identity(receipt["jobs"][name][label])
            reads.append(argv[3])
            if len(reads) == 1:
                raise RuntimeError("Temporary array readback failure")
        return execute(argv, **kwargs)

    monkeypatch.setattr(pipeline, "_execute", first_failure)
    with pytest.raises(RuntimeError, match="Temporary array readback"):
        pipeline.submit_plan(assessment_plan)
    partial = json.loads((assessment_plan.parent / "SUBMITTED.json").read_text())
    assert partial["status"] == "partial"
    assert len(partial["jobs"]) == 4
    complete = pipeline.submit_plan(assessment_plan)
    assert complete["status"] == "submitted"
    assert reads == ["7000002", "7000002", "7000002_0", "7000002_1", "7000002_2"]
    assert len([command for command in scheduler if command[0] == "submitit"]) == 3


@pytest.mark.parametrize("change", ["base", "missing", "extra", "throttle", "task"])
def test_array_effective_task_set_concurrency_and_member_identity_are_enforced(
    assessment_plan, scheduler, monkeypatch, change
):
    execute = pipeline._execute

    def changed(argv, **kwargs):
        result = execute(argv, **kwargs)
        if argv[3] == "7000002":
            if change == "base":
                result.stdout = result.stdout.replace("ArrayJobId=7000002", "ArrayJobId=7000009")
            elif change == "missing":
                result.stdout = result.stdout.replace("ArrayTaskId=0-2", "ArrayTaskId=0-1")
            elif change == "extra":
                result.stdout = result.stdout.replace("ArrayTaskId=0-2", "ArrayTaskId=0-3")
            elif change == "throttle":
                result.stdout = result.stdout.replace("%3", "%2")
        elif argv[3] == "7000002_0" and change == "task":
            result.stdout = result.stdout.replace("ArrayTaskId=0%3", "ArrayTaskId=1%3")
        return result

    monkeypatch.setattr(pipeline, "_execute", changed)
    with pytest.raises(ValueError, match=r"Effective.*array|Effective allocation belongs"):
        pipeline.submit_plan(assessment_plan)
    assert len([command for command in scheduler if command[0] == "submitit"]) == 2
    monkeypatch.setattr(pipeline, "_execute", execute)
    assert pipeline.submit_plan(assessment_plan)["status"] == "submitted"
    assert len([command for command in scheduler if command[0] == "submitit"]) == 3


@pytest.mark.parametrize("offset", [-1, 1])
def test_partial_or_extra_native_returned_tasks_are_journaled_and_never_resubmitted(
    assessment_plan, scheduler, monkeypatch, offset
):
    native = pipeline.submitit.SlurmExecutor.map_array

    def malformed(executor, function, commands):
        inputs = commands if offset < 0 else [*commands, commands[-1]]
        returned = native(executor, function, inputs)
        return returned[:-1] if offset < 0 else returned

    monkeypatch.setattr(pipeline.submitit.SlurmExecutor, "map_array", malformed)
    with pytest.raises(ValueError, match="different number of tasks"):
        pipeline.submit_plan(assessment_plan)
    receipt = json.loads((assessment_plan.parent / "SUBMITTED.json").read_text())
    group = receipt["arrays"]["reinjection-assess-batch-0001"]
    assert len(group["returned_tasks"]) == 3 + offset
    for task in group["returned_tasks"]:
        pipeline._validate_identity(task["script"])
        pipeline._validate_identity(task["submitted_pickle"])
    with pytest.raises(ValueError, match=r"partially journaled|incomplete or different task set"):
        pipeline.submit_plan(assessment_plan)
    assert len([command for command in scheduler if command[0] == "submitit"]) == 2
    assert [command[3] for command in scheduler if command[0] == "scontrol"] == ["7000001"]


@pytest.mark.parametrize("artifact", ["script", "submitted_pickle"])
def test_array_resume_rejects_changed_payload_without_resubmitting_siblings(assessment_plan, scheduler, artifact):
    receipt = pipeline.submit_plan(assessment_plan)
    Path(receipt["jobs"]["reinjection-assess-batch-0002"][artifact]["path"]).write_text("changed task")
    with pytest.raises(ValueError, match="Bound pipeline input changed"):
        pipeline.submit_plan(assessment_plan)
    assert len([command for command in scheduler if command[0] == "submitit"]) == 3


@pytest.mark.parametrize("change", ["resources", "needs", "packages", "native_plan", "profile", "module"])
def test_only_compatible_nonprofile_assessment_siblings_share_an_array(assessment_plan, scheduler, change):
    plan = json.loads(assessment_plan.read_text())
    row = plan["stages"][2]
    if change == "resources":
        row["resources"]["memory_gb"] = 16
    elif change == "needs":
        row["needs"].remove("pool")
    elif change == "packages":
        row["packages"] = ["pypdf==6.19.0"]
    elif change == "native_plan":
        row["argv"][row["argv"].index("--plan") + 1] += "-other"
    elif change == "profile":
        old = row["name"]
        row["name"] += "-profile"
        plan["stages"][-1]["needs"] = [row["name"] if value == old else value for value in plan["stages"][-1]["needs"]]
    else:
        row["argv"] = ["-m", "example.reducer"]
    assessment_plan.write_text(json.dumps(plan))
    receipt = pipeline.submit_plan(assessment_plan)
    assert len([command for command in scheduler if command[0] == "submitit"]) == 4
    group = receipt["arrays"]["reinjection-assess-batch-0001"]
    assert group["stages"] == ["reinjection-assess-batch-0001", "reinjection-assess-batch-0003"]
    assert "array_group" not in receipt["jobs"][row["name"]]


@pytest.mark.parametrize("cap", [0, -1, True, "3", 1.5])
def test_invalid_array_parallelism_fails_before_any_submission(assessment_plan, scheduler, cap):
    plan = json.loads(assessment_plan.read_text())
    plan["array_parallelism"] = cap
    assessment_plan.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="array_parallelism"):
        pipeline.submit_plan(assessment_plan)
    assert not scheduler


def test_scalar_or_array_payload_cannot_be_submitted_from_another_pipeline_version(stage_plan, scheduler):
    manifest = stage_plan.parent / "SOURCE.json"
    value = json.loads(manifest.read_text())
    row = next(row for row in value["files"] if row["relative"].endswith("figure5_pipeline.py"))
    source = Path(row["snapshot"]["path"])
    source.write_text(source.read_text() + "\nold_serialization = True\n")
    row["snapshot"] = pipeline._identity(source)
    manifest.write_text(json.dumps(value))
    plan = json.loads(stage_plan.read_text())
    plan["source_manifest"] = pipeline._identity(manifest)
    stage_plan.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="callable must match its frozen pipeline"):
        pipeline.submit_plan(stage_plan)
    assert not scheduler


def test_array_pickle_loads_the_callable_from_the_frozen_source(assessment_plan, scheduler):
    receipt = pipeline.submit_plan(assessment_plan)
    selected = receipt["jobs"]["reinjection-assess-batch-0002"]
    source = assessment_plan.parent / "source"
    script = """
import json
import sys
from pathlib import Path
from unittest.mock import patch

from submitit.core.utils import DelayedSubmission

from experiments.metaproteomics_explorations import figure5_pipeline as pipeline

payload = DelayedSubmission.load(Path(sys.argv[1]))
source = Path(sys.argv[2])
assert Path(pipeline.__file__).resolve().is_relative_to(source)
assert isinstance(payload.function, pipeline.ArrayStageRunner)
assert isinstance(payload.args[0], pipeline.StageCommand)
def run(argv, **kwargs):
    assert kwargs["check"] is True
    assert kwargs["cwd"] == source
    assert kwargs["env"]["PYTHONPATH"] == str(source)
    assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    assert argv[1:] == list(payload.args[0].command[1:])
with patch.object(pipeline.subprocess, "run", run), patch.object(pipeline.shutil, "which", return_value="/trusted/uv"):
    payload.function(*payload.args)
print(json.dumps({"pipeline": pipeline.__file__, "command": list(payload.args[0].command)}))
"""
    result = subprocess.run(  # noqa: S603 -- frozen fixture interpreter and execution double
        [
            str(source / ".venv/bin/python"),
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, sys.argv.pop(1));" + script,
            str(source),
            selected["submitted_pickle"]["path"],
            str(source),
        ],
        cwd=source,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    value = json.loads(result.stdout)
    assert Path(value["pipeline"]).resolve() == source / "experiments/metaproteomics_explorations/figure5_pipeline.py"
    assert value["command"] == selected["command"]


@pytest.mark.parametrize("timed_out", [False, True])
def test_native_array_task_preemption_and_timeout_never_requeue(tmp_path, monkeypatch, *, timed_out):
    command = pipeline.StageCommand(("uv", "run", "--no-sync", "python"), tmp_path / "source")
    delayed = DelayedSubmission(pipeline.ArrayStageRunner(), command)
    delayed.set_timeout(120, 0)

    def requeue(countdown):
        pytest.fail(f"Unexpected automatic array requeue: {countdown}")

    handler = SignalHandler(
        SimpleNamespace(global_rank=0, _requeue=requeue),
        JobPaths(tmp_path / "logs" / "%A", "7000002_1"),
        delayed,
    )
    monkeypatch.setattr(handler, "has_timed_out", lambda: timed_out)
    with pytest.raises(UncompletedJobError, match="Job not requeued"):
        handler.checkpoint_and_try_requeue(signal.SIGUSR2)
    assert not handler._job_paths.submitted_pickle.exists()


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"SLURM_JOB_ID": "7000001"}, "7000001"),
        ({"SLURM_JOB_ID": "7000013", "SLURM_ARRAY_JOB_ID": "7000002", "SLURM_ARRAY_TASK_ID": "1"}, "7000002_1"),
        ({"SLURM_JOB_ID": "7000002", "SLURM_ARRAY_JOB_ID": "7000002", "SLURM_ARRAY_TASK_ID": "0"}, "7000002_0"),
        ({"SLURM_JOB_ID": "7000013", "SLURM_ARRAY_JOB_ID": "7000002"}, None),
        ({"SLURM_JOB_ID": "7000013", "SLURM_ARRAY_TASK_ID": "1"}, None),
        ({"SLURM_JOB_ID": "7000013", "SLURM_ARRAY_JOB_ID": "7000002", "SLURM_ARRAY_TASK_ID": "01"}, None),
        ({"SLURM_JOB_ID": "7000002_1", "SLURM_ARRAY_JOB_ID": "7000002", "SLURM_ARRAY_TASK_ID": "1"}, None),
    ],
)
def test_slurm_environment_retains_numeric_allocation_and_normalizes_array_task(monkeypatch, environment, expected):
    for name in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    if expected is None:
        with pytest.raises(ValueError, match=r"Incomplete SLURM|numeric Submitit|base_task"):
            pipeline._allocation_job_id()
    else:
        assert pipeline._allocation_job_id() == expected


def test_run_stage_array_environment_certifies_its_exact_logical_task(assessment_plan, scheduler):
    receipt = pipeline.submit_plan(assessment_plan)
    name = "reinjection-assess-batch-0002"
    profile = assessment_plan.parent / "stages/reinjection-assess-batch-profile/COMPLETE.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({"status": "complete", "outputs": []}))
    (assessment_plan.parent / "pool.json").write_text(json.dumps({"status": "complete", "outputs": []}))
    source = assessment_plan.parent / "source"
    script = """
import json
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.metaproteomics_explorations import figure5_pipeline as pipeline

plan, stage = Path(sys.argv[1]), sys.argv[2]
row = next(row for row in json.loads(plan.read_text())["stages"] if row["name"] == stage)
def producer(argv, **kwargs):
    assert argv[1:4] == row["argv"][:3]
    assert kwargs["capture"] is False
    assert kwargs["cwd"] == Path.cwd()
    scratch = Path(argv[argv.index("--scratch") + 1])
    assert scratch.is_dir() and scratch.stat().st_mode & 0o777 == 0o700
    assert not scratch.is_relative_to(pipeline.SHARED_ROOT.resolve())
    Path(row["certificates"][0]).write_text(json.dumps({"status": "complete"}))
with patch.object(pipeline, "_execute", producer):
    pipeline.run_stage(plan, stage)
"""
    environment = os.environ | {
        "PYTHONPATH": str(source),
        "PYTHONDONTWRITEBYTECODE": "1",
        "SLURM_JOB_ID": "7000013",
        "SLURM_ARRAY_JOB_ID": "7000002",
        "SLURM_ARRAY_TASK_ID": "1",
    }
    result = subprocess.run(  # noqa: S603 -- frozen fixture interpreter and isolated producer double
        [str(source / ".venv/bin/python"), "-c", script, str(assessment_plan), name],
        cwd=source,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    certificate = assessment_plan.parent / "stages" / name / "COMPLETE.json"
    value = json.loads(certificate.read_text())
    assert value["slurm_job_id"] == receipt["jobs"][name]["job_id"] == "7000002_1"
    assert value["slurm_raw_job_id"] == "7000013"
    assert not Path(value["scratch_root"]).exists(), "stage scratch must be cleaned after the producer finishes"
    assert value["plan"] == pipeline._identity(assessment_plan)
    assert value["source_manifest"] == json.loads(assessment_plan.read_text())["source_manifest"]
    assert value["outputs"] == [pipeline._identity(assessment_plan.parent / f"{name}.json")]
    assert value["prerequisites"] == [
        pipeline._identity(profile),
        pipeline._identity(assessment_plan.parent / "pool.json"),
    ]


@pytest.mark.parametrize("job_id", ["7000002", "7000002_01", "7000002_-1", "0_1", "7000002_1.batch"])
def test_array_job_ids_require_a_deliberate_base_and_decimal_task_index(job_id):
    with pytest.raises(ValueError, match="base_task"):
        pipeline._array_task_id(job_id)


def test_effective_array_accepts_expanded_rows_with_one_reported_throttle(monkeypatch):
    array = {"base_job_id": "7000002", "stages": ["a", "b", "c"], "parallelism": 2}

    def expanded(argv, **kwargs):
        assert argv == ["scontrol", "show", "job", "7000002", "-o"]
        assert kwargs["env"]["SLURM_BITSTR_LEN"] == "0"
        return subprocess.CompletedProcess(
            argv,
            0,
            "ArrayJobId=7000002 ArrayTaskId=0 ArrayTaskThrottle=2\n"
            "ArrayJobId=7000002 ArrayTaskId=1\n"
            "ArrayJobId=7000002 ArrayTaskId=2",
            "",
        )

    monkeypatch.setattr(pipeline, "_execute", expanded)
    assert pipeline._verify_array(array)["task_indexes"] == [0, 1, 2]


def test_startup_waits_for_own_array_proofs_and_allocation_after_native_pickle_is_present(
    assessment_plan, scheduler, monkeypatch
):
    receipt = pipeline.submit_plan(assessment_plan)
    stage = "reinjection-assess-batch-0001"
    journal = assessment_plan.parent / "SUBMITTED.json"
    row = receipt["jobs"][stage]
    raw = json.loads(json.dumps(receipt))
    raw["status"] = "submitting"
    for label in ("script", "submitted_pickle", "effective_allocation"):
        del raw["jobs"][stage][label]
    del raw["arrays"][stage]["effective_array"]
    journal.unlink()
    assert Path(row["submitted_pickle"]["path"]).exists()
    monkeypatch.setenv("SLURM_JOB_ID", "7000013")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "7000002")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    sleeps = []

    def publish(delay):
        sleeps.append(delay)
        if len(sleeps) == 2:
            raw["jobs"][stage].update({label: row[label] for label in ("script", "submitted_pickle")})
        elif len(sleeps) == 3:
            raw["jobs"][stage]["effective_allocation"] = row["effective_allocation"]
            raw["arrays"][stage]["effective_array"] = receipt["arrays"][stage]["effective_array"]
        pipeline._replace(journal, raw)

    monkeypatch.setattr(pipeline.time, "sleep", publish)
    reads_before = len(scheduler)
    ready = pipeline._stage_submission(assessment_plan, stage)
    assert ready["status"] == "submitting"
    assert ready["jobs"][stage] == row
    assert sleeps == [0.25, 0.25, 0.25]
    assert len(scheduler) == reads_before


def test_startup_accepts_own_valid_proofs_when_a_different_stage_left_a_partial_journal(
    assessment_plan, scheduler, monkeypatch
):
    receipt = pipeline.submit_plan(assessment_plan)
    stage = "reinjection-assess-batch-0001"
    receipt["status"] = "partial"
    receipt["error"] = "Another stage allocation could not be verified"
    receipt["jobs"]["merge"].pop("effective_allocation")
    pipeline._replace(assessment_plan.parent / "SUBMITTED.json", receipt)
    monkeypatch.setenv("SLURM_JOB_ID", "7000013")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "7000002")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")

    def unexpected(delay):
        pytest.fail("A durable valid task must not wait for an unrelated stage")

    monkeypatch.setattr(pipeline.time, "sleep", unexpected)
    assert pipeline._stage_submission(assessment_plan, stage)["jobs"][stage] == receipt["jobs"][stage]


@pytest.mark.parametrize("failure", ["foreign_plan", "foreign_task", "partial", "incomplete", "allocation", "mutated"])
def test_startup_rejects_foreign_terminal_or_mutated_task_without_waiting(
    assessment_plan, scheduler, monkeypatch, failure
):
    receipt = pipeline.submit_plan(assessment_plan)
    stage = "reinjection-assess-batch-0001"
    if failure == "foreign_plan":
        receipt["plan"]["sha256"] = "foreign"
    elif failure == "foreign_task":
        receipt["jobs"][stage]["job_id"] = "7000002_1"
    elif failure == "allocation":
        receipt["jobs"][stage]["effective_allocation"]["job_id"] = "7000002_1"
    elif failure == "mutated":
        Path(receipt["jobs"][stage]["submitted_pickle"]["path"]).write_text("changed payload")
    else:
        receipt["status"] = "partial" if failure == "partial" else "submitted"
        receipt["jobs"][stage].pop("script")
    pipeline._replace(assessment_plan.parent / "SUBMITTED.json", receipt)
    monkeypatch.setenv("SLURM_JOB_ID", "7000013")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "7000002")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")

    def unexpected(delay):
        pytest.fail("A mismatched or terminal incomplete receipt must fail immediately")

    monkeypatch.setattr(pipeline.time, "sleep", unexpected)
    with pytest.raises(ValueError):
        pipeline._stage_submission(assessment_plan, stage)


def test_missing_startup_journal_has_a_bounded_wait(tmp_path, monkeypatch):
    plan = tmp_path / "PLAN.json"
    plan.write_text("{}")
    clock = iter([0, 0, 0.5, 1])
    sleeps = []
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(pipeline.time, "sleep", sleeps.append)
    with pytest.raises(TimeoutError, match="journal did not become ready"):
        pipeline._stage_submission(plan, "assessment", timeout_seconds=1)
    assert sleeps == [0.25, 0.25]
    assert not (tmp_path / "SUBMITTED.json").exists()


def test_array_identity_failure_is_journaled_and_recovers_without_repeated_submission(
    assessment_plan, scheduler, monkeypatch
):
    identity = pipeline._identity

    def interrupted(path):
        if path.name == "7000002_1_submitted.pkl":
            raise OSError("Interrupted artifact proof")
        return identity(path)

    monkeypatch.setattr(pipeline, "_identity", interrupted)
    with pytest.raises(OSError, match="Interrupted artifact proof"):
        pipeline.submit_plan(assessment_plan)
    receipt = json.loads((assessment_plan.parent / "SUBMITTED.json").read_text())
    group = receipt["arrays"]["reinjection-assess-batch-0001"]
    assert group["job_ids"] == ["7000002_0", "7000002_1", "7000002_2"]
    assert all(task["script_path"] and task["submitted_pickle_path"] for task in group["returned_tasks"])
    assert [command[3] for command in scheduler if command[0] == "scontrol"] == ["7000001"]
    monkeypatch.setattr(pipeline, "_identity", identity)
    complete = pipeline.submit_plan(assessment_plan)
    assert complete["status"] == "submitted"
    assert len([command for command in scheduler if command[0] == "submitit"]) == 3


def test_array_readback_disables_mask_truncation_without_mutating_process_environment(
    assessment_plan, scheduler, monkeypatch
):
    monkeypatch.setenv("SLURM_BITSTR_LEN", "8")
    receipt = pipeline.submit_plan(assessment_plan)
    assert receipt["arrays"]["reinjection-assess-batch-0001"]["effective_array"]["task_indexes"] == [0, 1, 2]
    assert os.environ["SLURM_BITSTR_LEN"] == "8"


def test_stage_command_streams_in_the_frozen_environment_and_propagates_failure(tmp_path: Path, monkeypatch):
    source = tmp_path / "source"
    command = pipeline.StageCommand(("uv", "run", "--no-sync", "python", "-m", "example.reporter"), source)
    monkeypatch.setenv("PYTHONPATH", "mutable-checkout")
    monkeypatch.setenv("FIGURE5_SOURCE_ASSETS", "mutable-assets")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "0")
    monkeypatch.setenv("SLURM_CPU_BIND", "cores")
    monkeypatch.setenv("FIGURE5_TEST_INHERITED", "present")
    monkeypatch.setattr(pipeline.shutil, "which", lambda executable: "/trusted/bin/uv")

    def run(argv, **kwargs):
        assert argv == ["/trusted/bin/uv", *command.command[1:]]
        assert kwargs["check"] is True
        assert kwargs["cwd"] == source
        assert "capture_output" not in kwargs
        assert "stdout" not in kwargs
        assert "stderr" not in kwargs
        environment = kwargs["env"]
        assert environment["PYTHONPATH"] == str(source)
        assert environment["FIGURE5_SOURCE_ASSETS"] == str(source / "figure5_assets")
        assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
        assert environment["SLURM_CPU_BIND"] == "none"
        assert environment["FIGURE5_TEST_INHERITED"] == "present"
        raise subprocess.CalledProcessError(17, argv)

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        command()
    assert failure.value.returncode == 17
    assert os.environ["PYTHONPATH"] == "mutable-checkout"
    assert os.environ["SLURM_CPU_BIND"] == "cores"


@pytest.mark.parametrize("timed_out", [False, True])
def test_submitit_preemption_and_timeout_never_requeue_a_stage(tmp_path: Path, monkeypatch, *, timed_out: bool):
    command = pipeline.StageCommand(("uv", "run", "--no-sync", "python"), tmp_path / "source")
    delayed = DelayedSubmission(command)
    delayed.set_timeout(120, 0)

    def requeue(countdown):
        pytest.fail(f"Unexpected automatic requeue: {countdown}")

    environment = SimpleNamespace(global_rank=0, _requeue=requeue)
    handler = SignalHandler(environment, JobPaths(tmp_path / "logs", "7000001"), delayed)
    monkeypatch.setattr(handler, "has_timed_out", lambda: timed_out)
    with pytest.raises(UncompletedJobError, match="Job not requeued"):
        handler.checkpoint_and_try_requeue(signal.SIGUSR2)
    assert not handler._job_paths.submitted_pickle.exists()


@pytest.mark.parametrize("artifact", ["script", "submitted_pickle"])
def test_changed_submitit_artifact_blocks_resume_without_duplicate_jobs(stage_plan: Path, scheduler, artifact: str):
    receipt = pipeline.submit_plan(stage_plan)
    Path(receipt["jobs"]["report"][artifact]["path"]).write_text("changed submission")
    with pytest.raises(ValueError, match="Bound pipeline input changed"):
        pipeline.submit_plan(stage_plan)
    assert sum(command[0] == "submitit" for command in scheduler) == 2
    assert json.loads((stage_plan.parent / "SUBMITTED.json").read_text())["status"] == "partial"


def test_unexpected_submitit_array_id_is_journaled_and_never_resubmitted(stage_plan: Path, scheduler, monkeypatch):
    submit = pipeline.submitit.SlurmExecutor.submit

    def array_job(executor, command):
        job = submit(executor, command)
        return SimpleNamespace(job_id=f"{job.job_id}_0", paths=job.paths)

    monkeypatch.setattr(pipeline.submitit.SlurmExecutor, "submit", array_job)
    for _ in range(2):
        with pytest.raises(ValueError, match="one numeric Submitit stage job ID"):
            pipeline.submit_plan(stage_plan)
    receipt = json.loads((stage_plan.parent / "SUBMITTED.json").read_text())
    assert receipt["status"] == "partial"
    assert list(receipt["jobs"]) == ["report"]
    assert receipt["jobs"]["report"]["job_id"] == "7000001_0"
    assert sum(command[0] == "submitit" for command in scheduler) == 1


@pytest.mark.parametrize("artifact", ["script", "submitted_pickle"])
def test_run_stage_rejects_changed_submitit_proof_before_producer_execution(
    stage_plan, scheduler, monkeypatch, artifact
):
    receipt = pipeline.submit_plan(stage_plan)
    monkeypatch.setenv("SLURM_JOB_ID", receipt["jobs"]["report"]["job_id"])
    Path(receipt["jobs"]["report"][artifact]["path"]).write_text("changed before execution")
    with pytest.raises(ValueError, match="Bound pipeline input changed"):
        pipeline.run_stage(stage_plan, "report")
    assert not (stage_plan.parent / "stages").exists()


def test_submission_rejects_mutated_producer_before_queuing(stage_plan: Path, scheduler) -> None:
    manifest = stage_plan.parent / "SOURCE.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="Bound pipeline input changed"):
        pipeline.submit_plan(stage_plan)
    assert not scheduler


@pytest.mark.parametrize("failure", ["missing", "foreign", "unlisted", "cli"])
def test_incomplete_frozen_import_or_cli_never_reaches_scheduler(stage_plan: Path, scheduler, failure: str) -> None:
    manifest = stage_plan.parent / "SOURCE.json"
    source = stage_plan.parent / "source"
    reporter = source / "example/reporter.py"
    if failure == "missing":
        reporter.write_text(_FIXTURE_CLI + "from example import missing_scientific_helper\n")
    elif failure == "foreign":
        reporter.write_text(_FIXTURE_CLI + "from alphanovo.utils import peptides\n")
    elif failure == "unlisted":
        (source / "example/helper.py").write_text("value = 1\n")
        reporter.write_text(_FIXTURE_CLI + "from example import helper\n")
    else:
        reporter.write_text("import typer\napp = typer.Typer()\n@app.callback()\ndef run(value: object):\n    pass\n")
    value = json.loads(manifest.read_text())
    row = next(row for row in value["files"] if row["relative"] == "example/reporter.py")
    row["snapshot"] = pipeline._identity(reporter)
    manifest.write_text(json.dumps(value))
    plan = json.loads(stage_plan.read_text())
    plan["source_manifest"] = pipeline._identity(manifest)
    stage_plan.write_text(json.dumps(plan))
    with pytest.raises(
        ValueError, match=r"Frozen stage imports or CLI failed|Imported producer is missing from SOURCE"
    ):
        pipeline.submit_plan(stage_plan)
    assert not scheduler
    assert not (stage_plan.parent / "SUBMITTED.json").exists()
    assert not (stage_plan.parent / "logs").exists()


@pytest.mark.parametrize("mutation", ["cycle", "unknown", "duplicate"])
def test_invalid_dag_never_reaches_scheduler(stage_plan: Path, scheduler, mutation: str) -> None:
    plan = json.loads(stage_plan.read_text())
    if mutation == "cycle":
        plan["stages"][1]["needs"] = ["reduce"]
    elif mutation == "unknown":
        plan["stages"][1]["needs"] = ["unbound"]
    else:
        plan["stages"].append(plan["stages"][0])
    stage_plan.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        pipeline.submit_plan(stage_plan)
    assert not scheduler


@pytest.mark.parametrize(("command", "cpus", "workers"), [("prepare", 24, 48), ("profile", 16, 32)])
def test_taxonomy_physical_worker_budget_is_rejected_before_submission(stage_plan, scheduler, command, cpus, workers):
    plan = json.loads(stage_plan.read_text())
    stage = plan["stages"][0]
    stage["argv"] = [
        "-m",
        "experiments.metaproteomics_explorations.figure5_taxonomy",
        command,
        "--workers",
        str(workers),
    ]
    stage["resources"]["cpus"] = cpus
    stage_plan.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="allocated physical CPUs"):
        pipeline.submit_plan(stage_plan)
    assert not scheduler


@pytest.mark.parametrize(("command", "workers"), [("prepare", 48), ("profile", 32)])
def test_taxonomy_stage_accepts_its_complete_physical_worker_allocation(command, workers):
    stage = pipeline.Stage(
        "taxonomy",
        ("-m", "experiments.metaproteomics_explorations.figure5_taxonomy", command, "--workers", str(workers)),
        (),
        pipeline.Resources(workers, 256, 2),
        ("complete.json",),
    )
    assert stage.resources.cpus == workers


def test_missing_effective_time_limit_is_recorded_as_partial_submission(stage_plan, scheduler, monkeypatch) -> None:
    execute = pipeline._execute

    def default_time(argv, **kwargs):
        result = execute(argv, **kwargs)
        if argv[0] == "scontrol":
            result.stdout = result.stdout.replace("02:00:00", "1-00:00:00")
        return result

    monkeypatch.setattr(pipeline, "_execute", default_time)
    with pytest.raises(ValueError, match="Effective allocation differs"):
        pipeline.submit_plan(stage_plan)
    receipt = json.loads((stage_plan.parent / "SUBMITTED.json").read_text())
    assert receipt["status"] == "partial"
    assert receipt["jobs"]["report"]["job_id"] == "7000001"
    assert sum(command[0] == "submitit" for command in scheduler) == 1


def test_allocation_failure_retains_submitit_proofs_and_resumes_the_same_job(stage_plan, scheduler, monkeypatch):
    execute = pipeline._execute
    allocation_reads = []

    def first_failure(argv, **kwargs):
        receipt = json.loads((stage_plan.parent / "SUBMITTED.json").read_text())
        submitted = receipt["jobs"]["report"]
        pipeline._validate_identity(submitted["script"])
        pipeline._validate_identity(submitted["submitted_pickle"])
        allocation_reads.append(argv[3])
        result = execute(argv, **kwargs)
        if len(allocation_reads) == 1:
            result.stdout = result.stdout.replace("02:00:00", "1-00:00:00")
        return result

    monkeypatch.setattr(pipeline, "_execute", first_failure)
    with pytest.raises(ValueError, match="Effective allocation differs"):
        pipeline.submit_plan(stage_plan)
    receipt = pipeline.submit_plan(stage_plan)
    assert receipt["status"] == "submitted"
    assert "error" not in receipt
    assert allocation_reads == ["7000001", "7000001", "7000002"]
    assert sum(command[0] == "submitit" for command in scheduler) == 2
    assert receipt["jobs"]["report"]["job_id"] == "7000001"
    assert receipt["jobs"]["reduce"]["dependencies"] == ["6032044", "7000001"]


@pytest.mark.parametrize("external", [False, True])
def test_changed_scientific_output_invalidates_successful_job_prerequisite(tmp_path: Path, *, external: bool) -> None:
    report = tmp_path / "report.json"
    report.write_text('{"status":"complete"}')
    complete = tmp_path / "stages" / "report" / "COMPLETE.json"
    complete.parent.mkdir(parents=True)
    complete.write_text(json.dumps({"status": "complete", "outputs": [pipeline._identity(report)]}))
    configuration = {
        "external_dependencies": {"report": None} if external else {},
        "external_certificates": {"report": str(complete)},
    }
    assert pipeline._prerequisite_certificates(configuration, tmp_path / "PLAN.json", ["report"])
    report.write_text('{"status":"complete","different_cohort":true}')
    with pytest.raises(ValueError, match="Bound pipeline input changed"):
        pipeline._prerequisite_certificates(configuration, tmp_path / "PLAN.json", ["report"])


def test_submitit_header_keeps_resources_and_frozen_setup_before_execution(tmp_path: Path, monkeypatch) -> None:
    stage = asdict(
        pipeline.Stage(
            "report",
            ("-m", "example.reporter"),
            (),
            pipeline.Resources(4, 32, 2),
            ("report.json",),
        )
    )
    monkeypatch.setattr(SlurmExecutor, "affinity", classmethod(lambda cls: 2))
    source = tmp_path / "source with spaces"
    executor = pipeline._stage_executor(
        stage,
        source,
        pipeline.ExecutorSettings(tmp_path / "logs", pipeline.Placement(pipeline.PARTITION, ()), ("6032044",)),
    )
    script = executor._make_submission_file_text(executor._submitit_command_str, "test")
    directives = script.split("set -euo pipefail", 1)[0]
    assert "#SBATCH --time=120" in directives
    assert "#SBATCH --cpus-per-task=4" in directives
    assert "#SBATCH --mem=32G" in directives
    assert "#SBATCH --nodes=1" in directives
    assert "#SBATCH --ntasks-per-node=1" in directives
    assert "#SBATCH --no-requeue" in directives
    assert "#SBATCH --kill-on-invalid-dep=yes" in directives
    assert "#SBATCH --dependency=afterok:6032044" in directives
    assert "#SBATCH --array" not in directives
    assert f"export PYTHONPATH={shlex.quote(str(source))}" in script
    assert f"export FIGURE5_SOURCE_ASSETS={shlex.quote(str(source / 'figure5_assets'))}" in script
    assert f"cd {shlex.quote(str(source))}" in script
    assert "export SLURM_CPU_BIND=none" in script
    assert f"{shlex.quote(str(source / '.venv/bin/python'))} -u -m submitit.core._submit" in script
    assert "srun --" not in script
    assert executor.max_num_timeout == 0


@pytest.mark.parametrize(
    ("partition", "nodes"),
    [
        ("p.hpcl93", ()),
        ("p.hpcl93", ("hpcl9307",) * 2),
        ("p.hpcl93", ("hpcl9302", "hpcl9303", "hpcl9304", "hpcl9305")),
        ("p.hpcl93", ("hpcl9404",)),
        ("p.hpcl91", ()),
        ("p.hpcl94c", ("hpcl9404",)),
        ("p.hpcl94c,p.hpcl93", ("hpcl9307",)),
        ("p.hpcl94c,p.hpcl93", ("hpcl9404", "hpcl9302", "hpcl9303", "hpcl9304", "hpcl9305")),
        ("p.hpcl93,p.hpcl93", ("hpcl9307",)),
        ("p.hpcl8", ("hpcl8001",)),
        ("p.hpcl8,p.hpcl93", ("hpcl8013", "hpcl9304", "hpcl9313", "hpcl9315")),
    ],
)
def test_unbounded_or_wrong_partition_placement_is_rejected(partition: str, nodes: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        pipeline.Placement(partition, nodes)


@pytest.mark.parametrize(
    ("partition", "nodes"),
    [
        ("p.hpcl8", ("hpcl8013",)),
        ("p.hpcl94c,p.hpcl8", ("hpcl9404", "hpcl9405", "hpcl8013")),
        ("p.hpcl94c,p.hpcl93,p.hpcl8", ("hpcl9404", "hpcl9405", "hpcl9304", "hpcl9313", "hpcl8013")),
    ],
)
def test_hpcl8_uses_the_shared_co_tenant_node_budget(partition: str, nodes: tuple[str, ...]) -> None:
    placement = pipeline.Placement(partition, nodes)
    assert placement.partition == partition
    assert placement.nodes == nodes


@pytest.fixture
def backfill_scheduler(scheduler, monkeypatch: pytest.MonkeyPatch):
    execute = pipeline._execute

    def backfill(argv, **kwargs):
        if argv[:3] == ["scontrol", "show", "hostnames"]:
            scheduler.append(argv)
            return subprocess.CompletedProcess(argv, 0, "hpcl9307\nhpcl9313\nhpcl9315\n", "")
        result = execute(argv, **kwargs)
        if argv[0] == "scontrol":
            result.stdout = result.stdout.replace("p.hpcl94c", "p.hpcl93").replace(
                "ReqNodeList=(null)", "ReqNodeList=hpcl[9307,9313,9315]"
            )
        return result

    monkeypatch.setattr(pipeline, "_execute", backfill)
    return scheduler


def test_backfill_preserves_commands_dependencies_and_verified_node_bounds(
    stage_plan: Path, backfill_scheduler
) -> None:
    plan = json.loads(stage_plan.read_text())
    plan["placement"] = asdict(pipeline.Placement("p.hpcl93", ("hpcl9307", "hpcl9313", "hpcl9315")))
    stage_plan.write_text(json.dumps(plan))
    before = stage_plan.read_bytes()
    receipt = pipeline.submit_plan(stage_plan)
    assert stage_plan.read_bytes() == before
    assert receipt["placement"] == plan["placement"]
    assert receipt["jobs"]["reduce"]["dependencies"] == ["6032044", "7000001"]
    assert receipt["jobs"]["report"]["effective_allocation"]["fields"]["Partition"] == "p.hpcl93"
    script = Path(receipt["jobs"]["report"]["script"]["path"]).read_text()
    assert "#SBATCH --partition=p.hpcl93" in script
    assert "#SBATCH --nodelist=hpcl9307,hpcl9313,hpcl9315" in script
    command = receipt["jobs"]["report"]["command"]
    assert command[command.index("--plan") + 1] == str(stage_plan)
    pipeline.submit_plan(stage_plan)
    assert sum(command[0] == "submitit" for command in backfill_scheduler) == 2


@pytest.mark.parametrize("effective_partition", ["p.hpcl94c,p.hpcl93", "p.hpcl93", "p.hpcl94c"])
def test_authorized_earliest_start_placement_accepts_pending_and_selected_partition(
    stage_plan: Path,
    backfill_scheduler,
    monkeypatch: pytest.MonkeyPatch,
    effective_partition: str,
) -> None:
    plan = json.loads(stage_plan.read_text())
    nodes = ("hpcl9404", "hpcl9405", "hpcl9307", "hpcl9313", "hpcl9315")
    plan["placement"] = asdict(pipeline.Placement("p.hpcl94c,p.hpcl93", nodes))
    stage_plan.write_text(json.dumps(plan))
    execute = pipeline._execute

    def selected(argv, **kwargs):
        result = execute(argv, **kwargs)
        if argv[:3] == ["scontrol", "show", "hostnames"]:
            result.stdout = "\n".join(nodes) + "\n"
        elif argv[:3] == ["scontrol", "show", "job"]:
            result.stdout = result.stdout.replace("Partition=p.hpcl93 ", f"Partition={effective_partition} ")
        return result

    monkeypatch.setattr(pipeline, "_execute", selected)
    receipt = pipeline.submit_plan(stage_plan)
    assert receipt["jobs"]["report"]["effective_allocation"]["fields"]["Partition"] == effective_partition
    script = Path(receipt["jobs"]["report"]["script"]["path"]).read_text()
    assert "#SBATCH --partition=p.hpcl94c,p.hpcl93" in script
    assert "#SBATCH --nodelist=hpcl9404,hpcl9405,hpcl9307,hpcl9313,hpcl9315" in script


@pytest.mark.parametrize("mutation", ["partition", "nodes", "gpu", "account"])
def test_backfill_effective_limits_reject_unreviewed_resources(
    stage_plan: Path,
    backfill_scheduler,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    plan = json.loads(stage_plan.read_text())
    plan["placement"] = asdict(pipeline.Placement("p.hpcl93", ("hpcl9307", "hpcl9313", "hpcl9315")))
    stage_plan.write_text(json.dumps(plan))
    execute = pipeline._execute

    def changed(argv, **kwargs):
        result = execute(argv, **kwargs)
        if argv[:3] == ["scontrol", "show", "hostnames"] and mutation == "nodes":
            result.stdout = "hpcl9306\n"
        elif argv[:3] == ["scontrol", "show", "job"]:
            if mutation == "partition":
                result.stdout = result.stdout.replace("p.hpcl93", "p.hpcl94c")
            elif mutation == "gpu":
                result.stdout = result.stdout.replace("ReqTRES=cpu=8", "ReqTRES=gres/gpu=1,cpu=8")
            elif mutation == "account":
                result.stdout = result.stdout.replace("b_borgwardt", "unreviewed")
        return result

    monkeypatch.setattr(pipeline, "_execute", changed)
    with pytest.raises(ValueError, match="Effective"):
        pipeline.submit_plan(stage_plan)
    receipt = json.loads((stage_plan.parent / "SUBMITTED.json").read_text())
    assert receipt["status"] == "partial"
    assert receipt["jobs"]["report"]["job_id"] == "7000001"
    assert sum(command[0] == "submitit" for command in backfill_scheduler) == 1


@pytest.mark.parametrize(("time_text", "seconds"), [("02:00:00", 7200), ("1-00:00:00", 86400), ("30:00", 1800)])
def test_scheduler_time_formats(time_text: str, seconds: int) -> None:
    assert pipeline._seconds(time_text) == seconds


def test_pending_single_node_range_and_resume_verify_allocation(stage_plan, scheduler, monkeypatch) -> None:
    execute = pipeline._execute

    def pending_nodes(argv, **kwargs):
        result = execute(argv, **kwargs)
        if argv[0] == "scontrol":
            result.stdout = result.stdout.replace("NumNodes=1 ", "NumNodes=1-1 ")
        return result

    monkeypatch.setattr(pipeline, "_execute", pending_nodes)
    receipt = pipeline.submit_plan(stage_plan)
    assert receipt["jobs"]["report"]["effective_allocation"]["fields"]["NumNodes"] == "1-1"
    del receipt["jobs"]["report"]["effective_allocation"]
    pipeline._replace(stage_plan.parent / "SUBMITTED.json", receipt)
    pipeline.submit_plan(stage_plan)
    assert sum(command[0] == "submitit" for command in scheduler) == 2
    assert sum(command[0] == "scontrol" for command in scheduler) == 3


@pytest.fixture
def reference_profile() -> dict:
    return {
        "status": "profile_complete",
        "scientific_complete": False,
        "coverage": {"uncovered_queries": 42},
        "resources": {
            "workers_observed": 32,
            "index_owner_peak_rss_kib": 20 * 1024**2,
            "coordinator_peak_rss_kib": 4 * 1024**2,
            "worker_pss_sum_kib": 32 * 1024**2,
            "max_worker_private_kib": 1024**2,
        },
        "partitions": {
            "uniref100": {
                "measured_partitions": 33,
                "reference_bytes": 10000,
                "measured_bytes": 1000,
                "measured_cpu_seconds": 3200,
                "measured_elapsed_seconds": 3500,
            },
            "human": {
                "measured_partitions": 1,
                "reference_bytes": 100,
                "measured_bytes": 100,
                "measured_cpu_seconds": 10,
                "measured_elapsed_seconds": 12,
            },
        },
        "timing": {"elapsed_seconds": 500, "worker_execution_seconds": 200},
    }


def test_complete_scan_sizes_actual_whole_partition_profile_without_query_cap(reference_profile) -> None:
    allocation, workers, estimate = pipeline.mapping_resources(reference_profile)
    assert workers == 64
    assert allocation.cpus == workers
    assert allocation.memory_gb >= 128
    assert allocation.hours >= 2
    assert estimate["projected_cpu_seconds"] == 32010
    assert reference_profile["coverage"]["uncovered_queries"] == 42
    assert reference_profile["scientific_complete"] is False


def test_uncertified_or_incomplete_partition_profile_cannot_release_scan(reference_profile) -> None:
    reference_profile["partitions"]["human"]["measured_partitions"] = 0
    with pytest.raises(ValueError, match="every required representative reference"):
        pipeline.mapping_resources(reference_profile)


def test_child_release_remains_idempotent_when_parent_prerequisite_finishes(stage_plan, scheduler, monkeypatch) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    pipeline.submit_plan(stage_plan)
    parent = json.loads(stage_plan.read_text())
    parent["run_root"] = str(stage_plan.parent / "run")
    parent["external_certificates"] = {}
    stage_plan.write_text(json.dumps(parent))
    receipt_path = stage_plan.parent / "SUBMITTED.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["plan"] = pipeline._identity(stage_plan)
    pipeline._replace(receipt_path, receipt)
    definition = stage_plan.parent / "definition.json"
    definition.write_text(
        json.dumps(
            {
                "stages": [
                    asdict(
                        pipeline.Stage(
                            "artwork",
                            ("-m", "example.renderer"),
                            ("report",),
                            pipeline.Resources(4, 32, 2),
                            ("artwork.json",),
                        )
                    )
                ]
            }
        )
    )
    child = pipeline.release_plan(stage_plan, definition, "child")
    assert json.loads(child.read_text())["external_dependencies"]["report"] == "7000001"
    complete = stage_plan.parent / "stages/report/COMPLETE.json"
    complete.parent.mkdir(parents=True)
    complete.write_text('{"status":"complete","outputs":[]}')
    assert pipeline.release_plan(stage_plan, definition, "child") == child
    assert sum(command[0] == "submitit" for command in scheduler) == 3


def test_taxonomy_release_resumes_its_bound_definition_and_rejects_changed_profile(
    stage_plan: Path,
    reference_profile: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = json.loads(stage_plan.read_text())
    parent["run_root"] = str(stage_plan.parent / "run")
    stage_plan.write_text(json.dumps(parent))
    history = {}
    for name in ("preparation", "scan"):
        certificate = stage_plan.parent / name / "COMPLETE.json"
        certificate.parent.mkdir()
        certificate.write_text("{}")
        history[name] = pipeline._identity(certificate)
    reference_profile["history"] = history
    run_root = Path(parent["run_root"])
    preparation = run_root / "taxonomy/preparation/PREPARATION.json"
    preparation.parent.mkdir(parents=True)
    preparation.write_text("{}")
    reference_profile["preparation"] = pipeline._identity(preparation)
    profile = run_root / "taxonomy/profile/PROFILE.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps(reference_profile))
    child = stage_plan.parent / "taxonomy/PLAN.json"

    def release(parent_path: Path, definition: Path, generation: str) -> Path:
        assert parent_path == stage_plan
        assert generation == "taxonomy"
        assert json.loads(definition.read_text())["profile"] == pipeline._identity(profile)
        reducer = next(row for row in json.loads(definition.read_text())["stages"] if row["name"] == "taxonomy-reduce")
        assert reducer["resources"]["cpus"] >= int(reducer["argv"][reducer["argv"].index("--threads") + 1])
        if not child.exists():
            child.parent.mkdir()
            child.write_text("{}")
            (child.parent / "SUBMITTED.json").write_text('{"status":"submitted"}')
        return child

    monkeypatch.setattr(pipeline, "release_plan", release)
    pipeline.release_taxonomy(stage_plan, profile)
    pipeline.release_taxonomy(stage_plan, profile)
    complete = stage_plan.parent / "taxonomy_release/COMPLETE.json"
    assert json.loads(complete.read_text())["plan"] == pipeline._identity(child)
    reference_profile["coverage"]["uncovered_queries"] += 1
    profile.write_text(json.dumps(reference_profile))
    with pytest.raises(ValueError, match="different inputs or resources"):
        pipeline.release_taxonomy(stage_plan, profile)
    reference_profile["preparation"]["sha256"] = "different cohort"
    profile.write_text(json.dumps(reference_profile))
    with pytest.raises(ValueError, match="another prepared query population"):
        pipeline.release_taxonomy(stage_plan, profile)


@pytest.fixture
def validation_plans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    shared = tmp_path / "shared"
    root = shared / "outputs/run"
    root.mkdir(parents=True)
    monkeypatch.setattr(pipeline, "SHARED_ROOT", shared)
    provenance = shared / "provenance/run"
    manifest = provenance / "SOURCE.json"
    _fixture_source(manifest, {"experiments.metaproteomics_explorations.figure5_artwork": _FIXTURE_CLI})
    populations = {}
    for index, (scope, final) in enumerate(
        (("reinjection", "reinjection-validation-report"), ("pooled", "clustering-report")), 1
    ):
        parent = provenance / scope / "PLAN.json"
        parent.parent.mkdir()
        parent.write_text(json.dumps({"run_root": str(root), "source_manifest": pipeline._identity(manifest)}))
        child = parent.parent / "assessment-fanout/PLAN.json"
        child.parent.mkdir()
        child.write_text(
            json.dumps(
                {
                    "run_root": str(root),
                    "parent_plan": pipeline._identity(parent),
                    "source_manifest": pipeline._identity(manifest),
                    "stages": [{"name": final}],
                }
            )
        )
        submitted = child.parent / "SUBMITTED.json"
        submitted.write_text(
            json.dumps(
                {
                    "status": "submitted",
                    "plan": pipeline._identity(child),
                    "jobs": {final: {"job_id": f"800000{index}"}},
                }
            )
        )
        release = child.parent / "RELEASED.json"
        release.write_text(
            json.dumps(
                {"status": "complete", "plan": pipeline._identity(child), "submission": pipeline._identity(submitted)}
            )
        )
        receipt = root / "validation" / scope / "FANOUT_QUEUED.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(
            json.dumps(
                {"status": "complete", "plan": pipeline._identity(child), "release": pipeline._identity(release)}
            )
        )
        populations[scope] = {
            "parent": parent,
            "released": receipt,
            "scope": scope,
            "output": receipt.parent / "ARTWORK_REGISTERED.json",
        }
    return populations


def test_validation_join_queues_once_after_both_scientific_report_jobs(validation_plans: dict, scheduler) -> None:
    first = pipeline.register_validation(**validation_plans["reinjection"])
    assert first["waiting_for"] == ["pooled"]
    assert not scheduler
    second = pipeline.register_validation(**validation_plans["pooled"])
    plan = Path(second["artwork_plan"]["path"])
    stages = json.loads(plan.read_text())["stages"]
    assert stages[0]["packages"] == ["pypdf==6.19.0"]
    assert "render-validation" in stages[0]["argv"]
    submissions = [command for command in scheduler if command[0] == "submitit"]
    assert len(submissions) == 1
    assert "--dependency=afterok:8000001:8000002" in submissions[0]
    pipeline.register_validation(**validation_plans["reinjection"])
    pipeline.register_validation(**validation_plans["pooled"])
    assert sum(command[0] == "submitit" for command in scheduler) == 1


def test_validation_join_rejects_a_foreign_parent_before_registering(validation_plans: dict, scheduler) -> None:
    population = validation_plans["reinjection"]
    parent = population["parent"]
    value = json.loads(parent.read_text())
    value["run_root"] += "-different-population"
    parent.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="another parent or run"):
        pipeline.register_validation(**population)
    assert not scheduler
    assert not population["output"].exists()


def test_validation_join_omits_a_completed_report_job(validation_plans: dict, scheduler) -> None:
    population = validation_plans["reinjection"]
    receipt = json.loads(population["released"].read_text())
    child = json.loads(Path(receipt["plan"]["path"]).read_text())
    completed = Path(receipt["plan"]["path"]).parent / "stages/reinjection-validation-report/COMPLETE.json"
    completed.parent.mkdir(parents=True)
    completed.write_text(
        json.dumps(
            {
                "status": "complete",
                "outputs": [],
                "plan": receipt["plan"],
                "source_manifest": child["source_manifest"],
                "stage": "reinjection-validation-report",
                "slurm_job_id": "8000001",
            }
        )
    )
    pipeline.register_validation(**population)
    pipeline.register_validation(**validation_plans["pooled"])
    submitted = next(command for command in scheduler if command[0] == "submitit")
    assert "--dependency=afterok:8000002" in submitted


@pytest.mark.parametrize("field", ["plan", "source_manifest", "stage", "slurm_job_id"])
def test_validation_join_rejects_a_foreign_completed_report(validation_plans: dict, scheduler, field: str) -> None:
    population = validation_plans["reinjection"]
    pipeline.register_validation(**population)
    receipt = json.loads(population["released"].read_text())
    child = json.loads(Path(receipt["plan"]["path"]).read_text())
    completed = Path(receipt["plan"]["path"]).parent / "stages/reinjection-validation-report/COMPLETE.json"
    completed.parent.mkdir(parents=True)
    value = {
        "status": "complete",
        "outputs": [],
        "plan": receipt["plan"],
        "source_manifest": child["source_manifest"],
        "stage": "reinjection-validation-report",
        "slurm_job_id": "8000001",
    }
    value[field] = "foreign scientific generation"
    completed.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="different registered jobs or producers"):
        pipeline.register_validation(**validation_plans["pooled"])
    assert not scheduler
