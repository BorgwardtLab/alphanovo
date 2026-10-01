import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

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
    for name in ("figure5_pipeline.py", "artifact_paths.py"):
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

    def execute(argv, **kwargs):
        commands.append(argv)
        if argv[0] == "sbatch":
            number = sum(command[0] == "sbatch" for command in commands)
            return subprocess.CompletedProcess(argv, 0, f"700000{number};hyde\n", "")
        assert argv[:3] == ["scontrol", "show", "job"]
        return subprocess.CompletedProcess(
            argv,
            0,
            "Partition=p.hpcl94c Account=b_borgwardt NumNodes=1 NumCPUs=8 CPUs/Task=4 "
            "MinMemoryNode=32G TimeLimit=02:00:00 ReqTRES=cpu=8,mem=32G,node=1 ReqNodeList=(null)",
            "",
        )

    monkeypatch.setattr(pipeline, "_execute", execute)
    return commands


def test_submission_orders_dependencies_and_omits_expired_completed_jobs(stage_plan: Path, scheduler) -> None:
    receipt = pipeline.submit_plan(stage_plan)
    submissions = [command for command in scheduler if command[0] == "sbatch"]
    assert receipt["status"] == "submitted"
    assert list(receipt["jobs"]) == ["report", "reduce"]
    assert not any(argument.startswith("--dependency") for argument in submissions[0])
    assert "--dependency=afterok:6032044:7000001" in submissions[1]
    assert receipt["jobs"]["reduce"]["effective_allocation"]["fields"]["TimeLimit"] == "02:00:00"
    pipeline.submit_plan(stage_plan)
    assert sum(command[0] == "sbatch" for command in scheduler) == 2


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
    assert not (stage_plan.parent / "scripts").exists()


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
    assert sum(command[0] == "sbatch" for command in scheduler) == 1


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


def test_batch_header_keeps_resources_before_shell_commands(tmp_path: Path) -> None:
    stage = asdict(
        pipeline.Stage(
            "report",
            ("-m", "example.reporter"),
            (),
            pipeline.Resources(4, 32, 2),
            ("report.json",),
        )
    )
    script = pipeline._script(
        tmp_path / "PLAN.json",
        stage,
        tmp_path / "source with spaces",
        tmp_path / "logs",
        pipeline.Placement(pipeline.PARTITION, ()),
    )
    directives = script.split("set -euo pipefail", 1)[0]
    assert "#SBATCH --time=2:00:00" in directives
    assert "#SBATCH --cpus-per-task=4" in directives
    assert "#SBATCH --mem=32G" in directives
    assert "TASK_SOURCE='" in script
    assert "export SLURM_CPU_BIND=none" in script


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
    assert f"--plan {stage_plan}" in script
    pipeline.submit_plan(stage_plan)
    assert sum(command[0] == "sbatch" for command in backfill_scheduler) == 2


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
    assert sum(command[0] == "sbatch" for command in backfill_scheduler) == 1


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
    assert sum(command[0] == "sbatch" for command in scheduler) == 2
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


def test_child_release_remains_idempotent_when_parent_prerequisite_finishes(stage_plan, scheduler) -> None:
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
    assert sum(command[0] == "sbatch" for command in scheduler) == 3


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
    submissions = [command for command in scheduler if command[0] == "sbatch"]
    assert len(submissions) == 1
    assert "--dependency=afterok:8000001:8000002" in submissions[0]
    pipeline.register_validation(**validation_plans["reinjection"])
    pipeline.register_validation(**validation_plans["pooled"])
    assert sum(command[0] == "sbatch" for command in scheduler) == 1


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
    submitted = next(command for command in scheduler if command[0] == "sbatch")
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
