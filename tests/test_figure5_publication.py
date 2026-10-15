"""Mixed-generation publication gates retain each original scientific owner."""

import copy
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from experiments.metaproteomics_explorations import figure5_pipeline as pipeline
from experiments.metaproteomics_explorations import figure5_publication as publication
from experiments.metaproteomics_explorations import figure5_search_results as results
from scripts.dda_search import native_hits, peptide_inputs

OUTPUT_LABELS = {
    "reinjection": (
        "reinjection_membership",
        "sequence_groups",
        "reinjection_source_groups",
        "reinjection_yields",
        "reinjection_yields_table",
        "identification_yields",
        "reinjection_observations",
    ),
    "pooled": (
        "pooled_endpoints",
        "pooled_sequence_groups",
        "pooled_observations",
        "pooled_assignments",
        "pooled_peptide_reports",
        "pooled_cohort",
        "pooled_membership",
    ),
}


def _write(path: Path, content: str) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return peptide_inputs.file_identity(path)


def _json(path: Path, value: dict) -> dict:
    return _write(path, json.dumps(value, sort_keys=True))


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _rows(shared: Path) -> tuple[list[dict], dict]:
    acquisitions = {f"run{index:02}": _write(shared / "raw" / f"run{index:02}.mzML", str(index)) for index in range(48)}
    rows = []
    for name in results.EXPECTED_SEARCHES:
        inputs = shared / name
        database = _write(inputs / "target_decoy.faa", f">reference\n{name}\n")
        parameters = _write(
            inputs / "fragger.params",
            f"database_name = {database['path']}\nnum_threads = 4\n"
            "variable_mod_01 = 15.9949 M 3\nvariable_mod_02 = 42.0106 [^ 1\nadd_C_cysteine = 57.02146\n",
        )
        runs = list(acquisitions) if name.startswith("pooled_") else list(acquisitions)[:4]
        frozen = {f"acquisition_{index}": acquisitions[run] for index, run in enumerate(runs)}
        frozen.update(
            {
                "target_decoy_fasta": database,
                "original_complete": _json(inputs / "original_complete.json", {"status": "complete", "name": name}),
                "fragpipe_workflow": _write(inputs / "search.workflow", "independent acceptance\n"),
            }
        )
        rows.append(
            {
                "name": name,
                "runs": len(runs),
                "run_stems": runs,
                "rescoring_population": runs,
                "qualification": "historical screening remains qualified",
                "database": database,
                "native_parameters": parameters,
                "originals": {"target_decoy": database, "parameters": parameters},
                "settings": {"database.db-path": database["path"], "phi-report.filter": "--psm 0.01 --pep 0.01"},
                "frozen_inputs": frozen,
            }
        )
    return rows, acquisitions


def _observations(name: str, run: str) -> pa.Table:
    return pa.Table.from_pylist(
        [{"observation_id": f"{name}:1", "search_name": name, "run": run, "sequence": "PEPTLDEK"}],
        schema=results.OBS_SCHEMA,
    )


def _report(root: Path, prepared: dict, row: dict, producers: dict) -> dict:
    name = row["name"]
    stage = root / "searches" / name
    output = root / "reporting/searches" / name
    stage.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    reports = {label: _write(stage / f"{label}.tsv", f"{name}:{label}\n") for label in ("psm", "peptide", "ion")}
    parameters = _write(stage / "fragger.params", Path(row["native_parameters"]["path"]).read_text())
    complete = _json(
        stage / "COMPLETE.json",
        {
            "schema": native_hits.SCHEMA,
            "execution": native_hits.EXECUTION,
            "status": "complete",
            "rows_dropped": 0,
            "scoring_recomputed": False,
            "inputs": row["frozen_inputs"],
            "outputs": {"parameters": parameters},
            "reports": {str(Path(identity["path"]).relative_to(stage)): identity for identity in reports.values()},
        },
    )
    matched = _json(
        stage / "MATCHED_COMPLETE.json",
        {
            "status": "complete",
            "name": name,
            "runs": row["runs"],
            "qualification": row["qualification"],
            "preparation": prepared,
            "search": complete,
            "matched_native_settings": {
                "original": row["native_parameters"],
                "executed": parameters,
                "equal_except": ["database_name", "num_threads"],
            },
        },
    )
    table = _observations(name, row["run_stems"][0])
    outputs = {}
    for label in ("accepted", "assignments", "peptide_report"):
        path = output / f"{label}.parquet"
        pq.write_table(table, path)
        outputs[label] = peptide_inputs.file_identity(path)
    return _json(
        output / "COMPLETE.json",
        {
            "schema": results.REPORT_SCHEMA,
            "status": "complete",
            "search_name": name,
            "policy": results.POLICY,
            "qualification": row["qualification"],
            "run_stems": row["run_stems"],
            "settings": row["settings"],
            "search_inputs": row["frozen_inputs"],
            "inputs": {
                "prepared": prepared,
                "search_complete": complete,
                "matched_complete": matched,
                "native_parameters": parameters,
                "original_parameters": row["native_parameters"],
                "source_database": row["database"],
            },
            "reports": reports,
            "outputs": outputs,
            "producers": producers,
            "counts": {"accepted_psms": 1},
        },
    )


def _aggregate(root: Path, prepared: dict, scope: str, producers: dict) -> Path:
    preparation = _json(root / "PREPARED.json", prepared)
    rows = [row for row in prepared["searches"] if row["name"].startswith("pooled_") == (scope == "pooled")]
    reports = {row["name"]: _report(root, preparation, row, producers) for row in rows}
    directory = root / "reporting" / scope
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for label in OUTPUT_LABELS[scope]:
        if label in ("reinjection_yields", "identification_yields", "pooled_endpoints"):
            outputs[label] = _json(directory / f"{label}.json", {"policy": results.POLICY, "scope": scope})
        elif label == "reinjection_yields_table":
            outputs[label] = _write(directory / "reinjection_yields.tsv", "fold\tcount\nA\t1\n")
        else:
            table = pa.concat_tables([_observations(row["name"], row["run_stems"][0]) for row in rows])
            path = directory / f"{label}.parquet"
            pq.write_table(table, path)
            outputs[label] = peptide_inputs.file_identity(path)
    _json(
        directory / "COMPLETE.json",
        {
            "schema": results.RESULTS_SCHEMA,
            "status": "complete",
            "scope": scope,
            "inputs": {"prepared": preparation, "search_reports": reports},
            "outputs": outputs,
            "producers": producers,
            "policy": results.POLICY,
            "qualification": prepared["qualification"],
        },
    )
    return directory


def _source(directory: Path, *, current: bool) -> Path:
    source = directory / "source"
    names = (
        publication.REQUIRED_PRODUCERS if current else {"experiments/metaproteomics_explorations/figure5_artwork.py"}
    )
    rows = []
    for relative in sorted(names):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if current:
            shutil.copyfile(relative, path)
        else:
            path.write_text(directory.name)
        rows.append({"relative": relative, "snapshot": pipeline._identity(path)})
    manifest = directory / "SOURCE.json"
    _json(manifest, {"status": "complete", "source": str(source), "files": rows})
    return manifest


def _released(root: Path, provenance: Path, scope: str) -> publication.ReleasedScope:
    directory = provenance / scope
    manifest = _source(directory, current=False)
    parent = directory / "PLAN.json"
    _json(parent, {"run_root": str(root), "source_manifest": pipeline._identity(manifest)})
    final = "reinjection-validation-report" if scope == "reinjection" else "clustering-report"
    validation = root / "validation" / ("reinjection" if scope == "reinjection" else "clustering")
    child = directory / "assessment-fanout/PLAN.json"
    _json(
        child,
        {
            "run_root": str(root),
            "parent_plan": pipeline._identity(parent),
            "source_manifest": pipeline._identity(manifest),
            "stages": [{"name": final, "certificates": [str(validation / "execution" / final / "COMPLETE.json")]}],
        },
    )
    submitted = child.parent / "SUBMITTED.json"
    _json(
        submitted,
        {
            "status": "submitted",
            "plan": pipeline._identity(child),
            "jobs": {final: {"job_id": "900001" if scope == "reinjection" else "900002"}},
        },
    )
    release = child.parent / "RELEASED.json"
    _json(
        release, {"status": "complete", "plan": pipeline._identity(child), "submission": pipeline._identity(submitted)}
    )
    receipt = validation / "FANOUT_QUEUED.json"
    _json(receipt, {"status": "complete", "plan": pipeline._identity(child), "release": pipeline._identity(release)})
    return publication.ReleasedScope(parent, receipt, validation)


@pytest.fixture
def mixed_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    shared = tmp_path / "shared"
    old, new = shared / "outputs/old", shared / "outputs/new"
    monkeypatch.setattr(pipeline, "SHARED_ROOT", shared)
    rows, acquisitions = _rows(shared)
    prepared = {
        "schema": "fig5_intact_search_preparation/v1",
        "status": "complete",
        "catalog": _json(shared / "catalog.json", {"historical_candidates": "unchanged"}),
        "common_reference": _write(shared / "reference.faa", ">reference\nPEPTLDEK\n"),
        "original_preparation": _json(shared / "original.json", {"native_scoring": "frozen"}),
        "qualification": "historical screening remains qualified",
        "historical_acquisitions": acquisitions,
        "searches": rows,
    }
    producers = results._producers()
    adapter = _write(shared / "adapter.java", "native adapter\n")
    entrypoint = _write(shared / "entrypoint.java", "native entrypoint\n")
    for row in rows:
        row["frozen_inputs"].update(
            {
                "producer": producers["native_hit_reuse"],
                "peptide_input_source": producers["peptide_inputs"],
                "protein_assignment_source": producers["native_assignment_normalization"],
                "assignment_files_producer": producers["assignment_files"],
                "file_relations_producer": producers["file_relations"],
                "fragpipe_runtime_source": producers["fragpipe_runtime"],
                "adapter_source": adapter,
                "adapter_entrypoint_source": entrypoint,
            }
        )
    old_aggregate = _aggregate(old, copy.deepcopy(prepared), "reinjection", producers)
    new_aggregate = _aggregate(new, copy.deepcopy(prepared), "pooled", producers)
    summary = results.join_results(new, old_aggregate, new_aggregate)
    scopes = {
        "reinjection": _released(old, shared / "provenance/old", "reinjection"),
        "pooled": _released(new, shared / "provenance/new", "pooled"),
    }
    directory = shared / "provenance/new/publication"
    manifest = _source(directory, current=True)
    paths = publication.PublicationPaths(manifest, summary, directory / "PLAN.json", new / "artwork/validation")
    return SimpleNamespace(shared=shared, old=old, new=new, scopes=scopes, paths=paths, summary=summary)


def _complete_scope(value: publication.ReleasedScope, scope: str) -> Path:
    registration = pipeline._validation_registration(value.parent, value.receipt, scope)
    native = value.root / publication.REPORTS[scope]
    if scope == "reinjection":
        tables = {
            name: _write(native.parent / name, name)
            for name in ("observations.parquet", "candidate_recovery.parquet", "peptides.parquet")
        }
        _json(
            native,
            {
                "status": "complete",
                "scientific_coverage_complete": False,
                "outputs": tables,
                "fold_summary": _write(native.parent / "per_fold.csv", "fold,count\nA,1\n"),
                "preflight": _json(value.root / "preflight/COMPLETE.json", {"status": "complete", "folds": {}}),
            },
        )
    else:
        for relative in (
            "summary/peptides.parquet",
            "summary/population_flow.csv",
            "spectra/examples.json",
            "alignments/pairs.parquet",
            "alignments/loci.parquet",
        ):
            _write(value.root / relative, relative)
        _json(native, {"complete": True, "all_expected_observations_accounted": True})
    helper = value.root / "execution" / registration["report_stage"] / "COMPLETE.json"
    _json(helper, {"status": "complete", "native": {str(native): {"identity": peptide_inputs.file_identity(native)}}})
    destination = Path(registration["certificate"])
    _json(
        destination,
        {
            "status": "complete",
            "outputs": [pipeline._identity(helper)],
            "plan": registration["plan"],
            "source_manifest": registration["source_manifest"],
            "stage": registration["report_stage"],
            "slurm_job_id": registration["job_id"],
        },
    )
    return destination


def _prepare(case: SimpleNamespace) -> Path:
    return publication.prepare_publication(case.scopes["reinjection"], case.scopes["pooled"], case.paths)


def _allocated(case: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> Path:
    plan = _prepare(case)
    source = Path(_load(case.paths.source_manifest)["source"])
    _json(
        plan.parent / "SUBMITTED.json",
        {
            "status": "submitted",
            "plan": pipeline._identity(plan),
            "jobs": {publication.STAGE: {"job_id": "900003"}},
        },
    )
    monkeypatch.setenv("SLURM_JOB_ID", "900003")
    monkeypatch.setenv("FIGURE5_STAGE", publication.STAGE)
    monkeypatch.setattr(publication, "__file__", str(source / publication.RELATIVE))
    monkeypatch.chdir(source)
    return plan


def _renderer(case: SimpleNamespace, commands: list) -> object:
    def execute(argv, **kwargs):
        commands.append(argv)
        output = case.paths.output
        image = _write(output / "artwork/figure5_supplementary.svg", "editable figure\n")
        table = _write(output / "data/per_fold.csv", "fold,count\nA,1\n")
        source = Path(_load(case.paths.source_manifest)["source"])
        _json(
            output / "COMPLETE.json",
            {
                "status": "complete",
                "publication": "candidate_pending_visual_review",
                "inputs": {
                    "reinjection": peptide_inputs.file_identity(
                        case.scopes["reinjection"].root / publication.REPORTS["reinjection"]
                    ),
                    "clustering": peptide_inputs.file_identity(
                        case.scopes["pooled"].root / publication.REPORTS["pooled"]
                    ),
                },
                "producer": peptide_inputs.file_identity(
                    source / "experiments/metaproteomics_explorations/figure5_artwork.py"
                ),
                "outputs": {"figure.svg": image},
                "fresh_data": {"per_fold.csv": table},
            },
        )
        return subprocess.CompletedProcess(argv, 0)

    return execute


def test_plan_retains_distinct_scope_generations_and_pending_report_jobs(mixed_publication) -> None:
    case = mixed_publication
    plan = _prepare(case)
    record = _load(plan)
    scopes = record["scoped_registrations"]["scopes"]
    assert record["schema"] == publication.PLAN_SCHEMA
    assert record["scoped_registrations"]["schema"] == publication.PREREQUISITE_SCHEMA
    assert "populations" not in record
    assert (
        scopes["reinjection"]["registration"]["source_manifest"] != scopes["pooled"]["registration"]["source_manifest"]
    )
    assert record["external_dependencies"] == {"validation-reinjection": "900001", "validation-pooled": "900002"}
    assert record["stages"][0]["argv"][:3] == ["-m", publication.MODULE, "render"]
    assert record["stages"][0]["packages"] == ["pypdf==6.19.0"]
    assert plan.stat().st_mode & 0o222 == 0
    assert not case.paths.output.exists()


def _search_source(case: SimpleNamespace, repository: Path) -> None:
    provenance = pipeline._run_provenance(case.new)
    source = provenance / "search-source"
    additions = pipeline._new_producers(repository, pipeline.NEW_MODULES, {})
    names = tuple(Path(name).stem for name in pipeline.NEW_MODULES) + pipeline.VALIDATION_MODULES
    for name in names:
        importlib.import_module(f"experiments.metaproteomics_explorations.{name}")
    relatives = {Path("alphanovo/utils/figures/baselines.yaml"), Path("alphanovo/constants/vocabulary.yaml")}
    for module in tuple(sys.modules.values()):
        if module is None:
            continue
        filename = vars(module).get("__file__")
        if filename is None:
            continue
        path = Path(filename).resolve()
        if path.suffix != ".py" or not path.is_relative_to(repository):
            continue
        relative = path.relative_to(repository)
        if (
            relative.parts[0] in {"alphanovo", "scripts", "experiments", "outputs"}
            and str(relative) not in additions
            and str(relative) not in pipeline.POSTSEARCH_DEPENDENCIES
        ):
            relatives.add(relative)
    files = []
    for relative in sorted(relatives):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / relative, path)
        identity = pipeline._identity(path)
        files.append({"relative": str(relative), "sha256": identity["sha256"], "size": identity["size"]})
    (source / ".venv").symlink_to((repository / ".venv").resolve(strict=True), target_is_directory=True)
    _json(provenance / "SOURCE.json", {"source": str(source), "source_files": files})


def test_frozen_publication_closure_prepares_and_submits_with_original_report_dependencies(mixed_publication) -> None:
    case = mixed_publication
    repository = Path(pipeline.__file__).resolve().parents[2]
    _search_source(case, repository)
    destination = pipeline._run_provenance(case.new) / "frozen-publication"
    manifest = pipeline.freeze_source(case.new, repository, destination, {}, pipeline.NEW_MODULES)
    frozen = publication._source(pipeline._identity(manifest), publication=True)
    source = Path(frozen["source"])
    rows = {row["relative"]: row for row in frozen["files"]}
    assert rows.keys() >= publication.REQUIRED_PRODUCERS
    assert rows[publication.RELATIVE]["original"] == pipeline._identity(Path(publication.__file__))
    assert rows[publication.RELATIVE]["snapshot"]["sha256"] == rows[publication.RELATIVE]["original"]["sha256"]
    assert (source / publication.RELATIVE).stat().st_mode & 0o222 == 0
    names = tuple(Path(name).stem for name in pipeline.NEW_MODULES) + pipeline.VALIDATION_MODULES
    assert frozen["imports"]["modules"] == sorted(f"experiments.metaproteomics_explorations.{name}" for name in names)
    assert "experiments.metaproteomics_explorations.validation" in frozen["imports"]["files"]
    assert all(
        rows[relative]["original"] == pipeline._identity(repository / relative)
        for relative in pipeline.POSTSEARCH_DEPENDENCIES
    )
    payload = {
        "shared": str(case.shared),
        "reinjection": {key: str(value) for key, value in vars(case.scopes["reinjection"]).items()},
        "pooled": {key: str(value) for key, value in vars(case.scopes["pooled"]).items()},
        "publication": {
            "source_manifest": str(manifest),
            "joined_summary": str(case.summary),
            "plan": str(destination / "PLAN.json"),
            "output": str(case.new / "artwork/frozen-validation"),
        },
    }
    script = """
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from submitit import SlurmExecutor
from submitit.core import utils as submitit_utils
from submitit.slurm import slurm as submitit_slurm

from experiments.metaproteomics_explorations import figure5_pipeline as pipeline
from experiments.metaproteomics_explorations import figure5_publication as publication
from experiments.metaproteomics_explorations import figure5_search_results as results

payload = json.loads(sys.argv[1])
pipeline.SHARED_ROOT = Path(payload["shared"])
scope = {name: publication.ReleasedScope(**{key: Path(value) for key, value in payload[name].items()})
         for name in ("reinjection", "pooled")}
paths = publication.PublicationPaths(**{key: Path(value) for key, value in payload["publication"].items()})
plan = publication.prepare_publication(scope["reinjection"], scope["pooled"], paths)
commands = []
class FakeSlurmExecutor(SlurmExecutor):
    @classmethod
    def affinity(cls):
        return 2

    def _submit_command(self, command):
        job = self.job_class(folder=self.folder, job_id="900003", tasks=[0])
        job.paths.folder.mkdir(parents=True, exist_ok=True)
        job.paths.submission_file.write_text(self._make_submission_file_text(command, "publication-test"))
        commands.append(["submitit", f"--dependency={self.parameters['dependency']}",
                         str(job.paths.submission_file)])
        return job

def scheduler(argv, **kwargs):
    commands.append(argv)
    assert argv[:3] == ["scontrol", "show", "job"]
    return subprocess.CompletedProcess(argv, 0,
        "Partition=p.hpcl94c Account=b_borgwardt NumNodes=1 NumCPUs=8 CPUs/Task=4 "
        "MinMemoryNode=32G TimeLimit=02:00:00 ReqTRES=cpu=8,mem=32G,node=1 ReqNodeList=(null)", "")
with (patch.object(pipeline.submitit, "SlurmExecutor", FakeSlurmExecutor),
      patch.object(submitit_slurm, "SlurmExecutor", FakeSlurmExecutor),
      patch.object(pipeline, "_execute", scheduler),
      patch.object(submitit_utils.CommandFunction, "__call__",
                   side_effect=AssertionError("Real scheduler commands are forbidden in this test"))):
    receipt = pipeline.submit_plan(plan)
print(json.dumps({"imports": [str(Path(module.__file__).resolve()) for module in (pipeline, publication, results)],
                  "receipt": receipt, "commands": commands}))
"""
    executed = subprocess.run(  # noqa: S603 -- frozen fixture Python and scheduler double; no real submissions
        [str(source / ".venv/bin/python"), "-c", script, json.dumps(payload)],
        cwd=source,
        env=os.environ | {"PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert executed.returncode == 0, executed.stdout + executed.stderr
    checked = json.loads(executed.stdout)
    assert checked["imports"] == [
        str(source / f"experiments/metaproteomics_explorations/{name}")
        for name in ("figure5_pipeline.py", "figure5_publication.py", "figure5_search_results.py")
    ]
    receipt = checked["receipt"]
    assert receipt["status"] == "submitted"
    assert receipt["plan"] == pipeline._identity(Path(payload["publication"]["plan"]))
    assert list(receipt["jobs"]) == [publication.STAGE]
    assert receipt["jobs"][publication.STAGE]["dependencies"] == ["900001", "900002"]
    queued = checked["commands"][0]
    assert queued[0] == "submitit"
    assert "--dependency=afterok:900001:900002" in queued
    batch = Path(receipt["jobs"][publication.STAGE]["script"]["path"]).read_text()
    assert f"export PYTHONPATH={source}" in batch
    assert f"cd {source}" in batch
    assert f"{source}/.venv/bin/python -u -m submitit.core._submit" in batch
    assert "#SBATCH --dependency=afterok:900001:900002" in batch
    assert "#SBATCH --no-requeue" in batch
    command = receipt["jobs"][publication.STAGE]["command"]
    assert command[:5] == ["uv", "run", "--no-sync", "--with", "pypdf==6.19.0"]
    assert "experiments.metaproteomics_explorations.figure5_pipeline" in command
    assert command[command.index("--stage") + 1] == publication.STAGE
    pipeline._validate_identity(receipt["jobs"][publication.STAGE]["script"])
    pipeline._validate_identity(receipt["jobs"][publication.STAGE]["submitted_pickle"])
    plan = _load(Path(payload["publication"]["plan"]))
    assert plan["stages"][0]["argv"][:3] == ["-m", publication.MODULE, "render"]
    assert str(manifest) == plan["source_manifest"]["path"]


@pytest.mark.parametrize("missing", pipeline.POSTSEARCH_DEPENDENCIES)
def test_incomplete_postsearch_closure_cannot_publish_complete_source(mixed_publication, monkeypatch, missing):
    case = mixed_publication
    repository = Path(pipeline.__file__).resolve().parents[2]
    _search_source(case, repository)
    destination = pipeline._run_provenance(case.new) / "incomplete-postsearch"
    dependencies = tuple(relative for relative in pipeline.POSTSEARCH_DEPENDENCIES if relative != missing)
    monkeypatch.setattr(pipeline, "POSTSEARCH_DEPENDENCIES", dependencies)
    expected = re.escape(Path(missing).stem) if Path(missing).suffix == ".py" else r"native C[+][+] source"
    with pytest.raises(ValueError, match=expected):
        pipeline.freeze_source(case.new, repository, destination, {}, pipeline.NEW_MODULES)
    assert not (destination / "SOURCE.json").exists()


def test_postsearch_dependencies_already_in_search_snapshot_keep_original_ownership(mixed_publication):
    case = mixed_publication
    repository = Path(pipeline.__file__).resolve().parents[2]
    _search_source(case, repository)
    previous_manifest = pipeline._run_provenance(case.new) / "SOURCE.json"
    previous = _load(previous_manifest)
    original = Path(previous["source"])
    for relative in pipeline.POSTSEARCH_DEPENDENCIES:
        path = original / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / relative, path)
        identity = pipeline._identity(path)
        previous["source_files"].append({"relative": relative, "sha256": identity["sha256"], "size": identity["size"]})
    _json(previous_manifest, previous)
    destination = pipeline._run_provenance(case.new) / "inherited-postsearch"
    manifest = pipeline.freeze_source(case.new, repository, destination, {}, pipeline.NEW_MODULES)
    rows = {row["relative"]: row for row in _load(manifest)["files"]}
    for relative in pipeline.POSTSEARCH_DEPENDENCIES:
        assert rows[relative]["original"] == pipeline._identity(original / relative)
        assert rows[relative]["snapshot"]["sha256"] == rows[relative]["original"]["sha256"]


def test_plan_omits_completed_report_dependency_with_original_producer_validation(mixed_publication) -> None:
    case = mixed_publication
    _complete_scope(case.scopes["reinjection"], "reinjection")
    assert _load(_prepare(case))["external_dependencies"]["validation-reinjection"] is None


def test_missing_fanout_receipt_creates_no_publication_plan(mixed_publication) -> None:
    case = mixed_publication
    case.scopes["pooled"].receipt.unlink()
    with pytest.raises(FileNotFoundError):
        _prepare(case)
    assert not case.paths.plan.exists()


@pytest.mark.parametrize("field", ["plan", "source_manifest", "stage", "slurm_job_id"])
def test_foreign_completed_report_fails_before_publication_plan(mixed_publication, field: str) -> None:
    case = mixed_publication
    path = _complete_scope(case.scopes["reinjection"], "reinjection")
    record = _load(path)
    record[field] = "another generation"
    _json(path, record)
    with pytest.raises(ValueError, match="different registered jobs or producers"):
        _prepare(case)
    assert not case.paths.plan.exists()


def test_summary_cannot_relabel_original_scope_preparation(mixed_publication) -> None:
    case = mixed_publication
    summary = _load(case.summary)
    summary["inputs"]["preparations"]["reinjection"] = summary["inputs"]["preparations"]["pooled"]
    _json(case.summary, summary)
    with pytest.raises(ValueError, match="relabels"):
        _prepare(case)


def test_changed_joined_table_fails_before_plan_write(mixed_publication) -> None:
    case = mixed_publication
    summary = _load(case.summary)
    Path(summary["outputs"]["reinjection_observations"]["path"]).write_bytes(b"changed table")
    with pytest.raises(ValueError, match="changed"):
        _prepare(case)
    assert not case.paths.plan.exists()


def test_validation_root_cannot_point_to_another_workspace_in_its_generation(mixed_publication) -> None:
    case = mixed_publication
    original = case.scopes["reinjection"]
    other = case.old / "validation/foreign"
    other.mkdir()
    with pytest.raises(ValueError, match="registered final report stage"):
        publication.prepare_publication(
            publication.ReleasedScope(original.parent, original.receipt, other), case.scopes["pooled"], case.paths
        )
    assert not case.paths.plan.exists()


def test_compatibility_guard_rejects_a_validly_bound_changed_reference(mixed_publication) -> None:
    case = mixed_publication
    preparation = _load(case.new / "PREPARED.json")
    preparation["common_reference"] = _write(case.shared / "changed_reference.faa", ">other\nMPEPTLDEK\n")
    aggregate_path = _aggregate(case.new, preparation, "pooled", results._producers()) / "COMPLETE.json"
    aggregate = _load(aggregate_path)
    summary = _load(case.summary)
    summary["inputs"]["prepared"] = aggregate["inputs"]["prepared"]
    summary["inputs"]["preparations"]["pooled"] = aggregate["inputs"]["prepared"]
    summary["inputs"]["source_aggregates"]["pooled"] = peptide_inputs.file_identity(aggregate_path)
    summary["inputs"]["search_reports"].update(aggregate["inputs"]["search_reports"])
    summary["outputs"].update(aggregate["outputs"])
    _json(case.summary, summary)
    with pytest.raises(ValueError, match="different frozen common_reference"):
        _prepare(case)
    assert not case.paths.plan.exists()


def test_runtime_gate_renders_original_roots_and_preserves_explicit_incomplete_science(
    mixed_publication, monkeypatch
) -> None:
    case = mixed_publication
    for scope, value in case.scopes.items():
        _complete_scope(value, scope)
    plan = _allocated(case, monkeypatch)
    commands = []
    monkeypatch.setattr(pipeline, "_execute", _renderer(case, commands))
    certificate = publication.render_publication(plan)
    result = _load(certificate)
    assert len(commands) == 1
    assert commands[0][commands[0].index("--reinjection-root") + 1] == str(case.scopes["reinjection"].root)
    assert commands[0][commands[0].index("--clustering-root") + 1] == str(case.scopes["pooled"].root)
    assert result["reports"]["reinjection"]["tables"]["candidate_recovery.parquet"]
    assert result["reports"]["pooled"]["tables"]["loci"]
    assert result["scientific_recomputation"] is False
    assert (
        _load(case.scopes["reinjection"].root / publication.REPORTS["reinjection"])["scientific_coverage_complete"]
        is False
    )
    assert certificate.stat().st_mode & 0o222 == 0


def test_runtime_missing_report_never_renders_or_certifies_absence(mixed_publication, monkeypatch) -> None:
    case = mixed_publication
    plan = _allocated(case, monkeypatch)
    commands = []
    monkeypatch.setattr(pipeline, "_execute", _renderer(case, commands))
    with pytest.raises(FileNotFoundError):
        publication.render_publication(plan)
    assert not commands
    assert not case.paths.output.exists()
    assert not (plan.parent / "stages" / publication.STAGE / "PUBLICATION.json").exists()


def test_runtime_rejects_other_allocation_before_rendering(mixed_publication, monkeypatch) -> None:
    case = mixed_publication
    plan = _allocated(case, monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "900004")
    with pytest.raises(ValueError, match="own submitted stage allocation"):
        publication.render_publication(plan)
    assert not case.paths.output.exists()


def test_runtime_requires_the_frozen_publication_module(mixed_publication, monkeypatch) -> None:
    case = mixed_publication
    plan = _allocated(case, monkeypatch)
    monkeypatch.setattr(publication, "__file__", str(case.old / publication.RELATIVE))
    with pytest.raises(ValueError, match="bound frozen snapshot"):
        publication.render_publication(plan)
    assert not case.paths.output.exists()


def test_runtime_detects_scientific_table_change_during_render(mixed_publication, monkeypatch) -> None:
    case = mixed_publication
    for scope, value in case.scopes.items():
        _complete_scope(value, scope)
    plan = _allocated(case, monkeypatch)
    render = _renderer(case, [])

    def changing_renderer(argv, **kwargs):
        result = render(argv, **kwargs)
        (case.scopes["pooled"].root / "summary/peptides.parquet").write_bytes(b"changed scientific output")
        return result

    monkeypatch.setattr(pipeline, "_execute", changing_renderer)
    with pytest.raises(ValueError, match="changed"):
        publication.render_publication(plan)
    assert not (plan.parent / "stages" / publication.STAGE / "PUBLICATION.json").exists()


def test_prepare_cli_keeps_all_original_parent_and_scope_paths_explicit(mixed_publication) -> None:
    case = mixed_publication
    cli = CliRunner().invoke(
        publication.app,
        [
            "prepare",
            "--reinjection-parent",
            str(case.scopes["reinjection"].parent),
            "--reinjection-receipt",
            str(case.scopes["reinjection"].receipt),
            "--reinjection-root",
            str(case.scopes["reinjection"].root),
            "--pooled-parent",
            str(case.scopes["pooled"].parent),
            "--pooled-receipt",
            str(case.scopes["pooled"].receipt),
            "--clustering-root",
            str(case.scopes["pooled"].root),
            "--source-manifest",
            str(case.paths.source_manifest),
            "--joined-summary",
            str(case.summary),
            "--plan",
            str(case.paths.plan),
            "--output",
            str(case.paths.output),
        ],
    )
    assert cli.exit_code == 0, cli.output
    assert _load(case.paths.plan)["joined_summary"] == peptide_inputs.file_identity(case.summary)
