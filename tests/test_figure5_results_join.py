"""Join independent Figure 5 populations while preserving their certified artifacts."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from experiments.metaproteomics_explorations import figure5_search_results as results
from scripts.dda_search import native_hits, peptide_inputs

PRODUCER_LABELS = (
    "results",
    "psm_probability",
    "report_helpers",
    "native_products",
    "chemistry",
    "normalization",
    "mass_equivalence",
    "peptide_inputs",
    "yield_comparison",
    "modification_translator",
    "native_hit_reuse",
    "native_assignment_normalization",
    "assignment_files",
    "file_relations",
    "fragpipe_runtime",
)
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


def _producer_files(root: Path) -> dict:
    return {label: _write(root / "source" / f"{label}.py", f"{root.name}:{label}\n") for label in PRODUCER_LABELS}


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


@pytest.fixture
def joined_generations(tmp_path: Path) -> SimpleNamespace:
    shared = tmp_path / "shared"
    rows, acquisitions = _rows(shared)
    prepared = {
        "schema": "fig5_intact_search_preparation/v1",
        "status": "complete",
        "catalog": _json(shared / "catalog.json", {"historical_candidates": "unchanged"}),
        "common_reference": _write(shared / "reference.faa", ">reference\nPEPTLDEK\n"),
        "original_preparation": _json(shared / "original_preparation.json", {"native_scoring": "frozen"}),
        "qualification": "historical screening remains qualified",
        "historical_acquisitions": acquisitions,
        "searches": rows,
    }
    old, new = tmp_path / "old", tmp_path / "new"
    old_producers, new_producers = _producer_files(old), _producer_files(new)
    preparations = {"old": copy.deepcopy(prepared), "new": copy.deepcopy(prepared)}
    for root, producers in ((old, old_producers), (new, new_producers)):
        adapter = _write(root / "source/adapter.java", root.name)
        entrypoint = _write(root / "source/entrypoint.java", root.name)
        for row in preparations[root.name]["searches"]:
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
    reinjection = _aggregate(old, preparations["old"], "reinjection", old_producers)
    pooled = _aggregate(new, preparations["new"], "pooled", new_producers)
    return SimpleNamespace(
        old=old,
        new=new,
        reinjection=reinjection,
        pooled=pooled,
        preparations=preparations,
        new_producers=new_producers,
    )


def test_join_cli_preserves_original_artifacts_and_both_producer_lineages(joined_generations) -> None:
    case = joined_generations
    before = {
        path: peptide_inputs.file_identity(path)
        for root in (case.old, case.new)
        for path in root.rglob("*")
        if path.is_file()
    }
    cli = CliRunner().invoke(
        results.app,
        [
            "join-results",
            "--run-root",
            str(case.new),
            "--reinjection-root",
            str(case.reinjection),
            "--pooled-root",
            str(case.pooled),
        ],
    )
    assert cli.exit_code == 0, cli.output
    joined = _load(case.new / "reporting/summary/COMPLETE.json")
    old, new = (_load(directory / "COMPLETE.json") for directory in (case.reinjection, case.pooled))
    assert joined["outputs"] == old["outputs"] | new["outputs"]
    assert set(joined["inputs"]["search_reports"]) == set(results.EXPECTED_SEARCHES)
    assert joined["inputs"]["preparations"] == {
        "reinjection": old["inputs"]["prepared"],
        "pooled": new["inputs"]["prepared"],
    }
    assert joined["inputs"]["source_aggregates"] == {
        "reinjection": peptide_inputs.file_identity(case.reinjection / "COMPLETE.json"),
        "pooled": peptide_inputs.file_identity(case.pooled / "COMPLETE.json"),
    }
    assert joined["scope"] == "all"
    assert joined["scientific_recomputation"] is False
    assert joined["policy"] == results.POLICY
    assert sorted(path.name for path in (case.new / "reporting/summary").iterdir()) == ["COMPLETE.json"]
    assert all(peptide_inputs.file_identity(path) == identity for path, identity in before.items())


@pytest.mark.parametrize(
    "mutation", ["catalog", "reference", "workflow", "acquisition", "rescoring", "original_scoring"]
)
def test_join_rejects_validly_bound_different_scientific_generations(joined_generations, mutation: str) -> None:
    case = joined_generations
    prepared = case.preparations["new"]
    row = next(row for row in prepared["searches"] if row["name"] == "pooled_augmented")
    if mutation == "catalog":
        prepared["catalog"] = _json(case.new / "different_catalog.json", {"historical_candidates": "changed"})
    elif mutation == "reference":
        prepared["common_reference"] = _write(case.new / "different_reference.faa", ">other\nMPEPTLDEK\n")
    elif mutation == "workflow":
        row["settings"]["phi-report.filter"] = "--psm 0.05 --pep 0.01"
    elif mutation == "acquisition":
        row["frozen_inputs"]["acquisition_0"] = _write(case.new / "different/run00.mzML", "changed acquisition")
    elif mutation == "rescoring":
        row["rescoring_population"] = row["rescoring_population"][:-1]
    else:
        row["frozen_inputs"]["original_complete"] = _json(
            case.new / "different_score.json", {"status": "complete", "rescored": True}
        )
    _aggregate(case.new, prepared, "pooled", case.new_producers)
    with pytest.raises(ValueError, match="Joined preparations"):
        results.join_results(case.new, case.reinjection, case.pooled)
    assert not (case.new / "reporting/summary").exists()


@pytest.mark.parametrize("mutation", ["producer", "psm_probability", "table", "search", "report"])
def test_join_rejects_changed_bound_source_artifacts(joined_generations, mutation: str) -> None:
    case = joined_generations
    aggregate = _load(case.reinjection / "COMPLETE.json")
    report = _load(Path(aggregate["inputs"]["search_reports"]["all12_A"]["path"]))
    identities = {
        "producer": aggregate["producers"]["native_assignment_normalization"],
        "psm_probability": aggregate["producers"]["psm_probability"],
        "table": aggregate["outputs"]["reinjection_observations"],
        "search": report["inputs"]["search_complete"],
        "report": aggregate["inputs"]["search_reports"]["all12_A"],
    }
    with Path(identities[mutation]["path"]).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        results.join_results(case.new, case.reinjection, case.pooled)
    assert not (case.new / "reporting/summary").exists()


@pytest.mark.parametrize(
    "mutation", ["missing_report", "extra_report", "missing_output", "wrong_scope", "incomplete", "policy", "census"]
)
def test_join_rejects_incomplete_or_misowned_scoped_certificates(joined_generations, mutation: str) -> None:
    case = joined_generations
    path = case.pooled / "COMPLETE.json"
    aggregate = _load(path)
    if mutation == "missing_report":
        del aggregate["inputs"]["search_reports"]["pooled_standard"]
    elif mutation == "extra_report":
        aggregate["inputs"]["search_reports"]["all12_A"] = next(iter(aggregate["inputs"]["search_reports"].values()))
    elif mutation == "missing_output":
        del aggregate["outputs"]["pooled_endpoints"]
    elif mutation == "wrong_scope":
        aggregate["scope"] = "all"
    elif mutation == "incomplete":
        aggregate["status"] = "running"
    elif mutation == "policy":
        aggregate["policy"]["pooled_acceptance"] = "changed acceptance"
    else:
        identity = aggregate["inputs"]["search_reports"]["pooled_standard"]
        report = _load(Path(identity["path"]))
        report["counts"]["accepted_psms"] += 1
        aggregate["inputs"]["search_reports"]["pooled_standard"] = _json(Path(identity["path"]), report)
    _json(path, aggregate)
    with pytest.raises(ValueError, match="Joined"):
        results.join_results(case.new, case.reinjection, case.pooled)
    assert not (case.new / "reporting/summary").exists()


def test_join_refuses_overwrite_and_writes_only_in_selected_reporting_workspace(joined_generations) -> None:
    case = joined_generations
    with pytest.raises(ValueError, match="generation's reporting workspace"):
        results.join_results(case.new, case.reinjection, case.pooled, case.old / "reporting/summary")
    complete = results.join_results(case.new, case.reinjection, case.pooled)
    before = peptide_inputs.file_identity(complete)
    with pytest.raises(FileExistsError):
        results.join_results(case.new, case.reinjection, case.pooled)
    assert peptide_inputs.file_identity(complete) == before


def test_join_checks_frozen_fasta_metadata_without_rereading_their_bodies(joined_generations, monkeypatch) -> None:
    case = joined_generations
    unused = {
        Path(identity["path"])
        for prep in case.preparations.values()
        for identity in [prep["common_reference"], *(row["database"] for row in prep["searches"])]
    }
    original = peptide_inputs.file_identity

    def validate_consumed_artifact(path: Path) -> dict:
        assert Path(path) not in unused, "Join must not reread immutable FASTA sequence bodies"
        return original(path)

    monkeypatch.setattr(peptide_inputs, "file_identity", validate_consumed_artifact)
    complete = results.join_results(case.new, case.reinjection, case.pooled)
    assert "sequence bodies not reread" in _load(complete)["input_verification"]["frozen_search_fastas"]


def test_join_rejects_changed_frozen_fasta_metadata(joined_generations) -> None:
    case = joined_generations
    reference = Path(case.preparations["old"]["common_reference"]["path"])
    with reference.open("a") as stream:
        stream.write("changed reference\n")
    with pytest.raises(ValueError, match="changed"):
        results.join_results(case.new, case.reinjection, case.pooled)
    assert not (case.new / "reporting/summary").exists()


@pytest.mark.parametrize("mutation", ["qualification", "searched_producer", "producer_closure"])
def test_join_rejects_validly_bound_broken_producer_or_match_lineage(joined_generations, mutation: str) -> None:
    case = joined_generations
    path = case.pooled / "COMPLETE.json"
    aggregate = _load(path)
    report_path = Path(aggregate["inputs"]["search_reports"]["pooled_standard"]["path"])
    report = _load(report_path)
    if mutation == "qualification":
        matched_path = Path(report["inputs"]["matched_complete"]["path"])
        matched = _load(matched_path)
        matched["qualification"] = "different qualification"
        report["inputs"]["matched_complete"] = _json(matched_path, matched)
    elif mutation == "searched_producer":
        replacement = _write(case.new / "source/different_assignment.py", "different assignment producer\n")
        aggregate["producers"]["native_assignment_normalization"] = replacement
        for identity in aggregate["inputs"]["search_reports"].values():
            other_path = Path(identity["path"])
            other_report = _load(other_path)
            other_report["producers"]["native_assignment_normalization"] = replacement
            aggregate["inputs"]["search_reports"][other_report["search_name"]] = _json(other_path, other_report)
        report = _load(report_path)
    else:
        del aggregate["producers"]["chemistry"]
    aggregate["inputs"]["search_reports"]["pooled_standard"] = _json(report_path, report)
    _json(path, aggregate)
    with pytest.raises(ValueError, match="Joined"):
        results.join_results(case.new, case.reinjection, case.pooled)
    assert not (case.new / "reporting/summary").exists()
