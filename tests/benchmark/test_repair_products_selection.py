import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from experiments.benchmark import repair_products
from experiments.benchmark.artifacts import file_identity, temporary_path_alias
from experiments.benchmark.repair_products import (
    _environment,
    _native_inventory,
    _native_selection,
    _prediction_bindings,
    _product_root,
    _registries,
    _scoring_registries,
    _selected_configs,
    _stage_predictions,
    _worker_environment_matches,
    app,
    declare_native,
    plan,
)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


@pytest.fixture
def campaign(tmp_path: Path) -> Path:
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    models = {"RNoVA": "rnova", "Casanovo": "casanovo", "AlphaNovo": "alphanovo"}
    hla_input = campaign / "inputs/hla1_pxd6939"
    hla_input.mkdir(parents=True)
    cohort = hla_input / "cohort.json"
    _write(cohort, {"schema_version": 1, "runs": ["run_a", "run_b"]})
    _write(hla_input / "reference.parquet", {"reference": "unchanged"})
    alphabet = campaign / "inputs/alphabet.json"
    _write(alphabet, {"saved": "native token contract"})
    state = {
        "root": str(campaign),
        "source": {"files": []},
        "hla": {"hla1_pxd6939": {"directory": str(hla_input), "cohort": str(cohort)}},
    }
    _write(campaign / "campaign.json", state)
    _write(campaign / "config/models.yaml", {"models": {name: {} for name in models}})
    _write(
        campaign / "config/datasets.yaml",
        {
            "root": str(campaign),
            "cells": {
                "five_leaked": {
                    "species_set": "five",
                    "execution": "direct",
                    "hdf_dir": "inputs/benchmark/five_leaked/hdf",
                    "mgf_dir": "inputs/benchmark/five_leaked/mgf",
                },
                "ptm_holdout": {
                    "species_set": "ptm",
                    "execution": "direct",
                    "hdf_dir": "inputs/benchmark/ptm_holdout/hdf",
                    "mgf_dir": "inputs/benchmark/ptm_holdout/mgf",
                },
                "five_derived": {
                    "species_set": "five",
                    "execution": "derived",
                    "source_cell": "five_leaked",
                    "hdf_dir": "inputs/benchmark/five_leaked/hdf",
                    "mgf_dir": "inputs/benchmark/five_leaked/mgf",
                },
            },
        },
    )
    for group, cells in (("benchmark", ("five_leaked", "ptm_holdout")), ("hla", ("hla1_pxd6939",))):
        wave = campaign / "waves" / f"{group}-full"
        tasks, config = [], {}
        for cell in cells:
            input_dir = campaign / "inputs/benchmark" / cell if group == "benchmark" else hla_input
            if group == "hla":
                config[cell] = {
                    "gt": str(hla_input / "reference.parquet"),
                    "cohort_path": str(cohort),
                    "mgf_dir": str(hla_input / "mgf"),
                    "eval_dir": str(wave / "hla" / cell / "eval"),
                    "pred_dirs": {alias: str(wave / "hla" / cell / "predictions" / alias) for alias in models.values()},
                    "native_dirs": {alias: str(wave / "hla" / cell / "native" / alias) for alias in models.values()},
                    "inference_inputs": {},
                    "checkpoints": {},
                    "source_roots": {},
                }
            for model, alias in models.items():
                checkpoint = campaign / "checkpoints" / model
                if not checkpoint.exists():
                    _write(checkpoint, {"model": model})
                native = (
                    wave / "predictions" / model / cell
                    if group == "benchmark"
                    else wave / "hla" / cell / "native" / alias
                )
                predictions = native if group == "benchmark" else wave / "hla" / cell / "predictions" / alias
                manifest = predictions / "input_manifest.json" if group == "hla" else None
                if manifest:
                    _write(manifest, {"cohort": file_identity(cohort), "runs": ["run_a", "run_b"]})
                    config[cell]["inference_inputs"][alias] = [
                        str(input_dir / "mgf" / f"{run}.mgf") for run in ("run_a", "run_b")
                    ]
                    config[cell]["checkpoints"][alias] = [str(checkpoint)]
                    config[cell]["source_roots"][alias] = str(campaign)
                for run in ("run_a", "run_b"):
                    mgf = input_dir / "mgf" / f"{run}.mgf"
                    if not mgf.exists():
                        _write(mgf, {"run": run})
                    tasks.append(
                        {
                            "index": len(tasks),
                            "group": group,
                            "cell": cell,
                            "model": model,
                            "alias": model if group == "benchmark" else alias,
                            "run": run,
                            "output": str(predictions / f"{run}_predictions.csv"),
                            "native_output": str(native / f"{run}_predictions.csv"),
                            "cohort": str(cohort) if group == "hla" else None,
                            "input_manifest": str(manifest) if manifest else None,
                            "unavailable": None,
                            "inputs": [file_identity(mgf)]
                            + ([file_identity(alphabet)] if model == "AlphaNovo" else []),
                            "checkpoints": [file_identity(checkpoint)],
                            "metadata": [file_identity(manifest), file_identity(cohort)] if manifest else [],
                            "native_evidence": {
                                "config": {
                                    "cell": cell,
                                    "checkpoint_profile": "five_leaked" if group == "hla" else cell,
                                    **({"saved_token_contract": str(alphabet)} if model == "AlphaNovo" else {}),
                                }
                            },
                            "environment": {"TMPDIR": str(wave / "work" / str(len(tasks)))},
                        }
                    )
        if config:
            _write(wave / "hla_config.json", config)
        _write(
            wave / "plan.json",
            {
                "schema_version": 1,
                "campaign": str(campaign),
                "name": wave.name,
                "smoke": False,
                "staging_source": state["source"],
                "hla_config": str(wave / "hla_config.json"),
                "tasks": tasks,
            },
        )
    return campaign


def _replacement(campaign: Path, name: str = "native-repair", model: str = "RNoVA") -> Path:
    wave = campaign / "waves" / name
    tasks = []
    for group in ("benchmark", "hla"):
        base = campaign / "waves" / f"{group}-full"
        payload = _read(base / "plan.json")
        for original in payload["tasks"]:
            if original["model"] != model:
                continue
            task = copy.deepcopy(original)
            task["index"] = len(tasks)
            for field in ("output", "native_output"):
                task[field] = str(wave / Path(task[field]).relative_to(base))
            task["environment"]["TMPDIR"] = str(wave / "work" / str(len(tasks)))
            if task["input_manifest"]:
                old_manifest = Path(task["input_manifest"])
                manifest = wave / old_manifest.relative_to(base)
                _write(manifest, _read(old_manifest))
                task["input_manifest"] = str(manifest)
                task["metadata"] = [file_identity(manifest), file_identity(Path(task["cohort"]))]
            tasks.append(task)
    config = _read(campaign / "waves/hla-full/hla_config.json")
    config = json.loads(json.dumps(config).replace(str(campaign / "waves/hla-full"), str(wave)))
    _write(wave / "hla_config.json", config)
    _write(
        wave / "plan.json",
        {
            "schema_version": 1,
            "campaign": str(campaign),
            "name": wave.name,
            "smoke": False,
            "staging_source": _read(campaign / "campaign.json")["source"],
            "hla_config": str(wave / "hla_config.json"),
            "tasks": tasks,
        },
    )
    return wave / "plan.json"


def _declare(
    campaign: Path, replacement: Path, *, name: str = "native_selection.json", predecessor: Path | None = None
) -> Path:
    destination = campaign / name
    declare_native(
        campaign=campaign,
        selection_output=destination,
        predecessor=predecessor,
        replacement_plan=[replacement],
    )
    return destination


def _inventory_settings(
    campaign: Path,
    selection_path: Path,
    native_limitations: Path | None = None,
    validation_species: tuple[str, ...] = (),
) -> dict:
    selection = _read(selection_path)
    plans = {Path(item["path"]): _read(Path(item["path"])) for item in selection["plans"]}
    product_root = campaign / "product_generations/current"
    return {
        "campaign": str(campaign),
        "product_root": str(product_root),
        "native_selection": file_identity(selection_path),
        "native_limitations": file_identity(native_limitations) if native_limitations is not None else None,
        "prediction_bindings": _prediction_bindings(product_root, selection, plans, validation_species),
        "validation_species": list(validation_species),
        "validation_policy": "validation_only_excluded_from_all_test_results",
    }


@pytest.fixture
def product(campaign: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict]:
    replacement = _replacement(campaign)
    selection = _declare(campaign, replacement)
    settings = _inventory_settings(campaign, selection)
    root = Path(settings["product_root"])
    producer = campaign / "producer.py"
    producer.write_text("PRODUCER = 1\n")
    settings.update(
        {
            "schema_version": 8,
            "source": str(repair_products.ROOT),
            "inputs": [
                file_identity(campaign / "config/models.yaml"),
                file_identity(campaign / "config/datasets.yaml"),
            ],
            "producers": [file_identity(producer)],
            "runtime_paths": [],
            "validation_species": [],
            "validation_policy": "validation_only_excluded_from_all_test_results",
            "packages": repair_products._packages(),
            "environment": _environment(root),
            "commands": {
                phase: repair_products._command(
                    repair_products.MODULE, "worker", "--product-root", root, "--phase", phase
                )
                for phase in repair_products.PHASES
            },
        }
    )
    _write(root / "plan.json", settings)
    monkeypatch.setattr(repair_products, "_registries", lambda _root: None)
    return root, settings


def test_validation_only_species_are_not_staged_as_test_predictions(campaign: Path) -> None:
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    settings = _inventory_settings(campaign, selection_path, validation_species=("run_a",))

    rows = _native_inventory(settings)

    validation_rows = [row for row in rows if row["run"] == "run_a" and row["wave"] == "benchmark-full"]
    test_rows = [row for row in rows if row["run"] == "run_b" and row["wave"] == "benchmark-full"]
    assert validation_rows
    assert all(row["publication_role"] == "validation_only" for row in validation_rows)
    assert test_rows
    assert all(row["publication_role"] == "test" for row in test_rows)
    assert all("run_a" not in path for path in settings["prediction_bindings"])
    assert any("run_b" in path for path in settings["prediction_bindings"])


@pytest.mark.parametrize("change", ["missing", "foreign_source", "foreign_destination"])
def test_worker_rejects_changed_prediction_contract_before_output(product: tuple[Path, dict], change: str) -> None:
    root, settings = product
    destination = next(iter(settings["prediction_bindings"]))
    source = settings["prediction_bindings"].pop(destination)
    if change == "foreign_source":
        settings["prediction_bindings"][destination] = str(root / "historical.csv")
    elif change == "foreign_destination":
        settings["prediction_bindings"][str(root / "foreign.csv")] = source
    _write(root / "plan.json", settings)
    with pytest.raises(ValueError, match="prediction aliases differ"):
        repair_products.worker(product_root=root, phase="inventory")
    assert not (root / "inventory.json").exists()
    assert not (root / "benchmark").exists()
    assert not (root / "foreign.csv").is_symlink()


def test_worker_revalidates_native_outputs_after_inventory(product: tuple[Path, dict]) -> None:
    root, settings = product
    repair_products.worker(product_root=root, phase="inventory")
    inventory = (root / "inventory.json").read_bytes()
    base = Path(settings["campaign"]) / "waves/benchmark-full/plan.json"
    task = next(task for task in _read(base)["tasks"] if task["model"] == "Casanovo")
    output = Path(task["output"])
    _write(output, {"partial": "no successful completion"})
    with pytest.raises(ValueError, match="lack successful task completion"):
        repair_products.worker(product_root=root, phase="score")
    assert (root / "inventory.json").read_bytes() == inventory
    assert _read(output) == {"partial": "no successful completion"}
    assert not (root / "benchmark/manifests").exists()


@pytest.mark.parametrize(
    ("state", "expected"),
    [("unavailable", "native_failed"), ("completed", "available")],
)
def test_native_availability_requires_successful_task_completion(campaign: Path, state: str, expected: str) -> None:
    plan_path = campaign / "waves/benchmark-full/plan.json"
    task = _read(plan_path)["tasks"][0]
    output = Path(task["output"])
    _write(output, {"prediction": "native output"})
    _write(
        plan_path.parent / "task_status" / f"{task['index']}.json",
        {"state": state, "output": str(output), "error": "producer failed" if state == "unavailable" else None},
    )

    outcome = repair_products._task_outcome(plan_path, task)

    assert outcome["status"] == expected
    if state == "unavailable":
        assert outcome["reason"] == "producer failed"


def test_inventory_accepts_completed_native_outputs(campaign: Path) -> None:
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    plan_path = campaign / "waves/benchmark-full/plan.json"
    task = next(task for task in _read(plan_path)["tasks"] if task["model"] == "Casanovo")
    output = Path(task["output"])
    _write(output, {"prediction": "completed native output"})
    _write(
        plan_path.parent / "task_status" / f"{task['index']}.json",
        {"state": "completed", "output": str(output)},
    )

    rows = _native_inventory(_inventory_settings(campaign, selection_path))

    selected = next(row for row in rows if row["plan"] == str(plan_path) and row["task_index"] == task["index"])
    assert selected["status"] == "available"


def test_replacement_selection_never_falls_back_to_existing_old_outputs(campaign: Path) -> None:
    replacement = _replacement(campaign)
    original = next(
        task for task in _read(campaign / "waves/benchmark-full/plan.json")["tasks"] if task["model"] == "RNoVA"
    )
    output = Path(original["output"])
    output.parent.mkdir(parents=True)
    output.write_text("old failed output\n")
    result = CliRunner().invoke(
        app,
        [
            "declare-native",
            "--campaign",
            str(campaign),
            "--selection-output",
            str(campaign / "native_selection.json"),
            "--replacement-plan",
            str(replacement),
        ],
    )
    assert result.exit_code == 0, result.output
    rows = _native_inventory(_inventory_settings(campaign, campaign / "native_selection.json"))
    replaced = [row for row in rows if row["model"] == "RNoVA"]
    assert all(row["plan"] == str(replacement) and row["status"] == "missing_native_output" for row in replaced)
    prior = next(row["supersedes"] for row in replaced if row["supersedes"]["output"] == str(output))
    assert prior["status"] == "incomplete_native_output"
    assert output.read_text() == "old failed output\n"
    selection, plans = _native_selection(campaign, campaign / "native_selection.json")
    models, hla = _selected_configs(campaign, selection, plans)
    assert models["models"]["RNoVA"]["prediction_dirs"]["ptm_holdout"] == str(
        replacement.parent / "predictions/RNoVA/ptm_holdout"
    )
    assert models["models"]["Casanovo"]["prediction_dirs"]["ptm_holdout"] == str(
        campaign / "waves/benchmark-full/predictions/Casanovo/ptm_holdout"
    )
    generation = campaign / "product_generations/first"
    scoring_models, _ = _selected_configs(campaign, selection, plans, generation)
    assert scoring_models["models"]["RNoVA"]["prediction_dirs"]["five_derived"] == str(
        generation / "benchmark/predictions/RNoVA/five_derived"
    )
    base_hla = _read(campaign / "waves/hla-full/hla_config.json")["hla1_pxd6939"]
    selected_hla = hla["hla1_pxd6939"]
    assert selected_hla["pred_dirs"]["rnova"] == str(replacement.parent / "hla/hla1_pxd6939/predictions/rnova")
    for alias in ("alphanovo", "casanovo"):
        assert selected_hla["pred_dirs"][alias] == base_hla["pred_dirs"][alias]
        assert selected_hla["native_dirs"][alias] == base_hla["native_dirs"][alias]
    for field in ("gt", "cohort_path", "mgf_dir"):
        assert selected_hla[field] == base_hla[field]


@pytest.mark.parametrize("change", ["missing_declaration", "unlisted_contract"])
def test_selected_hla_alphabet_requires_declared_native_contract(campaign: Path, change: str) -> None:
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    selection, plans = _native_selection(campaign, selection_path)
    native = next(
        task
        for plan in plans.values()
        for task in plan["tasks"]
        if task["group"] == "hla" and task["model"] == "AlphaNovo"
    )
    if change == "missing_declaration":
        del native["native_evidence"]["config"]["saved_token_contract"]
    else:
        native["native_evidence"]["config"]["saved_token_contract"] = str(campaign / "inputs/other_alphabet.json")
    with pytest.raises(ValueError, match="saved_token_contract"):
        _selected_configs(campaign, selection, plans)


def test_selection_is_required_and_base_only_declaration_is_exclusive(campaign: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _native_selection(campaign, campaign / "native_selection.json")
    declare_native(
        campaign=campaign,
        selection_output=campaign / "native_selection.json",
        predecessor=None,
        replacement_plan=[],
    )
    selection, plans = _native_selection(campaign, campaign / "native_selection.json")
    assert selection["superseded_tasks"] == []
    assert selection["selected_tasks"] == [
        {"plan": str(path), "task_index": task["index"]} for path, plan in plans.items() for task in plan["tasks"]
    ]
    before = (campaign / "native_selection.json").read_bytes()
    with pytest.raises(FileExistsError):
        declare_native(
            campaign=campaign,
            selection_output=campaign / "native_selection.json",
            predecessor=None,
            replacement_plan=[],
        )
    assert (campaign / "native_selection.json").read_bytes() == before


def test_incomplete_group_replacement_is_rejected(campaign: Path) -> None:
    replacement = _replacement(campaign)
    payload = _read(replacement)
    payload["tasks"].pop()
    _write(replacement, payload)
    with pytest.raises(ValueError, match="incomplete model/group"):
        _declare(campaign, replacement)
    assert not (campaign / "native_selection.json").exists()


@pytest.mark.parametrize("footprint", ["start", "output", "native_partial"])
def test_declaration_rejects_existing_execution_footprints(campaign: Path, footprint: str) -> None:
    replacement = _replacement(campaign)
    task = _read(replacement)["tasks"][0]
    if footprint == "start":
        _write(replacement.parent / "task_status/0.started.json", {"started_at": datetime.now(UTC).isoformat()})
    elif footprint == "output":
        _write(Path(task["output"]), {"old": "output"})
    else:
        _write(Path(task["native_output"]).parent / "partial-native-stage.bin", {"partial": True})
    with pytest.raises(ValueError, match="footprint|execution/output"):
        _declare(campaign, replacement)
    assert not (campaign / "native_selection.json").exists()


@pytest.mark.parametrize(
    "change",
    ["checkpoint_profile", "decoding", "cohort", "inputs", "smoke", "duplicate", "foreign_output", "foreign_campaign"],
)
def test_declaration_rejects_changed_scientific_or_plan_contracts(campaign: Path, change: str) -> None:
    replacement = _replacement(campaign)
    payload = _read(replacement)
    task = payload["tasks"][0]
    if change == "checkpoint_profile":
        task["native_evidence"]["config"]["checkpoint_profile"] = "wrong_profile"
    elif change == "decoding":
        task["native_evidence"]["config"]["run_cmd"] = "decoder --beam=1"
    elif change == "cohort":
        payload["tasks"][-1]["cohort"] = str(campaign / "inputs/wrong_cohort.json")
    elif change == "inputs":
        task["inputs"] = []
    elif change == "smoke":
        payload["smoke"] = True
    elif change == "duplicate":
        duplicate = copy.deepcopy(task)
        duplicate["index"] = len(payload["tasks"])
        payload["tasks"].append(duplicate)
    elif change == "foreign_output":
        task["output"] = str(campaign.parent / "historical/output.csv")
    else:
        payload["campaign"] = str(campaign.parent)
    _write(replacement, payload)
    with pytest.raises(ValueError):
        _declare(campaign, replacement)
    assert not (campaign / "native_selection.json").exists()


def test_consumption_rejects_prediction_outside_selected_model_directory(campaign: Path) -> None:
    replacement = _replacement(campaign)
    _declare(campaign, replacement)
    settings = _inventory_settings(campaign, campaign / "native_selection.json")
    payload = _read(replacement)
    payload["tasks"][0]["output"] = str(replacement.parent / "other.csv")
    _write(replacement, payload)
    with pytest.raises(ValueError, match="native benchmark output outside model/cell directory"):
        _native_inventory(settings)


@pytest.mark.parametrize("change", ["late_start", "selected_tasks"])
def test_consumption_rejects_late_or_incomplete_selection(campaign: Path, change: str) -> None:
    replacement = _replacement(campaign)
    _declare(campaign, replacement)
    selection_path = campaign / "native_selection.json"
    selection = _read(selection_path)
    declared = datetime.fromisoformat(selection["created_at"])
    start = {
        "started_at": (declared + timedelta(seconds=1)).isoformat(),
        "task": 0,
        "native_selection": file_identity(selection_path),
    }
    if change == "late_start":
        start["started_at"] = (declared - timedelta(seconds=1)).isoformat()
    else:
        selection["selected_tasks"].pop()
        _write(selection_path, selection)
    _write(replacement.parent / "task_status/0.started.json", start)
    with pytest.raises(ValueError, match="declaration does not precede|differs from complete"):
        _native_inventory(_inventory_settings(campaign, campaign / "native_selection.json"))


def test_missing_replacement_output_remains_selected_after_declared_start(campaign: Path) -> None:
    replacement = _replacement(campaign)
    _declare(campaign, replacement)
    selection_path = campaign / "native_selection.json"
    declared = datetime.fromisoformat(_read(selection_path)["created_at"])
    _write(
        replacement.parent / "task_status/0.started.json",
        {
            "started_at": (declared + timedelta(seconds=1)).isoformat(),
            "task": 0,
            "native_selection": file_identity(selection_path),
        },
    )
    rows = _native_inventory(_inventory_settings(campaign, campaign / "native_selection.json"))
    selected = next(row for row in rows if row["plan"] == str(replacement) and row["task_index"] == 0)
    assert selected["status"] == "missing_native_output"
    assert selected["supersedes"]["plan"] == str(campaign / "waves/benchmark-full/plan.json")


def test_worker_rejects_unselected_scoring_config(campaign: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    environment = _environment(campaign / "product_generations/first")
    environment["HLA_CAMPAIGN_CONFIG"] = str(campaign / "waves/hla-full/hla_config.json")
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="worker environment differs"):
        _registries(campaign / "product_generations/first")


def test_worker_accepts_only_temp_aliases_resolving_to_declared_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    product_root = tmp_path / "product"
    environment = _environment(product_root)
    Path(environment["TMPDIR"]).mkdir(parents=True)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    with temporary_path_alias(Path(environment["TMPDIR"])) as alias:
        for key in ("TMPDIR", "TMP", "TEMP"):
            monkeypatch.setenv(key, alias)
        assert _worker_environment_matches(product_root)
        monkeypatch.setenv("TMPDIR", str(tmp_path / "other"))
        assert not _worker_environment_matches(product_root)


def _historical_selection(campaign: Path, replacement: Path) -> Path:
    path = _declare(campaign, replacement)
    selection = _read(path)
    selection["schema_version"] = 1
    del selection["predecessor"]
    del selection["replacement_plans"]
    _write(path, selection)
    return path


def _start(plan_path: Path, selection: Path, index: int = 0) -> Path:
    start = plan_path.parent / "task_status" / f"{index}.started.json"
    declared = datetime.fromisoformat(_read(selection)["created_at"])
    _write(
        start,
        {
            "task": index,
            "started_at": (declared + timedelta(microseconds=1)).isoformat(),
            "native_selection": file_identity(selection),
        },
    )
    return start


def test_successor_retains_historical_starts_without_rebinding(campaign: Path) -> None:
    original_repair = _replacement(campaign)
    predecessor = _historical_selection(campaign, original_repair)
    start = _start(original_repair, predecessor)
    failed = original_repair.parent / "task_status/0.json"
    _write(failed, {"state": "unavailable", "error": "native access failed"})
    before = {path: path.read_bytes() for path in (predecessor, start, failed)}
    delta = _replacement(campaign, "casanovo-recovery", "Casanovo")
    successor = _declare(campaign, delta, name="selections/successor.json", predecessor=predecessor)
    _start(delta, successor)
    rows = _native_inventory(_inventory_settings(campaign, successor))
    retained = next(row for row in rows if row["plan"] == str(original_repair) and row["task_index"] == 0)
    assert retained["status"] == "native_failed"
    assert {row["plan"] for row in rows if row["model"] == "Casanovo"} == {str(delta)}
    assert all(path.read_bytes() == contents for path, contents in before.items())


def test_native_inventory_accepts_only_scientific_method_limitations(campaign: Path) -> None:
    base = campaign / "waves/benchmark-full/plan.json"
    payload = _read(base)
    target = next(task for task in payload["tasks"] if task["model"] == "RNoVA" and task["cell"] == "ptm_holdout")
    mgf = Path(target["inputs"][0]["path"])
    mgf.write_text("BEGIN IONS\nTITLE=scan=1\nEND IONS\n")
    for task in payload["tasks"]:
        task["inputs"] = [
            file_identity(mgf) if identity["path"] == str(mgf) else identity for identity in task["inputs"]
        ]
    _write(base, payload)
    replacement = _replacement(campaign)
    replacement_tasks = _read(replacement)["tasks"]
    limitation_index = next(task["index"] for task in replacement_tasks if task["cell"] == "ptm_holdout")
    unrelated_index = next(task["index"] for task in replacement_tasks if task["cell"] != "ptm_holdout")
    selection = _declare(campaign, replacement)
    _start(replacement, selection, limitation_index)
    _start(replacement, selection, unrelated_index)
    failed = replacement.parent / "task_status" / f"{limitation_index}.json"
    error = (
        "ValueError: Native discovery has no empirical n-grams in [6, 15]: "
        "maximum mass-tag length is 2; no fallback evidence is permitted"
    )
    _write(
        failed,
        {
            "state": "unavailable",
            "error": f"CalledProcessError: {replacement_tasks[limitation_index]['native_output']}",
        },
    )
    _write(
        replacement.parent / "task_status" / f"{unrelated_index}.json",
        {"state": "unavailable", "error": "RuntimeError: unrelated native infrastructure failure"},
    )
    stdout = replacement.parent / "logs" / f"{limitation_index}.out"
    stdout.parent.mkdir()
    stdout.write_text(
        "path-level fdr 0.00000000 cutoff 3.3535 retained 1\npin step 4/4: clustering + top-k PTM vocabulary\n"
    )
    stderr = replacement.parent / "logs" / f"{limitation_index}.err"
    stderr.write_text(error + "\nFATAL: stage 4 (workflow.py) failed (rc=1)\n")
    task = replacement_tasks[limitation_index]
    limitation = {
        "cell": task["cell"],
        "disposition": "native_method_limitation",
        "explanation": "The native empirical null cannot be fitted for this exact spectrum population.",
        "failed_stage": "ptm_discovery",
        "input": task["inputs"][0],
        "model": task["model"],
        "native_stderr": file_identity(stderr),
        "native_stdout": file_identity(stdout),
        "observed": {
            "maximum_observed_mass_tag_length": 2,
            "maximum_requested_ngram_length": 15,
            "minimum_ngram_length": 6,
            "n_spectra": 1,
            "retained_path_count": 1,
        },
        "plan": file_identity(replacement),
        "reason_code": "rnova_insufficient_empirical_ngram_support",
        "run": task["run"],
        "task_index": task["index"],
        "task_status": file_identity(failed),
    }
    manifest = campaign / "native_method_limitations.json"
    _write(
        manifest,
        {
            "schema_version": 1,
            "policy": "scientific_native_method_limitations",
            "native_selection": file_identity(selection),
            "entries": [limitation],
        },
    )
    settings = _inventory_settings(campaign, selection, manifest)
    rows = _native_inventory(settings)
    accepted = next(row for row in rows if row["plan"] == str(replacement) and row["task_index"] == limitation_index)
    unrelated = next(row for row in rows if row["plan"] == str(replacement) and row["task_index"] == unrelated_index)
    assert accepted["status"] == "native_method_limited"
    assert accepted["method_limitation"] == limitation
    assert unrelated["status"] == "native_failed"
    stderr.write_text("RuntimeError: native filesystem unavailable\n")
    with pytest.raises(ValueError):
        _native_inventory(settings)


def test_successor_replaces_complete_previously_replaced_groups(campaign: Path) -> None:
    first = _replacement(campaign)
    predecessor = _historical_selection(campaign, first)
    start = _start(first, predecessor)
    _write(first.parent / "task_status/0.json", {"state": "unavailable", "error": "failed native run"})
    delta = _replacement(campaign, "native-recovery")
    successor = _declare(campaign, delta, name="selections/successor.json", predecessor=predecessor)
    _start(delta, successor)
    rows = _native_inventory(_inventory_settings(campaign, successor))
    replaced = [row for row in rows if row["model"] == "RNoVA"]
    assert {row["plan"] for row in replaced} == {str(delta)}
    assert {row["supersedes"]["plan"] for row in replaced} == {str(first)}
    assert next(row["supersedes"]["status"] for row in replaced if row["task_index"] == 0) == "native_failed"
    assert _read(start)["native_selection"] == file_identity(predecessor)
    lineage = _read(successor)
    assert len(lineage["superseded_tasks"]) == 2 * len(_read(delta)["tasks"])
    assert {item["path"] for item in lineage["plans"]} == {
        str(campaign / "waves/benchmark-full/plan.json"),
        str(campaign / "waves/hla-full/plan.json"),
        str(first),
        str(delta),
    }


def test_successor_rejects_incomplete_delta_and_late_declaration(campaign: Path) -> None:
    first = _replacement(campaign)
    predecessor = _declare(campaign, first)
    delta = _replacement(campaign, "native-recovery")
    complete = _read(delta)
    incomplete = copy.deepcopy(complete)
    incomplete["tasks"].pop()
    _write(delta, incomplete)
    with pytest.raises(ValueError, match="incomplete model/group"):
        _declare(campaign, delta, name="selections/successor.json", predecessor=predecessor)
    _write(delta, complete)
    _write(delta.parent / "task_status/0.started.json", {"started_at": datetime.now(UTC).isoformat()})
    with pytest.raises(ValueError, match="footprint"):
        _declare(campaign, delta, name="selections/successor.json", predecessor=predecessor)
    assert not (campaign / "selections/successor.json").exists()


@pytest.mark.parametrize("change", ["cycle", "wrong_membership", "unknown_binding"])
def test_successor_rejects_invalid_ancestry(campaign: Path, change: str) -> None:
    first = _replacement(campaign)
    predecessor = _historical_selection(campaign, first)
    delta = _replacement(campaign, "native-recovery")
    successor = _declare(campaign, delta, name="selections/successor.json", predecessor=predecessor)
    if change == "cycle":
        payload = _read(successor)
        payload["predecessor"] = file_identity(successor)
        _write(successor, payload)
    elif change == "wrong_membership":
        _start(delta, predecessor)
    else:
        unrelated = campaign / "selections/unrelated.json"
        _write(unrelated, _read(successor))
        _start(delta, unrelated)
    with pytest.raises(ValueError):
        _native_selection(campaign, successor)


def test_independent_generation_configs_and_metric_outputs_preserve_native_files(
    campaign: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    selection, plans = _native_selection(campaign, selection_path)
    native_task = _read(replacement)["tasks"][0]
    output = Path(native_task["output"])
    _write(output, {"prediction": "native bytes"})
    native_metrics = output.parent / "prior_metrics.csv"
    native_metrics.write_text("old metrics\n")
    monkeypatch.setattr(repair_products, "reference_repair_dependencies", lambda _: [])
    generations = [campaign / "product_generations" / name for name in ("first", "recovery")]
    for generation in generations:
        _product_root(campaign, generation)
        _scoring_registries(campaign, generation, campaign / "ptm", selection, plans, ())
        _stage_predictions(_prediction_bindings(generation, selection, plans, ()))
        alias = generation / "benchmark/predictions" / native_task["model"] / native_task["cell"] / output.name
        assert alias.is_symlink()
        assert not alias.parent.is_symlink()
        assert file_identity(alias) == file_identity(output)
        (alias.parent / "prior_metrics.csv").write_text(generation.name)
    assert native_metrics.read_text() == "old metrics\n"
    assert _read(output) == {"prediction": "native bytes"}
    for generation in generations:
        assert (generation / "benchmark/predictions/RNoVA/five_leaked/prior_metrics.csv").read_text() == generation.name
        environment = _environment(generation)
        assert Path(environment["BENCHMARK_SUITE_ROOT"]).is_relative_to(generation)
        assert Path(environment["TMPDIR"]).is_relative_to(generation)
        config = _read(generation / "config/hla_config.json")["hla1_pxd6939"]
        assert Path(config["eval_dir"]).is_relative_to(generation)
        assert Path(config["gt"]).is_relative_to(generation)


def test_scoring_registries_materialize_validation_excluded_input_views(
    campaign: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    selection, plans = _native_selection(campaign, selection_path)
    for cell in ("five_leaked", "ptm_holdout"):
        hdf_dir = campaign / "inputs/benchmark" / cell / "hdf"
        hdf_dir.mkdir(parents=True)
        for run in ("run_a", "run_b"):
            (hdf_dir / f"{run}.hdf").write_text(run)
    generation = campaign / "product_generations/validation-excluded"
    monkeypatch.setattr(repair_products, "reference_repair_dependencies", lambda _: [])

    _scoring_registries(campaign, generation, campaign / "ptm", selection, plans, ("run_a",))

    datasets = repair_products.yaml.safe_load((generation / "config/datasets.yaml").read_text())
    for cell in ("five_leaked", "ptm_holdout", "five_derived"):
        mgf_dir = Path(datasets["cells"][cell]["mgf_dir"])
        hdf_dir = Path(datasets["cells"][cell]["hdf_dir"])
        assert sorted(path.name for path in mgf_dir.iterdir()) == ["run_b.mgf"]
        assert sorted(path.name for path in hdf_dir.iterdir()) == ["run_b.hdf"]
        assert datasets["cells"][cell]["species_set"].endswith("_test_without_validation")
    audit = _read(generation / "config/validation_exclusions.json")
    assert audit["policy"] == "validation_only_excluded_from_all_test_results"
    assert audit["species"] == ["run_a"]
    assert set(audit["cells"]) == {"five_leaked", "ptm_holdout", "five_derived"}


def test_species_hla_selection_excludes_unselected_ptm_inputs_and_panels(campaign: Path) -> None:
    base = campaign / "waves/benchmark-full/plan.json"
    payload = _read(base)
    payload["tasks"] = [task for task in payload["tasks"] if task["cell"] != "ptm_holdout"]
    for index, task in enumerate(payload["tasks"]):
        task["index"] = index
        task["environment"]["TMPDIR"] = str(base.parent / "work" / str(index))
    _write(base, payload)
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    selection, plans = _native_selection(campaign, selection_path)
    generation = campaign / "product_generations/species-hla"

    dependencies = _scoring_registries(campaign, generation, None, selection, plans, ())

    datasets = repair_products.yaml.safe_load((generation / "config/datasets.yaml").read_text())
    assert set(datasets["cells"]) == {"five_leaked", "five_derived"}
    assert not any("ptm_holdout" in str(path) or "reference_repair" in str(path) for path in dependencies)
    models = repair_products.yaml.safe_load((generation / "config/models.yaml").read_text())
    assert all("ptm_holdout" not in model["prediction_dirs"] for model in models["models"].values())
    hla = _read(generation / "config/hla_config.json")["hla1_pxd6939"]
    assert set(hla["alphabet_contracts"]) == {"alphanovo"}
    assert Path(hla["gt"]).resolve() == campaign / "inputs/hla1_pxd6939/reference.parquet"
    commands = repair_products._panel_commands(campaign, {"ptm_cell_root": None, "workers": 2}, generation / "panels")
    assert [command[2] for command in commands] == ["experiments.benchmark.figures"]
    assert commands[0][3] == "catalog"


@pytest.mark.parametrize("ptm_root", [None, "missing-contract"])
def test_registered_ptm_still_requires_authoritative_reference_repair(campaign: Path, ptm_root: str | None) -> None:
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    selection, plans = _native_selection(campaign, selection_path)
    generation = campaign / "product_generations/invalid-ptm"
    root = campaign / ptm_root if ptm_root is not None else None

    if root is None:
        with pytest.raises(ValueError, match="registered PTM products require --ptm-cell-root"):
            _scoring_registries(campaign, generation, root, selection, plans, ())
    else:
        root.mkdir()
        with pytest.raises(FileNotFoundError, match="reference_repair.json"):
            _scoring_registries(campaign, generation, root, selection, plans, ())
    assert not (generation / "config").exists()


def test_registered_ptm_retains_both_panel_populations(campaign: Path) -> None:
    ptm = campaign / "inputs/benchmark/ptm_holdout"
    destination = campaign / "product_generations/full/panels"
    commands = repair_products._panel_commands(campaign, {"ptm_cell_root": str(ptm), "workers": 2}, destination)
    assert [command[2] for command in commands] == [
        "experiments.benchmark.figures",
        "experiments.benchmark.ptm_holdout_panels",
        "experiments.benchmark.ptm_holdout_panels",
    ]
    assert commands[0][3] == "catalog"
    assert commands[1][commands[1].index("--cell-root") + 1] == str(ptm)
    assert commands[1][commands[1].index("--out-dir") + 1] == str(destination / "ptm")
    assert commands[2][commands[2].index("--out-dir") + 1] == str(destination / "ptm_all_strata")
    assert commands[2][-2:] == ["--min-psms", "3"]


@pytest.mark.parametrize("storage_alias", [False, True])
def test_product_plan_refuses_existing_or_nested_generation_roots(campaign: Path, *, storage_alias: bool) -> None:
    generation = campaign / "product_generations/first"
    _write(generation / "plan.json", {"old": "immutable"})
    before = (generation / "plan.json").read_bytes()
    exposed_campaign = campaign
    if storage_alias:
        exposed_campaign = campaign.with_name("shared-campaign")
        exposed_campaign.symlink_to(campaign, target_is_directory=True)
    with pytest.raises(FileExistsError):
        plan(campaign=exposed_campaign, product_root=exposed_campaign / "product_generations/first")
    assert (generation / "plan.json").read_bytes() == before
    for invalid in (campaign / "products/recovery", generation / "nested"):
        with pytest.raises(ValueError, match="independently addressed"):
            _product_root(campaign, invalid)


def test_successor_preserves_unbound_legacy_base_starts(campaign: Path) -> None:
    base = campaign / "waves/benchmark-full/plan.json"
    original = next(task for task in _read(base)["tasks"] if task["model"] == "Casanovo")
    start_path = base.parent / "task_status" / f"{original['index']}.started.json"
    _write(
        start_path,
        {"task": original["index"], "started_at": (datetime.now(UTC) - timedelta(days=1)).isoformat()},
    )
    first = _replacement(campaign)
    predecessor = _historical_selection(campaign, first)
    delta = _replacement(campaign, "native-recovery")
    successor = _declare(campaign, delta, name="selections/successor.json", predecessor=predecessor)
    rows = _native_inventory(_inventory_settings(campaign, successor))
    retained = next(row for row in rows if row["plan"] == str(base) and row["task_index"] == original["index"])
    assert retained["status"] == "missing_native_output"
    assert "native_selection" not in _read(start_path)


def test_pending_predictions_remain_in_generation_binding_contract(campaign: Path) -> None:
    replacement = _replacement(campaign)
    selection_path = _declare(campaign, replacement)
    selection, plans = _native_selection(campaign, selection_path)
    generation = campaign / "product_generations/pending"
    task = _read(replacement)["tasks"][0]
    output = Path(task["output"])
    bindings = _prediction_bindings(generation, selection, plans, ())
    alias = next(Path(destination) for destination, source in bindings.items() if source == str(output))
    _stage_predictions(bindings)
    assert alias.is_symlink()
    assert not alias.exists()
    _write(output, {"prediction": "completed after product declaration"})
    assert _prediction_bindings(generation, selection, plans, ()) == bindings
    assert file_identity(alias) == file_identity(output)
    prior_output = campaign / "waves/benchmark-full/predictions/RNoVA/five_leaked/run_a_predictions.csv"
    _write(prior_output, {"prediction": "superseded output"})
    assert _read(alias) == {"prediction": "completed after product declaration"}


def test_publication_uses_fresh_figures_from_selected_output_directory(product, monkeypatch, tmp_path) -> None:
    root, settings = product
    output = tmp_path / "publication"
    output.mkdir()
    for suffix in ("pdf", "png"):
        (output / f"benchmark_composite.{suffix}").write_text(f"old {suffix}")
    monkeypatch.setenv("ALPHANOVO_BENCHMARK_OUTPUT_DIR", str(output))
    monkeypatch.setattr(repair_products, "_native_inventory", lambda _settings: [])
    repair_products.worker(root, "inventory")
    panel = root / "panels" / "recall.pdf"
    panel.parent.mkdir()
    panel.write_text("validated recall panel")
    _write(
        root / "publication_gate.json",
        {
            "panels": [file_identity(panel)],
            "inputs": [],
            "native_selection": settings["native_selection"],
            "native_tasks": [],
            "validation_exclusions": {},
        },
    )
    for kind in ("panels", "motifs"):
        _write(root / "commands" / kind / "0000.command.json", {"command": [kind]})
        _write(root / "commands" / kind / "0000.result.json", {"returncode": 0})

    original_glob = Path.glob
    default_output = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/benchmark")
    monkeypatch.setattr(
        Path,
        "glob",
        lambda path, pattern, **kwargs: iter(()) if path == default_output else original_glob(path, pattern, **kwargs),
    )

    def render(command, _directory):
        assert command[2:] == ["experiments.benchmark.compositing.render_benchmark", "--refresh-data"]
        for suffix in ("pdf", "png"):
            (output / f"benchmark_composite.{suffix}").write_text(f"fresh {suffix}")

    export = repair_products._export_artifacts

    def export_local(campaign, configuration, figures):
        assert all(path.is_relative_to(tmp_path) for path in figures), "publication selected unrelated shared figures"
        export(campaign, configuration, figures)

    monkeypatch.setattr(repair_products, "_execute", render)
    monkeypatch.setattr(repair_products, "_export_artifacts", export_local)
    repair_products.worker(root, "export")

    producer_map = _read(Path(_read(root / "publication.json")["producer_map"]["path"]))
    artifact = producer_map["artifacts"][0]
    assert artifact["source"] == file_identity(panel)
    assert artifact["relative_path"] == "panels/recall.pdf"
    exported_panel = Path(artifact["destination"]["path"])
    assert artifact["destination"] == file_identity(exported_panel)
    assert exported_panel.read_bytes() == panel.read_bytes()
    assert {item["path"] for item in producer_map["benchmark_composite"]["outputs"]} == {
        str(output / "benchmark_composite.pdf"),
        str(output / "benchmark_composite.png"),
    }
    assert producer_map["benchmark_composite"]["command"][2:] == [
        "experiments.benchmark.compositing.render_benchmark",
        "--refresh-data",
    ]
    assert producer_map["benchmark_composite"]["environment"] == {"ALPHANOVO_BENCHMARK_OUTPUT_DIR": str(output)}
    for suffix in ("pdf", "png"):
        assert (output / f"benchmark_composite.{suffix}").read_text() == f"fresh {suffix}"
        assert (root / "prior_benchmark_composite" / f"benchmark_composite.{suffix}").read_text() == f"old {suffix}"
