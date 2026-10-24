"""Panel-construction invariants for the cross-species entrapment experiment."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from experiments.entrapment import workflow
from experiments.entrapment.build import (
    MASS_EQUIV_MAX_SUBSTITUTIONS,
    MIN_SCORE,
    _explained_by_universe,
    _filter_options,
    _score_match,
    _universe_screen_receipt,
    build_filter_reference,
    load_contaminant_records,
)
from experiments.entrapment.estimators import panel_sides
from experiments.entrapment.workflow import (
    _assert_filter_options,
    _assert_universe_screen,
    output_specs,
)


@pytest.fixture
def contaminant_records(tmp_path) -> dict[str, str]:
    first = tmp_path / "first.fasta"
    second = tmp_path / "second.fasta"
    first.write_text(">sp|P1|SHARED\nACDEFGHK\n", encoding="utf-8")
    second.write_text(">sp|P1|SHARED\nWYVTMHFNQ\n", encoding="utf-8")
    return load_contaminant_records([first, second])


@pytest.fixture
def workflow_config():
    return OmegaConf.create(
        {
            "workflow": {
                "from_stage": "speclib",
                "only_stage": None,
                "executor": {},
                "stages": {"analysis": {}},
            }
        }
    )


@pytest.fixture
def executor(monkeypatch):
    executor = Mock()
    monkeypatch.setattr(workflow.submitit, "AutoExecutor", lambda **kwargs: executor)
    return executor


def test_entrapment_excludes_exact_target_predictions() -> None:
    universe = {"PEPTIDEK", "ACDEFGHKR"}

    assert _explained_by_universe({"PEPTIDEK", "WYVTMHFNQ"}, universe) == {"PEPTIDEK"}


def test_entrapment_excludes_mass_equivalent_target_predictions() -> None:
    """A candidate one equal-mass substitution from a target prediction is unusable.

    The model resolves N against GG by prior rather than evidence, so the candidate carries
    the same mass hypothesis as the target's own peptide and a hit on it is not a false
    discovery.
    """
    universe = {"SAMPIERGGK"}

    assert _explained_by_universe({"SAMPIERNK"}, universe) == {"SAMPIERNK"}


def test_entrapment_excludes_reference_form_of_deamidated_target_prediction() -> None:
    """A target prediction D may encode a deamidated candidate N, so the candidate cannot entrap."""
    universe = {"VEIIANDQGDR"}

    assert _explained_by_universe({"VEIIANDQGNR"}, universe) == {"VEIIANDQGNR"}


def test_entrapment_universe_screen_composes_two_substitutions() -> None:
    """Two deamidation reversions still carry the target prediction's mass hypothesis."""
    universe = {"VEIIANDQGDR"}

    assert _explained_by_universe({"VEIIANNQGNR"}, universe) == {"VEIIANNQGNR"}


def test_entrapment_universe_deamidation_is_directional() -> None:
    """An unmodified target N does not explain an acidic candidate D."""
    universe = {"VEIIANDQGNR"}

    assert _explained_by_universe({"VEIIANDQGDR"}, universe) == set()


def test_foreign_peptides_survive_the_universe_screen() -> None:
    assert _explained_by_universe({"WYVTMHFNQ"}, {"PEPTIDEK"}) == set()
    assert _explained_by_universe({"WYVTMHFNQ"}, set()) == set()


def test_panel_filter_composes_two_substitutions() -> None:
    """Doubly deamidated peptidoforms must be attributed to the reference, not called novel."""
    assert _filter_options().mass_equiv_max_substitutions == MASS_EQUIV_MAX_SUBSTITUTIONS


def test_default_workflow_builds_both_entrapment_arms(tmp_path) -> None:
    """Both arms run by default: the foreign panels and the shuffled control each target."""
    specs = output_specs(tmp_path)
    foreign = [spec for spec in specs if spec[1] != "shuffled"]
    shuffled = [spec for spec in specs if spec[1] == "shuffled"]

    assert len(foreign) == 9
    assert len(shuffled) == len(foreign)
    assert all(path.name.startswith("entrapment_") for _, _, path in specs)
    assert all("T_litoralis" not in (target, entrapment) for target, entrapment, _ in specs)


def test_foreign_only_generation_stays_available(tmp_path) -> None:
    specs = output_specs(tmp_path, include_shuffled=False)

    assert all(entrapment != "shuffled" for _, entrapment, _ in specs)


def test_workflow_validates_filter_depth() -> None:
    options = asdict(_filter_options())
    _assert_filter_options({"options": options}, "test")
    options["mass_equiv_max_substitutions"] = 1

    with pytest.raises(ValueError, match="filter options differ"):
        _assert_filter_options({"options": options}, "test")


def test_workflow_validates_every_filter_option() -> None:
    options = asdict(_filter_options())
    options["remove_precursor_penalty"] = True

    with pytest.raises(ValueError, match="filter options differ"):
        _assert_filter_options({"options": options}, "test")


def test_workflow_validates_universe_screen_provenance() -> None:
    screen = _universe_screen_receipt()
    receipt = {"target_universe_screen": screen}
    _assert_universe_screen(receipt, "test")
    screen["direction"] = "candidate_to_target_prediction"

    with pytest.raises(ValueError, match="target universe screen differs"):
        _assert_universe_screen(receipt, "test")


def test_empty_contaminant_fasta_fails_loudly(tmp_path) -> None:
    empty = tmp_path / "empty.fasta"
    empty.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Empty contaminant FASTA"):
        load_contaminant_records([empty])


def test_filter_reference_namespaces_both_sources(contaminant_records: dict[str, str]) -> None:
    reference = build_filter_reference({"sp|P1|SHARED": "PEPTIDEK"}, contaminant_records)

    assert reference == {
        "target::sp|P1|SHARED": "PEPTIDEK",
        "contaminant::first::sp|P1|SHARED": "ACDEFGHK",
        "contaminant::second::sp|P1|SHARED": "WYVTMHFNQ",
    }


def test_score_matching_is_deterministic_and_respects_the_request() -> None:
    target = {f"T{i}": MIN_SCORE + 0.001 * i for i in range(20)}
    candidates = {f"C{i}": MIN_SCORE + 0.001 * i for i in range(40)}

    first = _score_match(target, candidates, requested=len(target))
    second = _score_match(target, candidates, requested=len(target))

    assert first == second
    assert len(first) == len(target)
    assert len(set(first)) == len(first)
    assert set(first) <= set(candidates)


def test_score_matching_ignores_candidate_iteration_order() -> None:
    target = {f"T{i}": MIN_SCORE + 0.001 * i for i in range(20)}
    items = [(f"C{i}", MIN_SCORE + 0.001 * i) for i in range(40)]

    forward = _score_match(target, dict(items), requested=len(target))
    backward = _score_match(target, dict(reversed(items)), requested=len(target))

    assert forward == backward


def test_fdp_sides_apply_the_minimum_length() -> None:
    receipt = {"T_A": ["PEPTIDEEK", "SHORTK"], "E_A": ["AGGGGGGGK", "AGGGK"]}

    target, entrap = panel_sides(receipt, min_length=9)

    assert target == {"PEPTIDEEK"}
    assert entrap == {"AGGGGGGGK"}


def test_final_reports_use_the_generation_and_shared_depth(tmp_path, monkeypatch) -> None:
    stack = Mock()
    monkeypatch.setattr(workflow, "stack", stack)

    workflow._run_fdp_reports(tmp_path, "fresh")

    options = stack.call_args.kwargs
    assert options["output_root"] == tmp_path
    assert options["out_csv"] == tmp_path / "fresh_fdp_stack.csv"
    assert options["panel_glob"] == "fresh_*"
    assert options["max_substitutions"] == MASS_EQUIV_MAX_SUBSTITUTIONS


def test_final_report_depends_on_every_analysis_job(tmp_path, monkeypatch, workflow_config) -> None:
    configs = [(tmp_path / "first", workflow_config), (tmp_path / "second", workflow_config)]
    submit_pipeline = Mock(
        side_effect=[
            {"speclib": "101", "search": "201", "analysis": "301"},
            {"speclib": "102", "search": "202", "analysis": "302"},
        ]
    )
    submit_reports = Mock(return_value="401")
    monkeypatch.setattr(workflow, "submit_dia_search_pipeline", submit_pipeline)
    monkeypatch.setattr(workflow, "_submit_fdp_reports", submit_reports)

    receipt_path = workflow._submit_workflows_and_reports(configs, tmp_path, "fresh")

    submit_reports.assert_called_once_with(workflow_config, ("301", "302"), tmp_path, "fresh")
    receipt = json.loads(receipt_path.read_text())
    assert [entry["job_ids"]["analysis"] for entry in receipt["workflows"]] == ["301", "302"]
    assert receipt["mass_equiv_max_substitutions"] == MASS_EQUIV_MAX_SUBSTITUTIONS
    assert receipt["fdp_report_job_id"] == "401"
    assert receipt["result"] == str(tmp_path / "fresh_fdp_stack.csv")


def test_report_submission_joins_analysis_dependencies(tmp_path, workflow_config, executor) -> None:
    executor.submit.return_value = SimpleNamespace(job_id="401_0")

    job_id = workflow._submit_fdp_reports(workflow_config, ("301", "302"), tmp_path, "fresh")

    assert job_id == "401"
    assert any(
        call.kwargs.get("slurm_dependency") == "afterok:301:302" for call in executor.update_parameters.call_args_list
    )
    executor.submit.assert_called_once_with(workflow._run_fdp_reports, tmp_path, "fresh")


def test_run_submits_one_coordinator_and_returns(tmp_path, monkeypatch, workflow_config, executor) -> None:
    sources = tmp_path / "sources"
    sources.mkdir()
    outputs = tmp_path / "outputs"
    contaminant_fasta = tmp_path / "contaminants.fasta"
    contaminant_fasta.write_text(">sp|P15636|API_ACHLY\nPEPTIDEK\n")
    proteome_dir = tmp_path / "proteomes"
    proteome_dir.mkdir()
    executor.submit.return_value = SimpleNamespace(job_id="501_0")
    generation = Mock()
    monkeypatch.setattr(workflow, "_run_generation", generation)
    monkeypatch.setattr(workflow, "_compose_workflow_config", Mock(return_value=workflow_config))
    monkeypatch.setattr(workflow, "validate_foreign_panel_inputs", Mock())
    monkeypatch.setattr(workflow, "validate_static_inputs", Mock())

    workflow.run(
        output_root=outputs,
        prediction_root=sources,
        proteome_dir=proteome_dir,
        contaminant_fastas=[contaminant_fasta],
        dataset="cross_species",
        cpu_partition="cpu",
        panel_prefix="fresh",
        include_shuffled=False,
    )

    executor.submit.assert_called_once_with(
        generation,
        outputs,
        sources,
        proteome_dir,
        (contaminant_fasta,),
        "cross_species",
        "cpu",
        "fresh",
        include_shuffled=False,
    )
    generation.assert_not_called()
    assert all(call.args[2] == sources for call in workflow.validate_foreign_panel_inputs.call_args_list)
    launch = json.loads((outputs / "fresh_launch.json").read_text())
    assert launch["coordinator_job_id"] == "501"
    assert launch["mass_equiv_max_substitutions"] == MASS_EQUIV_MAX_SUBSTITUTIONS
