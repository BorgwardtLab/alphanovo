"""Panel-construction invariants for the cross-species entrapment experiment."""

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.entrapment.estimators import panel_sides
from alphanovo.entrapment.panels import (
    _explained_by_universe,
    _score_match,
    build_filter_reference,
    select_donor_predictions,
)
from experiments.entrapment import dia
from experiments.entrapment.dia import output_specs

SCORE_MIN = 0.75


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
    monkeypatch.setattr(dia.submitit, "AutoExecutor", lambda **kwargs: executor)
    return executor


@pytest.mark.parametrize(
    ("candidates", "universe", "explained"),
    [
        pytest.param({"PEPTIDEK", "WYVTMHFNQ"}, {"PEPTIDEK", "ACDEFGHKR"}, {"PEPTIDEK"}, id="exact"),
        pytest.param({"SAMPIERNK"}, {"SAMPIERGGK"}, {"SAMPIERNK"}, id="mass-equivalent-N-GG"),
        pytest.param({"VEIIANDQGNR"}, {"VEIIANDQGDR"}, {"VEIIANDQGNR"}, id="deamidated-target"),
        pytest.param({"VEIIANNQGNR"}, {"VEIIANDQGDR"}, {"VEIIANNQGNR"}, id="two-substitutions"),
        pytest.param({"VEIIANDQGDR"}, {"VEIIANDQGNR"}, set(), id="deamidation-directional"),
        pytest.param({"WYVTMHFNQ"}, {"PEPTIDEK"}, set(), id="foreign"),
        pytest.param({"WYVTMHFNQ"}, set(), set(), id="empty-universe"),
    ],
)
def test_universe_screen_removes_candidates_a_target_prediction_explains(candidates, universe, explained) -> None:
    """A candidate carrying a target prediction's mass hypothesis cannot entrap."""
    assert _explained_by_universe(candidates, universe) == explained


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


def test_filter_reference_namespaces_both_sources() -> None:
    reference = build_filter_reference({"sp|P1|SHARED": "PEPTIDEK"}, {"sp|P1|SHARED": "ACDEFGHK"})

    assert reference == {
        "target::sp|P1|SHARED": "PEPTIDEK",
        "contaminant::sp|P1|SHARED": "ACDEFGHK",
    }


def test_score_matching_is_deterministic_and_respects_the_request() -> None:
    target = {f"T{i}": SCORE_MIN + 0.001 * i for i in range(20)}
    candidates = {f"C{i}": SCORE_MIN + 0.001 * i for i in range(40)}

    first = _score_match(target, candidates, requested=len(target), score_min=SCORE_MIN)
    second = _score_match(target, candidates, requested=len(target), score_min=SCORE_MIN)

    assert first == second
    assert len(first) == len(target)
    assert len(set(first)) == len(first)
    assert set(first) <= set(candidates)


def test_score_matching_ignores_candidate_iteration_order() -> None:
    target = {f"T{i}": SCORE_MIN + 0.001 * i for i in range(20)}
    items = [(f"C{i}", SCORE_MIN + 0.001 * i) for i in range(40)]

    forward = _score_match(target, dict(items), requested=len(target), score_min=SCORE_MIN)
    backward = _score_match(target, dict(reversed(items)), requested=len(target), score_min=SCORE_MIN)

    assert forward == backward


def test_donor_predictions_keep_top_beams_at_the_target_cutoff(tmp_path) -> None:
    """A foreign panel draws from the donor's top beams that the target's cutoff would accept."""
    predictions = tmp_path / "donor_predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [1, 1, 2, 3],
            "uncalibrated_score": [0.9, 0.95, 0.8, 0.7],
            "calibrated_score": [0.8, 0.99, SCORE_MIN, 0.74],
            "beam_rank": [0, 1, 0, 0],
            "prec_mz": [500.0, 500.0, 600.0, 700.0],
            "peptide_prediction_detokenized": ["PEPTIDEK", "PEPTLDEK", "SAMPLERK", "LOWSCRK"],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK", "PEPTLDEK", "SAMPLERK", "LOWSCRK"],
            "sequence_with_bags": ["PEPTIDEK", "PEPTLDEK", "SAMPLERK", "LOWSCRK"],
        }
    ).to_csv(predictions, index=False)
    destination = tmp_path / "entrap_predictions.csv"

    select_donor_predictions(predictions, SCORE_MIN, destination)

    selected = pd.read_csv(destination)
    assert sorted(selected["peptide_prediction_detokenized_unmodified"]) == ["PEPTIDEK", "SAMPLERK"]


def test_fdp_sides_apply_the_minimum_length() -> None:
    receipt = {"T_A": ["PEPTIDEEK", "SHORTK"], "E_A": ["AGGGGGGGK", "AGGGK"]}

    target, entrap = panel_sides(receipt, min_length=9, max_length=None)

    assert target == {"PEPTIDEEK"}
    assert entrap == {"AGGGGGGGK"}


def test_final_report_depends_on_every_analysis_job(tmp_path, monkeypatch, workflow_config, executor) -> None:
    configs = [(tmp_path / "first", workflow_config), (tmp_path / "second", workflow_config)]
    submit_pipeline = Mock(
        side_effect=[
            {"speclib": "101", "search": "201", "analysis": "301"},
            {"speclib": "102", "search": "202", "analysis": "302"},
        ]
    )
    executor.submit.return_value = SimpleNamespace(job_id="401_0")
    monkeypatch.setattr(dia, "submit_dia_search_pipeline", submit_pipeline)

    report_job_id = dia._submit_workflows_and_reports(configs, tmp_path, "fresh", None)

    assert any(
        call.kwargs.get("slurm_dependency") == "afterok:301:302" for call in executor.update_parameters.call_args_list
    )
    executor.submit.assert_called_once_with(dia._run_fdp_reports, tmp_path, "fresh", None)
    assert report_job_id == "401"


def test_run_submits_the_generation_coordinator(tmp_path, monkeypatch, executor) -> None:
    sources = tmp_path / "sources"
    sources.mkdir()
    outputs = tmp_path / "outputs"
    contaminant_fasta = tmp_path / "contaminants.fasta"
    contaminant_fasta.write_text(">sp|P15636|API_ACHLY\nPEPTIDEK\n")
    proteome_dir = tmp_path / "proteomes"
    proteome_dir.mkdir()
    executor.submit.return_value = SimpleNamespace(job_id="501_0")
    monkeypatch.setattr(dia, "validate_foreign_panel_inputs", Mock())
    monkeypatch.setattr(dia, "validate_static_inputs", Mock())

    dia.run(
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
        dia._run_generation,
        outputs,
        sources,
        proteome_dir,
        (contaminant_fasta,),
        "cross_species",
        "cpu",
        "fresh",
        include_shuffled=False,
    )
    assert all(call.args[2] == sources for call in dia.validate_foreign_panel_inputs.call_args_list)
