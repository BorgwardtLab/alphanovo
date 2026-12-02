"""Scheduler dependencies of submitted workflow stages."""

from enum import StrEnum
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from alphanovo.cli import search


class Step(StrEnum):
    PREPARE = "prepare"
    ARRAY = "array"
    SIDE = "side"
    SUMMARY = "summary"


@pytest.fixture
def config(tmp_path):
    return OmegaConf.create(
        {
            "paths": {"output_dir": str(tmp_path)},
            "workflow": {"executor": {"folder": str(tmp_path / "logs")}, "stages": {step.value: {} for step in Step}},
        }
    )


@pytest.fixture
def executors(monkeypatch):
    executors = [Mock() for _ in Step]
    for index, executor in enumerate(executors, 100):
        executor.submit.return_value = Mock(job_id=str(index))
        executor.map_array.return_value = [Mock(job_id=f"{index}_0")]
    monkeypatch.setattr(search.submitit, "AutoExecutor", Mock(side_effect=executors))
    return executors


def _dependencies(executor: Mock) -> list[str]:
    return [call.kwargs["slurm_dependency"] for call in executor.update_parameters.call_args_list if call.kwargs]


def test_stages_wait_for_their_selected_prerequisites(config, executors):
    calls = {step: (Mock(), [(0,), (1,)] if step is Step.ARRAY else ()) for step in Step}
    dependencies = {Step.ARRAY: (Step.PREPARE,), Step.SIDE: (Step.PREPARE,), Step.SUMMARY: (Step.ARRAY, Step.SIDE)}
    job_ids = search.submit_stages(config, tuple(Step), calls, "jobs.json", dependencies)
    assert job_ids == {"prepare": "100", "array": "101", "side": "102", "summary": "103"}
    assert [_dependencies(executor) for executor in executors] == [
        [],
        ["afterok:100"],
        ["afterok:100"],
        ["afterok:101:102"],
    ]


def test_unselected_prerequisites_are_taken_as_complete(config, executors):
    calls = {step: (Mock(), ()) for step in Step}
    steps = (Step.SIDE, Step.SUMMARY)
    search.submit_stages(config, steps, calls, "jobs.json", {Step.SUMMARY: (Step.ARRAY, Step.SIDE)})
    assert [_dependencies(executor) for executor in executors[:2]] == [[], ["afterok:100"]]


def test_stages_without_a_graph_form_a_chain(config, executors):
    calls = {step: (Mock(), ()) for step in Step}
    search.submit_stages(config, tuple(Step), calls, "jobs.json")
    assert [_dependencies(executor) for executor in executors] == [
        [],
        ["afterok:100"],
        ["afterok:101"],
        ["afterok:102"],
    ]


def test_prerequisites_must_be_submitted_first(config, executors):
    calls = {step: (Mock(), ()) for step in Step}
    with pytest.raises(ValueError, match="before its prerequisites"):
        search.submit_stages(config, tuple(Step), calls, "jobs.json", {Step.PREPARE: (Step.SUMMARY,)})
