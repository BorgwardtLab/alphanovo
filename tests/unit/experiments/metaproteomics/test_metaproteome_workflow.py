"""Stage chain that ``submit`` queues for Figure 5."""

from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from experiments.metaproteomics_explorations import metaproteome_workflow as workflow

Stage = workflow.Stage


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls = []

    def submit(config, steps, stage_calls, manifest_name):
        calls.append({"steps": steps, "stage_calls": stage_calls, "manifest_name": manifest_name})
        return {step.value: "42" for step in steps}

    monkeypatch.setattr(workflow, "submit_stages", submit)
    return calls


@pytest.fixture
def config(tmp_path: Path, cohort_path: Path) -> DictConfig:
    config = OmegaConf.load(Path(workflow.__file__).with_name("metaproteome.yaml"))
    config.cohort = str(cohort_path)
    config.paths.output_dir = str(tmp_path / "run")
    return config


@pytest.mark.parametrize("reused", [False, True])
def test_submit_queues_the_chain_with_one_task_per_discovery_set_and_search(
    tmp_path, config, submitted, search_names, reused
):
    config.reference_searches = str(tmp_path / "earlier") if reused else None
    workflow.submit(config)

    (call,) = submitted
    steps = [stage for stage in Stage if not (reused and stage == Stage.REFERENCE_SEARCH)]
    arrays = {
        Stage.REFERENCE_SEARCH: [(Stage.REFERENCE_SEARCH, name) for name in search_names[False]],
        Stage.CANDIDATES: [(Stage.CANDIDATES, None, scope) for scope in ("pooled", "all12", "A", "B", "C")],
        Stage.SEARCH: [(Stage.SEARCH, name) for name in search_names[True]],
    }
    assert list(call["steps"]) == steps
    assert call["stage_calls"] == {stage.value: (workflow._run_job, arrays.get(stage, (stage,))) for stage in steps}
    assert call["manifest_name"] == "submitted_jobs.json"


def test_submit_one_search_queues_a_single_task(config, submitted):
    config.workflow.only_stage = "search"
    config.workflow.search_name = "all12_B"
    jobs = workflow.submit(config)

    (call,) = submitted
    assert jobs == {"search": "42"}
    assert call["steps"] == (Stage.SEARCH,)
    assert call["stage_calls"]["search"][1] == [(Stage.SEARCH, "all12_B")]
    assert call["manifest_name"] == "submitted_search.json"


def test_resumed_chain_searches_only_the_named_search(config, submitted):
    config.workflow.from_stage = "prepare"
    config.workflow.search_name = "pooled_augmented"
    workflow.submit(config)

    (call,) = submitted
    assert call["steps"] == tuple(Stage)[list(Stage).index(Stage.PREPARE) :]
    assert call["stage_calls"]["search"][1] == [(Stage.SEARCH, "pooled_augmented")]


@pytest.mark.parametrize(
    ("from_stage", "search_name", "message"),
    [("prepare", "pooled_standard", "not a search of stage search"), ("report", "pooled_augmented", "needs a")],
)
def test_search_name_must_name_a_search_of_a_selected_search_stage(config, submitted, from_stage, search_name, message):
    config.workflow.from_stage = from_stage
    config.workflow.search_name = search_name
    with pytest.raises(ValueError, match=message):
        workflow.submit(config)
    assert not submitted
