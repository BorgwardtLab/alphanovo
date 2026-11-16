"""Stage chain that ``submit`` queues for Figure 5."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from experiments.metaproteomics_explorations import metaproteome_workflow as workflow

Stage = workflow.Stage
REFERENCE_SEARCHES = ["pooled_standard", "crossfit_A_standard", "crossfit_B_standard", "crossfit_C_standard"]
EXPANDED_SEARCHES = [
    "pooled_augmented",
    "crossfit_A_augmented",
    "crossfit_B_augmented",
    "crossfit_C_augmented",
    "all12_A",
    "all12_B",
    "all12_C",
]


@pytest.fixture
def submitted(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls = []

    def submit(config, steps, stage_calls, manifest_path):
        calls.append({"steps": steps, "stage_calls": stage_calls, "manifest_path": manifest_path})
        return {step.value: "42" for step in steps}

    monkeypatch.setattr(workflow, "submit_stages", submit)
    return calls


@pytest.fixture
def write_config(tmp_path, cohort_path, metaproteome_config):
    def write(reference_searches: str | None) -> Path:
        path = tmp_path / "metaproteome.yaml"
        config = {
            **metaproteome_config,
            "cohort": str(cohort_path),
            "output_root": str(tmp_path / "run"),
            "reference_searches": reference_searches,
        }
        OmegaConf.save(OmegaConf.create(config), path)
        return path

    return write


def invoke_submit(config: Path, *arguments: str) -> None:
    result = CliRunner().invoke(workflow.app, ["submit", "--config", str(config), *arguments])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("reused", [False, True])
def test_submit_queues_the_chain_with_one_task_per_discovery_set_and_search(tmp_path, write_config, submitted, reused):
    invoke_submit(write_config(str(tmp_path / "earlier") if reused else None))

    (call,) = submitted
    steps = [stage for stage in Stage if not (reused and stage == Stage.REFERENCE_SEARCH)]
    arrays = {
        Stage.REFERENCE_SEARCH: [(Stage.REFERENCE_SEARCH, name) for name in REFERENCE_SEARCHES],
        Stage.CANDIDATES: [(Stage.CANDIDATES, None, scope) for scope in ("pooled", "all12", "A", "B", "C")],
        Stage.SEARCH: [(Stage.SEARCH, name) for name in EXPANDED_SEARCHES],
    }
    assert list(call["steps"]) == steps
    assert call["stage_calls"] == {stage.value: (workflow._run_job, arrays.get(stage, (stage,))) for stage in steps}
    assert call["manifest_path"] == tmp_path / "run" / "submitted_jobs.json"


def test_submit_one_search_queues_a_single_task(tmp_path, write_config, submitted):
    invoke_submit(write_config(None), "--stage", "search", "--search-name", "all12_B")

    (call,) = submitted
    assert call["steps"] == (Stage.SEARCH,)
    assert call["stage_calls"]["search"][1] == [(Stage.SEARCH, "all12_B")]
    assert call["manifest_path"] == tmp_path / "run" / "submitted_search.json"
