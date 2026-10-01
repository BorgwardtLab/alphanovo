import json
from pathlib import Path

import pytest

from experiments.metaproteomics_explorations import package_mapping_pooled as pooled


@pytest.fixture
def relocated_execution(tmp_path: Path) -> tuple[dict, Path]:
    original_workflow = tmp_path / "removed" / "search.workflow"
    workflow = tmp_path / "shared" / "search.workflow"
    workflow.parent.mkdir()
    workflow.write_text("database.db-path=reference.fasta\n")
    command = ["fragpipe", "--workflow", str(original_workflow)]
    original = tmp_path / "original-completion.json"
    original.write_text(json.dumps({"command": command}))
    completion = {
        "command": command,
        "storage_relocation": {
            "original_manifest": pooled.runner.identity(original),
            "execution_paths": {str(original_workflow): pooled.runner.identity(workflow)},
        },
    }
    return completion, workflow


def test_relocated_search_validates_without_recreating_original_path(relocated_execution) -> None:
    completion, workflow = relocated_execution
    pooled._validate_execution_workflow(completion, workflow)
    assert not Path(completion["command"][-1]).exists()
    del completion["storage_relocation"]
    with pytest.raises(ValueError, match="does not use its bound workflow"):
        pooled._validate_execution_workflow(completion, workflow)


@pytest.mark.parametrize("tamper", ["command", "workflow", "original_manifest"])
def test_relocated_search_rejects_changed_execution_evidence(relocated_execution, tamper: str) -> None:
    completion, workflow = relocated_execution
    if tamper == "command":
        completion["command"][0] = "different-search-engine"
    elif tamper == "workflow":
        workflow.write_text("database.db-path=changed-reference.fasta\n")
    else:
        original = Path(completion["storage_relocation"]["original_manifest"]["path"])
        original.write_text("{}")
    with pytest.raises(ValueError):
        pooled._validate_execution_workflow(completion, workflow)
