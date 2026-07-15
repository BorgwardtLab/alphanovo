import json
from pathlib import Path

from alphanovo.cli import dia_search


def test_diann_validation_inference_profile_composes(hydra_config) -> None:
    config = hydra_config(
        config_name="inference",
        overrides=["+diann_validation=alphanovo"],
    )

    assert config.model.n_head == 8


def test_submit_pipeline_builds_six_stage_dependency_graph(hydra_config, monkeypatch, tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=lab_cohort_tryptic",
            f"paths.output_dir={output_dir}",
        ],
    )
    calls = []

    class Job:
        def __init__(self, job_id: str):
            self.job_id = job_id

    class FakeExecutor:
        def __init__(self, **kwargs):
            self.parameters = {}

        def update_parameters(self, **kwargs):
            self.parameters.update(kwargs)

        def submit(self, fn, *args):
            job_id = str(101 + len(calls))
            calls.append(("submit", self.parameters.copy(), fn, args))
            return Job(job_id)

        def map_array(self, fn, *iterables):
            job_id = str(101 + len(calls))
            calls.append(("array", self.parameters.copy(), fn, tuple(iterables)))
            return [Job(f"{job_id}_{index}") for index in range(len(iterables[0]))]

    monkeypatch.setattr(dia_search.submitit, "AutoExecutor", FakeExecutor)
    monkeypatch.setattr(
        dia_search,
        "validate_selected_steps",
        lambda config, steps: ([Path("a.hdf"), Path("b.hdf")], [Path("a.raw"), Path("b.raw")]),
    )
    inference_commands = []
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda command, **_kwargs: inference_commands.append(command),
    )

    job_ids = dia_search.submit_dia_search_pipeline(config, tmp_path)
    inference_job = calls[0]
    inference_job[2](
        inference_job[3][0][0],
        inference_job[3][1][0],
        inference_job[3][2][0],
    )

    assert list(job_ids) == [
        "inference",
        "extend_fasta",
        "speclib",
        "first_search",
        "second_search",
        "analysis",
    ]
    assert [kind for kind, *_rest in calls] == ["array", "submit", "submit", "array", "submit", "submit"]
    assert calls[0][1].get("slurm_dependency") is None
    assert [call[1].get("slurm_dependency") for call in calls[1:]] == [
        "afterok:101",
        "afterok:102",
        "afterok:103",
        "afterok:104",
        "afterok:105",
    ]
    assert calls[1][3][0].paths.predictions == [str(output_dir / "predictions" / "*_predictions.csv")]
    assert calls[4][3][2] == [Path("a.raw"), Path("b.raw")]
    assert "+diann_validation=alphanovo" in inference_commands[0]
    manifest = json.loads((output_dir / "dia_search_submission.json").read_text(encoding="utf-8"))
    assert manifest == {
        "status": "submitted",
        "selected_stages": [stage.value for stage in dia_search.DiaSearchStep],
        "job_ids": job_ids,
    }
