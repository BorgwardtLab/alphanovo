import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from experiments.plasma import personal_proteome_pipeline as pipeline


class FakeExecutor:
    def __init__(self, job_ids: list[str]) -> None:
        self.job_ids = job_ids
        self.calls: list[tuple[str, object, tuple[object, ...]]] = []

    def map_array(self, function: object, *iterables: list[object]) -> list[SimpleNamespace]:
        self.calls.append(("array", function, iterables))
        job_id = self.job_ids.pop(0)
        return [SimpleNamespace(job_id=f"{job_id}_{index}") for index in range(len(iterables[0]))]

    def submit(self, function: object, *arguments: object) -> SimpleNamespace:
        self.calls.append(("submit", function, arguments))
        return SimpleNamespace(job_id=self.job_ids.pop(0))


class FakeExecutorFactory:
    def __init__(self, job_ids: list[str]) -> None:
        self.job_ids = job_ids
        self.created: list[tuple[Path, dict[str, object], tuple[str, ...], FakeExecutor]] = []

    def __call__(
        self,
        folder: Path,
        parameters: dict[str, object],
        dependencies: tuple[str, ...],
    ) -> FakeExecutor:
        executor = FakeExecutor(self.job_ids)
        self.created.append((folder, dict(parameters), dependencies, executor))
        return executor


def _canonical_config(tmp_path: Path) -> pipeline.PipelineConfig:
    plasma_hdf = tmp_path / "hdf"
    plasma_hdf.mkdir()
    for donor in range(1, 19):
        (plasma_hdf / f"S{donor:02d}.hdf").touch()
    return pipeline.PipelineConfig(
        repository_root=tmp_path,
        output_root=tmp_path / "run",
        checkpoint=tmp_path / "model.ckpt",
        plasma_hdf=plasma_hdf,
        predictions=tmp_path / "predictions",
        cohort=tmp_path / "cohort",
        results=tmp_path / "results",
        ig_fasta=tmp_path / "ig_fasta",
        contaminant_fasta=tmp_path / "contaminants.fasta",
        figure_output=tmp_path / "figures",
    )


def _wgs_config(tmp_path: Path) -> pipeline.WgsConfig:
    manifest = tmp_path / "samples.txt"
    manifest.write_text("".join(f"s{donor:02d}\n" for donor in range(1, 20) if donor != 4), encoding="utf-8")
    return pipeline.WgsConfig(
        repository_root=tmp_path,
        output_root=tmp_path / "run",
        manifest=manifest,
        project_root=tmp_path / "project",
        genome=tmp_path / "genome.fna",
        vep_data=tmp_path / "vep",
        headers=tmp_path / "headers.txt",
        canonical_fasta=tmp_path / "canonical.fasta",
        pixi=tmp_path / "pixi",
        uv=tmp_path / "uv",
    )


def test_resource_profiles_match_migrated_wrappers() -> None:
    assert pipeline.INFERENCE_PARAMETERS == {
        "timeout_min": 240,
        "cpus_per_task": 8,
        "mem_gb": 64,
        "name": "plasma_inference",
        "slurm_partition": "p.hpcl91",
        "slurm_array_parallelism": 4,
        "slurm_gres": "gpu:h100:1",
        "slurm_additional_parameters": {"nice": "10000"},
    }
    assert pipeline.DIA_SCHEDULER_PARAMETERS == {
        "timeout_min": 30,
        "cpus_per_task": 1,
        "mem_gb": 4,
        "name": "plasma_dia_submit",
        "slurm_partition": "p.hpcl94c",
    }
    assert pipeline.POSTPROCESS_PARAMETERS == {
        "timeout_min": 960,
        "cpus_per_task": 18,
        "mem_gb": 200,
        "name": "plasma_postprocess",
        "slurm_partition": "p.hpcl94c",
    }
    assert pipeline.AIRR_PARAMETERS == {
        "timeout_min": 60,
        "cpus_per_task": 18,
        "mem_gb": 64,
        "name": "airr_fasta_cohort",
        "slurm_partition": "p.hpcl94c",
    }
    assert pipeline.WGS_VEP_PARAMETERS == {
        "timeout_min": 720,
        "cpus_per_task": 16,
        "mem_gb": 64,
        "name": "ppp_vep_maf",
        "slurm_partition": "p.hpcl94c",
    }
    assert pipeline.WGS_FASTA_PARAMETERS == {
        "timeout_min": 240,
        "cpus_per_task": 4,
        "mem_gb": 16,
        "name": "ppp_fasta",
        "slurm_partition": "p.hpcl94c",
    }
    assert pipeline.WGS_POSTPROCESS_PARAMETERS == {
        "timeout_min": 240,
        "cpus_per_task": 4,
        "mem_gb": 16,
        "name": "ppp_postprocess",
        "slurm_partition": "p.hpcl94c",
    }
    assert pipeline.NULL_PARAMETERS == {
        "timeout_min": 240,
        "cpus_per_task": 8,
        "mem_gb": 200,
        "name": "plasma_promiscuity_null",
        "slurm_partition": "p.hpcl94c",
    }
    assert pipeline.UNASSIGNED_PARAMETERS == {
        "timeout_min": 240,
        "cpus_per_task": 32,
        "mem_gb": 24,
        "name": "plasma_unassigned_peptide",
        "slurm_partition": "p.hpcl94c",
    }


def test_submit_pipeline_uses_inference_array_and_dependency(tmp_path: Path) -> None:
    config = _canonical_config(tmp_path)
    factory = FakeExecutorFactory(["101", "102"])

    job_ids = pipeline.submit_pipeline(config, executor_factory=factory)

    assert job_ids == {"inference": "101", "dia_scheduler": "102"}
    assert len(factory.created) == 2
    _, inference_parameters, inference_dependencies, inference_executor = factory.created[0]
    assert inference_dependencies == ()
    assert inference_parameters == pipeline.INFERENCE_PARAMETERS
    assert inference_executor.calls[0][0] == "array"
    assert len(inference_executor.calls[0][2][0]) == 18
    _, scheduler_parameters, scheduler_dependencies, scheduler_executor = factory.created[1]
    assert scheduler_dependencies == ("101",)
    assert scheduler_parameters == pipeline.DIA_SCHEDULER_PARAMETERS
    assert scheduler_executor.calls[0][1] is pipeline.schedule_dia_and_postprocess


def test_dia_scheduler_gates_postprocess_on_all_analyses(tmp_path: Path) -> None:
    config = _canonical_config(tmp_path)
    config.cohort.mkdir(parents=True)
    (config.cohort / "batch_submission.json").write_text(
        json.dumps({"job_ids_by_donor": {f"S{donor:02d}": {"analysis": str(200 + donor)} for donor in range(1, 19)}}),
        encoding="utf-8",
    )
    combined = config.cohort / "combined"
    combined.mkdir()
    (combined / "dia_search_submission.json").write_text(
        json.dumps({"job_ids": {"analysis": "301"}}),
        encoding="utf-8",
    )
    commands: list[tuple[str, ...]] = []
    factory = FakeExecutorFactory(["401"])

    postprocess_job_id = pipeline.schedule_dia_and_postprocess(
        config,
        executor_factory=factory,
        command_runner=lambda arguments, _root, _environment=None: commands.append(tuple(arguments)),
    )

    assert postprocess_job_id == "401"
    assert [command[:2] for command in commands[:3]] == [
        ("experiments.plasma.cohort_dia_search", "prepare"),
        ("experiments.plasma.cohort_dia_search", "manifest"),
        ("experiments.plasma.cohort_dia_search", "submit"),
    ]
    assert commands[3][0] == "scripts/dia_search.py"
    _, parameters, dependencies, executor = factory.created[0]
    assert parameters == pipeline.POSTPROCESS_PARAMETERS
    assert dependencies == (*tuple(str(200 + donor) for donor in range(1, 19)), "301")
    assert executor.calls[0][1] is pipeline.run_postprocess


def test_postprocess_runs_six_bcr_stages_then_figure(tmp_path: Path) -> None:
    config = _canonical_config(tmp_path)
    commands: list[tuple[str, ...]] = []

    pipeline.run_postprocess(
        config,
        command_runner=lambda arguments, _root, _environment=None: commands.append(tuple(arguments)),
    )

    assert [command[0] for command in commands] == [
        "experiments.plasma.bcr.01_aggregate_predictions",
        "experiments.plasma.bcr.02_classify_reference",
        "experiments.plasma.bcr.03_select_candidates",
        "experiments.plasma.bcr.04_match_repertoires",
        "experiments.plasma.bcr.05_place_regions",
        "experiments.plasma.bcr.06_compare_germline",
        "experiments.plasma.panels.figure4",
    ]


def test_airr_subcommand_uses_fake_executor_and_profile(tmp_path: Path) -> None:
    factory = FakeExecutorFactory(["501"])

    job_id = pipeline.submit_airr(
        tmp_path,
        tmp_path / "run",
        tmp_path / "airr",
        tmp_path / "fasta",
        "sequence_aa",
        executor_factory=factory,
    )

    assert job_id == "501"
    _, parameters, dependencies, executor = factory.created[0]
    assert parameters == pipeline.AIRR_PARAMETERS
    assert dependencies == ()
    assert executor.calls == [
        (
            "submit",
            pipeline.run_airr_build,
            (tmp_path, tmp_path / "airr", tmp_path / "fasta", "sequence_aa"),
        )
    ]


def test_wgs_subcommand_submits_array_then_afterok_chain(tmp_path: Path) -> None:
    config = _wgs_config(tmp_path)
    factory = FakeExecutorFactory(["601", "602", "603"])

    job_ids = pipeline.submit_wgs(config, executor_factory=factory)

    assert job_ids == {"vep": "601", "fasta": "602", "postprocess": "603"}
    assert len(factory.created) == 3
    _, vep_parameters, vep_dependencies, vep_executor = factory.created[0]
    assert vep_parameters == pipeline.WGS_VEP_PARAMETERS
    assert vep_dependencies == ()
    assert vep_executor.calls[0][0] == "array"
    assert len(vep_executor.calls[0][2][0]) == 18
    assert len(vep_executor.calls[0][2][1]) == 18
    _, fasta_parameters, fasta_dependencies, fasta_executor = factory.created[1]
    assert fasta_parameters == pipeline.WGS_FASTA_PARAMETERS
    assert fasta_dependencies == ("601",)
    assert fasta_executor.calls[0][1] is pipeline.run_wgs_fasta
    _, post_parameters, post_dependencies, post_executor = factory.created[2]
    assert post_parameters == pipeline.WGS_POSTPROCESS_PARAMETERS
    assert post_dependencies == ("602",)
    assert post_executor.calls[0][1] is pipeline.run_wgs_postprocess


def test_null_subcommand_uses_fake_executor_and_profile(tmp_path: Path) -> None:
    config = pipeline.NullConfig(
        repository_root=tmp_path,
        output_root=tmp_path / "run",
        search_dir=tmp_path / "search",
        ig_manifest=tmp_path / "ig.tsv",
        predictions=tmp_path / "predictions",
        out_dir=tmp_path / "null",
        replicates=10,
        seed=12345,
    )
    factory = FakeExecutorFactory(["701"])

    job_id = pipeline.submit_null(config, executor_factory=factory)

    assert job_id == "701"
    _, parameters, dependencies, executor = factory.created[0]
    assert parameters == pipeline.NULL_PARAMETERS
    assert dependencies == ()
    assert executor.calls == [("submit", pipeline.run_repertoire_null, (config,))]


def test_unassigned_subcommand_uses_fake_executor_and_profile(tmp_path: Path) -> None:
    config = pipeline.UnassignedConfig(
        repository_root=tmp_path,
        output_root=tmp_path / "run",
        origins=tmp_path / "origins.tsv",
        search_dir=tmp_path / "search",
        reference_fasta=tmp_path / "reference.fasta",
        ig_manifest=tmp_path / "ig.tsv",
        database_dir=tmp_path / "databases",
        sequence_match_dir=tmp_path / "matches",
        origin="unassigned",
    )
    factory = FakeExecutorFactory(["801"])

    job_id = pipeline.submit_unassigned(config, executor_factory=factory)

    assert job_id == "801"
    _, parameters, dependencies, executor = factory.created[0]
    assert parameters == pipeline.UNASSIGNED_PARAMETERS
    assert dependencies == ()
    assert executor.calls == [("submit", pipeline.run_unassigned, (config,))]


@pytest.mark.parametrize("command", ["canonical", "airr", "wgs", "null", "unassigned"])
def test_subcommand_help_never_submits_jobs(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    def forbidden_executor(*_args: object, **_kwargs: object) -> None:
        pytest.fail("CLI help attempted a real scheduler submission")

    monkeypatch.setattr(pipeline, "_slurm_executor", forbidden_executor)

    result = CliRunner().invoke(pipeline.app, [command, "--help"])

    assert result.exit_code == 0, result.output
