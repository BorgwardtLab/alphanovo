import json
import subprocess
from pathlib import Path

import pytest

from alphanovo.cli import dia_search


@pytest.fixture
def dia_config(hydra_config, tmp_path: Path):
    return hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"paths.output_dir={tmp_path / 'out'}",
        ],
    )


@pytest.fixture
def submit_recorder(monkeypatch):
    calls = []
    state = {"fail_on": None, "executors": []}

    class Job:
        def __init__(self, job_id: str):
            self.job_id = job_id

    class FakeExecutor:
        def __init__(self, **kwargs):
            self.constructor_kwargs = kwargs
            self.parameters = {}
            state["executors"].append(self)

        def update_parameters(self, **kwargs):
            self.parameters.update(kwargs)

        def _job_id(self) -> str:
            if len(calls) == state["fail_on"]:
                raise RuntimeError("submission failed")
            return str(101 + len(calls))

        def submit(self, fn, *args):
            job_id = self._job_id()
            calls.append(
                {
                    "kind": "submit",
                    "parameters": self.parameters.copy(),
                    "fn": fn,
                    "args": args,
                }
            )
            return Job(job_id)

        def map_array(self, fn, *iterables):
            job_id = self._job_id()
            calls.append(
                {
                    "kind": "array",
                    "parameters": self.parameters.copy(),
                    "fn": fn,
                    "iterables": tuple(iterables),
                }
            )
            return [Job(f"{job_id}_{index}") for index in range(len(iterables[0]))]

    monkeypatch.setattr(dia_search.submitit, "AutoExecutor", FakeExecutor)
    return calls, state


@pytest.mark.parametrize(
    ("from_stage", "expected"),
    [
        ("inference", list(dia_search.DiaSearchStep)),
        ("extend_fasta", list(dia_search.DiaSearchStep)[1:]),
        ("speclib", list(dia_search.DiaSearchStep)[2:]),
        ("first_search", list(dia_search.DiaSearchStep)[3:]),
        ("second_search", list(dia_search.DiaSearchStep)[4:]),
        ("analysis", [dia_search.DiaSearchStep.ANALYSIS]),
    ],
)
def test_select_steps_returns_fixed_pipeline_suffix(dia_config, from_stage, expected) -> None:
    dia_config.workflow.from_stage = from_stage

    assert list(dia_search.select_steps(dia_config)) == expected


@pytest.mark.parametrize("only_stage", list(dia_search.DiaSearchStep))
def test_select_steps_returns_only_requested_stage(dia_config, only_stage) -> None:
    dia_config.workflow.only_stage = only_stage.value

    assert dia_search.select_steps(dia_config) == (only_stage,)


def test_select_steps_rejects_unknown_stage(dia_config) -> None:
    dia_config.workflow.from_stage = "unknown"

    with pytest.raises(ValueError, match=r"Unknown DIA search stage for workflow\.from_stage"):
        dia_search.select_steps(dia_config)


def test_select_steps_rejects_conflicting_selectors(dia_config) -> None:
    dia_config.workflow.from_stage = "speclib"
    dia_config.workflow.only_stage = "analysis"

    with pytest.raises(ValueError, match="cannot both select non-default stages"):
        dia_search.select_steps(dia_config)


def test_stage_config_contains_resources_not_dependencies(dia_config) -> None:
    assert list(dia_config.workflow.stages) == [step.value for step in dia_search.DIA_SEARCH_STEPS]
    assert all("depends_on" not in dia_config.workflow.stages[step.value] for step in dia_search.DIA_SEARCH_STEPS)


def test_submitit_executor_translates_hydra_launcher(dia_config, submit_recorder) -> None:
    executor = dia_search.submitit_executor(
        dia_config.workflow.stages.inference.launcher,
        dependencies=("123", "456"),
    )

    assert executor.constructor_kwargs == {
        "cluster": "slurm",
        "folder": str(Path(dia_config.paths.output_dir) / "logs" / "submitit" / "%j"),
        "slurm_max_num_timeout": 0,
    }
    assert executor.parameters["cpus_per_task"] == 10
    assert executor.parameters["slurm_partition"] == "p.hpcl91"
    assert executor.parameters["slurm_gpus_per_task"] == 1
    assert executor.parameters["slurm_array_parallelism"] == 10
    assert executor.parameters["slurm_dependency"] == "afterok:123:456"


def test_submit_pipeline_builds_fixed_six_stage_chain(
    dia_config,
    monkeypatch,
    submit_recorder,
) -> None:
    calls, _state = submit_recorder
    hdf_files = [Path("a.hdf"), Path("b.hdf")]
    raw_files = [Path("a.raw"), Path("b.raw")]
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: (hdf_files, raw_files))

    job_ids = dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert list(job_ids) == [step.value for step in dia_search.DIA_SEARCH_STEPS]
    assert [call["kind"] for call in calls] == ["array", "submit", "submit", "array", "submit", "submit"]
    assert calls[0]["parameters"].get("slurm_dependency") is None
    assert [call["parameters"].get("slurm_dependency") for call in calls[1:]] == [
        "afterok:101",
        "afterok:102",
        "afterok:103",
        "afterok:104",
        "afterok:105",
    ]
    assert calls[0]["iterables"][2] == hdf_files
    assert calls[3]["iterables"][1] == raw_files
    assert calls[4]["args"][2] == raw_files
    assert calls[1]["args"][0].paths.predictions == [
        str(Path(dia_config.paths.output_dir) / "predictions" / "*_predictions.csv")
    ]
    manifest = json.loads(
        (Path(dia_config.paths.output_dir) / "dia_search_submission.json").read_text(encoding="utf-8")
    )
    assert manifest == {
        "status": "submitted",
        "selected_stages": [step.value for step in dia_search.DIA_SEARCH_STEPS],
        "job_ids": job_ids,
    }


def test_submit_pipeline_chains_only_selected_suffix(dia_config, monkeypatch, submit_recorder) -> None:
    calls, _state = submit_recorder
    dia_config.workflow.from_stage = "first_search"
    monkeypatch.setattr(
        dia_search,
        "validate_selected_steps",
        lambda config, steps: ([], [Path("a.raw"), Path("b.raw")]),
    )

    job_ids = dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert list(job_ids) == ["first_search", "second_search", "analysis"]
    assert [call["parameters"].get("slurm_dependency") for call in calls] == [
        None,
        "afterok:101",
        "afterok:102",
    ]


def test_submit_pipeline_isolates_single_stage(dia_config, monkeypatch, submit_recorder) -> None:
    calls, _state = submit_recorder
    dia_config.workflow.only_stage = "analysis"
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: ([], []))

    job_ids = dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert job_ids == {"analysis": "101"}
    assert len(calls) == 1
    assert calls[0]["fn"] is dia_search._run_analysis_job
    assert calls[0]["parameters"].get("slurm_dependency") is None


def test_submit_pipeline_records_partial_submission(dia_config, monkeypatch, submit_recorder) -> None:
    calls, state = submit_recorder
    state["fail_on"] = 2
    monkeypatch.setattr(
        dia_search,
        "validate_selected_steps",
        lambda config, steps: ([Path("a.hdf")], [Path("a.raw")]),
    )

    with pytest.raises(RuntimeError, match="submission failed"):
        dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert len(calls) == 2
    manifest = json.loads(
        (Path(dia_config.paths.output_dir) / "dia_search_submission.json").read_text(encoding="utf-8")
    )
    assert manifest == {
        "status": "partial",
        "selected_stages": [step.value for step in dia_search.DIA_SEARCH_STEPS],
        "job_ids": {"inference": "101", "extend_fasta": "102"},
    }


def test_inference_job_uses_dataset_overrides(dia_config, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )

    dia_search._run_inference_job(dia_config, Path("/repository"), Path("sample.hdf"))

    command, kwargs = calls[0]
    assert command[:5] == ["uv", "run", "--no-sync", "python", "scripts/inference.py"]
    assert "data.dataset_type=in_memory" in command
    assert "loaders.val_batch_size=32" in command
    assert "inference.peak_path=sample.hdf" in command
    assert kwargs == {"cwd": Path("/repository"), "check": True}


def test_build_diann_command_hla_first_search(dia_config) -> None:
    command = dia_search.build_diann_command(
        dia_config,
        dia_search.DiaSearchStep.FIRST_SEARCH,
        [Path("sample.raw")],
    )

    assert command[command.index("--threads") + 1] == "10"
    assert command[command.index("--cut") + 1] == dia_search.ALL_20_CUT
    assert command.count("--mod") == 2
    assert command[-2:] == ["--f", "sample.raw"]
    assert "--reanalyse" not in command
    assert "--gen-spec-lib" not in command


def test_build_diann_command_tryptic_second_search(hydra_config, tmp_path: Path) -> None:
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=lab_cohort_tryptic",
            f"paths.output_dir={tmp_path / 'out'}",
            "diann.use_quant=true",
        ],
    )

    command = dia_search.build_diann_command(
        config,
        dia_search.DiaSearchStep.SECOND_SEARCH,
        [Path("a.raw"), Path("b.raw")],
    )

    variable_mods = [value for index, value in enumerate(command) if command[index - 1] == "--var-mod"]
    assert command[command.index("--threads") + 1] == "64"
    assert command[command.index("--cut") + 1] == "K*,R*"
    assert variable_mods == list(dia_search.DIANN_VAR_MOD_VALUES.values())
    assert "--unimod4" in command
    assert "--met-excision" in command
    assert "--reanalyse" in command
    assert "--gen-spec-lib" in command
    assert "--use-quant" in command
    assert command[-4:] == ["--f", "a.raw", "--f", "b.raw"]


def test_diann_environment_adds_configured_dotnet_root(dia_config) -> None:
    dia_config.tools.dotnet_root = "/dotnet"

    environment = dia_search.diann_environment(dia_config, {"PATH": "/usr/bin", "KEEP": "yes"})

    assert environment == {
        "PATH": f"/dotnet{dia_search.os.pathsep}/dotnet/tools{dia_search.os.pathsep}/usr/bin",
        "KEEP": "yes",
        "LC_ALL": "C",
        "DOTNET_ROOT": "/dotnet",
    }


def test_read_diann_version_parses_stderr(monkeypatch) -> None:
    result = subprocess.CompletedProcess(
        args=["diann", "--version"],
        returncode=0,
        stdout="",
        stderr="DIA-NN 2.3.2 Academia\n",
    )
    monkeypatch.setattr(dia_search.subprocess, "run", lambda *args, **kwargs: result)

    assert dia_search._read_diann_version(Path("diann")) == "2.3.2"


def _configure_second_search_restart(dia_config, tmp_path: Path) -> list[Path]:
    raw_files = [tmp_path / "a.raw", tmp_path / "b.raw"]
    for raw_file in raw_files:
        raw_file.write_bytes(b"")
    dia_files = tmp_path / "dia.csv"
    dia_files.write_text(
        "run,path\n" + "".join(f"{index},{path}\n" for index, path in enumerate(raw_files)),
        encoding="utf-8",
    )
    diann_exe = tmp_path / "diann"
    diann_exe.write_bytes(b"")
    output_dir = Path(dia_config.paths.output_dir)
    output_dir.mkdir(parents=True)
    (output_dir / "extended.fasta").write_text(">protein\nPEPTIDE\n", encoding="utf-8")
    (output_dir / "speclib.tsv").write_text("", encoding="utf-8")
    search_dir = output_dir / f"search_{dia_files.stem}_diann"
    search_dir.mkdir()
    for raw_file in raw_files:
        (search_dir / f"{raw_file.name}.tsv").write_text("", encoding="utf-8")
    dia_config.paths.dia_files = str(dia_files)
    dia_config.tools.diann_exe = str(diann_exe)
    dia_config.diann.use_quant = True
    return raw_files


def test_second_search_restart_requires_quant_files(dia_config, monkeypatch, tmp_path: Path) -> None:
    raw_files = _configure_second_search_restart(dia_config, tmp_path)
    monkeypatch.setattr(dia_search, "_assert_supported_diann_version", lambda path: None)
    steps = (dia_search.DiaSearchStep.SECOND_SEARCH,)

    with pytest.raises(FileNotFoundError, match=r"Expected at least 2 first-search \.quant files"):
        dia_search.validate_selected_steps(dia_config, steps)

    quant_dir = dia_search._diann_search_dir(dia_config) / ".dia"
    quant_dir.mkdir()
    (quant_dir / "first.quant").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="found 1"):
        dia_search.validate_selected_steps(dia_config, steps)

    (quant_dir / "second.quant").write_bytes(b"")
    assert dia_search.validate_selected_steps(dia_config, steps) == ([], raw_files)


def test_validate_selected_steps_rejects_duplicate_raw_basenames(dia_config, tmp_path: Path) -> None:
    first = tmp_path / "first" / "sample.raw"
    second = tmp_path / "second" / "sample.raw"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"")
    second.write_bytes(b"")
    dia_files = tmp_path / "dia.csv"
    dia_files.write_text(f"run,path\n0,{first}\n1,{second}\n", encoding="utf-8")
    dia_config.paths.dia_files = str(dia_files)

    with pytest.raises(ValueError, match=r"DIA input basenames must be unique: sample\.raw"):
        dia_search.validate_selected_steps(dia_config, (dia_search.DiaSearchStep.FIRST_SEARCH,))
