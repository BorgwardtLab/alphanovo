import json
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from alphanovo.cli import dia_search

EXPECTED_STAGE_NAMES = (
    "inference",
    "extend_fasta",
    "speclib",
    "first_search",
    "second_search",
    "analysis",
)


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
    state = {"fail_on": None}

    class Job:
        def __init__(self, job_id: str):
            self.job_id = job_id

    class FakeExecutor:
        def __init__(self, **kwargs):
            self.constructor_kwargs = kwargs
            self.parameters = {}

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


def test_select_steps_contract(dia_config) -> None:
    assert dia_search.select_steps(dia_config) == dia_search.DIA_SEARCH_STEPS

    dia_config.workflow.from_stage = "first_search"
    assert dia_search.select_steps(dia_config) == (
        dia_search.DiaSearchStep.FIRST_SEARCH,
        dia_search.DiaSearchStep.SECOND_SEARCH,
        dia_search.DiaSearchStep.ANALYSIS,
    )

    dia_config.workflow.from_stage = "inference"
    dia_config.workflow.only_stage = "analysis"
    assert dia_search.select_steps(dia_config) == (dia_search.DiaSearchStep.ANALYSIS,)


def test_select_steps_rejects_invalid_selectors(dia_config) -> None:
    dia_config.workflow.from_stage = "unknown"
    with pytest.raises(ValueError, match=r"Unknown DIA search stage for workflow\.from_stage"):
        dia_search.select_steps(dia_config)

    dia_config.workflow.from_stage = "inference"
    dia_config.workflow.only_stage = "unknown"
    with pytest.raises(ValueError, match=r"Unknown DIA search stage for workflow\.only_stage"):
        dia_search.select_steps(dia_config)

    dia_config.workflow.from_stage = "speclib"
    dia_config.workflow.only_stage = "analysis"
    with pytest.raises(ValueError, match="cannot both select non-default stages"):
        dia_search.select_steps(dia_config)


def test_submitit_executor_translates_hydra_launcher(submit_recorder, tmp_path: Path) -> None:
    launcher = OmegaConf.create(
        {
            "_target_": "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher",
            "submitit_folder": str(tmp_path / "%j"),
            "timeout_min": 30,
            "cpus_per_task": 4,
            "gpus_per_node": None,
            "partition": "p.cpu",
            "max_num_timeout": 2,
            "additional_parameters": {"nodelist": "node01"},
            "array_parallelism": 7,
        }
    )

    executor = dia_search.submitit_executor(launcher, dependencies=("123", "456"))

    assert executor.constructor_kwargs == {
        "cluster": "slurm",
        "folder": str(tmp_path / "%j"),
        "slurm_max_num_timeout": 2,
    }
    assert executor.parameters["timeout_min"] == 30
    assert executor.parameters["cpus_per_task"] == 4
    assert executor.parameters["slurm_partition"] == "p.cpu"
    assert executor.parameters["slurm_additional_parameters"] == {"nodelist": "node01"}
    assert executor.parameters["slurm_array_parallelism"] == 7
    assert executor.parameters["slurm_dependency"] == "afterok:123:456"
    assert "slurm_gpus_per_node" not in executor.parameters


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

    assert tuple(job_ids) == EXPECTED_STAGE_NAMES
    assert [call["kind"] for call in calls] == ["array", "submit", "submit", "array", "submit", "submit"]
    assert [call["fn"] for call in calls] == [
        dia_search._run_inference_job,
        dia_search._run_extend_fasta_job,
        dia_search._run_speclib_job,
        dia_search._run_first_search_job,
        dia_search._run_second_search_job,
        dia_search._run_analysis_job,
    ]
    assert [call["parameters"].get("slurm_dependency") for call in calls] == [
        None,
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
        "selected_stages": list(EXPECTED_STAGE_NAMES),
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


def test_submit_pipeline_records_partial_submission(dia_config, monkeypatch, submit_recorder) -> None:
    _calls, state = submit_recorder
    state["fail_on"] = 2
    monkeypatch.setattr(
        dia_search,
        "validate_selected_steps",
        lambda config, steps: ([Path("a.hdf")], [Path("a.raw")]),
    )

    with pytest.raises(RuntimeError, match="submission failed"):
        dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    manifest = json.loads(
        (Path(dia_config.paths.output_dir) / "dia_search_submission.json").read_text(encoding="utf-8")
    )
    assert manifest == {
        "status": "partial",
        "selected_stages": list(EXPECTED_STAGE_NAMES),
        "job_ids": {"inference": "101", "extend_fasta": "102"},
    }


def test_inference_job_forwards_dataset_overrides(dia_config, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )

    dia_search._run_inference_job(dia_config, Path("/repository"), Path("sample.hdf"))

    command, kwargs = calls[0]
    assert command[:5] == ["uv", "run", "--no-sync", "python", "scripts/inference.py"]
    assert list(dia_config.inference.hydra_overrides) == [
        "data.dataset_type=in_memory",
        "loaders.val_batch_size=32",
    ]
    assert command[5:7] == list(dia_config.inference.hydra_overrides)
    assert f"inference.model.checkpoint={dia_config.paths.checkpoint}" in command
    assert f"inference.output_path={Path(dia_config.paths.output_dir) / 'predictions'}" in command
    assert "inference.peak_path=sample.hdf" in command
    assert kwargs == {"cwd": Path("/repository"), "check": True}


def test_build_diann_command_for_hla_first_search(hydra_config, tmp_path: Path) -> None:
    config = hydra_config(
        config_name="dia_search",
        overrides=["dia_search/dataset=humanp1", f"paths.output_dir={tmp_path / 'hla'}"],
    )
    raw_file = Path("sample.raw")

    command = dia_search.build_diann_command(
        config,
        dia_search.DiaSearchStep.FIRST_SEARCH,
        [raw_file],
    )
    search_dir = dia_search._diann_search_dir(config)

    mods = [command[index + 1] for index, argument in enumerate(command) if argument == "--mod"]
    assert command[0] == str(config.tools.diann_exe)
    assert command[command.index("--threads") + 1] == str(config.workflow.stages.first_search.launcher.cpus_per_task)
    assert command[command.index("--cut") + 1] == dia_search.ALL_20_CUT
    assert mods == ["Cysteinyl,119.004099", "Cysteinyl@C,119.004099"]
    assert command[command.index("--out") + 1] == str(search_dir / f"{raw_file.name}.tsv")
    assert command[command.index("--lib") + 1] == str(Path(config.paths.output_dir) / "speclib.tsv")
    assert command[command.index("--fasta") + 1] == str(Path(config.paths.output_dir) / "extended.fasta")
    assert command[-2:] == ["--f", str(raw_file)]
    assert "--gen-spec-lib" not in command
    assert "--reanalyse" not in command
    assert "--use-quant" not in command


def test_build_diann_command_for_tryptic_second_search(hydra_config, tmp_path: Path) -> None:
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=lab_cohort_tryptic",
            f"paths.output_dir={tmp_path / 'tryptic'}",
            "diann.use_quant=true",
        ],
    )
    raw_files = [Path("a.raw"), Path("b.raw")]

    command = dia_search.build_diann_command(
        config,
        dia_search.DiaSearchStep.SECOND_SEARCH,
        raw_files,
    )
    search_dir = dia_search._diann_search_dir(config)

    variable_mods = [command[index + 1] for index, argument in enumerate(command) if argument == "--var-mod"]
    assert command[0] == str(config.tools.diann_exe)
    assert command[command.index("--threads") + 1] == str(config.workflow.stages.second_search.launcher.cpus_per_task)
    assert command[command.index("--cut") + 1] == "K*,R*"
    assert variable_mods == list(dia_search.DIANN_VAR_MOD_VALUES.values())
    assert command[command.index("--out") + 1] == str(search_dir / "report.tsv")
    assert command[command.index("--lib") + 1] == str(Path(config.paths.output_dir) / "speclib.tsv")
    assert command[command.index("--fasta") + 1] == str(Path(config.paths.output_dir) / "extended.fasta")
    assert command[-4:] == ["--f", str(raw_files[0]), "--f", str(raw_files[1])]
    assert "--gen-spec-lib" in command
    assert "--reanalyse" in command
    assert "--use-quant" in command
    assert "--unimod4" in command
    assert "--met-excision" in command


def test_diann_environment_contract(dia_config) -> None:
    dia_config.tools.dotnet_root = None
    environment = dia_search.diann_environment(dia_config, {"PATH": "/usr/bin", "KEEP": "yes"})
    assert environment == {"PATH": "/usr/bin", "KEEP": "yes", "LC_ALL": "C"}

    dia_config.tools.dotnet_root = "/dotnet"
    environment = dia_search.diann_environment(dia_config, {"PATH": "/usr/bin", "KEEP": "yes"})
    assert environment["KEEP"] == "yes"
    assert environment["LC_ALL"] == "C"
    assert environment["DOTNET_ROOT"] == "/dotnet"
    assert environment["PATH"].split(dia_search.os.pathsep) == ["/dotnet", "/dotnet/tools", "/usr/bin"]


def test_diann_version_contract(monkeypatch) -> None:
    for stdout, stderr in [("DIA-NN 2.3.2\n", ""), ("", "DIA-NN 2.3.2\n")]:
        result = subprocess.CompletedProcess(["diann", "--version"], 0, stdout, stderr)
        monkeypatch.setattr(dia_search.subprocess, "run", lambda *args, result=result, **kwargs: result)
        assert dia_search._read_diann_version(Path("diann")) == "2.3.2"

    result = subprocess.CompletedProcess(["diann", "--version"], 0, "unknown version\n", "")
    monkeypatch.setattr(dia_search.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match="Could not determine DIA-NN version"):
        dia_search._read_diann_version(Path("diann"))

    monkeypatch.setattr(dia_search, "_read_diann_version", lambda path: "2.3.2")
    dia_search._assert_supported_diann_version(Path("diann"))
    monkeypatch.setattr(dia_search, "_read_diann_version", lambda path: "2.4.0")
    with pytest.raises(ValueError, match=r"DIA-NN 2\.3\.x is required"):
        dia_search._assert_supported_diann_version(Path("diann"))


def _configure_second_search_restart(dia_config, tmp_path: Path) -> tuple[list[Path], Path]:
    raw_files = [tmp_path / "a.raw", tmp_path / "b.raw"]
    for raw_file in raw_files:
        raw_file.touch()
    dia_files = tmp_path / "dia.csv"
    dia_files.write_text(
        "run,path\n" + "".join(f"{index},{path}\n" for index, path in enumerate(raw_files)),
        encoding="utf-8",
    )
    diann_exe = tmp_path / "diann"
    diann_exe.touch()
    output_dir = Path(dia_config.paths.output_dir)
    output_dir.mkdir(parents=True)
    (output_dir / "extended.fasta").touch()
    (output_dir / "speclib.tsv").touch()
    search_dir = output_dir / f"search_{dia_files.stem}_diann"
    search_dir.mkdir()
    for raw_file in raw_files:
        (search_dir / f"{raw_file.name}.tsv").touch()
    dia_config.paths.dia_files = str(dia_files)
    dia_config.tools.diann_exe = str(diann_exe)
    return raw_files, dia_search._diann_search_dir(dia_config)


def test_second_search_restart_contract(dia_config, monkeypatch, tmp_path: Path) -> None:
    raw_files, search_dir = _configure_second_search_restart(dia_config, tmp_path)
    monkeypatch.setattr(dia_search, "_assert_supported_diann_version", lambda path: None)
    (search_dir / f"{raw_files[-1].name}.tsv").unlink()
    steps = (dia_search.DiaSearchStep.SECOND_SEARCH,)

    with pytest.raises(FileNotFoundError, match="Missing first-search output"):
        dia_search.validate_selected_steps(dia_config, steps)

    (search_dir / f"{raw_files[-1].name}.tsv").touch()
    dia_config.diann.use_quant = True
    quant_dir = search_dir / ".dia"
    quant_dir.mkdir()
    (quant_dir / "first.quant").touch()

    with pytest.raises(FileNotFoundError, match=r"Expected at least 2 first-search \.quant files.*found 1"):
        dia_search.validate_selected_steps(dia_config, steps)

    (quant_dir / "second.quant").touch()
    hdf_files, validated_raw_files = dia_search.validate_selected_steps(dia_config, steps)
    assert hdf_files == []
    assert validated_raw_files == raw_files


def test_validate_selected_steps_rejects_duplicate_raw_basenames(dia_config, tmp_path: Path) -> None:
    first = tmp_path / "first" / "sample.raw"
    second = tmp_path / "second" / "sample.raw"
    dia_files = tmp_path / "dia.csv"
    dia_files.write_text(f"run,path\n0,{first}\n1,{second}\n", encoding="utf-8")
    dia_config.paths.dia_files = str(dia_files)

    with pytest.raises(ValueError, match=r"sample\.raw"):
        dia_search.validate_selected_steps(dia_config, (dia_search.DiaSearchStep.FIRST_SEARCH,))
