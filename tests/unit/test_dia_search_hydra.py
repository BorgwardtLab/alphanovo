import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from alphanovo.cli import dia_search


@pytest.mark.parametrize(
    "dataset",
    ["humanp1", "humanp1_ifng", "humanp2", "lab_cohort_tryptic", "mouse"],
)
def test_dataset_profiles_use_shared_accessible_dotnet_root(hydra_config, dataset: str) -> None:
    config = hydra_config(
        config_name="dia_search",
        overrides=[f"dia_search/dataset={dataset}"],
    )

    assert config.tools.dotnet_root == "/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8"


def test_cross_species_profile_composes(hydra_config) -> None:
    config = hydra_config(
        config_name="dia_search",
        overrides=["dia_search/dataset=cross_species", "cross_species.species=E_coli"],
    )

    assert config.cross_species.species == "E_coli"
    assert config.paths.reference_fastas[0].endswith("/E_coli_UP000000625.fasta")
    assert config.paths.hdf_dir.endswith("/JBMR/E_coli/hdf")
    assert config.paths.dia_name == "E_coli"
    assert len(config.paths.dia_files) == 1
    assert config.paths.dia_files[0].endswith("_E_coli_DIA.raw")
    assert "loaders.val_batch_size=32" in config.inference.hydra_overrides
    assert config.filter.mass_equiv_max_substitutions == 2


@pytest.fixture
def dia_config(hydra_config, tmp_path: Path):
    return hydra_config(
        config_name="dia_search",
        overrides=["dia_search/dataset=humanp1", f"paths.output_dir={tmp_path / 'out'}"],
    )


@pytest.fixture
def submitit_spy(monkeypatch):
    calls = []
    state = {"fail_on": None}

    def create_executor(**kwargs):
        executor = Mock(constructor_kwargs=kwargs, parameters={})
        executor.update_parameters.side_effect = executor.parameters.update

        def record(kind, fn, args):
            if len(calls) == state["fail_on"]:
                raise RuntimeError("submission failed")
            job_id = str(101 + len(calls))
            calls.append((kind, executor.parameters.copy(), fn, args))
            return job_id

        executor.submit.side_effect = lambda fn, *args: SimpleNamespace(job_id=record("submit", fn, args))

        def map_array(fn, *iterables):
            job_id = record("array", fn, iterables)
            return [SimpleNamespace(job_id=f"{job_id}_{index}") for index in range(len(iterables[0]))]

        executor.map_array.side_effect = map_array
        return executor

    monkeypatch.setattr(dia_search.submitit, "AutoExecutor", create_executor)
    return calls, state


def test_select_steps_contract(dia_config) -> None:
    assert dia_search.select_steps(dia_config) == dia_search.DIA_SEARCH_STEPS

    dia_config.workflow.from_stage = "search"
    assert dia_search.select_steps(dia_config) == tuple(dia_search.DiaSearchStep)[3:]

    dia_config.workflow.from_stage = "inference"
    dia_config.workflow.only_stage = "analysis"
    assert dia_search.select_steps(dia_config) == (dia_search.DiaSearchStep.ANALYSIS,)

    dia_config.workflow.only_stage = "unknown"
    with pytest.raises(ValueError, match=r"workflow\.only_stage"):
        dia_search.select_steps(dia_config)

    dia_config.workflow.from_stage = "speclib"
    dia_config.workflow.only_stage = "analysis"
    with pytest.raises(ValueError, match="cannot both select"):
        dia_search.select_steps(dia_config)


def test_static_preflight_defers_generated_restart_inputs(dia_config, monkeypatch) -> None:
    dia_config.workflow.from_stage = "speclib"
    steps = dia_search.select_steps(dia_config)
    monkeypatch.setattr(dia_search, "_static_inputs", lambda config, selected: ([], [], []))

    assert dia_search.validate_static_inputs(dia_config, steps) == ([], [])
    with pytest.raises(FileNotFoundError, match="extended FASTA"):
        dia_search.validate_selected_steps(dia_config, steps)


def test_read_dia_files_accepts_direct_paths(dia_config) -> None:
    dia_config.paths.dia_files = ["first.raw", "second.raw"]
    dia_config.paths.dia_name = "direct"

    assert dia_search.read_dia_files(dia_config) == [Path("first.raw"), Path("second.raw")]
    assert dia_search._diann_search_dir(dia_config).name == "search_direct_diann"


def test_submitit_executor_translates_launcher(submitit_spy, tmp_path: Path) -> None:
    launcher = OmegaConf.create(
        {
            "_target_": "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher",
            "submitit_folder": str(tmp_path / "%j"),
            "timeout_min": 30,
            "cpus_per_task": 4,
            "gpus_per_node": None,
            "partition": "p.cpu",
            "max_num_timeout": 2,
            "array_parallelism": 7,
        }
    )

    executor = dia_search.submitit_executor(launcher, dependencies=("123", "456"))

    assert executor.constructor_kwargs == {
        "cluster": "slurm",
        "folder": str(tmp_path / "%j"),
        "slurm_max_num_timeout": 2,
    }
    assert executor.parameters == {
        "timeout_min": 30,
        "cpus_per_task": 4,
        "slurm_partition": "p.cpu",
        "slurm_array_parallelism": 7,
        "slurm_dependency": "afterok:123:456",
    }


def test_submit_pipeline_builds_five_stage_chain(dia_config, monkeypatch, submitit_spy) -> None:
    calls, _state = submitit_spy
    hdf_files = [Path("a.hdf"), Path("b.hdf")]
    raw_files = [Path("a.raw"), Path("b.raw")]
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: (hdf_files, raw_files))

    job_ids = dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert tuple(job_ids) == tuple(stage.value for stage in dia_search.DiaSearchStep)
    assert [call[0] for call in calls] == ["array", "submit", "submit", "submit", "submit"]
    assert [call[2].__name__ for call in calls] == [f"_run_{stage.value}_job" for stage in dia_search.DiaSearchStep]
    assert [call[1].get("slurm_dependency") for call in calls] == [
        None,
        *(f"afterok:{job_id}" for job_id in range(101, 105)),
    ]
    assert calls[0][3][2] == hdf_files
    assert calls[3][3][1] == raw_files
    manifest = json.loads((Path(dia_config.paths.output_dir) / "dia_search_submission.json").read_text())
    assert manifest["status"] == "submitted"
    assert manifest["job_ids"] == job_ids


def test_submit_pipeline_records_partial_submission(dia_config, monkeypatch, submitit_spy) -> None:
    _calls, state = submitit_spy
    state["fail_on"] = 2
    monkeypatch.setattr(
        dia_search,
        "validate_selected_steps",
        lambda config, steps: ([Path("a.hdf")], [Path("a.raw")]),
    )

    with pytest.raises(RuntimeError, match="submission failed"):
        dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    manifest = json.loads((Path(dia_config.paths.output_dir) / "dia_search_submission.json").read_text())
    assert manifest["status"] == "partial"
    assert manifest["job_ids"] == {"inference": "101", "extend_fasta": "102"}


def test_build_diann_command_for_hla_search(dia_config, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    raw_file = Path("sample.raw")
    command = dia_search.build_diann_command(dia_config, [raw_file])

    assert command[command.index("--cut") + 1] == dia_search.ALL_20_CUT
    assert [command[index + 1] for index, value in enumerate(command) if value == "--mod"] == [
        "Cysteinyl,119.004099",
        "Cysteinyl@C,119.004099",
    ]
    assert command[command.index("--out") + 1].endswith("report.tsv")
    assert command[-2:] == ["--f", str(raw_file)]
    assert {"--gen-spec-lib", "--reanalyse"} <= set(command)
    assert "--use-quant" not in command


@pytest.mark.parametrize(("allocated_cpus", "expected"), [(32, "32"), (64, "64"), (128, "128")])
def test_diann_threads_track_the_slurm_affinity_mask(
    dia_config,
    monkeypatch,
    allocated_cpus: int,
    expected: str,
) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(allocated_cpus)), raising=False)

    command = dia_search.build_diann_command(dia_config, [Path("sample.raw")])

    assert command[command.index("--threads") + 1] == expected


def test_diann_threads_saturate_a_hyperthreaded_allocation(dia_config, monkeypatch) -> None:
    """A 64-core allocation binds both hardware threads of every core."""
    monkeypatch.setattr(
        dia_search.os,
        "sched_getaffinity",
        lambda pid: set(range(80, 144)) | set(range(272, 336)),
        raising=False,
    )

    command = dia_search.build_diann_command(dia_config, [Path("sample.raw")])

    assert command[command.index("--threads") + 1] == "128"


def test_search_step_is_not_bound_to_one_thread_per_core(dia_config, submitit_spy) -> None:
    """srun binds a step to one thread per core, halving a hyperthreaded allocation."""
    executor = dia_search.submitit_executor(dia_config.workflow.stages.search.launcher)

    assert executor.parameters["slurm_setup"] == ["export SLURM_CPU_BIND=none"]


def test_build_diann_command_for_tryptic_search(hydra_config, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=lab_cohort_tryptic",
            f"paths.output_dir={tmp_path / 'out'}",
            "diann.use_quant=true",
        ],
    )
    raw_files = [Path("a.raw"), Path("b.raw")]

    command = dia_search.build_diann_command(config, raw_files)

    assert command[command.index("--cut") + 1] == "K*,R*"
    assert [command[index + 1] for index, value in enumerate(command) if value == "--var-mod"] == list(
        dia_search.DIANN_VAR_MOD_VALUES.values()
    )
    assert command[command.index("--out") + 1].endswith("report.tsv")
    assert command[-4:] == ["--f", "a.raw", "--f", "b.raw"]
    assert {"--gen-spec-lib", "--reanalyse", "--use-quant", "--unimod4", "--met-excision"} <= set(command)
    assert "--reannotate" in command
    assert not {"--individual-mass-acc", "--individual-windows", "--no-norm"} & set(command)


def test_build_diann_command_with_library_annotation_and_run_settings(
    hydra_config, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=cross_species",
            "cross_species.species=E_coli",
            f"paths.output_dir={tmp_path / 'out'}",
            "diann.reannotate=false",
            "diann.individual_mass_acc=true",
            "diann.individual_windows=true",
            "diann.no_norm=true",
            "diann.full_unimod=true",
        ],
    )

    command = dia_search.build_diann_command(config, [Path("a.raw")])

    assert not {"--reannotate", "--fasta"} & set(command)
    assert {"--individual-mass-acc", "--individual-windows", "--no-norm", "--full-unimod"} <= set(command)


def test_speclib_job_passes_appended_forms(hydra_config, tmp_path: Path, monkeypatch) -> None:
    forms = tmp_path / "appended_forms.tsv"
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=cross_species",
            "cross_species.species=E_coli",
            f"paths.output_dir={tmp_path / 'out'}",
            f"speclib.appended_forms={forms}",
        ],
    )
    run = Mock()
    monkeypatch.setattr(dia_search.subprocess, "run", run)

    dia_search._run_speclib_job(config, tmp_path)

    command = run.call_args.args[0]
    assert command[command.index("--appended-forms") + 1] == str(forms)


def test_run_search_job_refuses_existing_search_directory(
    dia_config,
    monkeypatch,
) -> None:
    search_dir = dia_search._diann_search_dir(dia_config)
    search_dir.mkdir(parents=True)
    subprocess_calls = []
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda *args, **kwargs: subprocess_calls.append((args, kwargs)),
    )

    with pytest.raises(FileExistsError, match=str(search_dir)):
        dia_search._run_search_job(dia_config, [Path("sample.raw")])

    assert subprocess_calls == []


def test_diann_environment_isolates_dotnet_cli_writes(hydra_config, tmp_path: Path) -> None:
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    config = hydra_config(
        config_name="dia_search",
        overrides=["dia_search/dataset=humanp1"],
    )

    environment = dia_search.diann_environment(
        config,
        {
            "PATH": "/usr/bin",
            "TMPDIR": str(temp_root),
            "DOTNET_CLI_HOME": "/shared/dotnet-home",
        },
    )

    cli_home = temp_root / f"alphanovo-dotnet-{os.getuid()}"
    assert environment["DOTNET_CLI_HOME"] == str(cli_home)
    assert environment["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] == "1"
    assert environment["DOTNET_NOLOGO"] == "1"
    assert environment["DOTNET_CLI_TELEMETRY_OPTOUT"] == "1"
    assert cli_home.is_dir()
    assert cli_home.stat().st_mode & 0o777 == 0o700


def test_diann_version_probe_uses_runtime_environment(dia_config, monkeypatch) -> None:
    run = Mock(return_value=SimpleNamespace(stdout="DIA-NN 2.3.2", stderr=""))
    monkeypatch.setattr(dia_search.subprocess, "run", run)

    assert dia_search._read_diann_version(dia_config) == "2.3.2"
    environment = run.call_args.kwargs["env"]
    assert environment["LC_ALL"] == "C"
    assert environment["LANG"] == "C"
    assert environment["DOTNET_ROOT"] == dia_config.tools.dotnet_root

    run.assert_called_once()
    run.return_value = SimpleNamespace(stdout="DIA-NN 2.4.0", stderr="")
    with pytest.raises(ValueError, match=r"2.3.x is required.*2.4.0"):
        dia_search._assert_supported_diann_version(dia_config)
    assert run.call_count == 2


@pytest.mark.parametrize("executable_state", ["missing", "not_executable"])
def test_validate_dotnet_runtime_requires_accessible_executable(
    hydra_config,
    tmp_path: Path,
    executable_state: str,
) -> None:
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    if executable_state == "not_executable":
        dotnet.touch(mode=0o644)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"tools.dotnet_root={dotnet_root}",
        ],
    )

    with pytest.raises(FileNotFoundError, match=str(dotnet)):
        dia_search.validate_dotnet_runtime(config)


def test_validate_dotnet_runtime_rejects_old_sdk(hydra_config, monkeypatch, tmp_path: Path) -> None:
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    dotnet.touch(mode=0o755)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"tools.dotnet_root={dotnet_root}",
        ],
    )
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="8.0.302\n", stderr=""),
    )

    with pytest.raises(ValueError, match=r"8\.0\.407") as error:
        dia_search.validate_dotnet_runtime(config)

    assert str(dotnet) in str(error.value)
    assert "8.0.302" in str(error.value)


def test_validate_dotnet_runtime_accepts_supported_sdk(hydra_config, monkeypatch, tmp_path: Path) -> None:
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    dotnet.touch(mode=0o755)
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"tools.dotnet_root={dotnet_root}",
        ],
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="8.0.408\n", stderr="")

    monkeypatch.setattr(dia_search.subprocess, "run", fake_run)

    assert dia_search.validate_dotnet_runtime(config) == dotnet
    assert calls[0][0] == [str(dotnet), "--version"]
    assert calls[0][1]["env"]["DOTNET_ROOT"] == str(dotnet_root)
    assert calls[0][1]["env"]["DOTNET_CLI_HOME"] == str(temp_root / f"alphanovo-dotnet-{os.getuid()}")
    assert calls[0][1]["env"]["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] == "1"
    assert calls[0][1]["env"]["DOTNET_NOLOGO"] == "1"
    assert calls[0][1]["env"]["DOTNET_CLI_TELEMETRY_OPTOUT"] == "1"


def test_validate_dotnet_runtime_accepts_minimum_stable_sdk(
    hydra_config,
    monkeypatch,
    tmp_path: Path,
) -> None:
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    dotnet.touch(mode=0o755)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"tools.dotnet_root={dotnet_root}",
        ],
    )
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="8.0.407\n", stderr=""),
    )

    assert dia_search.validate_dotnet_runtime(config) == dotnet


def test_validate_dotnet_runtime_rejects_prerelease_sdk(hydra_config, monkeypatch, tmp_path: Path) -> None:
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    dotnet.touch(mode=0o755)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"tools.dotnet_root={dotnet_root}",
        ],
    )
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="8.0.407-preview.1\n", stderr=""),
    )

    with pytest.raises(ValueError) as error:
        dia_search.validate_dotnet_runtime(config)

    assert str(dotnet) in str(error.value)
    assert "8.0.407-preview.1" in str(error.value)
    assert "stable" in str(error.value)


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (SimpleNamespace(returncode=0, stdout="not-a-version\n", stderr=""), "determine"),
        (SimpleNamespace(returncode=17, stdout="", stderr="runtime failure\n"), "exit code 17"),
    ],
)
def test_validate_dotnet_runtime_rejects_invalid_version_command(
    hydra_config,
    monkeypatch,
    tmp_path: Path,
    result: SimpleNamespace,
    message: str,
) -> None:
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    dotnet.touch(mode=0o755)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"tools.dotnet_root={dotnet_root}",
        ],
    )
    monkeypatch.setattr(dia_search.subprocess, "run", lambda *args, **kwargs: result)

    with pytest.raises(RuntimeError) as error:
        dia_search.validate_dotnet_runtime(config)

    assert str(dotnet) in str(error.value)
    assert message in str(error.value)


def test_validate_dotnet_runtime_rejects_version_timeout(hydra_config, monkeypatch, tmp_path: Path) -> None:
    dotnet_root = tmp_path / "dotnet"
    dotnet_root.mkdir()
    dotnet = dotnet_root / "dotnet"
    dotnet.touch(mode=0o755)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            f"tools.dotnet_root={dotnet_root}",
        ],
    )
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired([str(dotnet)], 30)),
    )

    with pytest.raises(RuntimeError) as error:
        dia_search.validate_dotnet_runtime(config)

    assert str(dotnet) in str(error.value)
    assert "Timed out" in str(error.value)


def test_validate_dotnet_runtime_resolves_path_when_root_is_null(
    hydra_config,
    monkeypatch,
    tmp_path: Path,
) -> None:
    dotnet = tmp_path / "dotnet"
    dotnet.touch(mode=0o755)
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            "tools.dotnet_root=null",
        ],
    )
    monkeypatch.setattr(dia_search.shutil, "which", lambda _command, path: str(dotnet))
    monkeypatch.setattr(
        dia_search.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="8.0.408\n", stderr=""),
    )

    assert dia_search.validate_dotnet_runtime(config) == dotnet


def test_submit_pipeline_validates_dotnet_before_submission(
    hydra_config,
    monkeypatch,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "out"
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=humanp1",
            "workflow.only_stage=search",
            f"paths.output_dir={output_dir}",
        ],
    )
    monkeypatch.setattr(
        dia_search,
        "_static_inputs",
        lambda _config, _steps: ([], [], [Path("/raw/a.raw")]),
    )
    monkeypatch.setattr(dia_search, "_restart_inputs", lambda _config, _first: ())
    monkeypatch.setattr(dia_search, "_assert_supported_diann_version", lambda _config: None)
    monkeypatch.setattr(
        dia_search,
        "validate_dotnet_runtime",
        lambda _config: (_ for _ in ()).throw(RuntimeError("invalid .NET runtime")),
    )
    monkeypatch.setattr(
        dia_search,
        "submitit_executor",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("submission started")),
    )

    with pytest.raises(RuntimeError, match=r"invalid \.NET runtime"):
        dia_search.submit_dia_search_pipeline(config, tmp_path)

    assert not output_dir.exists()
