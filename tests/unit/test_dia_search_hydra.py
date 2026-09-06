import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from pyprojroot import here

from alphanovo.cli import dia_search
from alphanovo.cli.extend_fasta import CoverageScope, FilterOptions, FilterResult, FilterStats

DATASET_PROFILES = sorted(path.stem for path in (Path(here()) / "config" / "dia_search" / "dataset").glob("*.yaml"))
DIANN_PATH_FLAGS = {"--out", "--temp", "--out-lib", "--lib", "--f"}


def _without_path_flags(command: list[str]) -> list[str]:
    """Drop the flags whose values differ by construction between the monolithic and split passes."""
    kept = []
    skip_value = False
    for argument in command:
        if skip_value:
            skip_value = False
        elif argument in DIANN_PATH_FLAGS:
            skip_value = True
        else:
            kept.append(argument)
    return kept


@pytest.mark.parametrize("dataset", DATASET_PROFILES)
def test_every_dataset_profile_composes_on_the_shared_defaults(hydra_config, dataset: str) -> None:
    config = hydra_config(config_name="dia_search", overrides=[f"dia_search/dataset={dataset}"])

    assert config.tools.dotnet_root == "/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8"
    assert dia_search.speclib_path(config) == Path(config.paths.output_dir) / "speclib.parquet"
    assert config.diann.split_first_pass is False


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
    assert command[command.index("--lib") + 1] == str(Path(dia_config.paths.output_dir) / "speclib.parquet")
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


def test_diann_threads_saturate_a_hyperthreaded_allocation(monkeypatch) -> None:
    """A 64-core allocation binds both hardware threads of every core."""
    monkeypatch.setattr(
        dia_search.os,
        "sched_getaffinity",
        lambda pid: set(range(80, 144)) | set(range(272, 336)),
        raising=False,
    )

    assert dia_search.diann_threads() == 128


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


@pytest.mark.parametrize("sequence", ["ACDEFGHI", "ACDEFGHIK", "ACDEFGHIKMNPQRS", "ACDEFGHIKMNPQRSTVWYACDEFGHIKMNPQRS"])
def test_tryptic_length_bounds_reach_extension_and_search(hydra_config, tmp_path: Path, sequence: str) -> None:
    reference = tmp_path / "reference.fasta"
    reference.write_text(">sp|P1|REFERENCE\nWWWWWWWWWWWW\n")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        f"spec_idx,score,peptide_prediction_detokenized_unmodified,sequence_with_bags\n1,0.99,{sequence},{sequence}\n"
    )
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=lab_cohort_tryptic",
            f"paths.reference_fasta={reference}",
            f"paths.predictions=[{predictions}]",
            f"paths.output_dir={tmp_path / 'out'}",
        ],
    )

    dia_search._run_extend_fasta_job(config, tmp_path)

    manifest = json.loads((tmp_path / "out" / "extended.extend_manifest.json").read_text())
    assert [entry["sequence"] for entry in manifest.values()] == (
        [sequence.replace("L", "I")] if len(sequence) > 8 else []
    )
    command = dia_search.build_diann_command(config, [Path("a.raw")])
    assert command[command.index("--min-pep-len") + 1] == "9"
    assert command[command.index("--max-pep-len") + 1] == "30"


@pytest.fixture
def split_config(dia_config):
    dia_config.diann.split_first_pass = True
    dia_config.diann.mass_acc = 7
    dia_config.diann.mass_acc_ms1 = 4
    dia_config.diann.scan_window = 6
    return dia_config


def test_library_conversion_command_converts_through_a_symlink_without_dia_files(split_config, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    search_dir = dia_search._diann_search_dir(split_config)
    library_dir = search_dir / "library"

    command = dia_search.build_library_conversion_command(split_config)
    first_pass = dia_search.build_first_pass_command(split_config, Path("a.raw"), 0)

    assert dia_search.converted_library_path(split_config) == library_dir / "speclib.parquet.skyline.speclib"
    assert command[command.index("--lib") + 1] == str(library_dir / "speclib.parquet")
    assert command[command.index("--out") + 1] == str(library_dir / "report.tsv")
    assert command[command.index("--temp") + 1] == str(search_dir / "quant")
    assert "--f" not in command
    assert not {"--matrices", "--reanalyse", "--use-quant"} & set(command)
    assert _without_path_flags(command) == [
        argument for argument in _without_path_flags(first_pass) if argument not in {"--matrices", "--f", "a.raw"}
    ]


def test_first_pass_command_searches_one_file_through_the_converted_library(split_config, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    raw_files = [Path("a.raw"), Path("b.raw")]
    search_dir = dia_search._diann_search_dir(split_config)
    task_dir = search_dir / "first_pass" / "1"

    command = dia_search.build_first_pass_command(split_config, raw_files[1], 1)
    monolithic = dia_search.build_diann_command(split_config, raw_files)

    assert dia_search.first_pass_dir(split_config, 1) == task_dir
    assert command[command.index("--out") + 1] == str(task_dir / "report.tsv")
    assert command[command.index("--out-lib") + 1] == str(task_dir / "report_lib.tsv")
    assert command[command.index("--lib") + 1] == str(search_dir / "library" / "speclib.parquet.skyline.speclib")
    assert command[command.index("--temp") + 1] == str(search_dir / "quant")
    assert command[-2:] == ["--f", "b.raw"]
    assert "--reanalyse" not in command
    assert "--use-quant" not in command
    assert command[command.index("--mass-acc") + 1 : command.index("--mass-acc") + 6] == [
        "7",
        "--mass-acc-ms1",
        "4",
        "--window",
        "6",
    ]
    assert _without_path_flags(command) == [
        argument for argument in _without_path_flags(monolithic) if argument != "--reanalyse"
    ]


def test_final_pass_command_assembles_the_shared_quant_directory(split_config, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    raw_files = [Path("a.raw"), Path("b.raw")]
    search_dir = dia_search._diann_search_dir(split_config)

    command = dia_search.build_final_pass_command(split_config, raw_files)
    monolithic = dia_search.build_diann_command(split_config, raw_files)

    assert command[command.index("--out") + 1] == str(search_dir / "report.tsv")
    assert command[command.index("--out-lib") + 1] == str(search_dir / "report_lib.tsv")
    assert command[command.index("--lib") + 1] == str(search_dir / "library" / "speclib.parquet.skyline.speclib")
    assert monolithic[monolithic.index("--lib") + 1] == str(Path(split_config.paths.output_dir) / "speclib.parquet")
    assert command[command.index("--temp") + 1] == str(search_dir / "quant")
    assert monolithic[monolithic.index("--temp") + 1] == str(search_dir)
    assert command[-4:] == ["--f", "a.raw", "--f", "b.raw"]
    assert {"--gen-spec-lib", "--use-quant", "--reanalyse"} <= set(command)
    assert [argument for argument in _without_path_flags(command) if argument != "--use-quant"] == _without_path_flags(
        monolithic
    )


def test_run_library_conversion_job_symlinks_the_library_and_requires_the_converted_copy(
    split_config, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    monkeypatch.chdir(tmp_path)
    split_config.paths.output_dir = "out"
    library = dia_search.speclib_path(split_config)
    library.parent.mkdir()
    library.touch()
    search_dir = dia_search._diann_search_dir(split_config)
    converted = dia_search.converted_library_path(split_config)
    commands = []

    def diann_without_output(command, **kwargs):
        commands.append(command)

    def diann_converting(command, **kwargs):
        commands.append(command)
        converted.touch()

    monkeypatch.setattr(dia_search.subprocess, "run", diann_without_output)
    with pytest.raises(FileNotFoundError, match="converted library"):
        dia_search._run_library_conversion_job(split_config)
    link = search_dir / "library" / "speclib.parquet"
    assert link.is_symlink()
    assert link.readlink() == library.resolve()
    assert (search_dir / "quant").is_dir()
    assert commands == [dia_search.build_library_conversion_command(split_config)]

    with pytest.raises(FileExistsError, match="library"):
        dia_search._run_library_conversion_job(split_config)
    assert len(commands) == 1

    shutil.rmtree(search_dir / "library")
    monkeypatch.setattr(dia_search.subprocess, "run", diann_converting)
    dia_search._run_library_conversion_job(split_config)
    assert converted.is_file()


def test_run_first_pass_job_lays_out_its_task_directory_once(split_config, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    monkeypatch.chdir(tmp_path)
    split_config.paths.output_dir = "out"
    commands = []
    monkeypatch.setattr(dia_search.subprocess, "run", lambda command, **kwargs: commands.append(command))
    search_dir = dia_search._diann_search_dir(split_config)

    dia_search._run_first_pass_job(split_config, Path("a.raw"), 0)

    task_dir = search_dir / "first_pass" / "0"
    assert task_dir.is_dir()
    assert list(task_dir.iterdir()) == []
    assert commands == [dia_search.build_first_pass_command(split_config, Path("a.raw"), 0)]
    with pytest.raises(FileExistsError, match="first_pass"):
        dia_search._run_first_pass_job(split_config, Path("a.raw"), 0)
    assert len(commands) == 1


def test_run_final_pass_job_refuses_an_existing_report(split_config, monkeypatch) -> None:
    search_dir = dia_search._diann_search_dir(split_config)
    search_dir.mkdir(parents=True)
    (search_dir / "report.parquet").touch()
    commands = []
    monkeypatch.setattr(dia_search.subprocess, "run", lambda command, **kwargs: commands.append(command))

    with pytest.raises(FileExistsError, match=r"report\.parquet"):
        dia_search._run_final_pass_job(split_config, [Path("a.raw")])

    assert commands == []


def test_split_first_pass_requires_pinned_search_tolerances(dia_config, monkeypatch) -> None:
    raw_files = [Path("/raw/a.raw")]
    monkeypatch.setattr(dia_search, "_static_inputs", lambda _config, _steps: ([], [], raw_files))
    monkeypatch.setattr(dia_search, "_restart_inputs", lambda _config, _first: ())
    monkeypatch.setattr(dia_search, "_assert_supported_diann_version", lambda _path: None)
    monkeypatch.setattr(dia_search, "validate_dotnet_runtime", lambda _config: None)
    steps = (dia_search.DiaSearchStep.SEARCH,)

    assert dia_search.validate_selected_steps(dia_config, steps) == ([], raw_files)

    dia_config.diann.split_first_pass = True
    dia_config.diann.mass_acc = 7
    with pytest.raises(ValueError, match=r"diann\.mass_acc_ms1, diann\.scan_window") as error:
        dia_search.validate_selected_steps(dia_config, steps)
    assert "20 ppm" in str(error.value)

    dia_config.diann.mass_acc_ms1 = 4
    dia_config.diann.scan_window = 6
    assert dia_search.validate_selected_steps(dia_config, steps) == ([], raw_files)


def test_submit_pipeline_splits_the_search_into_an_array_and_a_final_pass(
    split_config,
    monkeypatch,
    submitit_spy,
) -> None:
    calls, _state = submitit_spy
    raw_files = [Path("a.raw"), Path("b.raw")]
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: ([Path("a.hdf")], raw_files))

    job_ids = dia_search.submit_dia_search_pipeline(split_config, Path("/repository"))

    assert [call[0] for call in calls] == ["array", "submit", "submit", "submit", "array", "submit", "submit"]
    assert [call[2].__name__ for call in calls] == [
        "_run_inference_job",
        "_run_extend_fasta_job",
        "_run_speclib_job",
        "_run_library_conversion_job",
        "_run_first_pass_job",
        "_run_final_pass_job",
        "_run_analysis_job",
    ]
    conversion, first_pass, final_pass, analysis = calls[3:]
    assert conversion[1]["slurm_dependency"] == "afterok:103"
    assert first_pass[1]["slurm_dependency"] == "afterok:104"
    assert first_pass[3][1:] == (raw_files, [0, 1])
    assert final_pass[1]["slurm_dependency"] == "afterok:105"
    assert final_pass[3][1] == raw_files
    assert analysis[1]["slurm_dependency"] == "afterok:106"
    assert job_ids == {
        "inference": "101",
        "extend_fasta": "102",
        "speclib": "103",
        "search_library_conversion": "104",
        "search_first_pass": "105",
        "search": "106",
        "analysis": "107",
    }
    manifest = json.loads((Path(split_config.paths.output_dir) / "dia_search_submission.json").read_text())
    assert manifest["job_ids"] == job_ids


def test_speclib_output_format_defaults_to_parquet(dia_config) -> None:
    assert dia_config.speclib.output_format == "parquet"
    assert dia_search.speclib_path(dia_config) == Path(dia_config.paths.output_dir) / "speclib.parquet"


def test_tsv_speclib_format_routes_the_library_through_every_stage(dia_config, monkeypatch) -> None:
    monkeypatch.setattr(dia_search.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    dia_config.speclib.output_format = "tsv"
    speclib_commands = []
    monkeypatch.setattr(dia_search.subprocess, "run", lambda command, **kwargs: speclib_commands.append(command))
    library = Path(dia_config.paths.output_dir) / "speclib.tsv"

    dia_search._run_speclib_job(dia_config, Path("/repo"))
    search_command = dia_search.build_diann_command(dia_config, [Path("sample.raw")])

    (speclib_command,) = speclib_commands
    assert speclib_command[speclib_command.index("--output-name") + 1] == "speclib.tsv"
    assert speclib_command[speclib_command.index("--output-format") + 1] == "tsv"
    assert search_command[search_command.index("--lib") + 1] == str(library)
    assert ("spectral library", library) in dia_search._restart_inputs(dia_config, dia_search.DiaSearchStep.SEARCH)


def test_unknown_speclib_output_format_is_rejected_before_submission(dia_config) -> None:
    dia_config.speclib.output_format = "xlsx"

    with pytest.raises(ValueError, match="xlsx"):
        dia_search.validate_selected_steps(dia_config, (dia_search.DiaSearchStep.SPECLIB,))
    with pytest.raises(ValueError, match="xlsx"):
        dia_search.build_diann_command(dia_config, [Path("sample.raw")])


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
    monkeypatch.setattr(dia_search, "_assert_supported_diann_version", lambda _path: None)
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


def test_dia_search_defaults_carry_extend_fasta_filter_keys(dia_config) -> None:
    assert list(dia_config.paths.contaminants) == []
    assert list(dia_config.filter.canonical_prefixes) == ["sp|", "tr|", "NP_"]
    assert dia_config.filter.remove_precursor_penalty is False
    assert dia_config.filter.sibling_requires_precursor_fit is True
    assert dia_config.filter.mass_equiv_max_substitutions == 2
    assert (dia_config.filter.min_length, dia_config.filter.max_length) == (8, 14)


def test_run_extend_fasta_job_passes_filter_config(dia_config, monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def fake_extend_fasta(patterns, reference, output, min_score, options, prefix="alphanovo", contaminant_paths=()):
        captured.update(
            reference=reference,
            output=output,
            min_score=min_score,
            options=options,
            contaminant_paths=list(contaminant_paths),
        )
        stats = FilterStats(**dict.fromkeys(FilterStats.__dataclass_fields__, 0))
        return FilterResult(appended=[], stats=stats, summary_entries=[], options=options)

    monkeypatch.setattr(dia_search, "extend_fasta", fake_extend_fasta)
    dia_config.filter.remove_precursor_penalty = True
    dia_config.filter.sibling_requires_precursor_fit = False
    dia_config.filter.mass_equiv_max_substitutions = 2
    dia_config.filter.min_length = 9
    dia_config.paths.contaminants = ["/databases/crap.fasta"]

    dia_search._run_extend_fasta_job(dia_config, tmp_path)

    assert (dia_config.speclib.min_len, dia_config.speclib.max_len) == (8, 14)
    assert captured["options"] == FilterOptions(
        use_anchor_bags=True,
        mass_equiv=True,
        mass_equiv_max_substitutions=2,
        require_full_coverage=CoverageScope.ALL,
        remove_precursor_penalty=True,
        sibling_requires_precursor_fit=False,
        min_length=9,
        max_length=14,
        canonical_prefixes=("sp|", "tr|", "NP_"),
    )
    assert captured["contaminant_paths"] == [Path("/databases/crap.fasta")]
    assert captured["reference"] == Path(dia_config.paths.reference_fasta)
    assert captured["min_score"] == dia_config.filter.min_score
    assert captured["output"] == Path(dia_config.paths.output_dir) / "extended.fasta"


FAIR_REBUILD_ROOT = "/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/fair_rebuild"


@pytest.mark.parametrize(
    ("dataset", "label", "remove_precursor_penalty", "n_predictions"),
    [
        ("humanp1_fair_old", "old", False, 8),
        ("humanp1_fair_jgw", "jgw", False, 1),
        ("humanp1_fair_jcw_fixed", "jcw_fixed", True, 1),
        ("humanp1_fair_b10w", "b10w", False, 1),
    ],
)
def test_humanp1_fair_track_profiles_compose(
    hydra_config,
    dataset: str,
    label: str,
    remove_precursor_penalty: bool,  # noqa: FBT001
    n_predictions: int,
) -> None:
    config = hydra_config(config_name="dia_search", overrides=[f"dia_search/dataset={dataset}"])

    assert config.paths.output_dir == f"{FAIR_REBUILD_ROOT}/tracks/{label}"
    assert config.filter.remove_precursor_penalty is remove_precursor_penalty
    assert config.filter.require_full_coverage == "all"
    assert config.filter.mass_equiv is True
    assert (config.filter.min_length, config.filter.max_length) == (9, 14)
    assert (config.speclib.min_len, config.speclib.max_len) == (8, 14)
    assert [Path(path).name for path in config.paths.contaminants] == ["crap_ccp.fasta", "haogroup_universal.fasta"]
    assert len(config.paths.predictions) == n_predictions
    assert all(path.endswith("_predictions.csv") for path in config.paths.predictions)
    assert dia_search.select_steps(config) == dia_search.DIA_SEARCH_STEPS


def test_humanp1_fair_old_profile_names_each_well_file(hydra_config) -> None:
    config = hydra_config(config_name="dia_search", overrides=["dia_search/dataset=humanp1_fair_old"])

    wells = [Path(path).parent.name.rsplit("_", maxsplit=1)[1] for path in config.paths.predictions]
    assert wells == ["C7", "C8", "C9", "C10", "C11", "C12", "D1", "D2"]
    assert not any("*" in path for path in config.paths.predictions)


def test_humanp1_fair_merged_profile_composes_from_speclib(hydra_config) -> None:
    config = hydra_config(
        config_name="dia_search",
        overrides=["dia_search/dataset=humanp1_fair_merged", "workflow.from_stage=speclib"],
    )

    assert config.paths.output_dir == f"{FAIR_REBUILD_ROOT}/merged"
    assert "predictions" not in config.paths
    assert (config.speclib.min_len, config.speclib.max_len) == (8, 14)
    assert dia_search.select_steps(config) == tuple(dia_search.DiaSearchStep)[2:]


@pytest.mark.parametrize("plate", ["HumanP1", "HumanP2", "HumanP3"])
def test_beam10_window_profiles_keep_every_path_on_their_plate(hydra_config, plate: str) -> None:
    config = hydra_config(config_name="dia_search", overrides=[f"dia_search/dataset={plate.lower()}_beam10_window"])
    plate_root = f"/fs/pool/pool-mann-projects/Lebedev/dark/{plate}/"

    assert config.paths.output_dir == f"{plate_root}beam10_window"
    assert config.paths.hdf_dir.startswith(plate_root)
    assert config.paths.dia_files.startswith(plate_root)
    assert list(config.paths.predictions) == [f"{plate_root}DDA/raw/joint_beam10_window/*_predictions.csv"]
    assert (
        config.paths.checkpoint
        == "/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt"
    )
    assert [Path(path).name for path in config.paths.contaminants] == ["crap_ccp.fasta", "haogroup_universal.fasta"]
    assert (config.filter.min_score, config.filter.min_length, config.filter.max_length) == (0.9, 9, 14)
    assert config.filter.require_full_coverage == "all"
    assert config.filter.mass_equiv is True
    assert config.filter.remove_precursor_penalty is False
    assert config.filter.sibling_requires_precursor_fit is True
    assert (config.speclib.mode, config.speclib.min_len, config.speclib.max_len) == ("hla", 8, 14)
    assert dia_search.select_steps(config) == dia_search.DIA_SEARCH_STEPS


@pytest.mark.parametrize("plate", ["HumanP1", "HumanP2", "HumanP3"])
def test_beam10_window_bags_profiles_change_only_the_coverage_scope_and_output_dir(hydra_config, plate: str) -> None:
    base = hydra_config(config_name="dia_search", overrides=[f"dia_search/dataset={plate.lower()}_beam10_window"])
    bags = hydra_config(config_name="dia_search", overrides=[f"dia_search/dataset={plate.lower()}_beam10_window_bags"])

    assert bags.filter.require_full_coverage == "novel"
    assert bags.paths.output_dir == f"/fs/pool/pool-mann-projects/Lebedev/dark/{plate}/beam10_window_bags"
    base_tree = OmegaConf.to_container(base, resolve=False)
    bags_tree = OmegaConf.to_container(bags, resolve=False)
    for tree in (base_tree, bags_tree):
        del tree["filter"]["require_full_coverage"], tree["paths"]["output_dir"]
    assert bags_tree == base_tree


MPNST_ROOT = "/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1"


def test_mpnst_beam10_window_profiles_change_only_inputs_outputs_and_scope(hydra_config) -> None:
    plate = hydra_config(config_name="dia_search", overrides=["dia_search/dataset=humanp1_beam10_window"])
    mpnst = hydra_config(config_name="dia_search", overrides=["dia_search/dataset=humanp1_mpnst_beam10_window"])
    bags = hydra_config(config_name="dia_search", overrides=["dia_search/dataset=humanp1_mpnst_beam10_window_bags"])

    assert list(mpnst.paths.predictions) == [
        f"{MPNST_ROOT}/DDA/raw/joint_bidir_eval/inf_unconstrained_window_beam10/*_predictions.csv"
    ]
    assert mpnst.paths.dia_files == f"{MPNST_ROOT}/diann_model_cmp/mpnst_dia_files.csv"
    assert mpnst.paths.output_dir == f"{MPNST_ROOT}/mpnst_beam10_window"
    assert mpnst.filter.require_full_coverage == "all"
    assert bags.paths.output_dir == f"{MPNST_ROOT}/mpnst_beam10_window_bags"
    assert bags.filter.require_full_coverage == "novel"
    plate_tree, mpnst_tree, bags_tree = (OmegaConf.to_container(c, resolve=False) for c in (plate, mpnst, bags))
    for tree in (plate_tree, mpnst_tree, bags_tree):
        del tree["paths"]["predictions"], tree["paths"]["dia_files"], tree["paths"]["output_dir"]
        del tree["filter"]["require_full_coverage"]
    assert mpnst_tree == plate_tree
    assert bags_tree == plate_tree


def test_beam10_window_inference_overrides_compose_the_unconstrained_window_decode(hydra_config) -> None:
    dataset = hydra_config(config_name="dia_search", overrides=["dia_search/dataset=humanp1_beam10_window"])

    inference = hydra_config(config_name="inference", overrides=list(dataset.inference.hydra_overrides))

    assert (inference.model.n_beams, inference.model.num_return_sequences) == (5, 10)
    assert inference.model.use_constraints is False
    assert inference.model.prediction_method == "constrained"
    assert inference.inference.precursor_match_mode == "window"
    assert inference.inference.save_speclib is True
    assert inference.model.precursor_encoding.encoder_pseudo_peak_charge2 is True
    assert inference.training.multi_objective.enabled is False
    assert inference.preprocessing.min_intensity == 0.0
    assert (inference.data.version, inference.data.dataset_type) == ("v0.7", "in_memory")
    assert inference.loaders.val_batch_size == 32
