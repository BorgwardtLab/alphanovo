import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from alphanovo.cli import dia_search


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

    dia_config.workflow.from_stage = "first_search"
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


def test_submit_pipeline_builds_six_stage_chain(dia_config, monkeypatch, submitit_spy) -> None:
    calls, _state = submitit_spy
    hdf_files = [Path("a.hdf"), Path("b.hdf")]
    raw_files = [Path("a.raw"), Path("b.raw")]
    monkeypatch.setattr(dia_search, "validate_selected_steps", lambda config, steps: (hdf_files, raw_files))

    job_ids = dia_search.submit_dia_search_pipeline(dia_config, Path("/repository"))

    assert tuple(job_ids) == tuple(stage.value for stage in dia_search.DiaSearchStep)
    assert [call[0] for call in calls] == ["array", "submit", "submit", "array", "submit", "submit"]
    assert [call[2].__name__ for call in calls] == [f"_run_{stage.value}_job" for stage in dia_search.DiaSearchStep]
    assert [call[1].get("slurm_dependency") for call in calls] == [
        None,
        *(f"afterok:{job_id}" for job_id in range(101, 106)),
    ]
    assert calls[0][3][2] == hdf_files
    assert calls[3][3][1] == raw_files
    assert calls[4][3][2] == raw_files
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


def test_build_diann_command_for_hla_first_search(dia_config) -> None:
    raw_file = Path("sample.raw")
    command = dia_search.build_diann_command(dia_config, dia_search.DiaSearchStep.FIRST_SEARCH, [raw_file])

    assert command[command.index("--cut") + 1] == dia_search.ALL_20_CUT
    assert [command[index + 1] for index, value in enumerate(command) if value == "--mod"] == [
        "Cysteinyl,119.004099",
        "Cysteinyl@C,119.004099",
    ]
    assert command[command.index("--out") + 1].endswith("sample.raw.tsv")
    assert command[-2:] == ["--f", str(raw_file)]
    assert not {"--gen-spec-lib", "--reanalyse", "--use-quant"} & set(command)


def test_build_diann_command_for_tryptic_second_search(hydra_config, tmp_path: Path) -> None:
    config = hydra_config(
        config_name="dia_search",
        overrides=[
            "dia_search/dataset=lab_cohort_tryptic",
            f"paths.output_dir={tmp_path / 'out'}",
            "diann.use_quant=true",
        ],
    )
    raw_files = [Path("a.raw"), Path("b.raw")]

    command = dia_search.build_diann_command(config, dia_search.DiaSearchStep.SECOND_SEARCH, raw_files)

    assert command[command.index("--cut") + 1] == "K*,R*"
    assert [command[index + 1] for index, value in enumerate(command) if value == "--var-mod"] == list(
        dia_search.DIANN_VAR_MOD_VALUES.values()
    )
    assert command[command.index("--out") + 1].endswith("report.tsv")
    assert command[-4:] == ["--f", "a.raw", "--f", "b.raw"]
    assert {"--gen-spec-lib", "--reanalyse", "--use-quant", "--unimod4", "--met-excision"} <= set(command)


def test_second_search_restart_validation(dia_config, monkeypatch, tmp_path: Path) -> None:
    raw_files = [tmp_path / "a.raw", tmp_path / "b.raw"]
    diann = tmp_path / "diann"
    for path in [*raw_files, diann]:
        path.touch()
    dia_files = tmp_path / "dia.csv"
    dia_files.write_text("run,path\n" + "".join(f"{index},{path}\n" for index, path in enumerate(raw_files)))
    dia_config.paths.dia_files = str(dia_files)
    dia_config.tools.diann_exe = str(diann)
    output_dir = Path(dia_config.paths.output_dir)
    output_dir.mkdir(parents=True)
    for name in ("extended.fasta", "speclib.tsv"):
        (output_dir / name).touch()
    search_dir = dia_search._diann_search_dir(dia_config)
    search_dir.mkdir()
    (search_dir / "a.raw.tsv").touch()
    monkeypatch.setattr(dia_search, "_assert_supported_diann_version", lambda path: None)
    steps = (dia_search.DiaSearchStep.SECOND_SEARCH,)

    with pytest.raises(FileNotFoundError, match="Missing first-search output"):
        dia_search.validate_selected_steps(dia_config, steps)

    (search_dir / "b.raw.tsv").touch()
    dia_config.diann.use_quant = True
    quant_dir = search_dir / ".dia"
    quant_dir.mkdir()
    (quant_dir / "first.quant").touch()
    with pytest.raises(FileNotFoundError, match="found 1"):
        dia_search.validate_selected_steps(dia_config, steps)

    (quant_dir / "second.quant").touch()
    assert dia_search.validate_selected_steps(dia_config, steps) == ([], raw_files)
