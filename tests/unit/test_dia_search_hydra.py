import json
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from alphanovo.cli import dia_search

CONFIG_DIR = Path(__file__).parents[2] / "config"


def _compose(*overrides: str):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return compose(config_name="dia_search", overrides=list(overrides), return_hydra_config=True)


def test_dia_search_composes_dataset_and_stage_launchers() -> None:
    unselected_config = _compose()
    assert "paths" not in unselected_config

    config = _compose(
        "dia_search/dataset=lab_cohort_tryptic",
        "workflow.stages.speclib.launcher.timeout_min=1800",
    )

    assert config.speclib.mode == "tryptic"
    assert config.tools.dotnet_root == "/fs/pool/pool-mann/dotnet8/.dotnet"
    assert config.workflow.stages.speclib.depends_on == ["extend_fasta"]
    assert config.workflow.stages.speclib.launcher.cpus_per_task == 8
    assert config.workflow.stages.speclib.launcher.timeout_min == 1800
    assert config.workflow.stages.first_search.launcher.cpus_per_task == 10
    assert config.workflow.stages.first_search.launcher.array_parallelism == 20
    assert config.workflow.stages.second_search.launcher.cpus_per_task == 64
    assert config.workflow.stages.first_search.launcher.timeout_min == 300
    assert config.workflow.stages.inference.launcher.partition == "p.hpcl91"
    assert config.workflow.stages.inference.launcher.array_parallelism == 10
    assert config.workflow.stages.first_search.launcher.partition == "p.hpcl94c"
    assert config.workflow.stages.first_search.launcher.additional_parameters == {}

    alternate_hardware = _compose(
        "dia_search/dataset=lab_cohort_tryptic",
        "workflow.hardware.gpu_partition=p.hpcl93",
        "workflow.hardware.cpu_partition=p.hpcl92",
    )
    assert alternate_hardware.workflow.stages.inference.launcher.partition == "p.hpcl93"
    assert alternate_hardware.workflow.stages.speclib.launcher.partition == "p.hpcl93"
    assert alternate_hardware.workflow.stages.extend_fasta.launcher.partition == "p.hpcl92"
    assert alternate_hardware.workflow.stages.first_search.launcher.partition == "p.hpcl92"
    assert alternate_hardware.workflow.stages.second_search.launcher.partition == "p.hpcl92"
    assert alternate_hardware.workflow.stages.analysis.launcher.partition == "p.hpcl92"

    hla_config = _compose("dia_search/dataset=humanp1_ifng")
    assert hla_config.speclib.charge_max == 3
    assert hla_config.diann.max_pr_charge == 4


def test_select_steps_supports_full_suffix_and_single_stage() -> None:
    steps = dia_search.DiaSearchStep
    config = _compose("dia_search/dataset=humanp1")

    assert dia_search.select_steps(config, steps.INFERENCE, None) == tuple(steps)
    assert dia_search.select_steps(config, steps.FIRST_SEARCH, None) == (
        steps.FIRST_SEARCH,
        steps.SECOND_SEARCH,
        steps.ANALYSIS,
    )
    assert dia_search.select_steps(config, steps.INFERENCE, steps.SECOND_SEARCH) == (steps.SECOND_SEARCH,)
    with pytest.raises(ValueError, match="from_stage and only_stage"):
        dia_search.select_steps(config, steps.SPECLIB, steps.SECOND_SEARCH)

    config.workflow.stages.inference.depends_on = ["analysis"]
    with pytest.raises(ValueError, match="cycle"):
        dia_search.select_steps(config, steps.INFERENCE, None)


def test_submitit_executor_uses_launcher_plugin_parameter_mapping(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    class FakeExecutor:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def update_parameters(self, **kwargs):
            captured["parameters"] = kwargs

    monkeypatch.setattr(dia_search.submitit, "AutoExecutor", FakeExecutor)
    launcher = OmegaConf.create(
        {
            "_target_": "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher",
            "submitit_folder": str(tmp_path / "%j"),
            "timeout_min": 30,
            "cpus_per_task": 4,
            "gpus_per_node": None,
            "tasks_per_node": 1,
            "mem_gb": 16,
            "nodes": 1,
            "name": "stage-name",
            "stderr_to_stdout": False,
            "partition": "p.cpu",
            "signal_delay_s": 120,
            "max_num_timeout": 2,
            "additional_parameters": {"nodelist": "node01"},
            "array_parallelism": 7,
        }
    )

    dia_search.submitit_executor(launcher, dependencies=("123", "456"))

    assert captured["init"] == {
        "cluster": "slurm",
        "folder": str(tmp_path / "%j"),
        "slurm_max_num_timeout": 2,
    }
    assert captured["parameters"]["timeout_min"] == 30
    assert captured["parameters"]["name"] == "stage-name"
    assert captured["parameters"]["slurm_partition"] == "p.cpu"
    assert captured["parameters"]["slurm_additional_parameters"] == {"nodelist": "node01"}
    assert captured["parameters"]["slurm_array_parallelism"] == 7
    assert captured["parameters"]["slurm_dependency"] == "afterok:123:456"
    assert "slurm_gpus_per_node" not in captured["parameters"]


def _diann_config(tmp_path: Path, mode: str = "tryptic"):
    return OmegaConf.create(
        {
            "paths": {
                "output_dir": str(tmp_path / "out"),
                "dia_files": str(tmp_path / "runs.csv"),
            },
            "tools": {
                "diann_exe": "/tools/diann-linux",
                "dotnet_root": "/tools/dotnet",
            },
            "speclib": {
                "mode": mode,
                "binding_model": None,
                "missed_cleavages": 1,
                "max_var_mods": 1,
                "var_mods": ["Oxidation@M", "Acetyl@Protein_N-term"] if mode == "tryptic" else [],
            },
            "diann": {
                "mass_acc": 10,
                "mass_acc_ms1": 0,
                "scan_window": 8,
                "reanalyse": True,
                "gen_lib": True,
                "use_quant": False,
                "min_pep_len": 7,
                "max_pep_len": 30,
                "min_pr_mz": 300,
                "max_pr_mz": 1800,
                "min_fr_mz": 200,
                "max_fr_mz": 1800,
                "min_pr_charge": 1,
                "max_pr_charge": 4,
                "full_unimod": False,
            },
            "workflow": {
                "from_stage": "inference",
                "only_stage": None,
                "stages": {
                    "first_search": {"launcher": {"cpus_per_task": 10}},
                    "second_search": {"launcher": {"cpus_per_task": 64}},
                },
            },
        }
    )


def test_build_diann_first_search_command_uses_one_tryptic_input(tmp_path: Path) -> None:
    config = _diann_config(tmp_path)
    raw_file = tmp_path / "sample.raw"

    command = dia_search.build_diann_command(config, dia_search.DiaSearchStep.FIRST_SEARCH, [raw_file])

    assert command[0] == "/tools/diann-linux"
    assert command[command.index("--f") + 1] == str(raw_file)
    assert command.count("--f") == 1
    assert command[command.index("--out") + 1].endswith("sample.raw.tsv")
    assert "--cut" in command
    assert command[command.index("--cut") + 1] == "K*,R*"
    assert "--unimod4" in command
    assert "--met-excision" in command
    assert "--var-mod" in command
    assert "UniMod:35,15.994915,M" in command
    assert "--mass-acc" in command
    assert "--mass-acc-ms1" not in command
    assert "--reanalyse" not in command


def test_build_diann_second_search_command_uses_all_hla_inputs(tmp_path: Path) -> None:
    config = _diann_config(tmp_path, mode="hla")
    raw_files = [tmp_path / "a.raw", tmp_path / "b.raw"]

    command = dia_search.build_diann_command(config, dia_search.DiaSearchStep.SECOND_SEARCH, raw_files)

    assert command.count("--f") == 2
    assert command[command.index("--out") + 1].endswith("report.tsv")
    assert "--reanalyse" in command
    assert "--gen-spec-lib" in command
    assert "--use-quant" not in command
    assert command[command.index("--cut") + 1].startswith("K*,R*,G*,A*")
    assert "Cysteinyl,119.004099" in command


def test_diann_environment_adds_configured_dotnet_runtime(tmp_path: Path) -> None:
    config = _diann_config(tmp_path)

    environment = dia_search.diann_environment(config, {"PATH": "/usr/bin", "KEEP": "yes"})

    assert environment["DOTNET_ROOT"] == "/tools/dotnet"
    assert environment["PATH"] == "/tools/dotnet:/tools/dotnet/tools:/usr/bin"
    assert environment["LC_ALL"] == "C"
    assert environment["KEEP"] == "yes"


def test_preflight_rejects_invalid_external_search_inputs(monkeypatch, tmp_path: Path) -> None:
    config = _diann_config(tmp_path)
    first_raw = tmp_path / "first" / "sample.raw"
    second_raw = tmp_path / "second" / "sample.raw"
    first_raw.parent.mkdir()
    second_raw.parent.mkdir()
    first_raw.touch()
    second_raw.touch()
    dia_files = tmp_path / "runs.csv"
    dia_files.write_text(f"name,path\na,{first_raw}\nb,{second_raw}\n", encoding="utf-8")
    diann_exe = tmp_path / "diann-linux"
    diann_exe.touch()
    config.paths.dia_files = str(dia_files)
    config.tools.diann_exe = str(diann_exe)

    config.speclib.var_mods = ["Phospho@S"]
    with pytest.raises(ValueError, match="Unsupported DIA-NN variable modifications"):
        dia_search.validate_selected_steps(config, (dia_search.DiaSearchStep.FIRST_SEARCH,))

    config.speclib.var_mods = ["Oxidation@M"]
    with pytest.raises(ValueError, match="basenames must be unique"):
        dia_search.validate_selected_steps(config, (dia_search.DiaSearchStep.FIRST_SEARCH,))

    unique_raw = tmp_path / "second" / "unique.raw"
    unique_raw.touch()
    dia_files.write_text(f"name,path\na,{first_raw}\nb,{unique_raw}\n", encoding="utf-8")
    output_dir = Path(config.paths.output_dir)
    output_dir.mkdir()
    (output_dir / "extended.fasta").touch()
    (output_dir / "speclib.tsv").touch()
    monkeypatch.setattr(dia_search, "_assert_supported_diann_version", lambda _path: None)
    _, validated_raw_files = dia_search.validate_selected_steps(
        config,
        (dia_search.DiaSearchStep.FIRST_SEARCH,),
    )
    assert validated_raw_files == [first_raw, unique_raw]

    config.speclib.mode = "hla"
    config.speclib.binding_model = str(tmp_path / "missing-model.pth")
    with pytest.raises(FileNotFoundError, match="Missing binding model"):
        dia_search.validate_selected_steps(config, (dia_search.DiaSearchStep.SPECLIB,))

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(dia_search.subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="Timed out while reading"):
        dia_search._read_diann_version(diann_exe)


def test_submit_pipeline_builds_six_stage_dependency_graph(monkeypatch, tmp_path: Path) -> None:
    config = _diann_config(tmp_path)
    config.paths.hdf_dir = str(tmp_path / "hdf")
    config.workflow.stages = {}
    previous_stage = None
    for index, stage in enumerate(dia_search.DiaSearchStep, start=1):
        config.workflow.stages[stage.value] = {
            "depends_on": [] if previous_stage is None else [previous_stage.value],
            "launcher": {
                "_target_": "hydra_plugins.hydra_submitit_launcher.submitit_launcher.SlurmLauncher",
                "submitit_folder": str(tmp_path / "logs" / "%j"),
                "timeout_min": 30,
                "cpus_per_task": index,
                "tasks_per_node": 1,
                "mem_gb": 2,
                "nodes": 1,
                "name": stage.value,
                "stderr_to_stdout": False,
                "partition": "p.test",
                "signal_delay_s": 120,
                "max_num_timeout": 0,
                "additional_parameters": {},
                "array_parallelism": 4,
            },
        }
        previous_stage = stage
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

    job_ids = dia_search.submit_dia_search_pipeline(config, tmp_path)

    assert list(job_ids) == [
        "inference",
        "extend_fasta",
        "speclib",
        "first_search",
        "second_search",
        "analysis",
    ]
    assert [kind for kind, *_rest in calls] == ["array", "submit", "submit", "array", "submit", "submit"]
    assert [call[1]["cpus_per_task"] for call in calls] == [1, 2, 3, 4, 5, 6]
    assert calls[0][1].get("slurm_dependency") is None
    assert [call[1].get("slurm_dependency") for call in calls[1:]] == [
        "afterok:101",
        "afterok:102",
        "afterok:103",
        "afterok:104",
        "afterok:105",
    ]
    assert calls[1][3][0].paths.predictions == [str(tmp_path / "out" / "predictions" / "*_predictions.csv")]
    assert calls[4][3][2] == [Path("a.raw"), Path("b.raw")]
    manifest = json.loads((tmp_path / "out" / "dia_search_submission.json").read_text(encoding="utf-8"))
    assert manifest == {
        "status": "submitted",
        "selected_stages": [stage.value for stage in dia_search.DiaSearchStep],
        "job_ids": job_ids,
    }
