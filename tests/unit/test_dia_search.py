import shlex
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
import typer
import yaml
from typer.testing import CliRunner

import alphanovo.cli.dia_search as dia_search_core
from alphanovo.cli.dia_search import (
    DiaSearchStep,
    SpecLibMode,
    load_dia_search_config,
    run_diann_search,
    submit_dia_search_pipeline,
)
from scripts import dia_search


def _tryptic_config() -> dict:
    raw = _full_config()
    raw["speclib"] = {
        "mode": "tryptic",
        "hla_threshold": 0.9,
        "binding_model": None,
        "min_len": 7,
        "max_len": 30,
        "charge_min": 2,
        "charge_max": 4,
        "missed_cleavages": 2,
        "max_var_mods": 1,
        "var_mods": ["Oxidation@M", "Acetyl@Protein_N-term"],
    }
    return raw


def _full_config() -> dict:
    return {
        "paths": {
            "checkpoint": None,
            "reference_fasta": "/ref.fasta",
            "hdf_dir": None,
            "predictions": ["/preds/*.csv"],
            "output_dir": "/out",
            "dia_files": "/dia.csv",
        },
        "tools": {"diann_exe": "/diann", "diann_scripts_dir": "/scripts"},
        "inference": {"hydra_overrides": ["data=x"]},
        "filter": {"min_score": 0.9, "require_full_coverage": True, "mass_equiv": True},
        "speclib": {
            "mode": "hla",
            "hla_threshold": 0.9,
            "binding_model": None,
            "min_len": 8,
            "max_len": 14,
            "charge_min": 1,
            "charge_max": 3,
            "missed_cleavages": 1,
            "max_var_mods": 0,
            "var_mods": [],
        },
        "slurm": {
            "partitions": {"cpu": ["cpu-a", "cpu-b"], "gpu": ["gpu-a"]},
            "resources": {
                "inference": {"cpus": 10, "mem": "120GB", "time": "5:00:00", "gres": "gpu:1"},
                "extend_fasta": {"cpus": 1, "mem": "16GB", "time": "0:30:00", "gres": None},
                "speclib": {"cpus": 4, "mem": "64GB", "time": "6:00:00", "gres": "gpu:1"},
                "search": {"cpus": 1, "mem": "5GB", "time": "14-00:00:00", "gres": None},
                "analysis": {"cpus": 1, "mem": "16GB", "time": "0:30:00", "gres": None},
            },
            "diann": {
                "max_parallel": 20,
                "nodelist": None,
                "first_search": {"cpus": 10, "mem": "110GB", "time": "5:00:00"},
                "second_search": {"cpus": 64, "mem": "450GB", "time": "14-00:00:00"},
            },
        },
    }


def _profiled_slurm_config() -> dict:
    slurm = deepcopy(_full_config()["slurm"])
    slurm["profile"] = "cluster-a"
    slurm["profiles"] = {
        "cluster-a": {
            "partitions": {"cpu": ["cpu-profile-a"], "gpu": ["gpu-profile-a"]},
            "diann": {"nodelist": "node01,node02,node03"},
        },
        "cluster-b": {
            "partitions": {"cpu": ["cpu-profile-b"], "gpu": ["gpu-profile-b"]},
            "diann": {"nodelist": None},
        },
    }
    del slurm["partitions"]
    slurm["diann"]["nodelist"] = None
    return slurm


def _write_default_slurm(tmp_path: Path, slurm: dict) -> Path:
    defaults = tmp_path / "default_slurm.yaml"
    defaults.write_text(yaml.safe_dump({"slurm": slurm}), encoding="utf-8")
    return defaults


def test_read_diann_version_parses_header(monkeypatch) -> None:
    def fake_run(args, check, capture_output, text):
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout="\nDIA-NN 2.3.2 Academia  (Data-Independent Acquisition by Neural Networks)\n",
            stderr="",
        )

    monkeypatch.setattr(dia_search_core.subprocess, "run", fake_run)

    assert dia_search_core._read_diann_version(Path("/diann-linux")) == "2.3.2"


def test_assert_supported_diann_version_rejects_other_versions(monkeypatch) -> None:
    monkeypatch.setattr(dia_search_core, "_read_diann_version", lambda diann_exe: "2.2.0")

    with pytest.raises(ValueError, match=r"DIA-NN 2\.3\.x is required"):
        dia_search_core._assert_supported_diann_version(Path("/diann-linux"))


def test_load_config_parses_yaml(tmp_path: Path) -> None:
    config = tmp_path / "dia_search.yaml"
    config.write_text(yaml.safe_dump(_full_config()), encoding="utf-8")

    settings = load_dia_search_config(config)

    assert settings.checkpoint is None
    assert settings.binding_model is None
    assert settings.reference_fasta == Path("/ref.fasta")
    assert settings.predictions == ["/preds/*.csv"]
    assert settings.min_score == 0.9
    assert settings.cpu_partitions == ["cpu-a", "cpu-b"]
    assert settings.gpu_partitions == ["gpu-a"]
    assert settings.resources[DiaSearchStep.SPECLIB].cpus == 4
    assert settings.resources[DiaSearchStep.SPECLIB].gres == "gpu:1"
    assert settings.diann_first_search.mem == "110GB"
    assert settings.max_parallel == 20


def test_load_config_resolves_relative_diann_scripts_dir(tmp_path: Path) -> None:
    raw = _full_config()
    raw["tools"]["diann_scripts_dir"] = "../diann"
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = config_dir / "dia_search.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    settings = load_dia_search_config(config)

    assert settings.diann_scripts_dir == tmp_path / "diann"


def test_load_config_merges_shared_slurm_defaults(tmp_path: Path) -> None:
    raw = _full_config()
    default_slurm = raw["slurm"]
    _write_default_slurm(tmp_path, default_slurm)
    raw["slurm"] = {
        "defaults": "default_slurm.yaml",
        "diann": {"first_search": {"cpus": 12}},
    }
    config = _write_config(tmp_path, raw)

    settings = load_dia_search_config(config)

    assert settings.cpu_partitions == ["cpu-a", "cpu-b"]
    assert settings.resources[DiaSearchStep.SPECLIB].mem == "64GB"
    assert settings.diann_first_search.cpus == 12
    assert settings.diann_first_search.mem == "110GB"


def test_load_config_applies_default_slurm_profile(tmp_path: Path) -> None:
    raw = _full_config()
    _write_default_slurm(tmp_path, _profiled_slurm_config())
    raw["slurm"] = {"defaults": "default_slurm.yaml"}
    config = _write_config(tmp_path, raw)

    settings = load_dia_search_config(config)

    assert settings.cpu_partitions == ["cpu-profile-a"]
    assert settings.gpu_partitions == ["gpu-profile-a"]
    assert settings.diann_nodelist == "node01,node02,node03"


def test_load_config_selects_slurm_profile_from_dataset_config(tmp_path: Path) -> None:
    raw = _full_config()
    _write_default_slurm(tmp_path, _profiled_slurm_config())
    raw["slurm"] = {"defaults": "default_slurm.yaml", "profile": "cluster-b"}
    config = _write_config(tmp_path, raw)

    settings = load_dia_search_config(config)

    assert settings.cpu_partitions == ["cpu-profile-b"]
    assert settings.gpu_partitions == ["gpu-profile-b"]
    assert settings.diann_nodelist is None


def test_load_config_profile_keeps_explicit_dataset_overrides(tmp_path: Path) -> None:
    raw = _full_config()
    _write_default_slurm(tmp_path, _profiled_slurm_config())
    raw["slurm"] = {
        "defaults": "default_slurm.yaml",
        "profile": "cluster-b",
        "partitions": {"cpu": ["p.custom"]},
        "diann": {"nodelist": "custom-node"},
    }
    config = _write_config(tmp_path, raw)

    settings = load_dia_search_config(config)

    assert settings.cpu_partitions == ["p.custom"]
    assert settings.diann_nodelist == "custom-node"


def test_repository_dataset_configs_use_default_hpcl92_profile() -> None:
    config_dir = Path("scripts/dia_search/configs")
    config_paths = sorted(path for path in config_dir.glob("*.yaml") if path.name != "default_slurm.yaml")

    assert config_paths
    for config_path in config_paths:
        settings = load_dia_search_config(config_path)
        assert settings.cpu_partitions == ["p.hpcl92"], config_path
        assert settings.gpu_partitions == ["p.hpcl93"], config_path
        assert settings.diann_nodelist == "hpcl9201,hpcl9202,hpcl9203", config_path


def test_load_config_missing_key_fails_loudly(tmp_path: Path) -> None:
    raw = _full_config()
    del raw["filter"]["min_score"]
    config = tmp_path / "dia_search.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(KeyError, match="min_score"):
        load_dia_search_config(config)


def test_load_config_missing_section_fails_loudly(tmp_path: Path) -> None:
    raw = _full_config()
    del raw["slurm"]
    config = tmp_path / "dia_search.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(KeyError, match="slurm"):
        load_dia_search_config(config)


def test_extend_fasta_accepts_prediction_override(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "dia_search.yaml"
    config.write_text("paths: {}\n", encoding="utf-8")
    captured = []
    monkeypatch.setattr(dia_search, "load_dia_search_config", lambda path: path)
    monkeypatch.setattr(
        dia_search,
        "extend_reference_fasta",
        lambda settings, predictions=None: captured.append((settings, predictions)),
    )

    result = CliRunner().invoke(
        dia_search.app,
        [
            "extend-fasta",
            "--config",
            str(config),
            "--predictions",
            "/out/predictions/*_predictions.csv",
            "--predictions",
            "/extra/predictions.csv",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured == [(config, ["/out/predictions/*_predictions.csv", "/extra/predictions.csv"])]


def test_submit_accepts_skip_to(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "dia_search.yaml"
    config.write_text("paths: {}\n", encoding="utf-8")
    captured = []
    monkeypatch.setattr(
        dia_search,
        "submit_dia_search_pipeline",
        lambda path, root, skip_to, overrides: captured.append((path, skip_to)),
    )

    result = CliRunner().invoke(dia_search.app, ["submit", "--config", str(config), "--skip-to", "speclib"])

    assert result.exit_code == 0, result.output
    assert captured == [(config, DiaSearchStep.SPECLIB)]


def _write_config(tmp_path: Path, raw: dict) -> Path:
    config = tmp_path / "dia_search.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config


class _FakeSubmititJob:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


def _capture_submitit(monkeypatch) -> list[dict]:
    calls = []

    class FakeExecutor:
        def __init__(self, folder):
            self.folder = Path(folder)
            self.parameters = {}

        def update_parameters(self, **kwargs):
            self.parameters.update(kwargs)

        def submit(self, fn, *args):
            job_id = str(100 + len(calls) + 1)
            calls.append(
                {
                    "kind": "submit",
                    "folder": self.folder,
                    "parameters": dict(self.parameters),
                    "fn": fn,
                    "args": args,
                    "job_id": job_id,
                }
            )
            return _FakeSubmititJob(job_id)

        def map_array(self, fn, *iterables):
            job_id = str(100 + len(calls) + 1)
            items = list(zip(*iterables, strict=False))
            calls.append(
                {
                    "kind": "map_array",
                    "folder": self.folder,
                    "parameters": dict(self.parameters),
                    "fn": fn,
                    "items": items,
                    "job_id": job_id,
                }
            )
            return [_FakeSubmititJob(f"{job_id}_{idx}") for idx, _item in enumerate(items)]

    monkeypatch.setattr(dia_search_core.submitit, "AutoExecutor", FakeExecutor)
    return calls


def test_submit_skip_to_speclib_chains_from_speclib(tmp_path: Path, monkeypatch) -> None:
    raw = _full_config()
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    calls = _capture_submitit(monkeypatch)

    job_ids = submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.SPECLIB)

    assert job_ids == {"speclib": "101", "search": "102", "analysis": "103"}
    assert [call["parameters"]["slurm_job_name"] for call in calls] == [
        "generate-speclib",
        "diann-search",
        "dia-analysis",
    ]
    assert calls[0]["parameters"]["slurm_dependency"] is None
    assert calls[1]["parameters"]["slurm_dependency"] == "afterok:101"
    assert calls[2]["parameters"]["slurm_dependency"] == "afterok:102"


@pytest.mark.parametrize(
    ("configured_nodelist", "expected_nodelist"),
    [("node01,node02,node03", "node01,node02,node03"), (None, None)],
)
def test_load_config_parses_diann_nodelist(tmp_path: Path, configured_nodelist, expected_nodelist) -> None:
    raw = _full_config()
    raw["slurm"]["diann"]["nodelist"] = configured_nodelist
    config = _write_config(tmp_path, raw)

    settings = load_dia_search_config(config)

    assert settings.diann_nodelist == expected_nodelist


def test_submit_submitit_includes_slurm_resources(tmp_path: Path, monkeypatch) -> None:
    raw = _full_config()
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    calls = _capture_submitit(monkeypatch)

    submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.SPECLIB)

    speclib_params = calls[0]["parameters"]
    assert speclib_params["slurm_partition"] == "gpu-a"
    assert speclib_params["cpus_per_task"] == 4
    assert speclib_params["slurm_mem"] == "64GB"
    assert speclib_params["slurm_time"] == "6:00:00"
    assert speclib_params["slurm_gres"] == "gpu:1"
    assert speclib_params["slurm_use_srun"] is False


def test_submit_full_pipeline_extends_from_inference_predictions(tmp_path: Path, monkeypatch) -> None:
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    (hdf_dir / "sample.hdf").write_text("", encoding="utf-8")
    raw = _full_config()
    raw["paths"]["checkpoint"] = str(tmp_path / "model.ckpt")
    raw["paths"]["hdf_dir"] = str(hdf_dir)
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    calls = _capture_submitit(monkeypatch)

    job_ids = submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.INFERENCE)

    assert job_ids == {
        "inference": "101",
        "extend-fasta": "102",
        "speclib": "103",
        "search": "104",
        "analysis": "105",
    }
    assert calls[0]["kind"] == "map_array"
    assert calls[0]["parameters"]["slurm_array_parallelism"] == 16
    assert calls[1]["parameters"]["slurm_dependency"] == "afterok:101"
    extend_script = Path(raw["paths"]["output_dir"]) / "run_extend-fasta.sh"
    script_text = extend_script.read_text(encoding="utf-8")
    assert "--predictions" in script_text
    assert str(Path(raw["paths"]["output_dir"]) / "predictions" / "*_predictions.csv") in script_text
    assert "/preds/*.csv" not in script_text


def _read_diann_config(config_path: Path) -> dict[str, str]:
    """Parse a written diann.config into a mapping, resolving shell quoting like ``source`` does."""
    return dict(assignment.split("=", 1) for assignment in shlex.split(config_path.read_text(encoding="utf-8")))


def _source_diann_config(config_path: Path, *keys: str, monkeypatch) -> list[str]:
    """Source a written diann.config in bash and return the named variables as the shell sees them.

    This is the real contract the config file has to satisfy, so the values are read back through
    ``source`` rather than by parsing the text.
    """
    script = 'set -eu; source "$1"; shift; for name in "$@"; do printf "%s\\0" "${!name}"; done'
    sourced = subprocess.run(  # noqa: S603
        [shutil.which("bash"), "-c", script, "_", str(config_path), *keys],
        capture_output=True,
        text=True,
        check=True,
    )
    return sourced.stdout.split("\0")[:-1]


def _run_diann_search_from_raw_config(
    tmp_path: Path, monkeypatch, raw: dict, overrides: dict[str, str] | None = None
) -> tuple[Path, Path, list[str]]:
    output_dir = tmp_path / "out"
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    diann_exe = tmp_path / "diann-linux"
    diann_exe.write_text("", encoding="utf-8")
    dia_files = tmp_path / "dia_files.csv"
    dia_files.write_text("run,path\nsample,/tmp/sample.raw\n", encoding="utf-8")
    raw["paths"]["output_dir"] = str(output_dir)
    raw["paths"]["dia_files"] = str(dia_files)
    raw["tools"]["diann_exe"] = str(diann_exe)
    raw["tools"]["diann_scripts_dir"] = str(scripts_dir)
    config = _write_config(tmp_path, raw)
    (output_dir / "speclib.tsv").parent.mkdir(parents=True)
    (output_dir / "speclib.tsv").write_text("", encoding="utf-8")
    (output_dir / "extended.fasta").write_text(">x\nPEPTIDE\n", encoding="utf-8")
    (scripts_dir / "run_diann_from_filelist.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (scripts_dir / "submit_diann_jobs.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    calls = []

    def fake_run(args, cwd, check):
        calls.append((args, cwd, check))
        report_dir = output_dir / f"search_{dia_files.stem}_diann"
        report_dir.mkdir()
        (report_dir / "report.parquet").write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(args=args, returncode=0)

    with monkeypatch.context() as run_monkeypatch:
        run_monkeypatch.setattr(dia_search_core, "_assert_supported_diann_version", lambda diann_exe: None)
        run_monkeypatch.setattr(dia_search_core.subprocess, "run", fake_run)
        search_dir = run_diann_search(load_dia_search_config(config), overrides=overrides)

    assert search_dir == output_dir / f"search_{dia_files.stem}_diann"
    return search_dir, output_dir / "diann.config", calls[0][0]


def test_run_diann_search_writes_config_resources_and_uses_config_only_slurm_args(tmp_path: Path, monkeypatch) -> None:
    raw = _full_config()
    raw["slurm"]["diann"]["nodelist"] = "node01,node02"
    raw["slurm"]["diann"]["first_search"]["cpus"] = 12

    _search_dir, config_path, command = _run_diann_search_from_raw_config(tmp_path, monkeypatch, raw)

    assert "--partition" not in command
    assert "--nodelist" not in command
    written = _read_diann_config(config_path)
    assert written["partition"] == "cpu-a,cpu-b"
    assert written["nodelist"] == "node01,node02"
    assert written["cpus_first_search"] == "12"
    assert written["mem_second_search"] == "450GB"


@pytest.mark.parametrize(
    ("profile", "expected_partition", "expected_nodelist"),
    [
        (None, "cpu-profile-a", "node01,node02,node03"),
        ("cluster-b", "cpu-profile-b", ""),
    ],
)
def test_run_diann_search_writes_selected_slurm_profile_to_diann_config(
    tmp_path: Path, monkeypatch, profile, expected_partition, expected_nodelist
) -> None:
    raw = _full_config()
    _write_default_slurm(tmp_path, _profiled_slurm_config())
    raw["slurm"] = {"defaults": "default_slurm.yaml"}
    if profile is not None:
        raw["slurm"]["profile"] = profile

    _search_dir, config_path, _command = _run_diann_search_from_raw_config(tmp_path, monkeypatch, raw)

    written = _read_diann_config(config_path)
    assert written["partition"] == expected_partition
    assert written["nodelist"] == expected_nodelist


def test_load_config_parses_speclib_mode(tmp_path: Path) -> None:
    hla_dir = tmp_path / "hla"
    hla_dir.mkdir()
    tryptic_dir = tmp_path / "tryptic"
    tryptic_dir.mkdir()
    hla_config = _write_config(hla_dir, _full_config())
    tryptic_config = _write_config(tryptic_dir, _tryptic_config())

    hla_settings = load_dia_search_config(hla_config)
    tryptic_settings = load_dia_search_config(tryptic_config)

    assert hla_settings.speclib_mode is SpecLibMode.HLA
    assert tryptic_settings.speclib_mode is SpecLibMode.TRYPTIC
    assert tryptic_settings.var_mods == ["Oxidation@M", "Acetyl@Protein_N-term"]
    assert tryptic_settings.charge_min == 2
    assert tryptic_settings.charge_max == 4
    assert tryptic_settings.missed_cleavages == 2


def test_run_diann_search_hla_mode_writes_nonspecific_flags(tmp_path: Path, monkeypatch) -> None:
    _search_dir, config_path, _command = _run_diann_search_from_raw_config(tmp_path, monkeypatch, _full_config())

    config_text = config_path.read_text(encoding="utf-8")
    assert dia_search_core.ALL_20_CUT in config_text
    assert "Cysteinyl" in config_text
    assert "min_pr_charge=1" in config_text
    assert "max_pr_charge=4" in config_text
    assert "missed_cleavages=1" in config_text


def test_run_diann_search_tryptic_mode_writes_tryptic_flags(tmp_path: Path, monkeypatch) -> None:
    _search_dir, config_path, _command = _run_diann_search_from_raw_config(tmp_path, monkeypatch, _tryptic_config())

    config_text = config_path.read_text(encoding="utf-8")
    assert "--cut K*;R*" in config_text
    assert "--unimod4" in config_text
    assert "--met-excision" in config_text
    assert "--var-mods 1" in config_text
    assert "--var-mod UniMod:35;15.994915;M" in config_text
    assert "--var-mod UniMod:1;42.010565;*n" in config_text
    assert "min_pr_charge=2" in config_text
    assert "max_pr_charge=4" in config_text
    assert "missed_cleavages=2" in config_text
    assert dia_search_core.ALL_20_CUT not in config_text
    assert "Cysteinyl" not in config_text


def test_diann_config_override_precedence_and_values(tmp_path: Path, monkeypatch, caplog) -> None:
    raw = _full_config()
    raw["diann"] = {"extra": {"mass_acc": 10, "scan_window": 8, "reanalyse": True, "use_quant": False}}

    _search_dir, config_path, _command = _run_diann_search_from_raw_config(
        tmp_path, monkeypatch, raw, overrides={"mass_acc": "20", "min_pr_charge": "3"}
    )

    written = _read_diann_config(config_path)
    assert written["mass_acc"] == "20"
    assert written["min_pr_charge"] == "3"
    assert written["scan_window"] == "8"
    assert written["mass_acc_ms1"] == "0"
    assert written["reanalyse"] == "yes"
    assert written["use_quant"] == "no"
    assert "speclib.charge_min" in caplog.text


def test_load_config_rejects_unknown_diann_extra_key(tmp_path: Path) -> None:
    raw = _full_config()
    raw["diann"] = {"extra": {"mass_accuracy": 10}}
    config = _write_config(tmp_path, raw)

    with pytest.raises(KeyError, match="mass_acc"):
        load_dia_search_config(config)


def test_diann_config_round_trips_through_bash_source(tmp_path: Path, monkeypatch) -> None:
    raw = _tryptic_config()
    raw["slurm"]["diann"]["nodelist"] = ""

    _search_dir, config_path, _command = _run_diann_search_from_raw_config(tmp_path, monkeypatch, raw)

    custom_mods, nodelist = _source_diann_config(config_path, "custom_mods", "nodelist", monkeypatch=monkeypatch)
    assert custom_mods == _read_diann_config(config_path)["custom_mods"]
    assert "--var-mod UniMod:35;15.994915;M" in custom_mods
    assert nodelist == ""


def test_submit_forwards_overrides_to_search_command(tmp_path: Path, monkeypatch) -> None:
    raw = _full_config()
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    _capture_submitit(monkeypatch)

    submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.SEARCH, {"mass_acc": "10"})

    script = (tmp_path / "out" / "run_diann-search.sh").read_text(encoding="utf-8")
    assert "--set mass_acc=10" in script


def test_submit_rejects_unknown_override_key_before_submitting(tmp_path: Path, monkeypatch) -> None:
    raw = _full_config()
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    submitted = _capture_submitit(monkeypatch)

    with pytest.raises(KeyError, match="Unknown DIA-NN config key"):
        submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.SEARCH, {"mass_accuracy": "10"})

    assert submitted == []


def test_parse_overrides_requires_key_value_pairs() -> None:
    assert dia_search._parse_overrides(["mass_acc=10", "scan_window=8"]) == {"mass_acc": "10", "scan_window": "8"}
    with pytest.raises(typer.BadParameter):
        dia_search._parse_overrides(["mass_acc"])


def test_generate_speclib_forwards_mode_and_mods(tmp_path: Path, monkeypatch) -> None:
    config = _write_config(tmp_path, _tryptic_config())
    captured: list[list[str]] = []
    captured_env: list[dict] = []

    def fake_run(command, check, env=None):
        captured.append(command)
        captured_env.append(env)
        return subprocess.CompletedProcess(args=command, returncode=0)

    monkeypatch.setattr(dia_search.subprocess, "run", fake_run)

    result = CliRunner().invoke(dia_search.app, ["generate-speclib", "--config", str(config)])

    assert result.exit_code == 0, result.output
    command = captured[0]
    assert command[:3] == ["uv", "run", "--script"]
    assert command[3].endswith("generate_speclib.py")
    assert "VIRTUAL_ENV" not in captured_env[0]
    assert "--mode" in command
    assert command[command.index("--mode") + 1] == "tryptic"
    assert command[command.index("--var-mods") + 1] == "Oxidation@M,Acetyl@Protein_N-term"
    assert command[command.index("--charge-max") + 1] == "4"
    assert command[command.index("--missed-cleavages") + 1] == "2"
