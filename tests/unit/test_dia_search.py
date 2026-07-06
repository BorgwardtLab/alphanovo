import subprocess
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import alphanovo.cli.dia_search as dia_search_core
from alphanovo.cli.dia_search import DiaSearchStep, load_dia_search_config, submit_dia_search_pipeline
from scripts.dark import dia_search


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
        "speclib": {"hla_threshold": 0.9, "binding_model": None, "min_len": 8, "max_len": 14},
        "slurm": {
            "partition": "p.hpcl8",
            "partition_gpu": "p.hpcl93",
            "partition_second": "p.hpcl92",
            "max_parallel": 20,
        },
    }


def test_extend_fasta_loads_config(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "dia_search.yaml"
    config.write_text("paths: {}\n", encoding="utf-8")
    captured = []
    monkeypatch.setattr(dia_search, "load_dia_search_config", lambda path: path)
    monkeypatch.setattr(
        dia_search,
        "extend_reference_fasta",
        lambda settings, predictions=None: captured.append((settings, predictions)),
    )

    result = CliRunner().invoke(dia_search.app, ["extend-fasta", "--config", str(config)])

    assert result.exit_code == 0, result.output
    assert captured == [(config, None)]


def test_load_config_parses_yaml(tmp_path: Path) -> None:
    config = tmp_path / "dia_search.yaml"
    config.write_text(yaml.safe_dump(_full_config()), encoding="utf-8")

    settings = load_dia_search_config(config)

    assert settings.checkpoint is None
    assert settings.binding_model is None
    assert settings.reference_fasta == Path("/ref.fasta")
    assert settings.predictions == ["/preds/*.csv"]
    assert settings.min_score == 0.9
    assert settings.max_parallel == 20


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
        dia_search, "submit_dia_search_pipeline", lambda path, root, skip_to: captured.append((path, skip_to))
    )

    result = CliRunner().invoke(dia_search.app, ["submit", "--config", str(config), "--skip-to", "speclib"])

    assert result.exit_code == 0, result.output
    assert captured == [(config, DiaSearchStep.SPECLIB)]


def _write_config(tmp_path: Path, raw: dict) -> Path:
    config = tmp_path / "dia_search.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config


def _capture_sbatch(monkeypatch) -> list[list[str]]:
    calls = []

    def fake_run(args, check, capture_output, text):
        calls.append(args)
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=f"Submitted batch job {100 + len(calls)}\n",
            stderr="",
        )

    monkeypatch.setattr(dia_search_core.subprocess, "run", fake_run)
    return calls


def test_submit_skip_to_speclib_chains_from_speclib(tmp_path: Path, monkeypatch) -> None:
    raw = _full_config()
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    calls = _capture_sbatch(monkeypatch)

    job_ids = submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.SPECLIB)

    assert job_ids == {"speclib": 101, "search": 102, "analysis": 103}
    assert [call[1] for call in calls] == [
        "--job-name=generate-speclib",
        "--job-name=diann-search",
        "--job-name=dia-analysis",
    ]
    assert not any(arg.startswith("--dependency=") for arg in calls[0])
    assert "--dependency=afterok:101" in calls[1]
    assert "--dependency=afterok:102" in calls[2]


def test_load_config_parses_nodelist_second(tmp_path: Path) -> None:
    raw = _full_config()
    raw["slurm"]["nodelist_second"] = "hpcl9201,hpcl9202,hpcl9203"
    config = _write_config(tmp_path, raw)

    settings = load_dia_search_config(config)

    assert settings.nodelist_second == "hpcl9201,hpcl9202,hpcl9203"


def test_load_config_defaults_nodelist_second_to_none(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _full_config())

    settings = load_dia_search_config(config)

    assert settings.nodelist_second is None


def test_submit_sbatch_includes_slurm_resources(tmp_path: Path, monkeypatch) -> None:
    raw = _full_config()
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    calls = _capture_sbatch(monkeypatch)

    submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.SPECLIB)

    speclib_args = calls[0]
    assert "--cpus-per-task=4" in speclib_args
    assert "--mem=64GB" in speclib_args
    assert "--time=6:00:00" in speclib_args
    assert "--gres=gpu:1" in speclib_args


def test_submit_full_pipeline_extends_from_inference_predictions(tmp_path: Path, monkeypatch) -> None:
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    (hdf_dir / "sample.hdf").write_text("", encoding="utf-8")
    raw = _full_config()
    raw["paths"]["checkpoint"] = str(tmp_path / "model.ckpt")
    raw["paths"]["hdf_dir"] = str(hdf_dir)
    raw["paths"]["output_dir"] = str(tmp_path / "out")
    config = _write_config(tmp_path, raw)
    _capture_sbatch(monkeypatch)

    job_ids = submit_dia_search_pipeline(config, tmp_path, DiaSearchStep.INFERENCE)

    assert list(job_ids) == ["inference", "extend-fasta", "speclib", "search", "analysis"]
    extend_script = Path(raw["paths"]["output_dir"]) / "run_extend-fasta.sh"
    script_text = extend_script.read_text(encoding="utf-8")
    assert "--predictions" in script_text
    assert str(Path(raw["paths"]["output_dir"]) / "predictions" / "*_predictions.csv") in script_text
    assert "/preds/*.csv" not in script_text
