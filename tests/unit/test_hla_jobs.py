import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from experiments.immunopeptidomics.shared import jobs


def test_evaluation_uses_the_frozen_cohort_and_saved_alphabet(monkeypatch):
    registry = SimpleNamespace(write_shared_rawbases=Mock(return_value="declared_runs.txt"))
    evaluator = SimpleNamespace(evaluate_model=Mock())
    modules = {f"{jobs.SHARED}.deleak": registry, f"{jobs.SHARED}.eval_model": evaluator}
    monkeypatch.setattr(jobs, "importlib", SimpleNamespace(import_module=modules.__getitem__))

    result = CliRunner().invoke(
        jobs.app,
        [
            "evaluate",
            "hla",
            "predictions",
            "gt.parquet",
            "output",
            "--cohort",
            "cohort.json",
            "--alphabet-contract",
            "alphabet.json",
        ],
    )

    assert result.exit_code == 0, result.exception
    registry.write_shared_rawbases.assert_called_once_with("hla")
    evaluator.evaluate_model.assert_called_once_with(
        "predictions", "gt.parquet", "output", "declared_runs.txt", "cohort.json", "alphabet.json"
    )


def test_failed_inference_cleans_its_private_staging_directory(tmp_path, monkeypatch):
    source = tmp_path / "run.hdf"
    source.write_bytes(b"hdf")
    commands = []

    def run(argv, *, check):
        assert check
        commands.append(argv)
        if "scripts/inference.py" in argv:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(jobs.subprocess, "run", run)
    result = CliRunner().invoke(
        jobs.app,
        ["inference", str(source), "model.ckpt", str(tmp_path / "predictions"), "--", "data.dataset_type=in_memory"],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, subprocess.CalledProcessError)
    staged = Path(commands[0][-1])
    assert f"inference.peak_path={staged}" in commands[1]
    assert "data.dataset_type=in_memory" in commands[1]
    assert not staged.parent.exists()


@pytest.mark.parametrize("model", ["casanovo", "instanovo", "instanovoplus", "modanovo", "primenovo", "rnova"])
def test_finalizer_preserves_native_adapter_arguments_and_scores_frozen_cohort(tmp_path, monkeypatch, model):
    tool = "instanovo" if model == "instanovoplus" else model
    source_name = {
        "casanovo": "grp1.mztab",
        "instanovo": "grp1.csv",
        "modanovo": "grp1.mztab",
        "primenovo": "run.tsv",
        "rnova": "run_rnova_denovo_seq.csv",
    }[tool]
    source_dir = tmp_path / ("mgf_rnova" if tool == "rnova" else tool)
    source_dir.mkdir()
    source = source_dir / source_name
    source.write_text("native output")
    parsers = {name: Mock(return_value={}) for name in ("casanovo", "instanovo", "modanovo", "primenovo", "rnova")}
    adapter = SimpleNamespace(
        **{f"parse_{name}": parser for name, parser in parsers.items()},
        write_predictions=Mock(),
        write_predictions_direct=Mock(),
    )
    evaluator = SimpleNamespace(evaluate_model=Mock())
    modules = {
        f"{jobs.SHARED}.external_to_predictions": adapter,
        f"{jobs.SHARED}.eval_model": evaluator,
        f"{jobs.SHARED}.deleak": SimpleNamespace(),
    }
    monkeypatch.setattr(jobs, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    output = tmp_path / f"predictions_{model}" if model != "rnova" else tmp_path / "predictions" / "rnova"
    output.mkdir(parents=True)
    (output / "stale_predictions.csv").touch()

    result = CliRunner().invoke(
        jobs.app,
        [
            "finalize",
            "hla",
            str(tmp_path),
            str(tmp_path / "gt.parquet"),
            "--model",
            model,
            "--mgf-dir",
            str(tmp_path / "mgf"),
            "--flat",
            "--reset",
            "--cohort",
            str(tmp_path / "cohort.json"),
        ],
    )

    assert result.exit_code == 0, result.exception
    assert not (output / "stale_predictions.csv").exists()
    if tool == "instanovo":
        peptide = "instanovoplus_predictions" if model == "instanovoplus" else "instanovo_predictions_beam_0"
        parsers[tool].assert_called_once_with(
            str(source), peptide, f"{model}_prediction_log_probability", listcol=model == "instanovoplus"
        )
    else:
        parsers[tool].assert_called_once_with(str(source))
    if tool in {"rnova", "primenovo"}:
        assert adapter.write_predictions_direct.call_args.args[0]["rawbase"] == "run"
    evaluator.evaluate_model.assert_called_once_with(
        str(output),
        str(tmp_path / "gt.parquet"),
        str(tmp_path / f"eval_{model}"),
        cohort_path=str(tmp_path / "cohort.json"),
    )
