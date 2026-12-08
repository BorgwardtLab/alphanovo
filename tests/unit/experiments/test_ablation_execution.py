"""Saved inference configs execute independently of the analysis index."""

import csv
import json
import subprocess

import h5py
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import call
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.tokenizers import Alphabet
from experiments.ablations.inference import executors
from experiments.ablations.inference.evaluate_checkpoints import app


@pytest.fixture
def source_labels():
    return {1: "PEPTIDE", 2: "PEPKIDE"}


@pytest.fixture
def checkpoint_alphabet(alphabet):
    return Alphabet(
        amino_acids=dict(reversed(alphabet.amino_acids.items())),
        modifications=alphabet.modifications,
        smiles_equivalences=alphabet.smiles_equivalences,
    )


@pytest.fixture
def saved_config_factory(tmp_path, hydra_config, source_labels, checkpoint_alphabet):
    source = tmp_path / "source/spectra.hdf"
    source.parent.mkdir()
    with h5py.File(source, "w") as handle:
        handle.create_dataset("library/precursor_df/spec_idx", data=list(source_labels))
        for name, values in {
            "sequence": list(source_labels.values()),
            "mods": [""] * len(source_labels),
            "mod_sites": [""] * len(source_labels),
        }.items():
            handle.create_dataset(f"library/precursor_df/{name}", data=[value.encode() for value in values])
        for name in (
            "isolation_window_target_mz",
            "isolation_window_lower_offset",
            "isolation_window_upper_offset",
        ):
            handle.create_dataset(f"library/precursor_df/{name}", data=[1] * len(source_labels))
    checkpoint = tmp_path / "checkpoint.ckpt"
    torch.save({"global_step": 17, "alphanovo_alphabet": checkpoint_alphabet.checkpoint_state()}, checkpoint)

    def save(variant="baseline", profile="holdouts"):
        destination = tmp_path / "evaluations" / variant / profile
        destination.mkdir(parents=True)
        config = hydra_config(
            "inference",
            overrides=[
                f"+ablations/training={variant}",
                f"+ablations/inference={profile}",
                f"inference.model.checkpoint={json.dumps(str(checkpoint))}",
                f"inference.peak_path={json.dumps(str(source))}",
                f"inference.output_path={json.dumps(str(destination / 'results'))}",
                "data.dataset_type=in_memory",
                "loaders.is_preprocessed=false",
                f"logs.path={json.dumps(str(destination))}",
            ],
        )
        path = destination / "config.yaml"
        OmegaConf.save(config, path, resolve=True)
        return path

    return save


@pytest.fixture
def saved_config(saved_config_factory):
    return saved_config_factory()


@pytest.fixture
def prediction_records(saved_config, source_labels, checkpoint_alphabet):
    config = OmegaConf.load(saved_config)
    rows = []
    for identifier, sequence in source_labels.items():
        tokens = [
            checkpoint_alphabet.cls_idx,
            *checkpoint_alphabet.encode(sequence, "", ""),
            checkpoint_alphabet.eos_idx,
        ]
        rows.extend(
            {
                "spec_idx": identifier,
                "beam_rank": rank,
                "uncalibrated_score": 0.9 - rank / 100,
                "truth": json.dumps(tokens),
                "peptide_prediction": json.dumps(tokens),
            }
            for rank in range(config.model.num_return_sequences)
        )
    return rows


@pytest.fixture
def inference_process(monkeypatch, prediction_records):
    calls = []

    def run(command, *, cwd, check):
        calls.append((command, cwd, check))
        directory = command[command.index("--config-path") + 1]
        name = command[command.index("--config-name") + 1]
        config = OmegaConf.load(f"{directory}/{name}.yaml")
        output = executors.REPOSITORY / config.inference.output_path
        output.mkdir(parents=True)
        with (output / "spectra_predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(prediction_records[0]))
            writer.writeheader()
            writer.writerows(prediction_records)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(executors.subprocess, "run", run)
    monkeypatch.setattr(executors, "configure_logging", lambda *_args: None)
    return calls


def test_cli_executes_saved_config_without_an_analysis_index(saved_config, inference_process):
    config = saved_config
    result = CliRunner().invoke(app, ["run", "--config", str(config)])
    assert result.exit_code == 0, result.output
    command, cwd, check = inference_process[0]
    assert command[:6] == ["uv", "run", "--no-sync", "python", "-m", "scripts.inference"]
    assert command[command.index("--config-path") + 1] == str(config.parent)
    assert cwd == executors.REPOSITORY
    assert check is True
    summary = json.loads((config.parent / "validation.json").read_text())
    assert summary["coverage"] == "complete"
    assert summary["source_spectra"] == summary["predicted_spectra"] == summary["correct_score_ge_zero"] == 2
    assert summary["global_step"] == 17
    assert summary["recall_score_ge_zero"] == 1.0


def test_hydra_dispatch_executes_a_saved_config(saved_config, inference_process):
    config = saved_config
    with initialize_config_dir(version_base="1.3", config_dir=str(executors.REPOSITORY / "experiments/ablations")):
        task = compose(config_name="launch", overrides=["task=inference", f"+task.config_path={config}"])
    call(task.task)
    assert len(inference_process) == 1
    command, _cwd, _check = inference_process[0]
    assert command[command.index("--config-path") + 1] == str(config.parent)


@pytest.mark.parametrize("expected_step", [17, 18])
def test_checkpoint_step_checked_before_inference(saved_config, inference_process, expected_step):
    summary_path = saved_config.parent / "validation.json"
    summary_path.write_text('{"global_step": 17}\n')
    if expected_step == 17:
        executors.execute_inference(saved_config, expected_checkpoint_step=expected_step)
        assert len(inference_process) == 1
        assert json.loads(summary_path.read_text())["coverage"] == "complete"
    else:
        with pytest.raises(ValueError, match="Checkpoint step 17 differs from expected step 18"):
            executors.execute_inference(saved_config, expected_checkpoint_step=expected_step)
        assert not inference_process
        assert not summary_path.exists()


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing_spectrum", "coverage differs"),
        ("missing_candidate", "candidates for every"),
        ("wrong_truth", "Saved truth differs"),
    ],
)
def test_completed_inference_requires_valid_source_coverage(
    saved_config, inference_process, prediction_records, defect, message
):
    if defect == "missing_spectrum":
        prediction_records[:] = [row for row in prediction_records if row["spec_idx"] == 1]
    elif defect == "missing_candidate":
        prediction_records.pop()
    else:
        prediction_records[0]["truth"] = "[]"

    with pytest.raises(ValueError, match=message):
        executors.execute_inference(saved_config)
    assert not (saved_config.parent / "validation.json").exists()


def test_limited_debug_run_validates_its_source_subset(saved_config, inference_process, prediction_records):
    config = OmegaConf.load(saved_config)
    config.debug.enable = True
    config.debug.limit_predict_batches = 1
    OmegaConf.save(config, saved_config)
    prediction_records[:] = [row for row in prediction_records if row["spec_idx"] == 1]

    executors.execute_inference(saved_config)

    summary = json.loads((saved_config.parent / "validation.json").read_text())
    assert summary["coverage"] == "debug_subset"
    assert summary["source_spectra"] == 2
    assert summary["predicted_spectra"] == summary["correct_score_ge_zero"] == 1
