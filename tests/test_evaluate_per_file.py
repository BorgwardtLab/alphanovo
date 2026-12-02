"""Per-file evaluation retains independent metrics for each input."""

import pandas as pd
from omegaconf import OmegaConf
from typer.testing import CliRunner

from scripts import evaluate_per_file


def test_cli_evaluates_each_input(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("human", "mouse"):
        (inputs / f"{name}.hdf").touch()
    config = OmegaConf.create(
        {
            "inference": {"compute_metrics": True},
            "model": {"prediction_method": "greedy", "n_beams": 1},
            "preprocessing": {"min_intensity": 0.0},
        }
    )
    captured = []

    class Controller:
        def __init__(self, config):
            self.config = config

        def prepare_inference(self):
            pass

        def predict_prepared(self, paths):
            assert self.config.inference.compute_metrics
            assert len(paths) == 1
            assert paths[0].parent == inputs
            captured.append(paths[0].stem)
            return ["batch"], None

        def prediction_blocks(self, predictions):
            assert predictions == ["batch"]
            yield pd.DataFrame({"beam_rank": [0, 1]})

        def compute_dataset_metrics(self, best):
            assert len(best) == 1
            return {"test/mass_precision_recall": {"pep_recall": 0.5}}

        def release_inference_data(self):
            pass

    monkeypatch.setattr(evaluate_per_file, "build_config", lambda *_args: config)
    monkeypatch.setattr(evaluate_per_file, "configure_logging", lambda _path: None)
    monkeypatch.setattr(evaluate_per_file, "ModelController", Controller)
    destination = tmp_path / "metrics.csv"
    result = CliRunner().invoke(
        evaluate_per_file.app,
        ["--checkpoint", str(tmp_path / "model.ckpt"), "--peak-dir", str(inputs), "--output-csv", str(destination)],
    )
    assert result.exit_code == 0, result.output
    assert captured == ["human", "mouse"]
    assert pd.read_csv(destination)["test/mass_precision_recall_pep_recall"].tolist() == [0.5, 0.5]
