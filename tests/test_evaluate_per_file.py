"""Per-file evaluation must score each input against its own complete labels."""

import pandas as pd
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.utils.data import Results
from scripts import evaluate_per_file


def test_cli_configures_independent_references_per_input(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("human", "mouse"):
        (inputs / f"{name}.hdf").touch()
    config = OmegaConf.create(
        {
            "inference": {"references": None},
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

        def evaluate_prepared(self, paths, name):
            reference = self.config.inference.references[0]
            assert reference.path == str(paths[0].resolve())
            captured.append(reference.species)
            return Results(
                metrics={"test/mass_precision_recall": {"pep_recall": 0.5}},
                predictions=pd.DataFrame({"beam_rank": [0]}),
                name=name,
            )

        def release_inference_data(self):
            pass

    monkeypatch.setattr(evaluate_per_file, "build_config", lambda *_args: config)
    monkeypatch.setattr(evaluate_per_file, "ModelController", Controller)
    destination = tmp_path / "metrics.csv"
    result = CliRunner().invoke(
        evaluate_per_file.app,
        ["--checkpoint", str(tmp_path / "model.ckpt"), "--peak-dir", str(inputs), "--output-csv", str(destination)],
    )
    assert result.exit_code == 0, result.output
    assert captured == ["human", "mouse"]
    assert pd.read_csv(destination)["test/mass_precision_recall_pep_recall"].tolist() == [0.5, 0.5]
