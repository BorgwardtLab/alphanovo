"""The nine-species benchmark omits recall at FDR from evaluation and export."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from alphanovo.model.outputs import InferenceOutput
from alphanovo.runtime import ModelController
from alphanovo.utils.metrics import MassRecallAtFDR
from experiments.species_benchmark.nine_species_benchmark import evaluate_species, save_results


def test_nine_species_benchmark_skips_fdr(test_config, monkeypatch, tmp_path):
    config = test_config(overrides=["inference=nine_sp_filtered"])
    config.logs.path = str(tmp_path / "logs")
    config.inference.species_data_root = str(tmp_path)
    config.inference.results.path = str(tmp_path / "results")
    config.inference.results.filename = "benchmark.csv"
    species_path = tmp_path / "Mus-musculus.hdf"
    species_path.touch()

    controller = ModelController(config)
    alphabet = controller.alphabet
    peptide = alphabet.encode("PEPTIDE", "", "")
    tokens = torch.tensor([[alphabet.cls_idx, *peptide, alphabet.eos_idx]] * 3)
    output = InferenceOutput(
        prediction=tokens,
        gt_tokens=tokens,
        conf=torch.tensor([0.9, 0.8, 0.7]),
        spec_idx=torch.arange(3),
        precursors=torch.tensor([[1000.0, 2.0, 501.0]] * 3),
    )
    controller.model = SimpleNamespace(alphabet=alphabet)
    controller.trainer = SimpleNamespace(predict=lambda *args, **kwargs: [output])
    controller.datamodule = SimpleNamespace(
        setup=lambda **kwargs: None, predict_dataloader=lambda **kwargs: [], test_dataset=None
    )
    monkeypatch.setattr(controller, "prepare_inference", lambda: None)
    monkeypatch.setattr(controller, "initialize_data_module", lambda **kwargs: None)

    general_result = controller.evaluate(species_path)
    assert general_result.metrics["test/mass_recall_at_fdr"]["recall"] == 1.0

    def fail_fdr_calculation(*args, **kwargs):
        pytest.fail("The benchmark must skip recall-at-FDR computation")

    monkeypatch.setattr(MassRecallAtFDR, "compute_unbatched", fail_fdr_calculation)
    result = evaluate_species("Mus_musculus", config, controller, [])
    save_results([result], config)

    expected = {name for name in general_result.metrics_df.index if "mass_recall_at_fdr" not in name}
    metrics_csv = tmp_path / "results" / "Mus_musculus" / "Mus_musculus_metrics.csv"
    assert set(pd.read_csv(metrics_csv, index_col=0).index) == expected
    assert set(pd.read_csv(tmp_path / "results" / "benchmark.csv")["index"]) == expected
