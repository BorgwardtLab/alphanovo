from pathlib import Path

import pandas as pd
import pytest

from experiments.benchmark import ptm_holdout_panels as panels


@pytest.mark.parametrize(
    ("model", "capability"),
    [("AlphaNovo", "fixed"), ("RNoVA", "open"), ("PrimeNovo-PTM", "mass_only"), ("Casanovo", "unsupported")],
)
def test_ptm_capabilities_use_canonical_model_identities(model: str, capability: str) -> None:
    assert panels.decoder_capability(model, "Phospho@S") == capability


@pytest.mark.parametrize("model", ["alphanovo", "RNovA"])
def test_ptm_rejects_noncanonical_model_identities(model: str) -> None:
    with pytest.raises(ValueError, match="canonical identities"):
        panels.filter_main_figure_models(pd.DataFrame({"model": [model]}))


def test_ptm_products_keep_one_model_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = ["AlphaNovo", "RNoVA"]
    metrics = [f"test/mass_precision_recall_batched_{metric}" for metric in ("pep_recall", "pep_precision")]
    master = pd.DataFrame(
        [
            {"model": model, "dataset": "ptm_holdout", "species": "phospho", "metric": metric, "value": 0.5}
            for model in models
            for metric in metrics
        ]
    )
    master.to_csv(tmp_path / "master_table.csv", index=False)
    pd.DataFrame([{"stratum": "phospho", "modification": "Phospho@S", "psms_emitted": 10, "built": True}]).to_csv(
        tmp_path / "manifest.csv", index=False
    )
    monkeypatch.setattr(panels, "bench_root", lambda _: tmp_path)

    frame, _ = panels.load_panel_data("benchmark", tmp_path, min_psms=1)
    panels.write_panel_evidence(frame, tmp_path / "products")
    capabilities = pd.read_csv(tmp_path / "products" / "ptm_checkpoint_capabilities.csv").set_index("model")

    assert set(frame.model) == set(models)
    assert "panel_key" not in frame
    assert capabilities.loc["AlphaNovo", "decoder_support"] == "fixed"
    assert capabilities.loc["RNoVA", "decoder_support"] == "open"
    assert capabilities.loc["RNoVA", "endpoint"] == "discovery_and_sequencing"
