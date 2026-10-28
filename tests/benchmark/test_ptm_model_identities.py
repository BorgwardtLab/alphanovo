from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments.benchmark import ptm_holdout_panels as panels
from experiments.benchmark.evaluation import ENTRY_KEYS
from experiments.benchmark.score import run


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


@pytest.mark.parametrize("emits", [True, False])
def test_scoring_writes_shared_ptm_intervals_consumed_by_panel_data(tmp_path: Path, monkeypatch, emits) -> None:
    models = ["AlphaNovo", "RNoVA"]
    references = pd.DataFrame(
        {
            "dataset": "ptm_holdout",
            "species": ["phospho"] * 3 + ["phospho_multi"] * 3,
            "input_file": "prepared.hdf",
            "input_entry_id": ["0", "1", "2"] * 2,
            "source_file": "source.raw",
            "source_spectrum_id": ["s:0", "s:0", "s:2"] * 2,
            "sequence": ["A", "C", "D"] * 2,
            "mods": "",
            "mod_sites": "",
        }
    )
    reference_path = tmp_path / "references.parquet"
    references.to_parquet(reference_path, index=False)
    predictions = references.loc[references.input_entry_id.ne("2"), ENTRY_KEYS].copy()
    predictions["pred_masses"] = [[71.037113805] if emits else []] * len(predictions)
    prediction_path = tmp_path / "predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    output = tmp_path / "scored"
    config = {
        "references": [
            {"path": str(reference_path), "dataset": "ptm_holdout", "species": species}
            for species in references.species.unique()
        ],
        "models": dict.fromkeys(models, str(prediction_path)),
        "output_root": str(output),
        "bootstrap": {"num_replicates": 32, "seed": 19, "chunk_size": 5, "resampling_unit": "backbone"},
        "curves": {
            "n_points": 10,
            "workers": 1,
            "bootstrap": {"num_replicates": 32, "seed": 19, "confidence_level": 0.95},
        },
    }
    config_path = tmp_path / "scoring.yaml"
    config_path.write_text(yaml.safe_dump(config))
    run(config_path)
    pd.DataFrame(
        [
            {"stratum": species, "modification": "Phospho@S", "psms_emitted": 3, "built": True}
            for species in references.species.unique()
        ]
    ).to_csv(tmp_path / "manifest.csv", index=False)
    monkeypatch.setenv("BENCHMARK_SUITE_ROOT", str(output))

    intervals = panels.load_intervals("benchmark")
    assert len(intervals) == 4
    assert intervals.n_psms.eq(3).all()
    assert intervals.n_spectra.eq(2).all()
    assert intervals.n_backbones.eq(3).all()
    assert intervals.num_replicates.eq(32).all()
    assert intervals.seed.eq(19).all()
    assert intervals.pep_recall.tolist() == pytest.approx([1 / 3 if emits else 0.0] * 4)
    assert intervals.pep_precision.eq(0.5 if emits else 1.0).all()
    if not emits:
        assert intervals.pep_precision_interval_status.eq("undefined_point").all()
        assert intervals.pep_precision_lo.isna().all()
        assert intervals.pep_precision_hi.isna().all()
    for metric in ("pep_recall", "pep_precision"):
        for bound in ("lo", "hi"):
            values = intervals[f"{metric}_{bound}"]
            np.testing.assert_allclose(values, values.iloc[0], equal_nan=True)

    frame, _ = panels.load_panel_data("benchmark", tmp_path, min_psms=1)
    panels.write_panel_evidence(frame, tmp_path / "products")
    capabilities = pd.read_csv(tmp_path / "products" / "ptm_checkpoint_capabilities.csv").set_index("model")
    assert set(frame.model) == set(models)
    assert len(frame) == 8
    assert frame.n_psms.eq(3).all()
    precision = frame.loc[frame.short_metric.eq("pep_precision"), "value"]
    assert precision.eq(0.5 if emits else 1.0).all()
    assert "panel_key" not in frame
    assert capabilities.loc["AlphaNovo", "decoder_support"].eq("fixed").all()
    assert capabilities.loc["RNoVA", "decoder_support"].eq("open").all()
    assert capabilities.loc["RNoVA", "endpoint"].eq("discovery_and_sequencing").all()

    (output / "metrics" / "ptm_holdout_bootstrap.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        panels.load_intervals("benchmark")
