import math
from pathlib import Path

import pandas as pd
import pytest
from loguru import logger

from experiments.benchmark import score_cell
from experiments.benchmark.registry import DatasetCell, ModelSpec
from experiments.benchmark.score import _flatten_metric, to_long
from experiments.benchmark.score_cell import _target_hdf

FX = Path("tests/test_data/benchmark")


def test_to_long_shape_from_alphanovo_metrics():
    cell = DatasetCell("nine_species", "nine", FX, FX)
    model = ModelSpec("AlphaNovo", "alphanovo", 1, "alphanovo", None, None, "ck")
    long = to_long(FX / "alphanovo_metrics.csv", model, cell)
    assert list(long.columns) == ["model", "dataset", "species", "metric", "value"]
    assert (long["model"] == "AlphaNovo").all()
    assert {"recall", "precision", "f1"} <= set(long["metric"])


def test_flatten_metric_warns_on_malformed_dict_cell():
    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        result = _flatten_metric("some_metric", "{malformed not a dict")
    finally:
        logger.remove(sink_id)
    assert result == {}
    assert any("some_metric" in str(m) for m in messages), "expected a WARNING mentioning the metric name 'some_metric'"


def test_flatten_metric_well_formed_dict_does_not_warn():
    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    try:
        result = _flatten_metric("test/mass_precision_recall", "{'pep_recall': 0.43, 'aa_prec': 0.61}")
    finally:
        logger.remove(sink_id)
    assert result == {"test/mass_precision_recall_pep_recall": 0.43, "test/mass_precision_recall_aa_prec": 0.61}
    assert messages == [], "well-formed dict cell must not emit any warnings"


def test_flatten_metric_parses_serialized_numpy_scalars():
    result = _flatten_metric(
        "test/mass_recall_at_fdr",
        "{'recall': np.float64(0.27836730405547383), 'threshold': np.float32(0.98481566)}",
    )

    assert result == {
        "test/mass_recall_at_fdr_recall": 0.27836730405547383,
        "test/mass_recall_at_fdr_threshold": 0.98481566,
    }


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        ("inf", math.inf),
        ("+inf", math.inf),
        ("-inf", -math.inf),
        ("nan", math.nan),
        ("tensor(-inf)", -math.inf),
        ("tensor(nan)", math.nan),
        ("np.float64(inf)", math.inf),
        ("np.float32(-inf)", -math.inf),
    ],
)
def test_flatten_metric_keeps_recall_with_nonfinite_threshold(threshold, expected):
    result = _flatten_metric("fdr", "{'recall': 0.5, 'threshold': " + threshold + "}")
    assert result["fdr_recall"] == 0.5
    if math.isnan(expected):
        assert math.isnan(result["fdr_threshold"])
    else:
        assert result["fdr_threshold"] == expected


def test_flatten_metric_preserves_quoted_nonfinite_keys():
    result = _flatten_metric("metric", "{'inf': 0.5, 'nan': 1.0}")
    assert result == {"metric_inf": 0.5, "metric_nan": 1.0}


def test_flatten_metric_does_not_evaluate_calls(tmp_path):
    marker = tmp_path / "must_not_exist"
    payload = "{'recall': 1.0, 'threshold': __import__('pathlib').Path(" + repr(str(marker)) + ").touch()}"
    assert _flatten_metric("fdr", payload) == {}
    assert not marker.exists()


def test_to_long_flattens_dict_and_tensor_cells(tmp_path):
    csv = tmp_path / "m.csv"
    csv.write_text(
        "species,test/recall,test/mass_precision_recall\n"
        "Homo,tensor(0.50),\"{'pep_recall': tensor(0.43), 'aa_prec': 0.61}\"\n"
    )
    cell = DatasetCell("nine_species", "nine", None, tmp_path)
    model = ModelSpec("Casanovo", "competitor", 1, "mztab", "casanovo", "cas", "ck")
    long = to_long(csv, model, cell)
    by_metric = dict(zip(long["metric"], long["value"], strict=True))
    assert by_metric["test/recall"] == 0.50
    assert by_metric["test/mass_precision_recall_pep_recall"] == 0.43
    assert by_metric["test/mass_precision_recall_aa_prec"] == 0.61
    assert all(isinstance(v, float) for v in long["value"])


def test_to_long_drops_stale_rnova_fdr_but_preserves_other_models(tmp_path):
    csv = tmp_path / "metrics.csv"
    pd.DataFrame(
        [{"species": "Homo", "test/mass_precision_recall_batched": 0.5, "test/mass_recall_at_fdr": 0.4}]
    ).to_csv(csv, index=False)
    cell = DatasetCell("cell", "five", None, tmp_path)
    rnova = ModelSpec("RNoVA", "competitor", 3, "csv", "rnova", "rnova", None)
    casanovo = ModelSpec("Casanovo", "competitor", 1, "mztab", "casanovo", "casanovo", "ckpt")

    rnova_metrics = set(to_long(csv, rnova, cell)["metric"])
    casanovo_metrics = set(to_long(csv, casanovo, cell)["metric"])

    assert rnova_metrics == {"test/mass_precision_recall_batched"}
    assert "test/mass_recall_at_fdr" in casanovo_metrics


def test_score_species_treats_missing_native_target_as_unavailable(tmp_path, monkeypatch, repaired_reference_pair):
    paths = repaired_reference_pair
    model = ModelSpec("RNoVA", "competitor", 3, "csv", "rnova", "rnova", None)
    cell = DatasetCell(
        "ptm_holdout", "ptm_holdout", paths["hdf"].parent, paths["mgf"].parent, reference_repair=paths["manifest"]
    )
    monkeypatch.setattr(score_cell, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(score_cell, "load_datasets", lambda _path: {cell.key: cell})
    monkeypatch.setattr(score_cell, "bench_root", lambda _runtag: tmp_path)
    predictions = score_cell.prediction_dir(tmp_path, model.name, cell.key)
    predictions.mkdir(parents=True)
    native = tmp_path / "native-rnova.csv"
    (predictions / "repaired.csv").symlink_to(native)
    shards = tmp_path / "shards"
    shards.mkdir()
    psm = shards / "RNoVA.repaired.psm.csv"

    unavailable = score_cell.score_species(
        cell.key, "repaired", str(paths["mgf"]), "run", str(shards), accept_malformed_pyroglu=False
    )
    assert unavailable == {}
    assert not psm.exists()

    native.write_text(
        "title,sequence,score\nfirst,PEPTIDE,1;1;1;1;1;1;1\nsecond,PEPTIDE,1;1;1;1;1;1;1\nthird,PEPTIDE,1;1;1;1;1;1;1\n"
    )
    available = score_cell.score_species(
        cell.key, "repaired", str(paths["mgf"]), "run", str(shards), accept_malformed_pyroglu=False
    )
    metrics = available[model.name]
    assert float(metrics["test/mass_precision_recall_batched"]["pep_recall"]) == pytest.approx(1 / 3)
    assert "test/mass_recall_at_fdr" not in metrics
    assert len(pd.read_csv(psm)) == 3


def test_target_hdf_resolves_canonical_species_name(tmp_path: Path) -> None:
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    expected = hdf_dir / "Apis-mellifera.hdf"
    expected.touch()
    cell = DatasetCell("nine_species", "nine", hdf_dir, tmp_path / "mgf")

    assert _target_hdf(cell, "apis_mellifera") == expected
