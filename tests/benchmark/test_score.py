from pathlib import Path

from loguru import logger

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


def test_target_hdf_resolves_canonical_species_name(tmp_path: Path) -> None:
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    expected = hdf_dir / "Apis-mellifera.hdf"
    expected.touch()
    cell = DatasetCell("nine_species", "nine", hdf_dir, tmp_path / "mgf")

    assert _target_hdf(cell, "apis_mellifera") == expected
