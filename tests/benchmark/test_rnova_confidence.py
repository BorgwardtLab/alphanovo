import csv
import math

import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

from alphanovo.utils.metrics import recall_at_fdr
from experiments.benchmark.bootstrap_metrics import _competitor_loader
from experiments.benchmark.registry import DatasetCell, ModelSpec
from experiments.benchmark.score import _flatten_metric, to_long
from external_model_evals.cli import app
from external_model_evals.external_model_helpers import prepare_file_pair, psm_rows


@pytest.fixture
def native_export(tmp_path):
    def write(rows):
        path = tmp_path / "predictions.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["title", "sequence", "score"])
            writer.writerows(rows)
        return path

    return write


@pytest.mark.parametrize(
    ("scores", "expected"),
    [("5.17;5.20;4.56", 14.93), ("2.89;-0.46;-1.64", 0.79), ("-1;-2;-3", -6.0), ("1;-inf;2", -math.inf)],
)
def test_native_q_scores_are_summed_without_probability_transform(native_export, scores, expected):
    loaded = _competitor_loader("rnova", None)(str(native_export([[595, "PEP", scores]])))
    assert loaded.sequences == ["PEP"]
    assert loaded.confidence.tolist() == pytest.approx([expected])
    assert not loaded.index_addressed


def test_native_scan_labels_do_not_sort_or_scatter_predictions(native_export):
    path = native_export([[900, "PEP", "1;2;3"], [42, "AAA", "4;5;6"], [900, "GGG", "7;8;9"]])
    loaded = _competitor_loader("rnova", None)(str(path))
    assert loaded.sequences == ["PEP", "AAA", "GGG"]
    assert loaded.confidence.tolist() == [6.0, 15.0, 24.0]
    assert not loaded.index_addressed
    assert not loaded.reference_aligned


def test_scattered_export_explicitly_declares_full_reference_alignment(tmp_path):
    path = tmp_path / "scattered.csv"
    pd.DataFrame(
        {
            "title": [0, 1, 2],
            "sequence": ["PEP", "", "AAA"],
            "score": ["1;2;3", "nan", "4;5;6"],
            "benchmark_alignment": ["full_reference"] * 3,
        }
    ).to_csv(path, index=False)
    loaded = _competitor_loader("rnova", None)(str(path))
    assert loaded.reference_aligned
    assert loaded.sequences == ["PEP", "", "AAA"]
    assert loaded.confidence[[0, 2]].tolist() == [6.0, 15.0]
    assert math.isnan(loaded.confidence[1])


def test_unmarked_native_export_cannot_use_scattered_nan_score(native_export):
    with pytest.raises(ValueError, match="score count|native score"):
        _competitor_loader("rnova", None)(str(native_export([[0, "", "nan"]])))


@pytest.mark.parametrize("marker", ["", "native", "FULL_REFERENCE"])
def test_partial_or_unknown_alignment_marker_is_rejected(tmp_path, marker):
    path = tmp_path / "misdeclared.csv"
    pd.DataFrame(
        {
            "title": [0, 1],
            "sequence": ["PEP", "AAA"],
            "score": ["1;2;3", "4;5;6"],
            "benchmark_alignment": ["full_reference", marker],
        }
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="benchmark_alignment.*uniformly"):
        _competitor_loader("rnova", None)(str(path))


def test_decimal_token_sums_preserve_complete_fdr_ties(native_export):
    path = native_export([[0, "AAA", "0.1;0.2;0"], [1, "AA", "0.3;0"]])
    loaded = _competitor_loader("rnova", None)(str(path))
    assert loaded.confidence.tolist() == [0.3, 0.3]
    assert recall_at_fdr([True, False], loaded.confidence)[0] == 0.0


@pytest.mark.parametrize("scores", ["1;2", "1;2;3;4", "", "1;nan;3", "1;+inf;3", "1;bad;3", "1;;3"])
def test_invalid_or_misaligned_native_scores_fail_loudly(native_export, scores):
    path = native_export([[0, "PEP", scores]])
    with pytest.raises(ValueError, match="native score|score count"):
        _competitor_loader("rnova", None)(str(path))


def test_empty_prediction_is_a_nan_scored_miss(native_export):
    loaded = _competitor_loader("rnova", None)(str(native_export([[0, "", ""]])))
    assert loaded.sequences == [""]
    assert math.isnan(loaded.confidence[0])


def test_malformed_sequence_keeps_its_native_ranking_score(native_export):
    loaded = _competitor_loader("rnova", None)(str(native_export([[0, "PEP[unclosed", "1;2;3"]])))
    assert loaded.mods == ["Unresolved@Any_N-term"]
    assert loaded.confidence.tolist() == [6.0]


def test_rnova_retokenization_and_psm_export_preserve_scores_and_numeric_mods(tmp_path, native_export):
    path = native_export([[900, "M[15.995]PEP", "-1;-2;-3;-4"], [42, "PEP", "1;-inf;2"]])
    mgf = tmp_path / "targets.mgf"
    mgf.write_text(
        "BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=M+15.995PEP\nEND IONS\n"
        "BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=PEP\nEND IONS\n"
    )
    pair = prepare_file_pair(str(path), str(mgf), _competitor_loader("rnova", None))
    rows = psm_rows("native", pair.predictions, pair.targets, pair.confidence, pair.alphabet)
    assert [row["is_correct"] for row in rows] == [True, True]
    assert [row["score"] for row in rows] == [-10.0, -math.inf]
    assert recall_at_fdr([True, True], pair.confidence)[0] == 1.0
    assert pair.confidence.dtype == torch.float64


def test_truncated_native_export_cannot_change_the_denominator(tmp_path, native_export):
    path = native_export([[0, "PEP", "1;2;3"]])
    mgf = tmp_path / "targets.mgf"
    mgf.write_text("BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=PEP\nEND IONS\n" * 2)
    with pytest.raises(ValueError):
        prepare_file_pair(str(path), str(mgf), _competitor_loader("rnova", None))


def test_rnova_cli_publishes_raw_accuracy_without_shared_fdr(tmp_path, native_export):
    native_export([[0, "PEP", "-1;-2;-3"], [1, "AAA", "-2;-3;-4"]])
    mgf = tmp_path / "predictions.mgf"
    mgf.write_text("BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=PEP\nEND IONS\n" * 2)
    output = tmp_path / "metrics" / "results.csv"
    output.parent.mkdir()
    result = CliRunner().invoke(app, ["rnova", str(tmp_path), "--mgf-dir", str(tmp_path), "--output", str(output)])
    assert result.exit_code == 0, result.output
    metrics = pd.read_csv(output).iloc[0]
    flat = {key: value for name, raw in metrics.items() for key, value in _flatten_metric(name, raw).items()}
    assert flat["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(0.5)
    assert not any(key.startswith("test/mass_recall_at_fdr") for key in flat)
    assert not any("auc" in column for column in metrics.index)


def test_stale_native_fdr_does_not_survive_long_table_roundtrip(tmp_path, native_export):
    native_export([[0, "PEP", "-1;-2;-3"], [1, "PEP", "1;-inf;2"]])
    (tmp_path / "predictions.mgf").write_text("BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=PEP\nEND IONS\n" * 2)
    output = tmp_path / "metrics" / "results.csv"
    output.parent.mkdir()
    result = CliRunner().invoke(app, ["rnova", str(tmp_path), "--mgf-dir", str(tmp_path), "--output", str(output)])
    assert result.exit_code == 0, result.output
    model = ModelSpec("RNoVA", "competitor", 3, "csv", "rnova", "rnova", None)
    cell = DatasetCell("native", "native", None, tmp_path)
    long = to_long(output, model, cell).set_index("metric")["value"]
    assert not any(metric.startswith("test/mass_recall_at_fdr") for metric in long.index)


def test_native_header_only_export_is_not_a_completed_prediction(native_export):
    assert _competitor_loader("rnova", None)(str(native_export([]))) is None


@pytest.mark.parametrize("content", ["title,sequence\n0,PEP\n", "title,sequence,score\n0,PEP\n"])
def test_native_missing_column_or_incomplete_row_fails(tmp_path, content):
    path = tmp_path / "incomplete.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match="requires columns|Incomplete RNoVA"):
        _competitor_loader("rnova", None)(str(path))
