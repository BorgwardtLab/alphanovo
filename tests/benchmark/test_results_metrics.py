"""Regression tests for ``Results`` nested-dict and tensor serialization."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from alphanovo.utils import data as data_utils
from alphanovo.utils.data import Results, result_artifacts_complete


def test_save_csv_has_no_tensor_strings(tmp_path):
    """Results.save() must produce a CSV with only numeric values in the metric file.

    Regression for bug C5(a): flat_metrics stored tensors directly, causing
    ``to_csv`` to write ``"tensor(0.5)"`` instead of a numeric value.
    """
    metrics = {
        "scalar_float": 0.9,
        "scalar_tensor": torch.tensor(0.75),
        "nested": {
            "sub_a": torch.tensor(0.5),
            "sub_b": 0.3,
        },
    }
    r = Results(metrics=metrics, name="test_species")
    r.save(tmp_path)

    csv_path = tmp_path / "test_species_metrics.csv"
    assert csv_path.exists(), "metrics CSV was not written"

    df = pd.read_csv(csv_path, index_col=0)

    for idx, row in df.iterrows():
        cell = row["value"]
        assert not str(cell).startswith("tensor("), f"Metric '{idx}' has a tensor-string value in CSV: {cell!r}"
        float(cell)  # raises if not numeric


def test_format_metrics_flattens_nested_dict_with_tensor_values():
    """format_metrics flattens nested dicts and converts tensor sub-values to float."""
    metrics = {
        "top_float": 1.0,
        "top_tensor": torch.tensor(2.5),
        "nested_metric": {
            "sub1": torch.tensor(0.1),
            "sub2": 0.2,
        },
    }
    r = Results(metrics=metrics, name="x")
    df = r.metrics_df

    assert "top_float" in df.index
    assert "top_tensor" in df.index
    assert "nested_metric_sub1" in df.index
    assert "nested_metric_sub2" in df.index

    for idx in df.index:
        v = df.loc[idx, "value"]
        assert isinstance(v, float), f"Expected float for '{idx}', got {type(v)}: {v!r}"


def test_result_artifacts_require_matching_pair_and_expected_cardinality(tmp_path):
    result = Results(
        metrics={"pep_recall": 0.5},
        predictions=pd.DataFrame({"spec_idx": [0, 1], "sequence": ["PEP", "TIDE"]}),
        name="species",
    )
    result.save(tmp_path)

    assert result_artifacts_complete(tmp_path, "species", expected_predictions=2)
    assert not result_artifacts_complete(tmp_path, "species", expected_predictions=3)

    (tmp_path / "species_metrics.csv").unlink()
    assert not result_artifacts_complete(tmp_path, "species", expected_predictions=2)


def test_prediction_replaced_without_metrics_marker_is_torn(tmp_path):
    result = Results(
        metrics={"pep_recall": 0.5},
        predictions=pd.DataFrame({"spec_idx": [0, 1]}),
        name="species",
    )
    result.save(tmp_path)

    pd.DataFrame({"spec_idx": [1, 0]}).to_csv(tmp_path / "species_predictions.csv", index=False)

    assert not result_artifacts_complete(tmp_path, "species", expected_predictions=2)


def test_failed_metrics_publication_restores_previous_complete_pair(tmp_path, monkeypatch):
    old_result = Results(
        metrics={"pep_recall": 0.5},
        predictions=pd.DataFrame({"spec_idx": [0], "sequence": ["OLD"]}),
        name="species",
    )
    old_result.save(tmp_path)
    old_predictions = (tmp_path / "species_predictions.csv").read_bytes()
    old_metrics = (tmp_path / "species_metrics.csv").read_bytes()
    real_replace = data_utils.os.replace
    failed = False

    def fail_first_metrics_replace(source, destination):
        nonlocal failed
        if Path(destination).name == "species_metrics.csv" and not failed:
            failed = True
            raise OSError("simulated interruption")
        return real_replace(source, destination)

    monkeypatch.setattr(data_utils.os, "replace", fail_first_metrics_replace)
    replacement = Results(
        metrics={"pep_recall": 0.9},
        predictions=pd.DataFrame({"spec_idx": [0], "sequence": ["NEW"]}),
        name="species",
    )

    with pytest.raises(OSError, match="simulated interruption"):
        replacement.save(tmp_path)

    assert (tmp_path / "species_predictions.csv").read_bytes() == old_predictions
    assert (tmp_path / "species_metrics.csv").read_bytes() == old_metrics
    assert result_artifacts_complete(tmp_path, "species", expected_predictions=1)
