"""Regression tests for ``Results`` nested-dict and tensor serialization."""

import pandas as pd
import torch

from alphanovo.utils.data import Results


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


def test_save_predictions_without_metrics_replaces_predictions_and_removes_stale_metrics(tmp_path):
    old_result = Results(
        metrics={"pep_recall": 0.5},
        predictions=pd.DataFrame({"spec_idx": [0], "sequence": ["OLD"]}),
        name="species",
    )
    old_result.save(tmp_path)
    assert (tmp_path / "species_metrics.csv").is_file()

    replacement = Results(
        metrics=None,
        predictions=pd.DataFrame({"spec_idx": [0], "sequence": ["NEW"]}),
        name="species",
    )
    replacement.save(tmp_path)

    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "species_predictions.csv"),
        replacement.predictions,
    )
    assert not (tmp_path / "species_metrics.csv").exists()
