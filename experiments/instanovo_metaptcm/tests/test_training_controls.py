"""Verify complete numeric summaries and read-only reference controls."""

import json

import pytest
import torch
from experiments.instanovo_metaptcm import verify_training_controls as controls
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json


def test_numeric_maximum_includes_tensors_beyond_detail_limit():
    one = {str(index): torch.tensor([0.0]) for index in range(150)}
    two = {str(index): torch.tensor([1.0]) for index in range(150)}
    two["0"] = torch.tensor([500.0])
    result = controls.all_leaf_differences(one, two)
    assert not result["exact_equal"]
    assert result["mismatched_nodes"] == 150
    assert len(result["details"]) == 100
    assert result["max_absolute_difference"] == 500.0
    assert result["max_absolute_path"] == "state/0"
    assert result["max_relative_difference"] == 1.0
    assert "state/0" not in [item["path"] for item in result["details"]]


def test_all_leaf_summary_keeps_exact_rng_and_scalar_differences():
    one = {"rng": torch.tensor([1, 2], dtype=torch.uint8), "loss": 1.0}
    assert controls.all_leaf_differences(one, one)["exact_equal"]
    result = controls.all_leaf_differences(one, {**one, "loss": 1.5})
    assert result["mismatched_nodes"] == 1
    assert result["max_absolute_difference"] == 0.5
    assert result["max_absolute_path"] == "state/loss"


def test_nonfinite_difference_is_reported_without_tolerance():
    result = controls.all_leaf_differences(torch.tensor([float("nan")]), torch.tensor([0.0]))
    assert not result["exact_equal"]
    assert result["nonfinite_difference_nodes"] == 1
    assert result["details"][0]["max_absolute_difference"] is None


def test_controls_reject_output_inside_reference_before_mkdir(monkeypatch, tmp_path):
    reference = tmp_path / "native_gpu" / "baseline"
    reference.mkdir(parents=True)
    forbidden = reference / "output"
    monkeypatch.setattr(
        controls, "validate_output_directory", lambda output, *args: output.resolve()
    )
    with pytest.raises(ValueError, match="read-only reference"):
        controls.guarded_output(forbidden, reference, "train", "valid", tmp_path / "residues")
    assert not forbidden.exists()


def test_roundtrip_copy_excludes_logs_and_tracking_ledger(monkeypatch, tmp_path):
    reference = tmp_path / "source"
    generation = reference / "checkpoints" / "checkpoint-000000000006-test"
    generation.mkdir(parents=True)
    (generation / "state.bin").write_bytes(b"native")
    atomic_write_json(generation / "complete.json", {"completed_updates": 6})
    pointer = {"generation": generation.name, "receipt_sha256": "test", "best": None}
    atomic_write_json(reference / "checkpoints" / "latest.json", pointer)
    atomic_write_json(reference / "provenance.json", {"source": "fixed"})
    atomic_write_json(reference / "tracking_state.json", {"run_id": "never-copy"})
    (reference / "training.log").write_text("never copy")
    output = tmp_path / "roundtrip"
    monkeypatch.setattr(controls, "native_checkpoint", lambda path: (generation, {}))
    controls.copy_roundtrip(reference, output)
    assert (output / "checkpoints" / generation.name / "state.bin").read_bytes() == b"native"
    assert json.loads((output / "checkpoints" / "latest.json").read_text()) == pointer
    assert not (output / "tracking_state.json").exists()
    assert not (output / "training.log").exists()
