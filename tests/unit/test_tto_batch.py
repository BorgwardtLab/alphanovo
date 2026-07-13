from pathlib import Path

import pytest
import torch
import yaml

from alphanovo.tto.batch import (
    _balanced_injection_batches,
    batch_pilot_configs,
    load_batch_manifest,
    run_production_config,
)


def test_batch_pilot_grid_is_compact_and_deterministic() -> None:
    configs = batch_pilot_configs()

    assert len(configs) == 12
    assert {config.learning_rate for config in configs} == {0.01, 0.025, 0.05}
    assert {config.support_epochs for config in configs} == {1, 5}
    assert {config.loss_variant for config in configs} == {"ce_composition", "full"}
    assert {config.l2_coefficient for config in configs} == {0.001}


def test_balanced_batches_repeat_shorter_injections_equally() -> None:
    batches = {
        "a": [({"id": "a0"}, torch.tensor(1.0))],
        "b": [({"id": "b0"}, torch.tensor(1.0)), ({"id": "b1"}, torch.tensor(1.0))],
    }

    balanced = _balanced_injection_batches(batches)

    assert [batch[0]["id"] for batch in balanced] == ["a0", "b0", "a0", "b1"]


def test_balanced_batches_reject_missing_injection_support() -> None:
    with pytest.raises(ValueError, match="no qualifying support"):
        _balanced_injection_batches({"a": [], "b": [({}, torch.tensor(1.0))]})


def test_load_batch_manifest_resolves_and_validates_paths(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("checkpoint.ckpt", "reference.fasta", "a.hdf", "b.hdf", "a.raw", "b.raw")]
    for path in paths:
        path.touch()
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "checkpoint": "checkpoint.ckpt",
                "fasta": "reference.fasta",
                "output_dir": "out",
                "overrides": ["compute.accelerator=gpu"],
                "injections": [
                    {
                        "name": "a",
                        "sample": "sample-a",
                        "source_hdf": "a.hdf",
                        "self_label_speclib": "labels/a/adapted_speclib.hdf",
                        "dia_raws": ["a.raw"],
                    },
                    {
                        "name": "b",
                        "sample": "sample-b",
                        "source_hdf": "b.hdf",
                        "self_label_speclib": "labels/b/adapted_speclib.hdf",
                        "dia_raws": ["b.raw"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = load_batch_manifest(manifest_path, require_self_labels=False)

    assert manifest.output_dir == tmp_path / "out"
    assert manifest.injections[0].source_hdf == tmp_path / "a.hdf"
    assert manifest.injections[1].dia_raws == (tmp_path / "b.raw",)


def test_production_config_rejects_unknown_index(tmp_path: Path) -> None:
    with pytest.raises(IndexError, match="Configuration index"):
        run_production_config(None, tmp_path, 12)  # type: ignore[arg-type]
