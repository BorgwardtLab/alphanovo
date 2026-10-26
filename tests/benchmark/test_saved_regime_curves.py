"""Rendering reuses analysis curves and their declared spectrum populations."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments.benchmark.score import run
from experiments.benchmark.species_precision_curves import load_saved_regime_curves


@pytest.fixture
def analyzed_regimes(tmp_path):
    identities = {
        "dataset": ["benchmark"] * 9,
        "species": [species for species in ("first", "second", "third") for _ in range(3)],
        "spectrum_id": [str(index) for index in range(9)],
    }
    pd.DataFrame({**identities, "backbone_id": "A", "target_masses": [[71.0]] * 9}).to_parquet(
        tmp_path / "references.parquet", index=False
    )
    pd.DataFrame(
        {
            **identities,
            "pred_masses": [[71.0], [99.0], []] * 3,
            "score": [0.9, 0.8, np.nan] * 3,
        }
    ).to_parquet(tmp_path / "predictions.parquet", index=False)
    configuration = {
        "references": "references.parquet",
        "models": {"AlphaNovo": "predictions.parquet"},
        "output_root": "results",
        "bootstrap": {"num_replicates": 16, "seed": 7, "chunk_size": 4, "resampling_unit": "backbone"},
        "curves": {
            "n_points": 20,
            "workers": 1,
            "bootstrap": {"num_replicates": 16, "confidence_level": 0.95, "seed": 7},
        },
        "pooled_groups": {"benchmark": {"non_tryptic": ["first", "second"]}},
    }
    config_path = tmp_path / "analysis.yaml"
    config_path.write_text(yaml.safe_dump(configuration))
    root = run(config_path)
    return (
        root,
        [("Non-tryptic", ["first", "second"]), ("Tryptic", ["third"])],
        dict.fromkeys(("first", "second", "third"), 3),
    )


def test_rendering_preserves_saved_curves_without_prediction_inputs(analyzed_regimes):
    root, groups, counts = analyzed_regimes
    before = load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)
    shutil.rmtree(root / "psm")

    after = load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)

    for label, total in (("Non-tryptic", 6), ("Tryptic", 3)):
        frame = after[label]["AlphaNovo"]
        pd.testing.assert_frame_equal(frame, before[label]["AlphaNovo"])
        assert frame.attrs == before[label]["AlphaNovo"].attrs
        assert frame.attrs["n_total"] == total
        assert frame.attrs["bootstrap_replicates"] == 16
        assert frame.attrs["bootstrap_seed"] == 7
        assert frame["recall"].max() == pytest.approx(1 / 3)


def test_saved_pooled_curve_requires_the_declared_members(analyzed_regimes):
    root, groups, counts = analyzed_regimes
    attributes = root / "regime_curves/benchmark/AlphaNovo/non_tryptic.attrs.json"
    saved = json.loads(attributes.read_text())
    saved["species_members"] = ["first", "third"]
    attributes.write_text(json.dumps(saved))

    with pytest.raises(ValueError, match="members disagree"):
        load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)


def test_missing_saved_curve_fails_without_recomputation(analyzed_regimes):
    root, groups, counts = analyzed_regimes
    (root / "curves/benchmark/AlphaNovo/third.csv").unlink()

    with pytest.raises((FileNotFoundError, ValueError)):
        load_saved_regime_curves(root, "benchmark", groups, ["AlphaNovo"], counts)


@pytest.mark.parametrize(
    "groups",
    [
        [("Tryptic", ["first"]), ("Tryptic", ["second"])],
        [("Tryptic", ["first", "second"]), ("Empty", [])],
        [],
    ],
    ids=["duplicate-labels", "empty-group", "no-groups"],
)
def test_invalid_digest_groups_cannot_overwrite_a_reference_cohort(tmp_path, groups):
    with pytest.raises(ValueError, match="unique labels and nonempty"):
        load_saved_regime_curves(tmp_path, "benchmark", groups, ["AlphaNovo"], {"first": 3, "second": 3})
