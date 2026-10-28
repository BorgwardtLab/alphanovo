from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.benchmark_scores import score_predictions
from experiments.benchmark import pr_reporting


@pytest.fixture
def scored_spectra() -> pd.DataFrame:
    references = pd.DataFrame(
        {
            "dataset": ["benchmark"] * 4,
            "species": ["species"] * 4,
            "spectrum_id": ["correct", "invalid", "abstention", "unscored"],
            "backbone_id": ["A"] * 4,
            "target_masses": [[71.0]] * 4,
            "pred_masses": [[71.0], [np.nan], [], [71.0]],
            "score": [0.9, 0.8, 1.0, np.nan],
        }
    )
    return score_predictions(references, "Model")


def _catalog(root: Path, frame: pd.DataFrame) -> pr_reporting.PrCurveCatalog:
    directory = root / "psm"
    directory.mkdir()
    frame.to_csv(directory / "Model_benchmark.csv", index=False)
    return pr_reporting.load_species_pr_curves(root, {"benchmark": ["species"]}, ["Model"])


def test_precision_curve_preserves_all_reference_spectra(tmp_path: Path, scored_spectra: pd.DataFrame) -> None:
    catalog = _catalog(tmp_path, scored_spectra)
    curve = catalog.curves["benchmark"]["species"]["Model"]

    np.testing.assert_array_equal(curve["threshold"], [0.8, 0.9])
    np.testing.assert_array_equal(curve["coverage"], [0.5, 0.25])
    np.testing.assert_array_equal(curve["recall"], [0.25, 0.25])
    np.testing.assert_array_equal(curve["precision"], [0.5, 1.0])
    assert curve.attrs["n_scored"] == 2
    assert curve.attrs["n_total"] == 4
    assert catalog.availability["status"].tolist() == ["observed"]
    saved = pd.read_csv(tmp_path / "psm" / "Model_benchmark.csv").set_index("spectrum_id")
    assert saved.loc["abstention", "score"] == 1.0
    assert np.isnan(saved.loc["unscored", "score"])


def test_precision_bootstrap_keeps_unranked_spectra_in_sampling_population(
    scored_spectra: pd.DataFrame,
) -> None:
    hits, kept = pr_reporting._bootstrap_ranked_counts(
        [(scored_spectra, 4)],
        np.array([0.8, 0.9]),
        pr_reporting.PrBootstrapConfig(num_replicates=1000),
        "benchmark/species/Model",
    )

    np.testing.assert_allclose(hits.mean(axis=0), [1.0, 1.0], atol=0.1)
    np.testing.assert_allclose(kept.mean(axis=0), [2.0, 1.0], atol=0.1)
    assert np.all(hits[:, 1] == kept[:, 1])
    assert np.all(kept[:, 0] <= 4)


def test_missing_emitted_confidence_cannot_be_replaced_by_abstention_scores(
    tmp_path: Path, scored_spectra: pd.DataFrame
) -> None:
    frame = pd.concat(
        [scored_spectra, scored_spectra.iloc[[2]].assign(spectrum_id="abstention_2", score=0.8)],
        ignore_index=True,
    )
    frame.loc[frame["emitted"], "score"] = np.nan
    catalog = _catalog(tmp_path, frame)

    assert catalog.curves["benchmark"]["species"] == {}
    assert catalog.availability["status"].tolist() == ["insufficient_variation"]
