"""Unfiltered bars preserve the cached regime estimands and denominators."""

from dataclasses import replace

import pandas as pd
import pytest

from alphanovo.utils.figures.baselines import CALIBRATED_ALPHANOVO, MODEL_ORDER, UNCALIBRATED_ALPHANOVO
from experiments.benchmark.compositing import render_unfiltered_bars as bars
from experiments.benchmark.compositing.figure_data import DATASET, BenchmarkData
from experiments.benchmark.gallery_figures import RegimeColumn
from experiments.benchmark.plotting import RESCORED_MODELS


@pytest.fixture
def benchmark():
    models = [
        CALIBRATED_ALPHANOVO if model == UNCALIBRATED_ALPHANOVO else model
        for model in MODEL_ORDER
        if model not in {"InstaNovo", "PiHelixNovo", "InstaNovo-P", "PrimeNovo-PTM"}
    ]
    columns = (
        RegimeColumn("Non-tryptic", ("a_first", "b_second")),
        RegimeColumn("Phospho-rich", ("c_third",)),
        RegimeColumn("Tryptic", ("d_fourth",)),
    )
    totals = (16, 24, 32)
    # Rescored models share AlphaNovo's predictions and therefore its estimates without a score cutoff.
    drawn = [model for model in models if model not in RESCORED_MODELS]
    position = {model: drawn.index("AlphaNovo" if model in RESCORED_MODELS else model) for model in models}
    records = []
    for regime, (species, total) in enumerate(zip(["non_tryptic", "c_third", "d_fourth"], totals, strict=True)):
        for model in models:
            for metric_index, metric in enumerate(["pep_recall", "pep_precision"]):
                point = (1 + regime + position[model] + metric_index) / total
                records.append(
                    {
                        "model": model,
                        "metric": metric,
                        "species": species,
                        "point": point,
                        "ci_low": point - 0.02,
                        "ci_high": point + 0.04,
                        "n_psms": total,
                        "n_spectra": total - 1,
                        "n_backbones": total - 2,
                    }
                )
    estimates = pd.DataFrame(records).assign(
        dataset=DATASET,
        resampling_unit="backbone",
        estimand="psm_weighted",
        interval_status="estimable",
        num_replicates=8,
        seed=7,
    )
    pooled = estimates["species"].eq("non_tryptic")
    return BenchmarkData(
        direct=estimates.loc[~pooled],
        pooled=estimates.loc[pooled],
        table=pd.DataFrame({"model": models, "dataset": DATASET}),
        columns=columns,
        regime_curves={},
        totals=totals,
        bootstrap_replicates=8,
    )


def test_render_exports_every_plotted_interval_and_population(benchmark, tmp_path):
    bars._save(benchmark, tmp_path)

    assert (tmp_path / "four_species_unfiltered.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "four_species_unfiltered.png").read_bytes().startswith(b"\x89PNG")
    actual = pd.read_csv(tmp_path / "four_species_unfiltered_statistics.csv")
    regimes = ["Non-tryptic", "Tryptic, phospho-enriched", "Tryptic"]
    assert actual[["benchmark", "regime"]].drop_duplicates().to_numpy().tolist() == [
        list(pair) for pair in enumerate(regimes)
    ]
    # The fixture includes every registered model; rescored ones repeat AlphaNovo and are not drawn.
    saved = (
        pd.concat([benchmark.pooled, benchmark.direct])
        .loc[lambda frame: ~frame["model"].isin(RESCORED_MODELS)]
        .assign(
            regime=lambda frame: frame["species"].map(
                dict(zip(["non_tryptic", "c_third", "d_fourth"], regimes, strict=True))
            )
        )
    )
    keys = ["regime", "model", "metric"]
    values = ["point", "ci_low", "ci_high", "n_psms", "n_spectra", "n_backbones", "num_replicates", "seed"]
    assert len(actual) == len(saved)
    pd.testing.assert_frame_equal(
        actual.set_index(keys, verify_integrity=True)[values].sort_index(),
        saved.set_index(keys, verify_integrity=True)[values].sort_index(),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("invalid", ["missing_interval", "incorrect_population"])
def test_renderer_rejects_incomplete_or_inconsistent_bootstrap_inputs(benchmark, invalid):
    data = (
        replace(benchmark, pooled=benchmark.pooled.iloc[1:])
        if invalid == "missing_interval"
        else replace(benchmark, totals=(17, *benchmark.totals[1:]))
    )
    with pytest.raises(AssertionError):
        bars._statistics(data)
