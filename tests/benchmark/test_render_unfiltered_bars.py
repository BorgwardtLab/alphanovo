"""Unfiltered bars preserve the cached regime estimands and denominators."""

from dataclasses import replace

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from experiments.benchmark.compositing import render_benchmark as main
from experiments.benchmark.compositing import render_unfiltered_bars as bars
from experiments.benchmark.plotting import MODEL_ORDER


@pytest.fixture
def benchmark():
    models = [
        model for model in MODEL_ORDER if model not in {"InstaNovo", "PiHelixNovo", "InstaNovo-P", "PrimeNovo-PTM"}
    ]
    columns = (
        ("Non-tryptic\n(A. first, B. second)", ["a_first", "b_second"], False),
        ("Tryptic, phospho-enriched\n(C. third)", ["c_third"], True),
        ("Tryptic, no enrichment\n(D. fourth)", ["d_fourth"], True),
    )
    totals = (16, 24, 32)
    records = []
    for regime, (species, total) in enumerate(zip(["non_tryptic", "c_third", "d_fourth"], totals, strict=True)):
        for index, model in enumerate(models):
            for metric_index, metric in enumerate(["pep_recall", "pep_precision"]):
                point = (1 + regime + index + metric_index) / total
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
        dataset=main.DATASET,
        resampling_unit="backbone",
        estimand="psm_weighted",
        interval_status="estimable",
        num_replicates=8,
        seed=7,
    )
    pooled = estimates["species"].eq("non_tryptic")
    return main.BenchmarkData(
        direct=estimates.loc[~pooled],
        pooled=estimates.loc[pooled],
        table=pd.DataFrame({"model": models, "dataset": main.DATASET}),
        columns=columns,
        groups=tuple((label, species) for label, species, _ in columns),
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
    saved = pd.concat([benchmark.pooled, benchmark.direct]).assign(
        regime=lambda frame: frame["species"].map(
            dict(zip(["non_tryptic", "c_third", "d_fourth"], regimes, strict=True))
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


def test_layout_rejects_overlapping_regime_panels():
    figure, axes = plt.subplots(2, 3)
    try:
        axes[0, 1].set_position(axes[0, 0].get_position())
        figure.canvas.draw()
        with pytest.raises(AssertionError, match="regime panels overlap"):
            bars._validate_layout(figure, axes)
    finally:
        plt.close(figure)
