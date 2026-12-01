"""Saved Figure 2 plot data retain populations, labels and curve metadata."""

import io
import json
from dataclasses import replace
from zipfile import ZipFile

import pandas as pd

from experiments.benchmark.compositing.figure_data import (
    DATASET,
    BenchmarkData,
    FigureData,
    HlaRowData,
    MotifData,
    deserialize_figure_data,
    serialize_figure_data,
)
from experiments.benchmark.gallery_figures import RegimeColumn


def test_plot_data_zip_round_trip():
    curve = pd.DataFrame({"precision": [0.75]}, index=pd.Index([0.5], name="coverage"))
    curve.attrs["species_members"] = ["a", "b"]
    benchmark = BenchmarkData(
        direct=pd.DataFrame({"point": [0.8]}),
        pooled=pd.DataFrame({"point": [0.7]}),
        table=pd.DataFrame({"model": ["AlphaNovo"], "dataset": [DATASET]}),
        columns=(RegimeColumn("Non-tryptic", ("a", "b")),),
        regime_curves={"Non-tryptic": {"AlphaNovo": curve}},
        totals=(8,),
        bootstrap_replicates=50,
    )
    counts = pd.Series([4], index=pd.Index([9], name="nAA"), name="n_labeled")
    hla = HlaRowData(
        kind="hla1",
        counts=counts,
        metric_frames={
            model: pd.DataFrame({"nAA": [9], "novor_recall": [recall]})
            for model, recall in [("AlphaNovo", 0.75), ("Casanovo", 0.5), ("InstaNovo+", 0.25)]
        },
        recovery=pd.DataFrame({"recovered": [1, 2, 3]}, index=["InstaNovo+", "Casanovo", "AlphaNovo"]),
        motifs=(MotifData("A", ["AAAA"], ["AAAV"], {"n_search": 1}),),
    )
    data = FigureData(benchmark, hla, replace(hla, kind="hla2"))

    payload = serialize_figure_data(data)
    with ZipFile(io.BytesIO(payload)) as archive:
        metadata = json.loads(archive.read("data.json"))
    assert metadata["benchmark"]["columns"] == [["Non-tryptic", ["a", "b"]]]
    assert "groups" not in metadata["benchmark"]
    for kind in ("hla1", "hla2"):
        assert list(metadata[kind]["metric_frames"]) == ["AlphaNovo", "Casanovo", "InstaNovo+"]
        assert {"recall_metric", "precision_metric", "open_groove", "motif_xlabel"}.isdisjoint(metadata[kind])

    restored = deserialize_figure_data(payload)

    assert restored.benchmark.columns == benchmark.columns
    assert restored.benchmark.totals == benchmark.totals
    assert restored.benchmark.bootstrap_replicates == benchmark.bootstrap_replicates
    pd.testing.assert_frame_equal(restored.benchmark.direct, benchmark.direct)
    pd.testing.assert_frame_equal(restored.benchmark.pooled, benchmark.pooled)
    pd.testing.assert_frame_equal(restored.benchmark.table, benchmark.table)
    restored_curve = restored.benchmark.regime_curves["Non-tryptic"]["AlphaNovo"]
    pd.testing.assert_frame_equal(restored_curve, curve)
    assert restored_curve.attrs == curve.attrs
    for actual, expected in ((restored.hla1, data.hla1), (restored.hla2, data.hla2)):
        assert actual.kind == expected.kind
        assert actual.motifs == expected.motifs
        pd.testing.assert_series_equal(actual.counts, expected.counts)
        pd.testing.assert_frame_equal(actual.recovery, expected.recovery)
        for model, frame in expected.metric_frames.items():
            pd.testing.assert_frame_equal(actual.metric_frames[model], frame)
