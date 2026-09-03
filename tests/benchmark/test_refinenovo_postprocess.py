"""RefineNovo append-file -> CSV conversion (the scorer needs a `prediction` column).

RefineNovo --mode=denovo appends one line per spectrum to denovo_LAUD.txt and its
CSV writer is commented out, so --output yields no CSV. parse_laud recovers a
title/prediction/charge/score table in file order (MGF row order).
"""

from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from experiments.benchmark import refinenovo_to_csv
from experiments.benchmark.refinenovo_to_csv import parse_laud


def test_parse_laud_extracts_rows_and_skips_garbage():
    text = (
        "loading model...\n"
        "label: scan=1 prediction: PEPTIDE charge: 2 score: 0.95\n"
        "label: scan=2 prediction:  charge: 3 score: -1.5\n"  # empty prediction
    )
    df = parse_laud(text)
    assert list(df.columns) == ["title", "prediction", "charge", "score"]
    assert len(df) == 2
    assert df.iloc[0]["title"] == "scan=1"
    assert df.iloc[0]["prediction"] == "PEPTIDE"
    assert int(df.iloc[0]["charge"]) == 2
    assert df.iloc[0]["score"] == 0.95
    assert df.iloc[1]["prediction"] == ""  # empty predictions preserved as rows
    assert df.iloc[1]["score"] == -1.5


def test_typer_cli_writes_benchmark_csv(tmp_path: Path):
    source = tmp_path / "denovo_LAUD.txt"
    output = tmp_path / "predictions.csv"
    source.write_text("label: scan=1 prediction: PEPTIDE charge: 2 score: 0.95\n")

    result = CliRunner().invoke(refinenovo_to_csv.app, [str(source), str(output)])

    assert result.exit_code == 0
    assert pd.read_csv(output).to_dict("records") == [
        {"title": "scan=1", "prediction": "PEPTIDE", "charge": 2, "score": 0.95}
    ]
