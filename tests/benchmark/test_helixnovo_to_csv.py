"""Contract tests for the pi-HelixNovo native -> benchmark CSV converter."""

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments.benchmark import helixnovo_to_csv
from experiments.benchmark.helixnovo_to_csv import convert_helixnovo


@pytest.fixture
def native_denovo(tmp_path: Path) -> Path:
    """A headerless pi-HelixNovo `_denovo.txt` whose first row is a real spectrum."""
    path = tmp_path / "Chromera_Velia_denovo.txt"
    path.write_text(
        "Index=0,SourceFile=Chromera_Velia\tALDNLPR\t0.95\n"
        "Index=1,SourceFile=Chromera_Velia\tVSDRVGF\t0.63\n"
        "Index=2,SourceFile=Chromera_Velia\t\t0.01\n"
    )
    return path


def test_first_spectrum_is_not_consumed_as_header(native_denovo: Path, tmp_path: Path):
    """The original bug: pd.read_csv without header=None ate spectrum Index=0 in every file."""
    out = tmp_path / "Chromera_Velia.csv"
    rows = convert_helixnovo(native_denovo, out)

    frame = pd.read_csv(out, keep_default_na=False)
    assert rows == 3
    assert len(frame) == 3
    assert frame.loc[0, "title"] == "Index=0,SourceFile=Chromera_Velia"
    assert frame.loc[0, "prediction"] == "ALDNLPR"


def test_columns_match_scorer_contract(native_denovo: Path, tmp_path: Path):
    out = tmp_path / "out.csv"
    convert_helixnovo(native_denovo, out)
    assert list(pd.read_csv(out).columns) == ["title", "prediction", "log_probs"]


def test_empty_prediction_row_is_preserved(native_denovo: Path, tmp_path: Path):
    """Empty predictions must stay as rows so row order still matches the MGF."""
    out = tmp_path / "out.csv"
    convert_helixnovo(native_denovo, out)
    frame = pd.read_csv(out, keep_default_na=False)
    assert frame.loc[2, "prediction"] == ""


def test_row_count_matches_spectrum_count(native_denovo: Path, tmp_path: Path):
    out = tmp_path / "out.csv"
    assert convert_helixnovo(native_denovo, out) == 3


def test_typer_cli_converts_native_sibling(native_denovo: Path, tmp_path: Path):
    out = tmp_path / "Chromera_Velia.csv"

    result = CliRunner().invoke(helixnovo_to_csv.app, [str(out)])

    assert result.exit_code == 0
    assert f"{out}: 3 rows" in result.stdout
    assert len(pd.read_csv(out)) == 3
