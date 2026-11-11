"""Hand-off of the pseudo-FDR selection to the panel build."""

from pathlib import Path

import pandas as pd
import pytest

from alphanovo.entrapment.panels import SELECTION_DIRECTORY, read_selection
from experiments.entrapment import selection

SPECIES = "E_coli"


@pytest.fixture
def panel_root(tmp_path: Path) -> Path:
    predictions = tmp_path / SPECIES / "tryptic" / "predictions"
    predictions.mkdir(parents=True)
    pd.DataFrame(
        {
            "spec_idx": [1, 2, 3, 4],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK", "AAAK", "LLLK", "MMMR"],
            "score": [0.99, 0.97, 0.5, 0.98],
        }
    ).to_csv(predictions / "run_predictions.csv", index=False)
    pseudo_fdr = tmp_path / SPECIES / SELECTION_DIRECTORY / "pseudo_fdr"
    pseudo_fdr.mkdir(parents=True)
    pd.DataFrame({"group": ["pooled"], "threshold": [0.96]}).to_csv(pseudo_fdr / "thresholds.csv", index=False)
    return tmp_path


def accept(panel_root: Path, spec_idx: list[int]) -> None:
    path = panel_root / SPECIES / SELECTION_DIRECTORY / "pseudo_fdr" / "accepted_predictions.csv"
    pd.DataFrame({"spec_idx": spec_idx, "raw_name": "run"}).to_csv(path, index=False)


def test_export_writes_the_accepted_rows_the_panel_build_reads(panel_root: Path) -> None:
    accept(panel_root, [1, 4])

    selection.export(species=[SPECIES], panel_root=panel_root)
    path, score_min = read_selection(SPECIES, panel_root)

    assert path.name == "run_predictions.csv"
    assert pd.read_csv(path)["peptide_prediction_detokenized_unmodified"].tolist() == ["PEPTIDEK", "MMMR"]
    assert score_min == 0.96


def test_export_rejects_accepted_scans_missing_from_the_predictions(panel_root: Path) -> None:
    accept(panel_root, [1, 9])

    with pytest.raises(ValueError, match="2 accepted predictions match 1 rows"):
        selection.export(species=[SPECIES], panel_root=panel_root)
