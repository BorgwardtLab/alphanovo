import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

BCR_DIR = Path(__file__).resolve().parents[1]
if str(BCR_DIR) not in sys.path:
    sys.path.insert(0, str(BCR_DIR))
aggregate = importlib.import_module("01_aggregate_predictions")


def test_aggregation_rejects_manifest_donor_prediction_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "run_Ind1_predictions.csv"
    second = tmp_path / "run_Ind2_predictions.csv"
    first.write_text("score\n0.9\n", encoding="utf-8")
    second.write_text("score\n0.9\n", encoding="utf-8")
    manifest = tmp_path / "cohort_manifest.tsv"
    pd.DataFrame(
        [
            {"donor": "Ind1", "prediction_csv": second},
            {"donor": "Ind2", "prediction_csv": first},
        ]
    ).to_csv(manifest, sep="\t", index=False)
    monkeypatch.setattr(aggregate, "N_DONORS", 2)

    with pytest.raises(ValueError, match="mismatched prediction file"):
        aggregate.prediction_files_from_manifest(manifest)


def test_aggregation_uses_only_manifest_recorded_prediction_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = []
    rows = []
    for index in (1, 2):
        path = tmp_path / f"run_Ind{index}_predictions.csv"
        path.write_text("score\n0.9\n", encoding="utf-8")
        recorded.append(path.resolve())
        rows.append({"donor": f"Ind{index}", "prediction_csv": path})
    (tmp_path / "run_Ind3_predictions.csv").write_text("score\n0.9\n", encoding="utf-8")
    manifest = tmp_path / "cohort_manifest.tsv"
    pd.DataFrame(rows).to_csv(manifest, sep="\t", index=False)
    monkeypatch.setattr(aggregate, "N_DONORS", 2)

    assert aggregate.prediction_files_from_manifest(manifest) == recorded
