import json
from pathlib import Path

import pandas as pd
import prism_data
import pytest
from alphanovo_to_peaks import app
from typer.testing import CliRunner


def test_convert_cohort_manifest_and_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "runs" / "10ms"
    run_dir.mkdir(parents=True)
    (run_dir / "a_predictions.csv").write_text(
        "peptide_prediction_detokenized_unmodified,score,spec_idx\nPEPTIDEK,0.9,1\nAAAAAAAA,0.5,2\n"
    )
    (tmp_path / "runs" / "confidence_stats.csv").write_text("x\n")

    peaks_dir = tmp_path / "peaks"
    monkeypatch.setitem(prism_data.INPUTS, "test_key", (tmp_path / "runs", True))
    monkeypatch.setattr(prism_data, "PEAKS_DIR", peaks_dir)

    runner = CliRunner()
    result = runner.invoke(app, ["convert-cohort", "test_key", "--cohort", "a375"])
    assert result.exit_code == 0, result.output

    manifest_path = peaks_dir / "test_key" / "manifest.tsv"
    assert manifest_path.exists()
    manifest = pd.read_csv(manifest_path, sep="\t")
    assert len(manifest) == 1
    assert manifest.iloc[0]["key"] == "test_key"

    cal_path = peaks_dir / "test_key" / "calibration.json"
    assert cal_path.exists()
    cal = json.loads(cal_path.read_text())
    assert "lo" in cal
    assert "hi" in cal
    assert cal["min_len"] == 8
    assert cal["max_len"] == 15
