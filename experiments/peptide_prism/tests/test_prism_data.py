from pathlib import Path

import prism_data
import pytest


def test_find_predictions_recursive_and_excludes_confidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "10ms").mkdir()
    (tmp_path / "10ms" / "a_predictions.csv").write_text("x\n")
    (tmp_path / "confidence_stats.csv").write_text("x\n")
    monkeypatch.setitem(prism_data.INPUTS, "k", (tmp_path, True))
    files = prism_data.find_predictions("k")
    assert [p.name for p in files] == ["a_predictions.csv"]


def test_find_predictions_raises_when_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(prism_data.INPUTS, "empty", (tmp_path, False))
    with pytest.raises(FileNotFoundError):
        prism_data.find_predictions("empty")
