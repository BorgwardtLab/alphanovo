from __future__ import annotations

# ruff: noqa: E402
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

sys.modules.pop("scripts.extend_fasta_from_predictions", None)

from scripts.extend_fasta_from_predictions import main as extend_main


def write_fasta(path: Path, entries: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for ident, sequence in entries.items():
            handle.write(f">{ident}\n{sequence}\n")


def read_fasta_entries(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    current_id = None
    seq_parts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if current_id is not None:
                    entries[current_id] = "".join(seq_parts)
                current_id = stripped[1:]
                seq_parts = []
            else:
                seq_parts.append(stripped)
        if current_id is not None:
            entries[current_id] = "".join(seq_parts)
    return entries


@pytest.mark.parametrize("min_score", [0.8])
def test_extend_fasta_appends_only_novel_peptides(tmp_path: Path, min_score: float) -> None:
    fasta_path = tmp_path / "reference.fasta"
    write_fasta(fasta_path, {"prot1": "PEPTIDEK", "prot2": "ACDIL"})

    predictions_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["peptidek", "EPTID", "TIDEK", "NEWPEP"],
            "score": [0.92, 0.85, 0.82, 0.95],
        }
    ).to_csv(predictions_path, index=False)

    output_path = tmp_path / "extended.fasta"

    exit_code = extend_main(
        [
            "--predictions",
            str(predictions_path),
            "--fasta",
            str(fasta_path),
            "--output-fasta",
            str(output_path),
            "--min-score",
            str(min_score),
        ]
    )
    assert exit_code == 0

    entries = read_fasta_entries(output_path)
    assert entries["prot1"] == "PEPTIDEK"
    assert entries["prot2"] == "ACDIL"
    assert entries["alphanovo_peptide_1"] == "NEWPEP"
    assert len(entries) == 3


def test_extend_fasta_no_peptides_pass_filter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fasta_path = tmp_path / "reference.fasta"
    write_fasta(fasta_path, {"prot1": "PEPTIDEK"})

    predictions_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK", "EPTID"],
            "score": [0.5, 0.4],
        }
    ).to_csv(predictions_path, index=False)

    output_path = tmp_path / "extended.fasta"

    exit_code = extend_main(
        [
            "--predictions",
            str(predictions_path),
            "--fasta",
            str(fasta_path),
            "--output-fasta",
            str(output_path),
            "--min-score",
            "0.8",
        ]
    )
    assert exit_code == 0

    entries = read_fasta_entries(output_path)
    assert entries == {"prot1": "PEPTIDEK"}

    captured = capsys.readouterr()
    assert "unique_after_score=0" in captured.out
    assert "appended=0" in captured.out
