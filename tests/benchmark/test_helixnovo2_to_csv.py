import csv
from pathlib import Path

import pytest

from experiments.benchmark.helixnovo2_to_csv import convert_helixnovo2


def _native_row(prediction: str, score: str, title: str = "scan=1") -> str:
    return f"{title}\tF\t0.5\tR\t0.5\tF2\t0.5\tR2\t0.5\t{prediction}\t{score}\n"


def test_converts_final_prediction_and_probability_without_dropping_first_row(
    tmp_path: Path,
):
    native = tmp_path / "pred_denovo.txt"
    native.write_text(
        "scan=1\tFONE\t0.10\tRENO\t0.20\tFTWO\t0.30\tRTWO\t0.40\tFINAL\t0.91\n"
        "scan=2\tF1\t0.11\tR1\t0.22\tF2\t0.33\tR2\t0.44\t\t0.00\n"
    )
    output = tmp_path / "pred.csv"

    assert convert_helixnovo2(native, output) == 2

    with output.open(newline="") as handle:
        assert list(csv.DictReader(handle)) == [
            {"title": "scan=1", "prediction": "FINAL", "score": "0.91"},
            {"title": "scan=2", "prediction": "", "score": "0.0"},
        ]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("scan=1\tTOO\tFEW", "expected 11 tab-separated fields"),
        ("scan=1\tF\t0\tR\t0\tF2\t0\tR2\t0\tP\tnan", "finite probability"),
    ],
)
def test_rejects_malformed_native_rows(tmp_path: Path, row: str, message: str):
    native = tmp_path / "bad.txt"
    native.write_text(row + "\n")
    with pytest.raises(ValueError, match=message):
        convert_helixnovo2(native, tmp_path / "out.csv")


@pytest.mark.parametrize("score", ["0.0", "-0.38", "3.59"])
def test_rejects_native_output_with_no_predictions_at_all(tmp_path: Path, score: str):
    """Empty predictions are the sm_90 decode corruption, in range or not.

    ``0.0`` reproduces the ``cysteinyl_c`` and ``trimethyl_k`` H100 output, which the
    old ``[0, 1]`` guard accepted and published as 100% empty CSVs; ``-0.38`` and
    ``3.59`` reproduce ``glc_ta_succinamide_any_n_term`` and ``acetyl_any_n_term``.
    """
    native = tmp_path / "collapsed_denovo.txt"
    native.write_text("".join(_native_row("", score, f"Index={i}") for i in range(64)))

    with pytest.raises(ValueError, match="predictions are empty"):
        convert_helixnovo2(native, tmp_path / "out.csv")


def test_rejects_constant_score_column(tmp_path: Path):
    native = tmp_path / "constant_denovo.txt"
    native.write_text("".join(_native_row("PEPTIDEK", "0.42", f"Index={i}") for i in range(64)))

    with pytest.raises(ValueError, match="not a per-spectrum confidence"):
        convert_helixnovo2(native, tmp_path / "out.csv")


def test_keeps_out_of_range_scores_instead_of_killing_the_file(tmp_path: Path):
    """A single out-of-range score must not discard a file that holds predictions.

    The old guard raised here, which is how a whole 5,000-spectrum stratum was lost
    over 904 corrupted rows while quieter all-empty files went through untouched.
    """
    native = tmp_path / "mixed_denovo.txt"
    native.write_text(_native_row("PEPTIDEK", "0.91") + _native_row("PEPTIDER", "1.1", "scan=2"))
    output = tmp_path / "out.csv"

    assert convert_helixnovo2(native, output) == 2

    with output.open(newline="") as handle:
        assert [row["score"] for row in csv.DictReader(handle)] == ["0.91", "1.1"]
