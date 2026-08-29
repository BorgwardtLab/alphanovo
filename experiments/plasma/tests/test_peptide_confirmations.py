from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.plasma.peptide_confirmations import (
    COLUMNS,
    donor_confirmations,
    read_accepted_identifications,
    read_appended_peptides,
    read_predictions,
    run,
)

MIN_SCORE = 0.9


def _write_predictions(path: Path) -> None:
    pd.DataFrame(
        [
            # Two rows for the same peptide: the table keeps the better score and counts both.
            {"score": 0.95, "peptide_prediction_detokenized_unmodified": "PEPTLDEK", "sequence_with_bags": "PEPTLDEK"},
            {
                "score": 0.99,
                "peptide_prediction_detokenized_unmodified": "PEPTIDEK",
                "sequence_with_bags": "PEPT[ID]EK",
            },
            {"score": 0.93, "peptide_prediction_detokenized_unmodified": "ACDEFGHK", "sequence_with_bags": "ACDEFGHK"},
            {
                "score": 0.94,
                "peptide_prediction_detokenized_unmodified": "DIAFNYKR",
                "sequence_with_bags": "DIAFNYKR",
            },
            {
                "score": 0.91,
                "peptide_prediction_detokenized_unmodified": "YFWGR<unk>",
                "sequence_with_bags": "YFWGR[<>knu]",
            },
            {
                "score": 0.50,
                "peptide_prediction_detokenized_unmodified": "LOWSCOREK",
                "sequence_with_bags": "LOWSCOREK",
            },
        ]
    ).to_csv(path, index=False)


def _write_donor_dir(
    donor_dir: Path, *, appended: tuple[str, ...], accepted: tuple[tuple[str, str, float], ...]
) -> None:
    search_dir = donor_dir / "search_dia_files_diann"
    search_dir.mkdir(parents=True)
    records = "".join(
        f">a|alphanovo_{index}|alphanovo_{index}\n{peptide}\n" for index, peptide in enumerate(appended, 1)
    )
    (donor_dir / "extended.fasta").write_text(f">sp|P1|REF\nMKVLLPSLL\n{records}")
    pq.write_table(
        pa.table(
            {
                "Run": [run_name for run_name, _, _ in accepted],
                "Stripped.Sequence": [peptide for _, peptide, _ in accepted],
                "Q.Value": [q_value for _, _, q_value in accepted],
            }
        ),
        search_dir / "report.parquet",
    )


@pytest.fixture
def cohort(tmp_path: Path) -> Path:
    predictions = tmp_path / "Ind1_predictions.csv"
    _write_predictions(predictions)
    _write_donor_dir(
        tmp_path / "Ind1",
        appended=("PEPTLDEK", "ACDEFGHK"),
        accepted=(
            ("DIA_Neat_Ind1_A1", "PEPTLDEK", 0.004),
            ("DIA_SPEC_Ind1_B1", "PEPTLDEK", 0.001),
            ("DIA_SPEC_Ind1_B1", "ACDEFGHK", 0.008),
            ("DIA_Neat_Ind1_A1", "UNRELATEDK", 0.002),
            ("DIA_Neat_Ind1_A1", "DIAFNYKR", 0.003),
            ("DIA_Neat_Ind1_A1", "PEPTLDEK", 0.5),
        ),
    )
    pd.DataFrame([{"donor": "Ind1", "prediction_csv": str(predictions), "min_score": MIN_SCORE}]).to_csv(
        tmp_path / "cohort_manifest.tsv", sep="\t", index=False
    )
    return tmp_path


def test_predictions_collapse_to_one_row_per_peptide(cohort: Path) -> None:
    table = read_predictions(cohort / "Ind1_predictions.csv", MIN_SCORE).set_index("peptide")

    assert set(table.index) == {"PEPTIDEK", "ACDEFGHK", "DIAFNYKR"}
    assert table.loc["PEPTIDEK", "prediction_rows"] == 2
    assert table.loc["PEPTIDEK", "prediction_score_max"] == pytest.approx(0.99)
    assert bool(table.loc["PEPTIDEK", "bagged"]) is True
    assert bool(table.loc["ACDEFGHK", "bagged"]) is False


def test_predictions_drop_sequences_that_are_not_peptides(cohort: Path) -> None:
    """An <unk> token can never appear in a FASTA or a DIA report, so it is not a candidate."""
    table = read_predictions(cohort / "Ind1_predictions.csv", MIN_SCORE)

    assert not table["peptide"].str.contains("<", regex=False).any()


def test_appended_peptides_come_from_the_run_that_searched_them(cohort: Path) -> None:
    appended = read_appended_peptides(cohort / "Ind1" / "extended.fasta")

    assert appended == {"PEPTIDEK", "ACDEFGHK"}


def test_confirmation_uses_each_preparation_independently(cohort: Path) -> None:
    table = donor_confirmations("Ind1", cohort / "Ind1_predictions.csv", cohort / "Ind1", MIN_SCORE, 0.01).set_index(
        "peptide"
    )

    assert bool(table.loc["PEPTIDEK", "confirmed_neat"]) is True
    assert bool(table.loc["PEPTIDEK", "confirmed_spec"]) is True
    assert bool(table.loc["ACDEFGHK", "confirmed_neat"]) is False
    assert bool(table.loc["ACDEFGHK", "confirmed_spec"]) is True
    assert table.loc["PEPTIDEK", "best_q_value"] == pytest.approx(0.001)
    assert table.loc["PEPTIDEK", "accepted_rows"] == 2
    assert table.loc["ACDEFGHK", "accepted_rows"] == 1


def test_dia_acceptance_without_fasta_membership_is_not_confirmation(cohort: Path) -> None:
    table = donor_confirmations("Ind1", cohort / "Ind1_predictions.csv", cohort / "Ind1", MIN_SCORE, 0.01).set_index(
        "peptide"
    )

    assert bool(table.loc["DIAFNYKR", "appended_to_extended_fasta"]) is False
    assert table.loc["DIAFNYKR", "best_q_value"] == pytest.approx(0.003)
    assert table.loc["DIAFNYKR", "accepted_rows"] == 1
    assert bool(table.loc["DIAFNYKR", "confirmed"]) is False
    assert bool(table.loc["DIAFNYKR", "confirmed_neat"]) is False
    assert bool(table.loc["DIAFNYKR", "confirmed_spec"]) is False


def test_identification_read_pushes_q_value_filter_and_excludes_nulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    search_dir = tmp_path / "search"
    search_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "Run": ["DIA_Neat_Ind1_A", "DIA_SPEC_Ind1_B", "DIA_Neat_Ind1_C"],
                "Stripped.Sequence": ["PEPTLDEK", "REJECTEDK", "NULLVALUEK"],
                "Q.Value": [0.01, 0.02, None],
            }
        ),
        search_dir / "report.parquet",
    )
    original = pq.read_table
    calls: list[dict[str, object]] = []

    def read_filtered(path: Path, **kwargs: object) -> pa.Table:
        calls.append(kwargs)
        return original(path, **kwargs)

    monkeypatch.setattr(pq, "read_table", read_filtered)

    accepted = read_accepted_identifications(search_dir, q_max=0.01)

    assert accepted["peptide"].tolist() == ["PEPTIDEK"]
    assert calls == [
        {
            "columns": ["Run", "Stripped.Sequence", "Q.Value"],
            "filters": [("Q.Value", "<=", 0.01)],
        }
    ]


def test_run_publishes_one_generation_and_reruns_without_wedging(cohort: Path) -> None:
    partial = cohort / "Ind1" / "peptide_confirmations.tsv"
    partial.write_text("interrupted\n", encoding="utf-8")
    run(cohort_root=cohort, out_root=None, q_max=0.01)

    donor_path = cohort / "Ind1" / "peptide_confirmations.tsv"
    cohort_path = cohort / "peptide_confirmations.tsv"
    donor_table = pd.read_csv(donor_path, sep="\t")
    cohort_table = pd.read_csv(cohort_path, sep="\t")

    assert tuple(donor_table.columns) == COLUMNS
    assert donor_table.equals(cohort_table)
    assert set(donor_table["donor"]) == {"Ind1"}
    assert donor_path.is_symlink()
    assert cohort_path.is_symlink()

    run(cohort_root=cohort, out_root=None, q_max=0.01)
    assert pd.read_csv(cohort_path, sep="\t").equals(cohort_table)


def test_unsearchable_predictions_fail_loudly(tmp_path: Path) -> None:
    path = tmp_path / "empty_predictions.csv"
    pd.DataFrame(
        [{"score": 0.1, "peptide_prediction_detokenized_unmodified": "PEPTLDEK", "sequence_with_bags": "PEPTLDEK"}]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="no prediction at or above score"):
        read_predictions(path, MIN_SCORE)
