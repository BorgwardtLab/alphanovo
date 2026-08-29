import importlib
from pathlib import Path

import pandas as pd
import pytest

stage03 = importlib.import_module("03_select_candidates")

COLUMNS = ["individual", "peptide", "score", "category", "pep_len", "sequence_with_bags"]
CANDIDATE_ROWS = (
    (1, "PEPTLDEKR", 0.99, "non_canonical", 9, "nan"),
    (2, "PEPTLDEKR", 0.98, "non_canonical", 9, "nan"),
    (1, "EIGHTPEP", 0.97, "non_canonical", 8, "nan"),
    (1, "LONGBAGGEDPEP", 0.99, "non_canonical", 13, "LONGBA[GGEDPEP]"),
    (2, "PARTLYBAGGEDPEP", 0.99, "non_canonical", 15, "PARTLYBAGG[EDPEP]"),
    (1, "CANONICALPEP", 0.99, "canonical_other", 12, "nan"),
    (1, "LOWSCOREPEP", 0.50, "non_canonical", 11, "nan"),
)


def classified() -> pd.DataFrame:
    return pd.DataFrame(CANDIDATE_ROWS, columns=COLUMNS)


def test_resolved_position_count_excludes_unresolved_regions() -> None:
    counts = stage03.resolved_position_counts(
        pd.Series(["PEPTIDEKR", "LONGBAGGEDPEP"]),
        pd.Series(["nan", "LONGBA[GGEDPEP]"]),
    )

    assert counts.tolist() == [9, 6]


def test_candidate_gate_requires_score_non_reference_length_and_donor_dia_confirmation() -> None:
    confirmed = {(1, "PEPTIDEKR"), (2, "PARTIYBAGGEDPEP")}

    candidates = stage03.select_candidates(classified(), confirmed, score_cutoff=0.9)

    assert list(zip(candidates["individual"], candidates["peptide"], strict=True)) == [
        (1, "PEPTLDEKR"),
        (2, "PARTLYBAGGEDPEP"),
    ]
    assert candidates["peptide_il"].tolist() == ["PEPTIDEKR", "PARTIYBAGGEDPEP"]


def test_candidate_gate_rejects_an_empty_population() -> None:
    with pytest.raises(ValueError, match="no non-reference peptide survives"):
        stage03.select_candidates(classified(), {(5, "OTHERPEPTIDE")}, score_cutoff=0.9)


def test_confirmation_table_is_keyed_by_donor_and_collapses_il(tmp_path: Path) -> None:
    pd.DataFrame(
        [
            {"donor": "Ind1", "peptide": "PEPTLDEKR", "confirmed": True},
            {"donor": "Ind2", "peptide": "PEPTLDEKR", "confirmed": False},
        ]
    ).to_csv(tmp_path / "peptide_confirmations.tsv", sep="\t", index=False)

    assert stage03.load_dia_confirmed(tmp_path) == {(1, "PEPTIDEKR")}


def test_confirmation_table_without_a_confirmed_peptide_fails(tmp_path: Path) -> None:
    pd.DataFrame([{"donor": "Ind1", "peptide": "PEPTLDEKR", "confirmed": False}]).to_csv(
        tmp_path / "peptide_confirmations.tsv",
        sep="\t",
        index=False,
    )

    with pytest.raises(ValueError, match="contains no confirmed peptide"):
        stage03.load_dia_confirmed(tmp_path)


def test_stage_03_publishes_confirmations_before_selecting_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results_dir = tmp_path / "results"
    cohort = tmp_path / "cohort"
    results_dir.mkdir()
    cohort.mkdir()
    pd.DataFrame(
        [
            {
                "individual": 1,
                "peptide": "PEPTLDEKR",
                "score": 0.99,
                "sequence_with_bags": "nan",
                "peptide_mod": "PEPTLDEKR",
            }
        ]
    ).to_parquet(results_dir / "peptides_all.parquet", index=False)
    pd.DataFrame([{"peptide": "PEPTLDEKR", "category": "non_canonical", "n_hits": 0, "example_hit": ""}]).to_parquet(
        results_dir / "peptide_categories.parquet", index=False
    )
    calls: list[Path] = []

    def publish(*, cohort_root: Path, out_root: Path | None, q_max: float) -> None:
        assert out_root is None
        assert q_max == stage03.Q_VALUE_MAX
        calls.append(cohort_root)
        pd.DataFrame([{"donor": "Ind1", "peptide": "PEPTLDEKR", "confirmed": True}]).to_csv(
            cohort_root / "peptide_confirmations.tsv",
            sep="\t",
            index=False,
        )

    monkeypatch.setattr(stage03, "publish_peptide_confirmations", publish)

    stage03.main(results_dir=results_dir, dia_confirmed_root=cohort, score_cutoff=0.9)

    assert calls == [cohort]
    selected = pd.read_parquet(results_dir / stage03.CANDIDATE_TABLE)
    assert selected[["individual", "peptide"]].to_dict("records") == [{"individual": 1, "peptide": "PEPTLDEKR"}]
