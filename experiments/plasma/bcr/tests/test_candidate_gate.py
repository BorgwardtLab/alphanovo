from pathlib import Path

import pandas as pd
import plasma_bcr_data as pbd
import pytest

# (individual, peptide, score, category, pep_len, sequence_with_bags)
# The bag column is what the floor reads: a peptide is admitted on the residues its prediction
# resolved, not on its length, so LONGBAGGEDPEP is longer than the floor and still fails it, and
# SHORTPEP clears the length the floor names but not the floor itself.
CANDIDATE_ROWS = (
    (1, "PEPTLDEKR", 0.99, "non_canonical", 9, "nan"),
    (2, "PEPTLDEKR", 0.98, "non_canonical", 9, "nan"),
    (1, "SHORTPEP", 0.97, "non_canonical", 8, "nan"),
    (1, "LONGBAGGEDPEP", 0.99, "non_canonical", 13, "LONGBA[GGEDPEP]"),
    (2, "PARTLYBAGGEDPEP", 0.99, "non_canonical", 15, "PARTLYBAGG[EDPEP]"),
    (1, "CANONICALPEP", 0.99, "canonical_other", 12, "nan"),
    (1, "LOWSCOREPEP", 0.50, "non_canonical", 11, "nan"),
    (3, "UNCONFIRMEDPEP", 0.99, "non_canonical", 14, "nan"),
)

COLUMNS = ["individual", "peptide", "score", "category", "pep_len", "sequence_with_bags"]


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pd.DataFrame(CANDIDATE_ROWS, columns=COLUMNS).to_parquet(tmp_path / "peptides_classified.parquet", index=False)
    monkeypatch.setattr(pbd, "RESULTS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def dia_root(tmp_path: Path) -> Path:
    root = tmp_path / "dia"
    root.mkdir()
    pd.DataFrame(
        [
            # Ind1 confirms the peptide; Ind2 sees the same sequence but DIA never confirmed it.
            {"donor": "Ind1", "peptide": "PEPTLDEKR", "confirmed": True},
            {"donor": "Ind2", "peptide": "PEPTLDEKR", "confirmed": False},
            {"donor": "Ind1", "peptide": "SHORTPEP", "confirmed": True},
            {"donor": "Ind3", "peptide": "UNCONFIRMEDPEP", "confirmed": False},
        ]
    ).to_csv(root / "peptide_confirmations.tsv", sep="\t", index=False)
    return root


def test_a_resolved_peptide_is_measured_by_its_own_length() -> None:
    assert pbd.resolved_lengths(pd.Series(["PEPTIDEKR"]), pd.Series(["nan"])).tolist() == [9]


def test_bagged_residues_do_not_count_towards_the_floor() -> None:
    resolved = pbd.resolved_lengths(pd.Series(["LONGBAGGEDPEP"]), pd.Series(["LONGBA[GGEDPEP]"]))

    assert resolved.tolist() == [6]


def test_candidates_below_the_resolved_floor_leave_the_analysis(results_dir: Path) -> None:
    """A peptide whose prediction left its middle in a bag carries no sequence evidence."""
    candidates = pbd.load_candidates()

    assert sorted(zip(candidates["individual"], candidates["peptide"], strict=True)) == [
        (1, "PEPTLDEKR"),
        (2, "PARTLYBAGGEDPEP"),
        (2, "PEPTLDEKR"),
        (3, "UNCONFIRMEDPEP"),
    ]


def test_the_gate_is_keyed_on_the_donor_that_confirmed_the_peptide(results_dir: Path, dia_root: Path) -> None:
    """A sequence confirmed in one donor is evidence about that donor only."""
    candidates = pbd.load_candidates(dia_confirmed_root=dia_root)

    assert sorted(zip(candidates["individual"], candidates["peptide"], strict=True)) == [(1, "PEPTLDEKR")]


def test_candidates_carry_the_il_collapsed_peptide(results_dir: Path) -> None:
    candidates = pbd.load_candidates()

    assert set(candidates["peptide_il"]) == {"PEPTIDEKR", "PARTIYBAGGEDPEP", "UNCONFIRMEDPEP"}


def test_an_empty_gated_population_fails_loudly(results_dir: Path, tmp_path: Path) -> None:
    root = tmp_path / "none"
    root.mkdir()
    pd.DataFrame([{"donor": "Ind5", "peptide": "OTHERPEPTIDE", "confirmed": True}]).to_csv(
        root / "peptide_confirmations.tsv", sep="\t", index=False
    )

    with pytest.raises(ValueError, match="no candidate survives DIA confirmation"):
        pbd.load_candidates(dia_confirmed_root=root)


def test_a_confirmation_table_without_a_confirmed_peptide_fails_loudly(tmp_path: Path) -> None:
    root = tmp_path / "unconfirmed"
    root.mkdir()
    pd.DataFrame([{"donor": "Ind1", "peptide": "PEPTLDEKR", "confirmed": False}]).to_csv(
        root / "peptide_confirmations.tsv", sep="\t", index=False
    )

    with pytest.raises(ValueError, match="no confirmed peptide"):
        pbd.load_dia_confirmed(root)
