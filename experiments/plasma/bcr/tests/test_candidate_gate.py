from pathlib import Path

import pandas as pd
import plasma_bcr_data as pbd
import pytest

CANDIDATE_ROWS = (
    # (individual, peptide, score, category, pep_len)
    (1, "PEPTLDEKR", 0.99, "non_canonical", 9),
    (2, "PEPTLDEKR", 0.98, "non_canonical", 9),
    (1, "SHORTPEP", 0.97, "non_canonical", 8),
    (1, "CANONICALPEP", 0.99, "canonical_other", 12),
    (1, "LOWSCOREPEP", 0.50, "non_canonical", 11),
    (3, "UNCONFIRMEDPEP", 0.99, "non_canonical", 14),
)


@pytest.fixture
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    frame = pd.DataFrame(CANDIDATE_ROWS, columns=["individual", "peptide", "score", "category", "pep_len"])
    frame.to_parquet(tmp_path / "peptides_classified.parquet", index=False)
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


def test_ungated_candidates_keep_every_scoring_non_canonical_row(results_dir: Path) -> None:
    candidates = pbd.load_candidates(min_len=9)

    assert sorted(zip(candidates["individual"], candidates["peptide"], strict=True)) == [
        (1, "PEPTLDEKR"),
        (2, "PEPTLDEKR"),
        (3, "UNCONFIRMEDPEP"),
    ]


def test_the_gate_is_keyed_on_the_donor_that_confirmed_the_peptide(results_dir: Path, dia_root: Path) -> None:
    """A sequence confirmed in one donor is evidence about that donor only."""
    candidates = pbd.load_candidates(min_len=9, dia_confirmed_root=dia_root)

    assert list(zip(candidates["individual"], candidates["peptide"], strict=True)) == [(1, "PEPTLDEKR")]


def test_candidates_carry_the_il_collapsed_peptide(results_dir: Path) -> None:
    candidates = pbd.load_candidates(min_len=8)

    assert set(candidates["peptide_il"]) == {"PEPTLDEKR", "SHORTPEP", "UNCONFLRMEDPEP"}


def test_an_empty_gated_population_fails_loudly(results_dir: Path, tmp_path: Path) -> None:
    root = tmp_path / "none"
    root.mkdir()
    pd.DataFrame([{"donor": "Ind5", "peptide": "OTHERPEPTIDE", "confirmed": True}]).to_csv(
        root / "peptide_confirmations.tsv", sep="\t", index=False
    )

    with pytest.raises(ValueError, match="no candidate survives DIA confirmation"):
        pbd.load_candidates(min_len=9, dia_confirmed_root=root)


def test_a_confirmation_table_without_a_confirmed_peptide_fails_loudly(tmp_path: Path) -> None:
    root = tmp_path / "unconfirmed"
    root.mkdir()
    pd.DataFrame([{"donor": "Ind1", "peptide": "PEPTLDEKR", "confirmed": False}]).to_csv(
        root / "peptide_confirmations.tsv", sep="\t", index=False
    )

    with pytest.raises(ValueError, match="no confirmed peptide"):
        pbd.load_dia_confirmed(root)
