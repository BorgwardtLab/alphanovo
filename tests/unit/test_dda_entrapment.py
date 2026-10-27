import pytest

from experiments.entrapment.dda import load_accepted, sweep_rows

PSM_HEADER = "Peptide\tProbability\tProtein\tMapped Proteins\n"


@pytest.fixture
def receipt() -> dict:
    return {
        "target": "E_coli",
        "entrap": "shuffled",
        "T_A": ["AAAAVAVAAGPVEAAEGIK", "PEPTIDEKAR", "SHORTK"],
        "E_A": ["GVAAEAAVAPAAAGVAEIK", "TIDEPEPKAR", "HSORTK"],
        "pairs": [
            ["AAAAVAVAAGPVEAAEGIK", "GVAAEAAVAPAAAGVAEIK"],
            ["PEPTIDEKAR", "TIDEPEPKAR"],
            ["SHORTK", "HSORTK"],
        ],
    }


@pytest.fixture
def psm_path(tmp_path):
    rows = [
        ("AAAAVAVAAGPVEAAEGLK", 0.999, "a|alphanovo_1|alphanovo_1", ""),
        ("AAAAVAVAAGPVEAAEGLK", 0.95, "a|alphanovo_1|alphanovo_1", ""),
        ("GVAAEAAVAPAAAGVAEIK", 0.995, "a|entrap_1|entrap_1", ""),
        ("TIDEPEPKAR", 0.98, "a|entrap_2|entrap_2", ""),
        ("PEPTIDEKAR", 0.999, "a|alphanovo_2|alphanovo_2", "sp|P00001|REF_ECOLI"),
        ("SHORTK", 0.999, "a|alphanovo_3|alphanovo_3", ""),
    ]
    path = tmp_path / "psm.tsv"
    path.write_text(PSM_HEADER + "".join(f"{p}\t{q}\t{r}\t{m}\n" for p, q, r, m in rows), encoding="utf-8")
    return path


def test_load_accepted_drops_reference_shared_and_short_rows(psm_path) -> None:
    accepted = load_accepted(psm_path)
    assert set(accepted["peptide"]) == {"AAAAVAVAAGPVEAAEGIK", "GVAAEAAVAPAAAGVAEIK", "TIDEPEPKAR"}
    assert accepted["is_novel"].sum() == 2
    assert accepted["is_entrap"].sum() == 2


def test_sweep_rows_counts_distinct_peptides_and_pairs(receipt, psm_path) -> None:
    rows = sweep_rows(receipt, {0.01: load_accepted(psm_path)}, None)
    unfiltered, filtered = (row for row in rows if row["counted"] == "panel")
    assert (unfiltered["N_T"], unfiltered["N_E"]) == (1, 2)
    assert unfiltered["r"] == 1.0
    assert unfiltered["lower_bound"] == pytest.approx(200 / 3)
    assert unfiltered["N_E_without_T"] == 1
    assert unfiltered["N_E_over_T"] == 0
    assert unfiltered["paired"] == pytest.approx(300 / 3)
    assert filtered["evidence_filter"] == "accept_list"
    assert (filtered["N_T"], filtered["N_E"]) == (1, 1)


def test_sweep_rows_counts_digestion_products_only_when_asked(receipt, psm_path) -> None:
    with psm_path.open("a", encoding="utf-8") as handle:
        handle.write("AVAAGPVEAAEGIK\t0.999\ta|alphanovo_1|alphanovo_1\t\n")
    rows = sweep_rows(receipt, {0.01: load_accepted(psm_path)}, None)
    unfiltered = {row["counted"]: row for row in rows if row["evidence_filter"] == "none"}
    assert (unfiltered["panel"]["N_T"], unfiltered["appended"]["N_T"]) == (1, 2)
    assert unfiltered["panel"]["r"] == unfiltered["appended"]["r"]
