from pathlib import Path

import pytest
from omegaconf import OmegaConf

from alphanovo.entrapment.panels import SEARCHABLE_MAX_LENGTH
from experiments.entrapment import dda
from experiments.entrapment.dda import FDR_LEVELS, load_accepted, search_panel, sweep_psm, sweep_rows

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
    (unfiltered, filtered), _ = sweep_rows(receipt, {0.01: load_accepted(psm_path)}, SEARCHABLE_MAX_LENGTH)
    assert (unfiltered["N_T"], unfiltered["N_E"]) == (1, 2)
    assert unfiltered["r"] == 1.0
    assert unfiltered["lower_bound"] == pytest.approx(200 / 3)
    assert unfiltered["N_E_without_T"] == 1
    assert unfiltered["N_E_over_T"] == 0
    assert unfiltered["paired"] == pytest.approx(300 / 3)
    assert filtered["evidence_filter"] == "accept_list"
    assert (filtered["N_T"], filtered["N_E"]) == (1, 1)


def test_sweep_rows_count_only_whole_panel_members(receipt, psm_path) -> None:
    with psm_path.open("a", encoding="utf-8") as handle:
        handle.write("AVAAGPVEAAEGIK\t0.999\ta|alphanovo_1|alphanovo_1\t\n")
    (unfiltered, _), _ = sweep_rows(receipt, {0.01: load_accepted(psm_path)}, SEARCHABLE_MAX_LENGTH)
    assert unfiltered["N_T"] == 1


def test_search_panel_sweeps_the_shared_search_into_the_run_directory(tmp_path, monkeypatch) -> None:
    template = tmp_path / "Default.workflow"
    template.write_text("database.decoy-tag=rev_\nmsfragger.run-msfragger=true\n", encoding="utf-8")
    targets = tmp_path / "extended.fasta"
    targets.write_text(">sp|P1|REF\nPEPTIDEKAR\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    config = OmegaConf.create(
        {
            "paths": {"output_dir": str(run)},
            "tools": {"tools_folder": str(tmp_path / "tools")},
            "msfragger": {
                "workflow_template": str(template),
                "workflow_overrides": {},
                "database_slices": 1,
                "experiment": "dda",
            },
        }
    )
    searched = []
    calls = []

    def philosopher(arguments: list[str], cwd: Path, executable: Path) -> None:
        calls.append(arguments)
        if arguments == ["report"]:
            (cwd / "psm.tsv").write_text(PSM_HEADER, encoding="utf-8")

    monkeypatch.setattr(dda, "run_dda_search", lambda prepared: searched.append(prepared.paths.output_dir))
    monkeypatch.setattr(dda, "_philosopher", philosopher)

    search_panel(config, targets, [tmp_path / "run.mzML"])

    assert searched == [str((run / "search").resolve())]
    assert all(sweep_psm(run, level).is_file() for level in FDR_LEVELS)
    pepxml = {arguments[arguments.index("--pepxml") + 1] for arguments in calls if arguments[0] == "filter"}
    assert pepxml == {str((run / "search" / "dda").resolve())}
