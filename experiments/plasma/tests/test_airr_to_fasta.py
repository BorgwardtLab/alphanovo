import json
from pathlib import Path

import airr_to_fasta
import pandas as pd
import pytest
from airr_to_fasta import (
    Selection,
    build_cohort,
    build_one,
    donor_label,
    read_repertoire,
    record_path,
    sequence_id,
    write_fasta,
)

from experiments.plasma.plasma_config import DONORS

# The columns a row must carry: the ones the selection reads, plus the ones the record table names
# a hit by. A complete AIRR table carries all of them, so a fixture missing one would test a table
# this module never accepts.
SELECTION_COLUMNS = ("sequence_id", "locus", "productive", "sequence_alignment_aa", "junction_aa")
NAMING_COLUMNS = (
    "germline_alignment_aa",
    "v_call",
    "j_call",
    "cdr3_aa",
    "fwr1_aa",
    "cdr1_aa",
    "fwr2_aa",
    "cdr2_aa",
    "fwr3_aa",
    "fwr4_aa",
)
HEADER = "\t".join((*SELECTION_COLUMNS, *NAMING_COLUMNS)) + "\n"


def _write_airr(path: Path, rows: list[tuple[str, ...]], header: str = HEADER) -> Path:
    """Write an AIRR TSV, padding each row with placeholder values for the naming columns."""
    width = len(header.rstrip("\n").split("\t"))
    padded = [(*row, *([""] * (width - len(row)))) for row in rows]
    path.write_text(header + "".join("\t".join(row) + "\n" for row in padded))
    return path


def _write_cohort_airr(root: Path, rows: list[tuple[str, ...]]) -> Path:
    for index in range(1, len(DONORS) + 1):
        sample = root / f"sample_S{index:02d}"
        sample.mkdir(parents=True)
        _write_airr(sample / "airr.tsv", rows)
    return root


@pytest.fixture
def repertoire_rows() -> list[tuple[str, ...]]:
    """Six rearrangements covering every disposition the selection has to separate."""
    return [
        ("r1", "IGH", "T", "QVQLVQSGAEVKKPG", "CARDYW"),
        ("r2", "IGH", "T", "QVQLVQSGAEVKKPG", "CARDYW"),
        ("r3", "IGK", "T", "DL..VMTQ-SPLSLP", "CQQYW"),
        ("r4", "IGL", "F", "QSVLTQPPSVSGAPG", "CQSYW"),
        ("r5", "TRB", "T", "GAVSQTPSNKVTEKG", "CASSW"),
        ("r6", "IGH", "T", "QVQLV*SGAEVKKPG", "CARDYW"),
    ]


@pytest.fixture
def airr_tsv(tmp_path: Path, repertoire_rows: list[tuple[str, ...]]) -> Path:
    return _write_airr(tmp_path / "airr.tsv", repertoire_rows)


def test_selection_partitions_every_row(airr_tsv: Path) -> None:
    _entries, selection = read_repertoire(airr_tsv)

    assert selection == Selection(
        sequence_field="sequence_alignment_aa",
        rows=6,
        not_productive=1,
        other_locus=1,
        empty_alignment=0,
        stop_codon=1,
        kept=3,
        distinct=2,
        multi_locus=0,
    )


def test_clonal_copies_collapse_to_one_sequence(airr_tsv: Path) -> None:
    entries, _selection = read_repertoire(airr_tsv)

    assert entries["QVQLVQSGAEVKKPG"] == ("IGH", 2)


def test_gap_characters_are_removed_from_the_alignment(airr_tsv: Path) -> None:
    entries, _selection = read_repertoire(airr_tsv)

    assert "DLVMTQSPLSLP" in entries


def test_empty_alignment_is_counted_not_written(tmp_path: Path) -> None:
    path = _write_airr(tmp_path / "airr.tsv", [("r1", "IGH", "T", "", "C"), ("r2", "IGH", "T", "QVQLVQSGAE", "C")])

    entries, selection = read_repertoire(path)

    assert selection.empty_alignment == 1
    assert list(entries) == ["QVQLVQSGAE"]


def test_a_repertoire_with_nothing_productive_fails_loudly(tmp_path: Path) -> None:
    path = _write_airr(tmp_path / "airr.tsv", [("r1", "IGH", "F", "QVQLVQSGAE", "C")])

    with pytest.raises(ValueError, match="no productive"):
        read_repertoire(path)


def test_chunk_boundaries_do_not_change_the_result(airr_tsv: Path) -> None:
    whole, whole_selection = read_repertoire(airr_tsv, chunk_rows=1_000)
    split, split_selection = read_repertoire(airr_tsv, chunk_rows=1)

    assert whole == split
    assert whole_selection == split_selection


def test_identifier_is_derived_from_the_sequence() -> None:
    first = sequence_id("IGH", "QVQLVQSGAE")

    assert first == sequence_id("IGH", "QVQLVQSGAE")
    assert first != sequence_id("IGH", "QVQLVQSGAA")
    assert first.replace("_", "").isalnum()


def test_fasta_holds_one_record_per_distinct_sequence(tmp_path: Path) -> None:
    out = tmp_path / "ig.fasta"

    write_fasta({"QVQLVQSGAE": ("IGH", 3), "DLVMTQSPLS": ("IGK", 1)}, out)

    lines = out.read_text().splitlines()
    assert len(lines) == 4
    assert lines[0].startswith(">IGK_")
    assert "copies=1" in lines[0]
    assert lines[1] == "DLVMTQSPLS"


def test_fasta_identifier_stands_alone_before_the_first_space(tmp_path: Path) -> None:
    out = tmp_path / "ig.fasta"

    write_fasta({"QVQLVQSGAE": ("IGH", 3)}, out)

    header = out.read_text().splitlines()[0]
    assert header[1:].split(" ")[0] == sequence_id("IGH", "QVQLVQSGAE")


@pytest.mark.parametrize(("sample", "donor"), [("sample_S01", "Ind1"), ("sample_S18", "Ind18")])
def test_sample_directories_map_to_donors(sample: str, donor: str) -> None:
    assert donor_label(sample) == donor


def test_a_directory_outside_the_convention_is_rejected() -> None:
    with pytest.raises(ValueError, match="not an AIRR sample directory"):
        donor_label("S01")


def test_build_cohort_publishes_one_complete_generation_with_resolved_paths(
    tmp_path: Path, repertoire_rows: list[tuple[str, ...]]
) -> None:
    airr_dir = _write_cohort_airr(tmp_path / "airr", repertoire_rows)
    out_dir = tmp_path / "fasta"

    manifest_path = build_cohort(airr_dir=airr_dir, out_dir=out_dir)

    assert manifest_path == out_dir / "current" / "ig_fasta_manifest.tsv"
    assert (out_dir / "current").is_symlink()
    manifest = pd.read_csv(manifest_path, sep="\t")
    assert manifest["donor"].tolist() == list(DONORS)
    assert manifest["distinct"].tolist() == [2] * len(DONORS)
    for row in manifest.itertuples(index=False):
        assert Path(row.ig_fasta).is_absolute()
        assert Path(row.records).is_absolute()
        assert Path(row.selection).is_absolute()
        assert Path(row.ig_fasta).parent == (out_dir / "current").resolve()
    assert json.loads((out_dir / "current" / "generation.json").read_text())["schema"] == 2
    assert "germline_alignment_aa" in pd.read_parquet(out_dir / "current" / "Ind1.ig.records.parquet").columns
    assert json.loads((out_dir / "current" / "Ind1.ig.selection.json").read_text())["kept"] == 3


def test_incomplete_airr_roster_is_fatal_before_publication(
    tmp_path: Path, repertoire_rows: list[tuple[str, ...]]
) -> None:
    airr_dir = tmp_path / "airr"
    sample = airr_dir / "sample_S01"
    sample.mkdir(parents=True)
    _write_airr(sample / "airr.tsv", repertoire_rows)
    out_dir = tmp_path / "fasta"

    with pytest.raises(ValueError, match="complete 18-donor AIRR roster"):
        build_cohort(airr_dir=airr_dir, out_dir=out_dir)

    assert not (out_dir / "current").exists()


def test_failed_rebuild_keeps_the_previous_complete_generation(
    tmp_path: Path,
    repertoire_rows: list[tuple[str, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    airr_dir = _write_cohort_airr(tmp_path / "airr", repertoire_rows)
    out_dir = tmp_path / "fasta"
    build_cohort(airr_dir, out_dir, workers=1)
    published = (out_dir / "current").resolve()
    (airr_dir / "sample_S18" / "airr.tsv").write_text((airr_dir / "sample_S18" / "airr.tsv").read_text() + "\n")
    original_build_task = airr_to_fasta._build_task

    def interrupted_build(job: tuple[Path, Path, str]) -> Selection:
        if job[0].parent.name == "sample_S18":
            raise RuntimeError("interrupted donor build")
        return original_build_task(job)

    monkeypatch.setattr(airr_to_fasta, "_build_task", interrupted_build)

    with pytest.raises(RuntimeError, match="interrupted donor build"):
        build_cohort(airr_dir, out_dir, workers=1)

    assert (out_dir / "current").resolve() == published
    assert len(pd.read_csv(out_dir / "current" / "ig_fasta_manifest.tsv", sep="\t")) == len(DONORS)


def test_forked_donors_give_what_building_them_in_turn_gives(
    tmp_path: Path, repertoire_rows: list[tuple[str, ...]]
) -> None:
    """Donors are independent, so splitting the build across processes cannot move a sequence."""
    airr_dir = _write_cohort_airr(tmp_path / "airr", repertoire_rows)

    serial = pd.read_csv(build_cohort(airr_dir, tmp_path / "serial", workers=1), sep="\t")
    parallel = pd.read_csv(build_cohort(airr_dir, tmp_path / "parallel", workers=3), sep="\t")

    assert (tmp_path / "serial/current/Ind3.ig.fasta").read_text() == (
        tmp_path / "parallel/current/Ind3.ig.fasta"
    ).read_text()
    path_columns = ["ig_fasta", "records", "selection"]
    assert serial.drop(columns=path_columns).equals(parallel.drop(columns=path_columns))


def test_the_full_read_column_carries_residues_the_alignment_stops_short_of(tmp_path: Path) -> None:
    """``sequence_aa`` holds the whole translated read, so a peptide past FR4 is searchable there."""
    header = "\t".join((*SELECTION_COLUMNS, "sequence_aa", *NAMING_COLUMNS)) + "\n"
    path = _write_airr(
        tmp_path / "airr.tsv",
        [("r1", "IGH", "T", "QVQLVQSGAE", "C", "QVQLVQSGAEASTKGPSVFPLAP")],
        header=header,
    )

    aligned, _ = read_repertoire(path, sequence_field="sequence_alignment_aa")
    whole, selection = read_repertoire(path, sequence_field="sequence_aa")

    assert list(aligned) == ["QVQLVQSGAE"]
    assert list(whole) == ["QVQLVQSGAEASTKGPSVFPLAP"]
    assert selection.sequence_field == "sequence_aa"


def test_every_kept_record_is_named_by_the_entry_it_became(
    tmp_path: Path, repertoire_rows: list[tuple[str, ...]]
) -> None:
    """A hit lands on a FASTA entry, so each record has to carry that entry's name to be named by it."""
    airr = _write_airr(tmp_path / "airr.tsv", repertoire_rows)
    fasta = tmp_path / "Ind1.ig.fasta"

    selection = build_one(airr, fasta)
    records = pd.read_parquet(record_path(fasta))

    assert len(records) == selection.kept
    assert records["sequence_id"].tolist() == ["r1", "r2", "r3"]
    assert records["name"].nunique() == selection.distinct
    assert records.loc[records["sequence_id"] == "r1", "name"].item() == sequence_id("IGH", "QVQLVQSGAEVKKPG")


def test_record_parquet_publishes_the_germline_alignment(tmp_path: Path) -> None:
    airr = _write_airr(
        tmp_path / "airr.tsv",
        [("r1", "IGH", "T", "QVQLVQSGAE", "C", "QVQLVQSGAA")],
    )
    fasta = tmp_path / "Ind1.ig.fasta"

    build_one(airr, fasta)
    records = pd.read_parquet(record_path(fasta))

    assert records.loc[0, "germline_alignment_aa"] == "QVQLVQSGAA"


def test_a_column_outside_the_two_the_module_reads_is_rejected(tmp_path: Path) -> None:
    """A typo must fail here rather than silently select a narrower protein."""
    path = _write_airr(tmp_path / "airr.tsv", [("r1", "IGH", "T", "QVQLVQSGAE", "C")])

    with pytest.raises(ValueError, match="sequence_field must be one of"):
        read_repertoire(path, sequence_field="germline_alignment_aa")
