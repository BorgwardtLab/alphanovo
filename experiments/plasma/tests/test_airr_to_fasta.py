import json
from pathlib import Path

import pandas as pd
import pytest
from airr_to_fasta import (
    Selection,
    build_cohort_cmd,
    donor_label,
    read_repertoire,
    sequence_id,
    write_fasta,
)

HEADER = "sequence_id\tlocus\tproductive\tsequence_alignment_aa\tjunction_aa\n"


def _write_airr(path: Path, rows: list[tuple[str, ...]]) -> Path:
    path.write_text(HEADER + "".join("\t".join(row) + "\n" for row in rows))
    return path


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
    with pytest.raises(ValueError, match="not an IgBLAST sample directory"):
        donor_label("S01")


def test_build_cohort_writes_a_fasta_and_selection_per_donor(
    tmp_path: Path, repertoire_rows: list[tuple[str, ...]]
) -> None:
    igblast = tmp_path / "igblast"
    for sample in ("sample_S01", "sample_S02"):
        (igblast / sample).mkdir(parents=True)
        _write_airr(igblast / sample / "airr.tsv", repertoire_rows)
    out_dir = tmp_path / "fasta"

    build_cohort_cmd(igblast_dir=igblast, out_dir=out_dir)

    manifest = pd.read_csv(out_dir / "ig_fasta_manifest.tsv", sep="\t")
    assert manifest["donor"].tolist() == ["Ind1", "Ind2"]
    assert manifest["distinct"].tolist() == [2, 2]
    assert json.loads((out_dir / "Ind1.ig.selection.json").read_text())["kept"] == 3
