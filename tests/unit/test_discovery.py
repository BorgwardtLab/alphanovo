"""Small, offline checks for the installed discovery workflow."""

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.cli.discover import app
from alphanovo.discovery import database, index
from alphanovo.discovery.index import Protein, build_index, search_index

PEPTIDE = "ACDEFGHIKM"


def test_index_matches_exhaustive_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index, "SHARD_RESIDUES", 80)
    proteins = [
        Protein("lab", "overlaps", "A" * 12),
        Protein("a", "first", PEPTIDE),
        Protein("b", "second", PEPTIDE),
        Protein("lab", "left", "ABCDE"),
        Protein("lab", "right", "KQRST"),
        *(Protein("lab", str(n), "Q" * n + PEPTIDE.replace("I", "L") + "VVV") for n in range(10)),
    ]
    directory = tmp_path / "proteins"
    build_index(directory, proteins, {})
    queries = ["A" * 10, PEPTIDE, PEPTIDE + "VV", "ABCDEKQRST"]
    expected = [
        (query, protein, start + 1)
        for query in queries
        for protein in proteins
        for start in range(len(protein.sequence))
        if protein.sequence.replace("L", "I").startswith(query, start)
    ]
    assert sorted(search_index(directory, [*queries, PEPTIDE[:9], PEPTIDE.replace("I", "L")])) == sorted(expected)
    assert len(list(directory.glob("*/seeds.npy"))) > 1
    with pytest.raises(FileExistsError):
        build_index(directory, [], {})


def test_variant_must_span_changed_residue(tmp_path: Path) -> None:
    annotations = tmp_path / "humsavar.txt"
    annotations.write_text("GENE P001 VAR_01 p.Ala1Val LB/B rs1 -\nGENE P001 VAR_02 p.Ile8Leu LB/B rs2 -\n")
    parent = Protein("Swiss-Prot", "sp|P001|TEST", PEPTIDE * 2)
    records = database._with_variants(iter([parent]), annotations)
    directory = tmp_path / "index"
    build_index(directory, records, {})
    changed = "V" + PEPTIDE[1:]
    hits = sorted((p.source, start) for _, p, start in search_index(directory, [PEPTIDE, changed]))
    assert hits == [("Humsavar", 1), ("Swiss-Prot", 1), ("Swiss-Prot", 11)]


def test_discover_reports_shared_explanations_and_keeps_reference_fixed(tmp_path: Path) -> None:
    runner = CliRunner()
    reference = tmp_path / "reference.fasta"
    reference.write_text(">one\nVVVVVVVVVV\n")
    extra = tmp_path / "extra.fasta.gz"
    with gzip.open(extra, "wt") as stream:
        stream.write(f">a OS=Mouse OX=1\n{PEPTIDE}\n>b OS=Human OX=2\n{PEPTIDE}\n>c OS=Human OX=2\n{PEPTIDE}\n")
    directory = tmp_path / "lab"
    result = runner.invoke(
        app, ["index", "build", "--fasta", str(extra), "--output", str(directory)], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    predictions = tmp_path / "example.csv"
    pd.DataFrame(
        {
            "spec_idx": [0, 1, 2, 3, 4, 5, 5],
            "beam_rank": [0, 0, 0, 0, 0, 0, 1],
            "uncalibrated_score": [1.0] * 7,
            "calibrated_score": [0.99] * 5 + [0.1, 1.0],
            "peptide_prediction_detokenized_unmodified": [
                PEPTIDE,
                PEPTIDE.replace("I", "L"),
                "VVVVVVVVVV",
                "AAAA",
                "Q" * 10,
                "P" * 10,
                "H" * 10,
            ],
        }
    ).to_csv(predictions, index=False)
    search = tmp_path / "reported.tsv"
    search.write_text("sequence\nACDEFGHLKM\n")
    output = tmp_path / "report"
    result = runner.invoke(
        app,
        [
            "discover",
            str(predictions),
            "--fasta",
            str(reference),
            "--index",
            str(directory),
            "--search",
            str(search),
            "--output",
            str(output),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    report = pd.read_table(output / "peptides.tsv", index_col="peptide")
    assert report.status.to_dict() == {
        PEPTIDE: "candidate",
        "V" * 10: "in_reference",
        "AAAA": "too_short",
        "Q" * 10: "unexplained",
    }
    assert report.loc[PEPTIDE, ["spectra", "sources", "in_search"]].tolist() == [2, 2, True]
    assert pd.read_table(output / "sources.tsv").exclusive.tolist() == [0, 0]
    assert len(pd.read_table(output / "matches.tsv")) == 3
    assert reference.read_text() == ">one\nVVVVVVVVVV\n"


def test_install_reuses_snapshot_and_failed_update_leaves_it_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    releases = iter(["v1", "v2"])
    monkeypatch.setattr(database, "_release", lambda: next(releases))
    monkeypatch.setattr(
        database, "_uniprot", lambda *args: (iter([Protein("lab", "test", PEPTIDE)]), {"version": "v1"})
    )
    original = database.install(database.Collection.DEFAULT)
    assert database.install(database.Collection.DEFAULT) == original
    monkeypatch.setattr(database, "_uniprot", lambda *args: (iter([Protein("lab", "empty", "")]), {}))
    with pytest.raises(ValueError, match="Invalid FASTA"):
        database.install(database.Collection.DEFAULT, update=True)
    assert database.install(database.Collection.DEFAULT) == original
    assert not (original.parent / "v2").exists()
    assert json.loads((original / "manifest.json").read_text())["sources"] == {"version": "v1"}
    result = CliRunner().invoke(app, ["db", "list"])
    assert str(original) in result.output


def test_only_reference_and_short_hits_skip_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    reference = tmp_path / "proteome.fasta"
    reference.write_text(f">one\n{PEPTIDE}\n")
    output = tmp_path / "report"
    inputs = []
    for name in ("run1", "run2"):
        path = tmp_path / f"{name}.csv"
        inputs.append(str(path))
        path.write_text(
            "spec_idx,beam_rank,uncalibrated_score,calibrated_score,peptide_prediction_detokenized_unmodified\n"
            f"0,0,1.0,0.99,{PEPTIDE}\n1,0,1.0,0.99,ACDEF\n"
        )
    result = CliRunner().invoke(
        app, ["discover", *inputs, "--fasta", str(reference), "--output", str(output)], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    assert not database.cache_root().exists()
    assert pd.read_table(output / "peptides.tsv").spectra.tolist() == [2, 2]
    assert pd.read_table(output / "sources.tsv").empty
