"""Small, offline checks for the installed discovery workflow."""

import gzip
import hashlib
import json
import stat
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.cli.discover import app
from alphanovo.discovery import database, index
from alphanovo.discovery.index import Protein, build_index, search_index

PEPTIDE = "ACDEFGHIKM"
COLUMNS = "spec_idx,beam_rank,uncalibrated_score,calibrated_score,peptide_prediction_detokenized_unmodified"


def run_cli(*args: str | Path, exit_code: int = 0) -> str:
    result = CliRunner().invoke(app, list(map(str, args)), catch_exceptions=False)
    assert result.exit_code == exit_code, result.output
    return result.output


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
    assert stat.S_IMODE(directory.stat().st_mode) == stat.S_IMODE((directory / "0").stat().st_mode)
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
    reference = tmp_path / "reference.fasta"
    reference.write_text(">one\nVVVVVVVVVV\n")
    extra = tmp_path / "extra.fasta.gz"
    with gzip.open(extra, "wt") as stream:
        stream.write(f">a OS=Mouse OX=1\n{PEPTIDE}\n>b OS=Human OX=2\n{PEPTIDE}\n>c OS=Human OX=2\n{PEPTIDE}\n")
    directory = tmp_path / "lab"
    run_cli("index", "build", "--fasta", extra, "--output", directory)
    predictions = tmp_path / "example.csv"
    predictions.write_text(
        f"{COLUMNS}\n"
        "0,0,1,0.99,ACDEFGHIKM\n"
        "1,0,1,0.99,ACDEFGHLKM\n"
        "2,0,1,0.99,VVVVVVVVVV\n"
        "3,0,1,0.99,AAAA\n"
        "4,0,1,0.99,QQQQQQQQQQ\n"
        "5,0,1,0.10,PPPPPPPPPP\n"
        "5,1,1,1.00,HHHHHHHHHH\n"
    )
    search = tmp_path / "reported.tsv.gz"
    with gzip.open(search, "wt") as stream:
        stream.write("sequence\tscore\nACDEFGHLKM\t45\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--index", directory, "--search", search, "--output", output)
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
    assert b"\r" not in (output / "matches.tsv").read_bytes()
    metadata = json.loads((output / "indexes.json").read_text())
    assert metadata["reference_sha256"] == {str(reference): database.checksum(reference)}
    assert metadata["indexes"] == {str(directory.resolve()): index.read_manifest(directory)}
    assert metadata["predicted_error"] == 0.05
    assert metadata["score_cutoff"] == 0.99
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
    assert not list(original.parent.glob("v2*"))
    assert json.loads((original / "manifest.json").read_text())["sources"] == {"version": "v1"}
    assert str(original) in run_cli("db", "list")


def test_only_reference_and_short_hits_skip_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    reference = tmp_path / "proteome.fasta"
    reference.write_text(f">one\n{PEPTIDE}\n")
    output = tmp_path / "report"
    inputs = [tmp_path / name / "predictions.csv" for name in ("run1", "run2")]
    for path in inputs:
        path.parent.mkdir()
        path.write_text(f"{COLUMNS}\n0,0,1.0,0.99,{PEPTIDE}\n1,0,1.0,0.99,ACDEF\n")
    run_cli("discover", *inputs, "--fasta", reference, "--output", output)
    assert not database.cache_root().exists()
    assert pd.read_table(output / "peptides.tsv").spectra.tolist() == [2, 2]
    assert set(pd.read_table(output / "spectra.tsv").source_file) == set(map(str, inputs))
    assert pd.read_table(output / "sources.tsv").empty


def test_dda_checks_index_before_inference_and_protects_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acquisition = tmp_path / "sample.mgf"
    checkpoint = tmp_path / "model.ckpt"
    acquisition.touch()
    checkpoint.touch()
    reference = tmp_path / "reference.fasta"
    reference.write_text(">one\nVVVVVVVVVV\n")
    output = tmp_path / "report"
    directory = tmp_path / "lab"
    args = ["discover", acquisition, "--fasta", reference, "--checkpoint", checkpoint]
    args.extend(["--output", output, "--index", directory])

    def predict(command: list[str], *, check: bool) -> None:
        assert check
        assert "inference.precursor_match_mode=ppm" in command
        (output / "sample").mkdir()
        (output / "sample/sample_predictions.csv").write_text(f"{COLUMNS}\n0,0,1.0,0.99,{PEPTIDE}\n")

    monkeypatch.setattr(subprocess, "run", predict)
    run_cli(*args, exit_code=2)
    assert not output.exists()
    build_index(directory, [Protein("lab", "hit", PEPTIDE)], {})
    run_cli(*args)
    run_cli(*args, exit_code=2)
    assert pd.read_table(output / "peptides.tsv").status.tolist() == ["candidate"]


def test_reused_scan_numbers_in_a_merged_export(tmp_path: Path) -> None:
    table = tmp_path / "merged.csv"
    table.write_text(f"source_file,{COLUMNS}\none,1,0,1.0,0.99,{PEPTIDE}\ntwo,1,0,1.0,0.99,QRTYGFDAPL\n")
    reference = tmp_path / "reference.fasta"
    reference.write_text(f">one\n{PEPTIDE}QRTYGFDAPL\n")
    output = tmp_path / "report"
    run_cli("discover", table, "--fasta", reference, "--output", output)
    assert pd.read_table(output / "spectra.tsv").source_file.tolist() == ["one", "two"]


def test_antibody_install_filters_targets_and_works_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    search = database.requests.Response()
    search.status_code = 200
    search._content = b'{"esearchresult":{"count":"2","querykey":"1","webenv":"session"}}'
    batch = database.requests.Response()
    batch.status_code = 200
    batch._content = b">first immunoglobulin heavy chain\nACDEFGHIKM\n>second immunoglobulin receptor\nACDEFGHIKM\n"
    responses = iter([search, batch])
    monkeypatch.setattr(database.requests.Session, "get", lambda *args, **kwargs: next(responses))
    run_cli("db", "install", "antibodies")
    path = database.install(database.Collection.ANTIBODIES)
    assert [p.header for _, p, _ in search_index(path, [PEPTIDE])] == ["first immunoglobulin heavy chain"]


def test_noncanonical_install_verifies_gencode_and_labels_catalogues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    orfs = f">c1riboseqorf1:GENE:lncRNA gencode=v45\n{PEPTIDE}\n".encode()
    files = {
        f"{database.GENCODE_ORFS}/Ribo-seq_ORFs.comprehensive.faa": orfs,
        f"{database.GENCODE_ORFS}/MD5SUM": b"0" * 32 + b"  ./Ribo-seq_ORFs.comprehensive.faa\n",
        database.NUORFDB: f">ENST1_1_1:1-30:+|GN=GENE lincRNA|nuORFdb_human_v1.1\r\nQQ{PEPTIDE}\r\n".encode(),
    }

    def get(session: object, url: str, **kwargs: object) -> database.requests.Response:
        response = database.requests.Response()
        response.status_code = 200
        response._content = files[url]
        response._content_consumed = True
        return response

    monkeypatch.setattr(database.requests.Session, "get", get)
    with pytest.raises(ValueError, match="MD5SUM"):
        database.install(database.Collection.NONCANONICAL)
    assert not (database.cache_root() / "noncanonical" / "current").exists()
    files[f"{database.GENCODE_ORFS}/MD5SUM"] = (
        hashlib.md5(orfs, usedforsecurity=False).hexdigest().encode() + b"  ./Ribo-seq_ORFs.comprehensive.faa\n"
    )
    path = database.install(database.Collection.NONCANONICAL)
    assert sorted((p.source, start) for _, p, start in search_index(path, [PEPTIDE])) == [
        ("GENCODE Ribo-seq ORFs", 1),
        ("nuORFdb", 3),
    ]


@pytest.mark.parametrize(
    ("rank", "catalogues"),
    [
        ([], "Swiss-Prot | nuORFdb | notes.fasta"),
        (["notes.fasta", "nuORFdb"], "notes.fasta | nuORFdb | Swiss-Prot"),
    ],
)
def test_catalogues_follow_ranking(tmp_path: Path, rank: list[str], catalogues: str) -> None:
    reference = tmp_path / "reference.fasta"
    reference.write_text(">one\nVVVVVVVVVV\n")
    directory = tmp_path / "lab"
    proteins = [Protein(name, name, PEPTIDE) for name in ("notes.fasta", "nuORFdb", "Swiss-Prot")]
    build_index(directory, proteins, {"notes.fasta": "checksum"})
    predictions = tmp_path / "example.csv"
    predictions.write_text(f"{COLUMNS}\n0,0,1,0.99,{PEPTIDE}\n")
    args = ["discover", predictions, "--fasta", reference, "--index", directory]
    for name in rank:
        args.extend(["--rank", name])
    run_cli(*args, "--output", tmp_path / "report")
    assert pd.read_table(tmp_path / "report/peptides.tsv").catalogues.tolist() == [catalogues]
    assert len(pd.read_table(tmp_path / "report/matches.tsv")) == 3
    run_cli(*args, "--rank", "UniProt", "--output", tmp_path / "unknown", exit_code=2)
