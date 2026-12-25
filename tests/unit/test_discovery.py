"""Small, offline checks for the installed discovery workflow."""

import gzip
import hashlib
import json
import shlex
import stat
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from typer import unstyle
from typer.testing import CliRunner

from alphanovo.cli.discover import MODEL_REVISION, app
from alphanovo.cli.extend_fasta import filter_novel_peptides
from alphanovo.discovery import database, index
from alphanovo.discovery.index import Protein, build_index, search_index
from alphanovo.utils.fasta_mapping import load_reference_fasta
from alphanovo.utils.reference_matching import FilterOptions

PEPTIDE = "ACDEFGHIKM"
COLUMNS = "spec_idx,beam_rank,uncalibrated_score,calibrated_score,peptide_prediction_detokenized_unmodified"


def run_cli(*args: str | Path, exit_code: int = 0) -> str:
    result = CliRunner().invoke(app, list(map(str, args)), catch_exceptions=False)
    assert result.exit_code == exit_code, result.output
    return unstyle(result.output)


def rerun_args(*args: str | Path) -> list[str]:
    message = run_cli("discover", *args, exit_code=2)
    (command,) = (line for line in message.splitlines() if line.startswith("alphanovo discover "))
    return shlex.split(command)[1:]


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    path = tmp_path / "proteome.fasta"
    path.write_text(f">sp|P001|TEST Example GN=TEST\n{PEPTIDE}\n")
    return path


@pytest.fixture
def predictions(tmp_path: Path) -> Path:
    path = tmp_path / "predictions.csv"
    path.write_text(f"{COLUMNS}\n1,0,1,0.99,{PEPTIDE}\n")
    return path


@pytest.fixture
def human_collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: Path) -> Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(database, "_release", lambda: "2026_04")

    def download(_session: database.requests.Session, url: str, path: Path) -> Path:
        if url == f"{database.UNIPROT}/{database.HUMAN_FASTA}":
            path.write_bytes(gzip.compress(reference.read_bytes(), mtime=0))
        elif url.endswith("humsavar.txt"):
            path.write_text("OTHER Q002 VAR_01 p.Val1Thr LB/B rs1 -\n")
        else:
            path.write_bytes(gzip.compress(b">sp|Q002|OTHER\nVVVVVVVVVV\n"))
        return path

    monkeypatch.setattr(database, "_download", download)
    return database.install(database.Collection.DEFAULT)


def test_human_predictions_reuse_the_installed_primary_proteome(
    human_collection: Path, predictions: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(database, "_download", Mock(side_effect=AssertionError))
    monkeypatch.setattr("alphanovo.cli.discover.hf_hub_download", Mock(side_effect=AssertionError))
    output = tmp_path / "report"
    args = [predictions, "--human", "--output", output]
    run_cli("discover", *args)
    assert pd.read_table(output / "peptides.tsv").status.item() == "in_reference"
    metadata = json.loads((output / "indexes.json").read_text())
    assert metadata["reference_sha256"] == {
        str(database.human_fasta().relative_to(database.cache_root())): index.read_manifest(human_collection)[
            "sources"
        ]["Human"]
    }
    assert str(tmp_path) not in (output / "reference_matches.tsv").read_text()
    assert "checkpoint_sha256" not in metadata
    retry = rerun_args(*args)
    assert "--human" in retry
    run_cli(*retry)


def test_older_index_only_accepts_the_matching_fasta(human_collection: Path, reference: Path) -> None:
    path = database.human_fasta()
    path.unlink()
    assert database.human_fasta() == path
    path.unlink()
    reference.write_text(">changed\nTTTTTTTTTT\n")
    with pytest.raises(ValueError, match="alphanovo db update"):
        database.human_fasta()
    assert not path.exists()


@pytest.mark.parametrize("local", [True, False])
def test_human_raw_loads_weights_once_for_all_inputs(
    human_collection: Path, tmp_path: Path, predictions: Path, monkeypatch: pytest.MonkeyPatch, *, local: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / ".." / tmp_path.name))
    weights = tmp_path / ("checkpoints/alphanovo.ckpt" if local else "hub/weights.ckpt")
    weights.parent.mkdir()
    weights.touch()
    download = Mock(return_value=str(weights))
    monkeypatch.setattr("alphanovo.cli.discover.hf_hub_download", download)
    inputs = [Path("one.raw"), Path("two.mzML")]
    for path in inputs:
        path.touch()

    def predict(command: list[str], *, check: bool) -> None:
        options = dict(item.split("=", 1) for item in command if "=" in item)
        assert json.loads(options["inference.model.checkpoint"]) == str(weights)
        out = Path(json.loads(options["inference.output_path"]))
        out.mkdir()
        (out / f"{out.name}_predictions.csv").write_bytes(predictions.read_bytes())

    monkeypatch.setattr(subprocess, "run", predict)
    run_cli("discover", *inputs, "--human")
    assert pd.read_table("discovery/peptides.tsv").spectra.item() == 2
    metadata = json.loads(Path("discovery/indexes.json").read_text())
    assert metadata["checkpoint_sha256"] == database.checksum(weights)
    assert list(metadata["indexes"]) == [f"default/{human_collection.name}"]
    assert str(tmp_path) not in Path("discovery/indexes.json").read_text()
    if local:
        download.assert_not_called()
    else:
        download.assert_called_once_with("MannLabs/alphanovo", "alphanovo.ckpt", revision=MODEL_REVISION)


def test_explicit_reference_and_checkpoint_errors_precede_downloads(
    predictions: Path, reference: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(database, "_release", Mock(side_effect=AssertionError))
    monkeypatch.setattr("alphanovo.cli.discover.hf_hub_download", Mock(side_effect=AssertionError))
    assert "--human" in run_cli("discover", predictions, exit_code=2)
    assert "--fasta" in run_cli("discover", predictions, "--human", "--fasta", reference, exit_code=2)
    raw = tmp_path / "input.raw"
    raw.touch()
    error = run_cli("discover", raw, "--human", "--checkpoint", tmp_path / "missing.ckpt", exit_code=2)
    assert "--checkpoint" in error


@pytest.fixture
def variant_index(tmp_path: Path) -> Path:
    parent = Protein("Swiss-Prot", "sp|Q6UWP7|LCLT1_HUMAN OS=Homo sapiens GN=LCLAT1", "A" * 287 + "YPIDTLPTSK")
    annotations = tmp_path / "humsavar.txt"
    annotations.write_text(
        "LCLAT1 Q6UWP7 VAR_032830 p.Ile290Val LB/B rs12471868 -\nLCLAT1 Q6UWP7 VAR_02 p.Lys297Arg LB/B - -\n"
    )
    directory = tmp_path / "variants"
    build_index(directory, database._with_variants(iter([parent]), annotations), {})
    return directory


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
    queries = ["A" * 9, "A" * 10, *(PEPTIDE[:n] for n in range(6, 11)), PEPTIDE + "VV", "ABCDEKQRST"]
    expected = [
        (query, protein, start + 1)
        for query in queries
        for protein in proteins
        for start in range(len(protein.sequence))
        if protein.sequence.replace("L", "I").startswith(query, start)
    ]
    assert sorted(search_index(directory, [*queries, PEPTIDE.replace("I", "L")])) == sorted(expected)
    with pytest.raises(ValueError, match="at least 6 residues"):
        list(search_index(directory, [PEPTIDE, "ABCDE"]))
    assert len(list(directory.glob("*/seeds.npy"))) > 1
    assert stat.S_IMODE(directory.stat().st_mode) == stat.S_IMODE((directory / "0").stat().st_mode)
    with pytest.raises(FileExistsError):
        build_index(directory, [], {})


@pytest.mark.parametrize("length", range(6, 11))
def test_short_peptides_at_every_alignment_and_end_of_shard(tmp_path: Path, length: int) -> None:
    query = PEPTIDE[:length]
    for padding in range(index.STRIDE):
        protein = Protein("lab", "tail", "Q" * padding + query.replace("I", "L"))
        directory = tmp_path / str(padding)
        build_index(directory, [protein], {})
        assert list(search_index(directory, [query])) == [(query, protein, padding + 1)]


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


def test_reference_assignments_preserve_every_protein_and_fasta(tmp_path: Path, reference: Path) -> None:
    other = tmp_path / "other.fasta.gz"
    with gzip.open(other, "wt") as stream:
        stream.write(
            f">sp|P001|TEST Second description GN=TEST\n{PEPTIDE}\n"
            ">tr|A002-2|OTHER GN=SECOND\nACDEFGHLKM\n"
            f">lab_id Unlabelled\n{PEPTIDE * 2}\n"
        )
    predictions = tmp_path / "example.csv"
    predictions.write_text(f"{COLUMNS}\n1,0,1,0.99,{PEPTIDE}\n2,0,1,0.99,ACDEFGHLKM\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--fasta", other, "--output", output)
    matches = pd.read_table(output / "reference_matches.tsv", keep_default_na=False)
    assert matches.peptide.tolist() == [PEPTIDE] * 4
    assert set(zip(matches.fasta, matches.accession, matches.gene, strict=True)) == {
        (str(reference), "P001", "TEST"),
        (str(other), "P001", "TEST"),
        (str(other), "A002-2", "SECOND"),
        (str(other), "lab_id", ""),
    }


@pytest.mark.parametrize("same_file", [True, False])
def test_conflicting_reference_ids_fail_before_creating_a_report(
    tmp_path: Path, reference: Path, predictions: Path, *, same_file: bool
) -> None:
    other = reference if same_file else tmp_path / "other.fasta"
    with other.open("a") as stream:
        stream.write(">sp|P001|TEST Incompatible entry\nVVVVVVVVVV\n")
    fastas = ["--fasta", reference] if same_file else ["--fasta", reference, "--fasta", other]
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="Conflicting sequences for protein ID"):
        run_cli("discover", predictions, *fastas, "--output", output)
    assert not output.exists()


def test_variant_rows_link_to_the_reference_peptide(tmp_path: Path, reference: Path, variant_index: Path) -> None:
    predictions = tmp_path / "example.csv"
    predictions.write_text(f"{COLUMNS}\n1,0,1,0.99,YPVDTIPTSK\n2,0,1,0.99,YPIDTLPTSK\n3,0,1,0.99,YPIDTLPTSR\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--index", variant_index, "--output", output)
    matches = pd.read_table(output / "matches.tsv", keep_default_na=False, index_col="peptide")
    peptides = pd.read_table(output / "peptides.tsv", index_col="peptide")
    hit = matches.loc["YPVDTIPTSK"]
    assert (hit.accession, hit.gene, hit.start) == ("Q6UWP7", "LCLAT1", 288)
    assert (hit.variant_id, hit.protein_change, hit.rsid) == ("VAR_032830", "p.Ile290Val", "rs12471868")
    assert hit.header == "VAR_032830 p.Ile290Val rs12471868 sp|Q6UWP7|LCLT1_HUMAN OS=Homo sapiens GN=LCLAT1"
    assert int(hit.variant_site) == 290
    assert hit.matched_sequence == "YPVDTLPTSK"
    assert hit.reference_peptide == peptides.loc[hit.reference_key, "best_sequence"] == "YPIDTLPTSK"
    assert matches.loc["YPIDTIPTSR", "reference_peptide"] == "YPIDTLPTSK"
    assert matches.loc["YPIDTIPTSR", "rsid"] == ""
    assert matches.loc[hit.reference_key, "collection"] == "Swiss-Prot"
    assert matches.loc[hit.reference_key, "variant_id"] == ""
    assert matches.loc[hit.reference_key, "reference_key"] == ""
    assert pd.read_table(output / "reference_matches.tsv").empty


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
        PEPTIDE: "found_elsewhere",
        "V" * 10: "in_reference",
        "AAAA": "too_short",
        "Q" * 10: "unexplained",
    }
    assert report.loc[PEPTIDE, ["spectra", "sources", "in_search"]].tolist() == [2, 2, True]
    assert pd.read_table(output / "sources.tsv").exclusive.tolist() == [0, 0]
    matches = pd.read_table(output / "matches.tsv")
    assert matches.accession.tolist() == ["a", "b", "c"]
    assert matches.matched_sequence.tolist() == [PEPTIDE] * 3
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


def test_retry_after_default_index_download_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, predictions: Path, reference: Path, variant_index: Path
) -> None:
    with predictions.open("a") as stream:
        stream.write("2,0,1,0.99,YPVDTLPTSK\n")
    install = Mock(side_effect=[ConnectionError("download interrupted"), variant_index])
    monkeypatch.setattr("alphanovo.cli.discover.install", install)
    output = tmp_path / "report"
    args = ["discover", predictions, "--fasta", reference, "--output", output]

    with pytest.raises(ConnectionError, match="download interrupted"):
        run_cli(*args)
    run_cli(*args)

    assert pd.read_table(output / "reference_matches.tsv").peptide.tolist() == [PEPTIDE]
    assert pd.read_table(output / "matches.tsv").matched_sequence.tolist() == ["YPVDTLPTSK"]


def test_only_reference_and_short_hits_skip_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reference: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    output = tmp_path / "report"
    inputs = [tmp_path / name / "predictions.csv" for name in ("run1", "run2")]
    for path in inputs:
        path.parent.mkdir()
        path.write_text(f"{COLUMNS}\n0,0,1.0,0.99,{PEPTIDE}\n1,0,1.0,0.99,ACDEF\n")
    run_cli("discover", *inputs, "--fasta", reference, "--output", output)
    assert not database.cache_root().exists()
    peptides = pd.read_table(output / "peptides.tsv")
    assert peptides.spectra.tolist() == [2, 2]
    assert peptides.n_acquisitions.tolist() == [2, 2]
    assert set(pd.read_table(output / "spectra.tsv").source_file) == set(map(str, inputs))
    assert pd.read_table(output / "sources.tsv").empty


@pytest.mark.parametrize(
    ("filename", "column", "sep"),
    [
        ("msms.txt", "Sequence", "\t"),
        ("evidence.TXT.GZ", "Sequence", "\t"),
        ("accepted.tsv", "Sequence", "\t"),
        ("search.csv.gz", "sequence", ","),
        ("peptides.csv", "Sequence", ","),
    ],
)
def test_search_uses_the_unmodified_sequence(
    tmp_path: Path, predictions: Path, reference: Path, filename: str, column: str, sep: str
) -> None:
    search = tmp_path / filename
    pd.DataFrame({"Modified sequence": ["_ACDEFGHLKM_"], column: ["ACDEFGHLKM"]}).to_csv(search, sep=sep, index=False)
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--search", search, "--output", output)
    assert pd.read_table(output / "peptides.tsv").in_search.item()


def test_maxquant_excludes_reverse_hits_and_keeps_contaminants(
    tmp_path: Path, predictions: Path, reference: Path, human_collection: Path
) -> None:
    predictions.write_text(f"{COLUMNS}\n1,0,1,0.99,{PEPTIDE}\n2,0,1,0.99,VVVVVVVVV\n")
    search = tmp_path / "peptides.txt"
    search.write_text(f"Sequence\tReverse\tPotential contaminant\n{PEPTIDE}\t+\t\nVVVVVVVVV\t\t+\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--search", search, "--output", output)
    assert pd.read_table(output / "peptides.tsv").set_index("peptide").in_search.to_dict() == {
        PEPTIDE: False,
        "VVVVVVVVV": True,
    }
    assert str(tmp_path) not in (output / "matches.tsv").read_text()


@pytest.mark.parametrize("header", ["Modified sequence", "sequence\tSequence", "Reverse"])
def test_search_requires_an_unambiguous_sequence_column(
    tmp_path: Path, predictions: Path, reference: Path, header: str
) -> None:
    search = tmp_path / "search.txt"
    search.write_text(f"{header}\n")
    output = tmp_path / "report"
    error = run_cli("discover", predictions, "--fasta", reference, "--search", search, "--output", output, exit_code=2)
    assert "--search" in error
    assert "Sequence" in error
    assert not output.exists()


def test_compressed_predictions_and_copyable_rerun(tmp_path: Path, predictions: Path, reference: Path) -> None:
    compressed = tmp_path / "sample's second run.CSV.GZ"
    with gzip.open(compressed, "wb") as stream:
        stream.write(predictions.read_bytes())
    output = tmp_path / "first report"
    args = [predictions, compressed, "--fasta", reference, "--output", output]
    run_cli("discover", *args)
    report = pd.read_table(output / "peptides.tsv")
    assert report.n_acquisitions.item() == 2
    retry = rerun_args(*args)
    run_cli(*retry)
    destination = Path(retry[retry.index("--output") + 1])
    assert (destination / "spectra.tsv").read_bytes() == (output / "spectra.tsv").read_bytes()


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
    retry = rerun_args(*args[1:])
    assert "--checkpoint" not in retry
    assert str(output / "sample/sample_predictions.csv") in retry
    run_cli(*retry)
    assert pd.read_table(output / "peptides.tsv").status.tolist() == ["found_elsewhere"]


def test_partial_rerun_reuses_only_requested_files_and_preserves_options(
    tmp_path: Path, reference: Path, predictions: Path
) -> None:
    first, second = tmp_path / "first.raw", tmp_path / "second.raw"
    checkpoint = tmp_path / "my model.ckpt"
    search = tmp_path / "my search.txt"
    for path in (first, second, checkpoint, search):
        path.touch()
    output = tmp_path / "report"
    (tmp_path / "report-rerun").mkdir()
    saved = output / "first/first_predictions.csv.gz"
    saved.parent.mkdir(parents=True)
    with gzip.open(saved, "wb") as stream:
        stream.write(predictions.read_bytes())
    unrelated = output / "unrelated_predictions.csv"
    unrelated.write_bytes(predictions.read_bytes())
    other = tmp_path / "other.fasta"
    other.write_text(">other\nACDEFGHIKM\n")
    retry = rerun_args(
        first,
        predictions,
        second,
        "--output",
        output,
        "--checkpoint",
        checkpoint,
        "--search",
        search,
        "--fasta",
        reference,
        "--fasta",
        other,
        "--index",
        "default",
        "--index",
        "custom index",
        "--predicted-error",
        "0.02",
    )
    assert retry[1:4] == list(map(str, (saved, predictions, second)))
    assert str(unrelated) not in retry
    assert retry[retry.index("--checkpoint") + 1] == str(checkpoint)
    assert retry[retry.index("--search") + 1] == str(search)
    assert retry[retry.index("--predicted-error") + 1] == "0.02"
    assert [retry[i + 1] for i, flag in enumerate(retry) if flag == "--fasta"] == [str(reference), str(other)]
    assert [retry[i + 1] for i, flag in enumerate(retry) if flag == "--index"] == ["default", "custom index"]
    assert not Path(retry[retry.index("--output") + 1]).exists()
    assert unrelated.read_bytes() == predictions.read_bytes()


def test_occupied_directory_without_matching_predictions(tmp_path: Path, reference: Path) -> None:
    acquisition = tmp_path / "sample.raw"
    acquisition.touch()
    output = tmp_path / "report"
    output.mkdir()
    existing = output / "other_predictions.csv"
    existing.write_text("unrelated\n")
    error = run_cli("discover", acquisition, "--fasta", reference, "--output", output, exit_code=2)
    assert "empty output directory" in error
    assert "alphanovo discover " not in error
    assert existing.read_text() == "unrelated\n"


def test_best_spectrum_and_precursors_in_a_merged_export(tmp_path: Path, reference: Path) -> None:
    table = tmp_path / "merged.csv"
    table.write_text(
        f"source_file,{COLUMNS},prec_mz,prec_charge\n"
        f"one,1,0,1.0,0.97,{PEPTIDE},500.25,2\n"
        f"one,2,0,1.0,0.98,{PEPTIDE},500.26,2\n"
        "two,1,0,1.0,0.99,ACDEFGHLKM,334.15,3\n"
        f"two,3,0,1.0,0.99,{PEPTIDE},500.27,2\n"
    )
    output = tmp_path / "report"
    run_cli("discover", table, "--fasta", reference, "--output", output)
    summary = pd.read_table(output / "peptides.tsv").squeeze(axis=0)
    assert (summary.peptide, summary.spectra, summary.n_acquisitions) == (PEPTIDE, 4, 2)
    assert (summary.best_sequence, summary.best_score) == ("ACDEFGHLKM", 0.99)
    assert (summary.best_source_file, summary.best_spec_idx) == ("two", 1)
    spectra = pd.read_table(output / "spectra.tsv", index_col=["source_file", "spec_idx"])
    best = spectra.loc[(summary.best_source_file, summary.best_spec_idx)]
    assert (best.prec_mz, best.prec_charge) == (334.15, 3)


def test_overlapping_exports_cannot_double_count_a_spectrum(tmp_path: Path, reference: Path) -> None:
    plain = tmp_path / "run.csv"
    compressed = tmp_path / "run.csv.gz"
    plain.write_text(f"source_file,{COLUMNS}\none.raw,22,0,1.0,0.99,{PEPTIDE}\n")
    with gzip.open(compressed, "wb") as stream:
        stream.write(plain.read_bytes())
    with pytest.raises(ValueError, match=r"Overlapping predictions for one\.raw scan 22"):
        run_cli("discover", plain, compressed, "--fasta", reference, "--output", tmp_path / "report")


def test_mixed_exports_keep_acquisition_labels_and_optional_measurements(tmp_path: Path, reference: Path) -> None:
    legacy = tmp_path / "legacy.csv"
    legacy.write_text(f"raw_name,{COLUMNS}\n001,7,0,1.0,0.96,{PEPTIDE}\n1,7,0,1.0,0.97,{PEPTIDE}\n")
    current = tmp_path / "current.csv"
    current.write_text(f"source_file,{COLUMNS},prec_mz,prec_charge\n001,8,0,1.0,0.99,{PEPTIDE},500.25,2\n")
    output = tmp_path / "report"
    run_cli("discover", legacy, current, "--fasta", reference, "--output", output)
    spectra = pd.read_table(output / "spectra.tsv", dtype={"source_file": str})
    assert spectra.source_file.tolist() == ["001", "1", "001"]
    assert spectra.prec_mz.isna().tolist() == [True, True, False]
    assert spectra.prec_charge.isna().tolist() == [True, True, False]
    assert pd.read_table(output / "peptides.tsv").n_acquisitions.item() == 2


@pytest.fixture
def alternative_reference(tmp_path: Path) -> Path:
    path = tmp_path / "muscle.fasta"
    path.write_text(
        ">sp|P02511|CRYAB_HUMAN GN=CRYAB\nQDEHGFISR\n"
        ">myosin GN=MYH7\nENGELSR\n"
        ">double\nVANNSTFK\n"
        ">oxidation\nVANMSTFK\n"
        ">swap\nQGNVPEPTK\n"
        ">amine\nAAPTIDER\n"
        ">bag\nWQMFYHPTIDEK\n"
    )
    return path


def test_reference_alternatives_agree_with_extend_fasta(tmp_path: Path, alternative_reference: Path) -> None:
    predictions = tmp_path / "predictions.csv"
    rows = [
        ("EDEHGFISR", "EDEHGFISR", ""),
        ("EDEHGFISR", "[Glu->pyro-Glu@E^Any_N-term]DEHGFISR", ""),
        ("EDGELSR", "EDGELSR", ""),
        ("VADDSTFK", "VADDSTFK", ""),
        ("VANMSTYK", "VAN[Oxidation@M]STYK", ""),
        ("QGGGVPEPTK", "QGGGVPEPTK", ""),
        ("GAAPTIDER", "GAAPTIDER", ""),
        ("WQHYFMPTIDEK", "WQHYFMPTIDEK", "WQ[HYFM]PTIDEK"),
        ("ENGELSR", "ENGELSR", ""),
        ("PATTAYLHTEPESGK", "PATTAYLHTEPESGK", ""),
    ]
    predictions.write_text(
        f"{COLUMNS},peptide_prediction_detokenized,sequence_with_bags\n"
        + "".join(f"{i},0,1,0.99,{seq},{modified},{bag}\n" for i, (seq, modified, bag) in enumerate(rows))
    )
    index_path = tmp_path / "extra"
    build_index(index_path, [Protein("Isoforms", seq, seq) for seq in dict.fromkeys(r[0] for r in rows)], {})
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", alternative_reference, "--index", index_path, "--output", output)
    extension = filter_novel_peptides([predictions], load_reference_fasta([alternative_reference]), FilterOptions())
    report = pd.read_table(output / "peptides.tsv", index_col="peptide")
    assert set(report[report.status == "found_elsewhere"].index) == set(extension.novel_peptides) == {"PATTAYIHTEPESGK"}
    assert report.loc["ENGEISR", "status"] == "in_reference"
    assert report.loc["EDEHGFISR", "spectra"] == 2
    assert report.loc[report.status == "reference_alternative", "sources"].tolist() == [0] * 7
    alternatives = pd.read_table(output / "reference_alternatives.tsv", keep_default_na=False, dtype={"mod_sites": str})
    assert set(alternatives[alternatives.gene == "CRYAB"].mods) == {"Deamidated@Q", "Gln->pyro-Glu@Q^Any_N-term"}
    assert set(alternatives.loc[alternatives.gene == "MYH7", "reference_peptide"]) == {"ENGELSR"}
    assert alternatives.loc[alternatives.peptide == "VADDSTFK", "mod_sites"].item() == "3;4"
    assert alternatives.loc[alternatives.peptide == "VANMSTYK", "mods"].item() == "Oxidation@M;Oxidation@F"
    assert alternatives.loc[alternatives.peptide == "VANMSTYK", "mod_sites"].item() == "4;7"
    assert alternatives.loc[alternatives.peptide == "GAAPTIDER", "mods"].item() == "Carbamidomethyl@Any_N-term"
    assert alternatives.loc[alternatives.peptide == "WQHYFMPTIDEK", "reference_peptide"].item() == "WQMFYHPTIDEK"
    assert pd.read_table(output / "matches.tsv").matched_sequence.tolist() == ["PATTAYLHTEPESGK"]
    assert pd.read_table(output / "sources.tsv").peptides.tolist() == [1]
    assert (output / "candidates.fasta").read_text().splitlines()[1:] == ["PATTAYLHTEPESGK"]
    assert len(pd.read_table(output / "spectra.tsv")) == len(rows)


def test_reference_readings_work_without_modification_columns_or_index(
    tmp_path: Path, alternative_reference: Path
) -> None:
    predictions = tmp_path / "legacy.csv"
    predictions.write_text(f"{COLUMNS}\n1,0,1,0.99,EDGELSR\n2,0,1,0.99,VANMSTYK\n")
    second = tmp_path / "second.fasta"
    second.write_text(">myosin GN=MYH7\nENGELSR\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", alternative_reference, "--fasta", second, "--output", output)
    alternatives = pd.read_table(output / "reference_alternatives.tsv")
    assert set(alternatives[alternatives.gene == "MYH7"].fasta) == {str(second), str(alternative_reference)}
    assert set(alternatives.mods) == {"Deamidated@N", "Oxidation@F"}
    assert json.loads((output / "indexes.json").read_text())["indexes"] == {}
    assert pd.read_table(output / "matches.tsv").empty


def test_search_overlap_refers_to_the_prediction(tmp_path: Path, alternative_reference: Path) -> None:
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(f"{COLUMNS}\n1,0,1,0.99,EDEHGFISR\n2,0,1,0.99,QDEHGFISR\n")
    search = tmp_path / "peptides.txt"
    search.write_text("Sequence\nQDEHGFISR\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", alternative_reference, "--search", search, "--output", output)
    report = pd.read_table(output / "peptides.tsv", index_col="peptide")
    assert report.loc["EDEHGFISR", "status"] == "reference_alternative"
    assert report.in_search.to_dict() == {"EDEHGFISR": False, "QDEHGFISR": True}


def test_mixed_exports_keep_all_spectra_but_only_compatible_forms(tmp_path: Path, alternative_reference: Path) -> None:
    current = tmp_path / "current.csv"
    legacy = tmp_path / "legacy.csv"
    current.write_text(
        f"{COLUMNS},peptide_prediction_detokenized,sequence_with_bags\n"
        "1,0,1,0.99,VANMSTYK,VANMST[Phospho@Y]K,VANMSTYK\n"
    )
    legacy.write_text(f"{COLUMNS}\n1,0,1,0.98,VANMSTYK\n")
    output = tmp_path / "report"
    run_cli("discover", current, legacy, "--fasta", alternative_reference, "--output", output)
    report = pd.read_table(output / "peptides.tsv")
    assert report.status.item() == "reference_alternative"
    assert report.spectra.item() == 2
    alternatives = pd.read_table(output / "reference_alternatives.tsv")
    assert alternatives.peptide_prediction_detokenized.tolist() == ["VANMSTYK"]
    assert alternatives.mods.item() == "Oxidation@F"


def test_incompatible_bag_does_not_hide_a_reference_modification(tmp_path: Path) -> None:
    """The first residue of a pyroglutamate prediction cannot swap with the second."""
    reference = tmp_path / "muscle.fasta"
    reference.write_text(">reordered\nRQLEEEVK\n>KIF13A\nELREEVEK\n")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        f"{COLUMNS},peptide_prediction_detokenized,sequence_with_bags\n"
        "1,0,1,0.99,QRLEEEVK,[Gln->pyro-Glu@Q^Any_N-term]RLEEEVK,[QR]LEEEVK\n"
    )
    index_path = tmp_path / "extra"
    build_index(index_path, [Protein("Isoforms", "isoform", "QRLEEEVK")], {})
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--index", index_path, "--output", output)
    alternatives = pd.read_table(output / "reference_alternatives.tsv")
    assert alternatives.reference_peptide.tolist() == ["ELREEVEK"]
    assert alternatives.mods.item() == "Glu->pyro-Glu@E^Any_N-term"
    assert pd.read_table(output / "matches.tsv").empty
    result = filter_novel_peptides([predictions], load_reference_fasta([reference]), FilterOptions())
    assert result.novel_peptides == []
    assert result.reference_forms.sequence.tolist() == ["ELREEVEK"]


def test_modified_residue_cannot_be_rewritten_as_another_modification(
    tmp_path: Path, alternative_reference: Path
) -> None:
    predictions = tmp_path / "modified.csv"
    predictions.write_text(f"{COLUMNS},peptide_prediction_detokenized\n1,0,1,0.99,VANMSTYK,VANMST[Phospho@Y]K\n")
    index_path = tmp_path / "extra"
    build_index(index_path, [Protein("Isoforms", "phospho", "VANMSTYK")], {})
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", alternative_reference, "--index", index_path, "--output", output)
    assert pd.read_table(output / "peptides.tsv").status.item() == "found_elsewhere"
    assert pd.read_table(output / "reference_alternatives.tsv").empty


def test_unsearchable_bags_do_not_count_as_candidate_sources(tmp_path: Path, reference: Path) -> None:
    predictions = tmp_path / "ambiguous.csv"
    predictions.write_text(f"{COLUMNS},sequence_with_bags\n1,0,1,0.99,PEPTIDE,PE[IPT]DE\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--output", output)
    assert pd.read_table(output / "peptides.tsv").status.item() == "unresolved_bags"
    assert pd.read_table(output / "sources.tsv").empty
    assert pd.read_table(output / "reference_alternatives.tsv").empty


def test_empty_selection_writes_joinable_headers(tmp_path: Path, reference: Path) -> None:
    predictions = tmp_path / "example.csv"
    predictions.write_text(f"{COLUMNS}\n1,0,1,0.1,{PEPTIDE}\n")
    output = tmp_path / "report"
    run_cli("discover", predictions, "--fasta", reference, "--output", output)
    for name in ("peptides", "spectra", "matches", "reference_matches", "reference_alternatives"):
        table = pd.read_table(output / f"{name}.tsv")
        assert table.empty
        assert "peptide" in table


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
    proteins = [
        Protein("notes.fasta", "notes", PEPTIDE),
        Protein("nuORFdb", "ENST1_1_1:1-30:+|GN=GENE lincRNA|nuORFdb_human_v1.1", PEPTIDE),
        Protein("Swiss-Prot", "sp|P001|TEST", PEPTIDE),
    ]
    build_index(directory, proteins, {"notes.fasta": "checksum"})
    predictions = tmp_path / "example.csv"
    predictions.write_text(f"{COLUMNS}\n0,0,1,0.99,{PEPTIDE}\n")
    args = ["discover", predictions, "--fasta", reference, "--index", directory]
    for name in rank:
        args.extend(["--rank", name])
    output = tmp_path / "report"
    run_cli(*args, "--output", output)
    assert pd.read_table(output / "peptides.tsv").catalogues.tolist() == [catalogues]
    matches = pd.read_table(output / "matches.tsv")
    assert len(matches) == 3
    assert matches.loc[matches.collection == "nuORFdb", "gene"].item() == "GENE"
    retry = rerun_args(*args[1:], "--output", output)
    run_cli(*retry)
    rerun = Path(retry[retry.index("--output") + 1])
    assert (rerun / "peptides.tsv").read_bytes() == (output / "peptides.tsv").read_bytes()
    assert (rerun / "indexes.json").read_bytes() == (output / "indexes.json").read_bytes()
    run_cli(*args, "--rank", "UniProt", "--output", tmp_path / "unknown", exit_code=2)
