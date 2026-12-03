import csv
import gzip
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from Bio.SeqIO.FastaIO import SimpleFastaParser

from experiments.plasma.provenance import mmseqs, summarize_partial_alignments


@pytest.fixture
def alignment():
    def make(query, target, *, sequence=None, start=1, evalue=5000, identifier="q1", accession="target"):
        return {
            "query": identifier,
            "target": accession,
            "nident": str(sum(left == right and left != "-" for left, right in zip(query, target, strict=True))),
            "alnlen": str(len(query)),
            "qlen": str(len(sequence if sequence is not None else query.replace("-", ""))),
            "tlen": str(len(target.replace("-", ""))),
            "qstart": str(start),
            "qend": str(start + len(query.replace("-", "")) - 1),
            "tstart": "1",
            "tend": str(len(target.replace("-", ""))),
            "evalue": str(evalue),
            "bits": "20",
            "qaln": query,
            "taln": target,
            "theader": accession,
        }

    return make


@pytest.fixture
def native_search(tmp_path, monkeypatch, alignment):
    database = tmp_path / "prebuilt" / "target"
    database.parent.mkdir()
    for suffix, contents in [("", "sequences"), (".idx.0", "index"), ("_h", "headers")]:
        Path(str(database) + suffix).write_text(contents)
    binary = tmp_path / "mmseqs"
    query = tmp_path / "queries.fasta"
    query.write_text(">q1\nACDEFGHIKL\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        prefix = Path(command[3])
        assert prefix.read_text() == "sequences"
        assert Path(str(prefix) + ".idx.0").read_text() == "index"
        assert Path(str(prefix) + "_h").read_text() == "headers"
        with Path(command[2]).open() as handle:
            sequence = dict(SimpleFastaParser(handle))["q1"]
        rows = [
            alignment(sequence, sequence.replace("I", "L"), accession="accepted"),
            alignment(sequence, "W" + sequence[1:], accession="low_identity", evalue=0.001),
            alignment(sequence[:8], sequence[:8], sequence=sequence, accession="low_coverage", evalue=0.001),
        ]
        with Path(command[4]).open("w") as handle:
            csv.DictWriter(handle, fieldnames=mmseqs.FIELDS, delimiter="\t", lineterminator="\n").writerows(rows)

    monkeypatch.setattr(mmseqs.subprocess, "run", run)
    config = {
        "mmseqs_database": str(database),
        "mmseqs": str(binary),
        "threads": 4,
        "memory_limit": "1G",
        "scratch_dir": str(scratch),
        "mmseqs_target_scratch_dir": str(scratch),
        "mmseqs_acceptance": {
            "identity_percent_min": 95,
            "query_coverage_percent_min": 90,
            "retrieval_evalue_max": 7654,
        },
    }
    return config, query, scratch, calls


@pytest.mark.parametrize("stage_locally", [False, True])
def test_native_search_writes_only_passing_hits_from_configured_target(tmp_path, native_search, stage_locally):
    config, query, scratch, calls = native_search
    accepted = tmp_path / "accepted_hits.tsv.gz"
    config["mmseqs_target_scratch_dir"] = str(scratch) if stage_locally else None
    unrelated = scratch / "other-work"
    unrelated.mkdir()
    (unrelated / "keep").write_text("keep")
    mmseqs.search(query, accepted, config)
    assert list(scratch.iterdir()) == [unrelated]
    assert (Path(calls[0][3]).parent.parent == scratch) is stage_locally
    if not stage_locally:
        assert calls[0][3] == config["mmseqs_database"]
    assert calls[0][-2:] == ["--db-load-mode", "2"]
    assert calls[0][10:22] == [
        "-s",
        "7",
        "-e",
        "7654",
        "--min-seq-id",
        "0",
        "-c",
        "0",
        "--cov-mode",
        "0",
        "--max-seqs",
        "300",
    ]
    with gzip.open(accepted, "rt") as handle:
        assert [row["target"] for row in csv.DictReader(handle, delimiter="\t")] == ["accepted"]


@pytest.mark.parametrize("failure", ["copy", "search"])
def test_failed_target_staging_or_search_preserves_task_files(tmp_path, native_search, monkeypatch, failure):
    config, query, scratch, _calls = native_search

    def fail_copy(source, destination):
        Path(destination).write_text("incomplete copy")
        raise OSError("copy failed")

    def fail_search(command, **kwargs):
        kwargs["stdout"].write("search failed\n")
        raise subprocess.CalledProcessError(1, command)

    if failure == "copy":
        monkeypatch.setattr(mmseqs.shutil, "copyfile", fail_copy)
    else:
        monkeypatch.setattr(mmseqs.subprocess, "run", fail_search)
    accepted = tmp_path / "accepted_hits.tsv.gz"
    with pytest.raises((OSError, subprocess.CalledProcessError)):
        mmseqs.search(query, accepted, config)
    directories = list(scratch.glob("plasma-mmseqs-target-*"))
    assert len(directories) == 1
    assert (directories[0] / "target").is_file()
    assert Path(config["mmseqs_database"]).read_text() == "sequences"
    if failure == "search":
        assert (tmp_path / "mmseqs.log").read_text() == "search failed\n"
    assert not accepted.exists()


def test_target_staging_checks_capacity_before_copying(native_search, monkeypatch):
    config, _query, scratch, _calls = native_search
    monkeypatch.setattr(mmseqs.shutil, "disk_usage", lambda _path: SimpleNamespace(free=1))
    with pytest.raises(OSError, match="scratch bytes"), mmseqs._stage_target(Path(config["mmseqs_database"]), scratch):
        pytest.fail("An undersized disk must not receive the target")
    assert not list(scratch.iterdir())


@pytest.mark.parametrize(
    ("sequence", "query", "target", "start", "expected_identity", "expected_coverage", "accepted"),
    [
        ("I" * 20, "I" * 20, "L" * 19 + "A", 1, 0.95, 1.0, True),
        ("I" * 20, "I" * 20, "L" * 18 + "AA", 1, 0.9, 1.0, False),
        ("I" * 20, "I" * 18, "L" * 18, 2, 1.0, 0.9, True),
        ("I" * 20, "I" * 17, "L" * 17, 2, 1.0, 0.85, False),
        ("I" * 20, "I" * 20, "L" * 19 + "-", 1, 0.95, 1.0, False),
        ("I" * 20, "I" * 20 + "-", "L" * 21, 1, 20 / 21, 1.0, False),
    ],
)
def test_acceptance_uses_il_alignment_columns_complete_length_and_no_extra_evalue_gate(
    alignment, sequence, query, target, start, expected_identity, expected_coverage, accepted
):
    row = alignment(query, target, sequence=sequence, start=start)
    identity, coverage, keep = mmseqs._accept(row, 95, 90)
    assert identity == expected_identity
    assert coverage == expected_coverage
    assert keep is accepted


def test_configured_cutoffs_change_partial_alignment_acceptance(alignment):
    row = alignment("I" * 18, "L" * 17 + "A", sequence="I" * 20)
    assert mmseqs._accept(row, 94, 90)[2]
    assert not mmseqs._accept(row, 95, 90)[2]
    assert not mmseqs._accept(row, 94, 91)[2]


def test_longest_ncbi_alignment_counts_each_peptide_once(tmp_path, alignment):
    (tmp_path / "queries").mkdir()
    (tmp_path / "queries/query_map.tsv").write_text("query_id\tpeptide\nq1\tA\nq1\tB\nq2\tA\nq3\tC\n")
    (tmp_path / "memberships.tsv").write_text(
        "peptide\tprovenance\nA\tncbi_partial_other\nB\tncbi_partial_other\nC\tuniref90\n"
    )
    rows = [
        alignment("BCDEF", "BCDEF", sequence="ABCDEF", start=2, identifier="q1", accession="ncbi|one"),
        alignment("ABCDEF", "ABCDEF", identifier="q2", accession="ncbi|two"),
        alignment("BCDEF", "BCDEF", sequence="ABCDEF", start=2, identifier="q3", accession="uniref90|three"),
    ]
    hits = tmp_path / "accepted.tsv"
    output = tmp_path / "counts.tsv"
    pd.DataFrame(rows).to_csv(hits, sep="\t", index=False)
    summarize_partial_alignments.summarize(tmp_path, hits, output)
    counts = pd.read_csv(output, sep="\t").set_index("provenance")
    assert counts.loc["ncbi_partial_other"].to_dict() == {"peptides": 2, "one_terminal_residue_missing": 1}
    assert counts.loc["uniref90"].to_dict() == {"peptides": 1, "one_terminal_residue_missing": 0}
