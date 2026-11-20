import gzip
import hashlib
import json

import pandas as pd
import pytest

from experiments.plasma.ig_annotation import match_ncbi as matching
from experiments.plasma.ig_annotation import number_ncbi as numbering
from experiments.plasma.ig_annotation.match_ig_airr import _prepare_matcher
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence
from experiments.plasma.provenance.sequence_relation import scan_fastas


@pytest.fixture
def ncbi_matcher(monkeypatch):
    def prepare(evidence):
        matcher = _prepare_matcher(evidence)
        monkeypatch.setattr(matching.WorkerState, "matcher", matcher)

    return prepare


@pytest.fixture
def completed_numbering(tmp_path):
    def domain(sequence):
        identifier = hashlib.sha256(sequence.encode("ascii")).hexdigest()
        checked = numbering.validate_numbering(
            sequence,
            {
                "numbering": [((index + 1, ""), residue) for index, residue in enumerate(sequence)],
                "query_start": 0,
                "query_end": len(sequence),
                "chain_type": "H",
                "score": 100,
                "scheme": "imgt",
            },
        )
        row = dict(
            checked,
            sequence_id=identifier,
            domain_id=identifier,
            numbered_sequence=sequence,
            domain_class="antibody",
        )
        numbering._set_domain_status(row)
        return row

    def create(sequences):
        source = tmp_path / "previous"
        source.mkdir()
        records = [domain(sequence) for sequence in sequences]
        with gzip.open(source / "numbered_domains.jsonl.gz", "wt") as handle:
            handle.writelines(json.dumps(row) + "\n" for row in records)
        manifest = {
            "kind": "ncbi_imgt_coverage",
            "workflow": "uniprot",
            "numbering": numbering._numbering_metadata(
                {"cpu": False, "ncpu": 8, "batch_size": 256, "sequence_batch_size": 2048}
            ),
            "summary": {"matched_sequences": len(records)},
            "outputs": ["numbered_domains.jsonl.gz"],
        }
        (source / "manifest.json").write_text(json.dumps(manifest))
        return source, records, domain

    return create


def test_completed_numbering_cache_reuses_reordered_matches_and_numbers_only_new_sequences(
    tmp_path, completed_numbering, monkeypatch
):
    sequences = ("ACDEFGHIK", "ACDEFGHIKLM", "ACDEFGHIKRS")
    source, old_domains, make_domain = completed_numbering(sequences)
    directory = tmp_path / "current"
    directory.mkdir()
    peptide = sequences[0]
    current_sequences = (sequences[1], "ACDEFGHIKNP", sequences[0])
    current = [
        {
            "sequence_id": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
            "sequence": sequence,
            "matches": {peptide: [["exact", 0, len(peptide)]]},
        }
        for sequence in current_sequences
    ]
    with gzip.open(directory / "matches.jsonl.gz", "wt") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in current)
    calls = []

    def number_missing(records, numberer, classifier):
        calls.extend(row["sequence"] for row in records)
        return [make_domain(row["sequence"]) for row in records]

    monkeypatch.setattr(numbering, "_number_batch", number_missing)
    cache, receipt = numbering._load_numbering_cache(directory, source)
    summary = numbering._process(directory, {peptide}, None, None, 2, cache)
    assert calls == [current_sequences[1]]
    assert summary["sequences_reused"] == 2
    assert summary["sequences_numbered"] == 1
    assert summary["sequences_cache_unused"] == 1
    assert summary["matched_sequences"] == summary["sequences_accepted"] == 3
    with gzip.open(directory / "numbered_domains.jsonl.gz", "rt") as handle:
        domains = [json.loads(line) for line in handle]
    assert [row["sequence_id"] for row in domains] == [row["sequence_id"] for row in current]
    assert domains[0] == old_domains[1]
    assert receipt["numbering"]["cpu"] is False
    assert receipt["loaded_sequences"] == 3
    assert receipt["manifest"] == str((source / "manifest.json").resolve())
    assert str((source / "numbered_domains.jsonl.gz").resolve()) in receipt["inputs"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("anarcii_version", "incompatible"),
        ("classifier_version", "incompatible"),
        ("classifier", "other"),
        ("scheme", "kabat"),
        ("mode", "speed"),
        ("seq_type", "tcr"),
        ("scfv", False),
    ],
)
def test_completed_numbering_cache_rejects_changed_scientific_settings(tmp_path, completed_numbering, key, value):
    source, _, _ = completed_numbering(("ACDEFGHIK",))
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["numbering"][key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=key):
        numbering._load_numbering_cache(tmp_path / "current", source)


@pytest.mark.parametrize("correction", ["sequence_id", "domain_id", "numbered_sequence", "alignment"])
def test_completed_numbering_cache_rejects_invalid_domain_identity_or_reconstruction(
    tmp_path, completed_numbering, correction
):
    sequence = "ACDEFGHIK"
    source, (row,), _ = completed_numbering((sequence,))
    identifier = row["sequence_id"]
    if correction in {"sequence_id", "domain_id"}:
        row[correction] = "f" * 64
    elif correction == "numbered_sequence":
        row[correction] = "ACDEFGHIR"
    else:
        row["alignment"][0]["residue"] = "R"
    with gzip.open(source / "numbered_domains.jsonl.gz", "wt") as handle:
        handle.write(json.dumps(row) + "\n")
    if correction in {"sequence_id", "domain_id"}:
        with pytest.raises(ValueError):
            numbering._load_numbering_cache(tmp_path / "current", source)
    else:
        cache, _ = numbering._load_numbering_cache(tmp_path / "current", source)
        with pytest.raises(ValueError):
            numbering._number_with_cache(({"sequence_id": identifier, "sequence": sequence},), cache, None, None)


def test_ncbi_scan_keeps_seeded_bag_spans_and_skips_unseeded_patterns(tmp_path, ncbi_matcher):
    peptide = "ACDEFGHIK"
    evidence = {
        peptide: PeptideMappingEvidence((), ("ACDE[FGHI]K", "A[CDEFGHI]K", "[ACDEFGHIK]"), (), (), "projected_complete")
    }
    ncbi_matcher(evidence)
    reference = tmp_path / "reference.fasta"
    reference.write_text(
        ">seeded\nACDEIHGFKXXACDEIHGFK\n"
        ">seeded_alias\nACDEIHGFKXXACDEIHGFK\n"
        ">unseeded_only\nAIHGFEDCKKIHGFEDCA\n"
        ">wrong_composition\nACDEIHGFR\n"
        ">boundary_left\nACDEI\n>boundary_right\nHGFK\n"
    )
    counters = matching._scan(reference, tmp_path, workers=1, chunk_size=2)
    assert {key: value for key, value in counters.items() if key != "scan_seconds"} == {
        "reference_records": 6,
        "unique_reference_sequences": 5,
        "matched_sequences": 1,
        "matched_peptides": 1,
    }
    records = list(numbering._match_records(tmp_path / "matches.jsonl.gz", {peptide}))
    spans = {
        (record["sequence"], method, start, end)
        for record in records
        for method, start, end in record["matches"][peptide]
    }
    assert spans == {("ACDEIHGFKXXACDEIHGFK", "anchor_bag", start, end) for start, end in ((0, 9), (11, 20))}
    canonical_path = tmp_path / "canonical.tsv"
    scan_fastas(evidence, [reference], canonical_path, workers=1)
    canonical = pd.read_csv(canonical_path, sep="\t")
    assert set(canonical.accession) == {"seeded", "seeded_alias"}
    assert spans == {("ACDEIHGFKXXACDEIHGFK", row.method, row.start, row.stop) for row in canonical.itertuples()}
    with gzip.open(tmp_path / "reference_accessions.tsv.gz", "rt") as handle:
        aliases = pd.read_csv(handle, sep="\t")
    assert set(aliases.accession) == {
        "seeded",
        "seeded_alias",
        "unseeded_only",
        "wrong_composition",
        "boundary_left",
        "boundary_right",
    }


def test_ncbi_keeps_literal_il_keys_and_recorded_mass_relations(tmp_path, ncbi_matcher):
    evidence = {
        "ACDILK": PeptideMappingEvidence((), (), (), (), "projected_complete"),
        "ACDLLK": PeptideMappingEvidence((), (), (), (), "projected_complete"),
        "ACDNK": PeptideMappingEvidence(("ACDGGK",), (), (), (), "projected_complete"),
        "PEPNK": PeptideMappingEvidence((), (), (), (), "projected_complete"),
    }
    ncbi_matcher(evidence)
    sequence = "ACDLLKXACDILKXACDGGKXPEPGGK"
    reference = tmp_path / "reference.fasta"
    reference.write_text(f">target\n{sequence}\n")
    matching._scan(reference, tmp_path, workers=1, chunk_size=1)
    (record,) = numbering._match_records(tmp_path / "matches.jsonl.gz", set(evidence))
    assert record["matches"] == {
        "ACDLLK": [["exact", 0, 6], ["il_equivalent", 7, 13]],
        "ACDILK": [["exact", 7, 13], ["il_equivalent", 0, 6]],
        "ACDNK": [["mass_equivalent", 14, 20]],
    }


def test_ncbi_projected_bags_are_not_expanded_again(ncbi_matcher):
    complete = "PEPGGQACDEFGK"
    raw = "PEPNQACDEFGK"
    pattern = "PEP[GG]Q[ACDEFG]K"
    ncbi_matcher(
        {
            complete: PeptideMappingEvidence((), (pattern,), (), (), "projected_complete"),
            raw: PeptideMappingEvidence((), (pattern,), (), (), "raw"),
        }
    )
    records, count = matching._match_chunk(
        [
            ("allowed", "PEPGGQGFEDCAK", 1, ""),
            ("second_substitution", "PEPGGAGGFEDCAK", 1, ""),
        ]
    )
    assert count == 2
    by_target = {record["sequence_id"]: set(record["matches"]) for record in records}
    assert by_target == {"allowed": {complete, raw}, "second_substitution": {raw}}
