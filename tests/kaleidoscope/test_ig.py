import os
from collections import Counter
from pathlib import Path

import pytest

import kaleidoscope.ig as ig_module
from kaleidoscope.deliverables import add_mapping_ids
from kaleidoscope.ig import (
    AirrRecord,
    airr_null_realizations,
    airr_null_sequences,
    airr_peptide_presence,
    build_airr_null_plan,
    map_airr_peptides,
    read_airr_with_selection,
)
from kaleidoscope.search import PeptideSearcher

DATA = Path(__file__).parent / "test_data"


def _queries(scores):
    return {pattern: (pattern.replace("[", "").replace("]", "").replace("L", "I"),) for pattern in scores}


def _query_scores(scores):
    return {
        (pattern, pattern.replace("[", "").replace("]", "").replace("L", "I")): score
        for pattern, score in scores.items()
    }


def test_airr_track_uses_productive_ig_records_only():
    scores = {
        "[AG]HFDSYPYS": 0.9,
        "DIQMTQSPS": 0.8,
        "LSTSVGDRV": 0.7,
        "MPEPTIDER": 0.6,
    }
    provenance, realizations = map_airr_peptides(
        DATA / "sample_airr.tsv",
        PeptideSearcher(_queries(scores)),
        _query_scores(scores),
        "sample-a",
        min_len=9,
    )

    assert set(provenance["peptide"]) == {"AGHFDSYPYS", "DIQMTQSPS"}
    assert set(provenance["category"]) == {"IG"}
    assert provenance["source_record_id"].nunique() == 1
    assert provenance["source_record_id"].iloc[0].startswith("AV241101:")
    assert '"chain":"IGK"' in provenance["source_locus"].iloc[0]
    assert provenance["source_start"].iloc[0] >= 0
    assert provenance["source_end"].iloc[0] > provenance["source_start"].iloc[0]
    assert not realizations.empty
    assert set(realizations["category"]) == {"IG"}


def test_airr_target_track_does_not_inject_reverse_sequence_decoys(tmp_path):
    airr = tmp_path / "sample.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tXXACDEFGHIK--\tIGH\tIGHV1*01\tIGHJ1*01\tACDEFGH\n"
    )
    scores = {"ACDEFGHIK": 0.9, "KIHGFEDCA": 0.8}
    provenance, realizations = map_airr_peptides(
        airr,
        PeptideSearcher(_queries(scores)),
        _query_scores(scores),
        "sample-a",
        min_len=9,
    )

    assert set(provenance["pattern"]) == {"ACDEFGHIK"}
    assert set(realizations["pattern"]) == {"ACDEFGHIK"}
    assert not realizations["is_decoy"].any()


def test_airr_track_filters_short_target_realizations(tmp_path):
    airr = tmp_path / "short-realization.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tNACDDCAN\tIGH\tIGHV1*01\tIGHJ1*01\tACDDC\n"
    )
    pattern = "[GG]ACDDCAN"
    query_sequence = "GGACDDCAN"
    searcher = PeptideSearcher({pattern: (query_sequence,)})
    query_scores = {(pattern, query_sequence): 0.9}

    provenance, retained = map_airr_peptides(
        airr,
        searcher,
        query_scores,
        "sample-a",
        min_len=8,
    )
    excluded_provenance, excluded_realizations = map_airr_peptides(
        airr,
        searcher,
        query_scores,
        "sample-a",
        min_len=9,
    )

    assert len(provenance) == 1
    assert set(retained["resolved_seq"]) == {"NACDDCAN"}
    assert set(retained["is_decoy"]) == {False}
    assert excluded_provenance.empty
    assert excluded_realizations.empty


def test_airr_null_repertoires_are_reproducible_and_composition_preserving():
    record = AirrRecord(
        record_id="record-1",
        sequence="ACDEFGHKMNPQRSTVWY",
        chain="IGH",
        source_locus="{}",
    )
    plan = build_airr_null_plan([record])

    first = airr_null_sequences(plan, replicate=7, seed=123)
    repeated = airr_null_sequences(plan, replicate=7, seed=123)
    next_replicate = airr_null_sequences(plan, replicate=8, seed=123)

    assert first == repeated
    assert first != next_replicate
    assert first[0] != record.sequence
    assert Counter(first[0]) == Counter(record.sequence)


def test_airr_null_plan_rejects_non_disjoint_il_only_composition():
    record = AirrRecord(
        record_id="record-1",
        sequence="ILIL",
        chain="IGH",
        source_locus="{}",
    )

    with pytest.raises(ValueError, match="equal-size target-disjoint null"):
        build_airr_null_plan([record])


def test_airr_null_plan_deduplicates_sources_in_matcher_space():
    records = [
        AirrRecord(record_id="record-1", sequence="AIL", chain="IGH", source_locus="{}"),
        AirrRecord(record_id="record-2", sequence="ALL", chain="IGH", source_locus="{}"),
    ]
    plan = build_airr_null_plan(records)

    sequences = airr_null_sequences(plan, replicate=0, seed=123)

    assert plan.source_sequences == ("AII",)
    assert len(sequences) == 1
    assert set(sequences).isdisjoint(plan.source_sequences)
    assert Counter(sequences[0]) == Counter(plan.source_sequences[0])


def test_airr_null_realizations_use_standard_decoy_schema():
    record = AirrRecord(
        record_id="record-1",
        sequence="ACDEFGHKMNPQRSTVWY",
        chain="IGH",
        source_locus="{}",
    )
    plan = build_airr_null_plan([record])
    permuted = airr_null_sequences(plan, replicate=3, seed=456)[0]
    searcher = PeptideSearcher({permuted: (permuted,)})

    realizations = airr_null_realizations(
        plan,
        searcher,
        replicate=3,
        seed=456,
        min_len=9,
    )

    assert len(realizations) == 1
    assert realizations.loc[0, "is_decoy"]
    assert realizations.loc[0, "locus_type"] == "airr"
    assert realizations.loc[0, "allele_path"] == "not_applicable"


def test_airr_track_resolves_anchor_bag_patterns(tmp_path):
    airr = tmp_path / "sample.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\t--MACKPEPTIDEK.X\tIGK\tIGKV1*01\tIGKJ1*01\tPEPTIDE\n"
    )
    pattern = "MACKPE[IPT]DEK"
    query_sequence = "MACKPEIPTDEK"
    provenance, _realizations = map_airr_peptides(
        airr,
        PeptideSearcher({pattern: (query_sequence,)}),
        {(pattern, query_sequence): 0.9},
        "sample-a",
        min_len=9,
    )

    assert provenance.loc[0, "pattern"] == pattern
    assert provenance.loc[0, "query_sequence"] == query_sequence
    assert provenance.loc[0, "resolved_seq"] == "MACKPEPTIDEK"
    assert provenance.loc[0, "match_mode"] in {"bag_resolved", "both"}


def test_airr_track_retains_distinct_records_and_repeated_occurrences(tmp_path):
    airr = tmp_path / "sample.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tACDEFGHIKXXACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\tHIKXXAC\n"
        "record-2\tT\tACDEFGHIK\tIGH\tIGHV2*01\tIGHJ2*01\tDEFGH\n"
    )
    scores = {"ACDEFGHIK": 0.9}

    provenance, _realizations = map_airr_peptides(
        airr,
        PeptideSearcher(_queries(scores)),
        _query_scores(scores),
        "sample-a",
        min_len=9,
    )
    identified = add_mapping_ids(provenance)

    assert len(provenance) == 3
    assert set(provenance["source_record_id"]) == {"record-1", "record-2"}
    record_one = provenance.loc[provenance["source_record_id"].eq("record-1")]
    assert set(record_one["source_start"]) == {0, 11}
    assert identified["mapping_id"].nunique() == 3
    assert identified["physical_locus_id"].nunique() == 3


def test_airr_records_sharing_one_sequence_keep_provenance_and_realize_once(tmp_path):
    """Two records carrying the same rearrangement: two provenance rows, one realization row."""
    airr = tmp_path / "shared-sequence.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
        "record-2\tT\tACDEFGHIK\tIGK\tIGKV1*01\tIGKJ1*01\tDEFGH\n"
    )
    scores = {"ACDEFGHIK": 0.9}

    provenance, realizations = map_airr_peptides(
        airr,
        PeptideSearcher(_queries(scores)),
        _query_scores(scores),
        "sample-a",
        min_len=9,
    )

    # Provenance is per record and stays in record order; the realization is a property of the
    # sequence, so it is emitted once instead of once per record and collapsed afterwards.
    assert provenance["source_record_id"].to_list() == ["record-1", "record-2"]
    assert len(realizations) == 1
    assert realizations.loc[0, "resolved_seq"] == "ACDEFGHIK"


def test_airr_track_rejects_duplicate_record_ids(tmp_path):
    airr = tmp_path / "duplicate.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
        "record-1\tT\tLMNPQRSTV\tIGH\tIGHV2*01\tIGHJ2*01\tNPQRS\n"
    )

    with pytest.raises(ValueError, match="record ID is not unique"):
        map_airr_peptides(
            airr,
            PeptideSearcher({"ACDEFGHIK": ("ACDEFGHIK",)}),
            {("ACDEFGHIK", "ACDEFGHIK"): 0.9},
            "sample-a",
            min_len=9,
        )


def test_header_only_airr_assay_is_rejected(tmp_path):
    airr = tmp_path / "empty.tsv"
    airr.write_text("sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n")

    with pytest.raises(ValueError, match="no productive IGH/IGK/IGL"):
        map_airr_peptides(
            airr,
            PeptideSearcher({"ACDEFGHIK": ("ACDEFGHIK",)}),
            {("ACDEFGHIK", "ACDEFGHIK"): 0.9},
            "sample-a",
            min_len=9,
        )


def test_airr_presence_removes_alignment_gaps_and_canonicalizes_il(tmp_path):
    airr = tmp_path / "gapped.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tACD-EF.GHLK\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
    )

    assert airr_peptide_presence(airr, {"ACDEFGHIK", "MISSINGAA"}) == {"ACDEFGHIK"}


def test_airr_track_requires_airr_columns(tmp_path):
    airr = tmp_path / "invalid.tsv"
    airr.write_text("sequence_id\tsequence_alignment_aa\nrecord-1\tACDEFGHIK\n")

    with pytest.raises(ValueError, match="missing required columns"):
        map_airr_peptides(
            airr,
            PeptideSearcher({"ACDEFGHIK": ("ACDEFGHIK",)}),
            {("ACDEFGHIK", "ACDEFGHIK"): 0.9},
            "sample-a",
            min_len=9,
        )


def test_airr_selection_counts_productive_rows_missing_required_annotations(tmp_path):
    airr = tmp_path / "partially-annotated.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tjunction_aa\tcdr3_aa\n"
        "missing-junction\tT\tACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\t\t\n"
        "missing-v-call\tT\tACDEFGHIK\tIGH\t\tIGHJ1*01\tDEFGH\tDEFGH\n"
        "retained\tT\tACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\tDEFGH\n"
        "fallback-cdr3\tT\tACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\tNOTINSEQ\tDEFGH\n"
    )

    records, _identity, selection = read_airr_with_selection(airr)

    assert [record.record_id for record in records] == ["retained", "fallback-cdr3"]
    assert selection == {
        "input_rows": 4,
        "excluded_nonproductive": 0,
        "excluded_non_ig_locus": 0,
        "excluded_empty_or_stop_sequence": 0,
        "excluded_missing_junction": 1,
        "excluded_inconsistent_junction": 0,
        "excluded_missing_vj_calls": 1,
        "excluded_missing_record_id": 0,
        "retained_records": 2,
    }


def test_airr_selection_excludes_productive_eligible_rows_without_record_ids(tmp_path):
    airr = tmp_path / "missing-record-ids.tsv"
    airr.write_text(
        "sequence_id\trearrangement_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "\t\tT\tACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
        "\tfallback-id\tT\tLMNPQRSTV\tIGH\tIGHV2*01\tIGHJ2*01\tNPQRS\n"
    )

    records, _identity, selection = read_airr_with_selection(airr)

    assert [record.record_id for record in records] == ["fallback-id"]
    assert "version" not in selection
    assert selection["input_rows"] == 2
    assert selection["excluded_missing_record_id"] == 1
    assert selection["retained_records"] == 1
    assert sum(count for name, count in selection.items() if name.startswith("excluded_")) == 1


def test_airr_reader_rejects_missing_terminal_newline(tmp_path):
    airr = tmp_path / "truncated.tsv"
    airr.write_text("sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa")

    with pytest.raises(ValueError, match="truncated"):
        read_airr_with_selection(airr)


def test_airr_reader_rejects_same_size_timestamp_preserving_mutation_during_parse(tmp_path, monkeypatch):
    airr = tmp_path / "mutated.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tACDEFGHIK\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
    )
    source_stat = airr.stat()
    original_reader = ig_module._read_airr_rows

    def mutate_after_parse(handle):
        result = original_reader(handle)
        airr.write_text(airr.read_text().replace("record-1", "record-2"))
        os.utime(airr, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        mutated_stat = airr.stat()
        assert (mutated_stat.st_size, mutated_stat.st_mtime_ns) == (
            source_stat.st_size,
            source_stat.st_mtime_ns,
        )
        return result

    monkeypatch.setattr(ig_module, "_read_airr_rows", mutate_after_parse)

    with pytest.raises(ValueError, match="changed while it was being read"):
        read_airr_with_selection(airr)


@pytest.mark.parametrize(
    ("sequence", "locus", "v_call", "j_call", "message"),
    [
        ("ACDEFGHIK", "IGH", "IGKV1*01", "IGHJ1*01", "do not match locus"),
        ("AC?EFGHIK", "IGH", "IGHV1*01", "IGHJ1*01", "unsupported residues"),
    ],
)
def test_airr_track_rejects_inconsistent_annotations(
    tmp_path,
    sequence,
    locus,
    v_call,
    j_call,
    message,
):
    airr = tmp_path / "invalid.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        f"record-1\tT\t{sequence}\t{locus}\t{v_call}\t{j_call}\tDEFGH\n"
    )

    with pytest.raises(ValueError, match=message):
        map_airr_peptides(
            airr,
            PeptideSearcher({"ACDEFGHIK": ("ACDEFGHIK",)}),
            {("ACDEFGHIK", "ACDEFGHIK"): 0.9},
            "sample-a",
            min_len=9,
        )
