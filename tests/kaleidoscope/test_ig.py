from pathlib import Path

import pytest

from kaleidoscope.ig import map_airr_peptides
from kaleidoscope.search import PeptideSearcher

DATA = Path(__file__).parent / "test_data"


def _queries(scores):
    return {pattern: (pattern.replace("L", "I"),) for pattern in scores}


def _query_scores(scores):
    return {(pattern, pattern.replace("L", "I")): score for pattern, score in scores.items()}


def test_airr_track_uses_productive_ig_records_only():
    scores = {
        "AGHFDSYPYS": 0.9,
        "DIQMTQSPS": 0.8,
        "LSTSVGDRV": 0.7,
        "MPEPTIDER": 0.6,
    }
    provenance, realizations = map_airr_peptides(
        DATA / "sample_airr.tsv",
        PeptideSearcher(_queries(scores)),
        _query_scores(scores),
        "sample-a",
    )

    assert set(provenance["peptide"]) == {"AGHFDSYPYS", "DIQMTQSPS"}
    assert set(provenance["category"]) == {"IG"}
    assert set(provenance["locus_type"]) == {"airr"}
    assert not realizations.empty
    assert set(realizations["category"]) == {"IG"}


def test_airr_track_adds_reversed_sequence_decoys(tmp_path):
    airr = tmp_path / "sample.tsv"
    airr.write_text("sequence_id\tproductive\tsequence_alignment_aa\tlocus\nrecord-1\tT\tXXACDEFGHIK--\tIGH\n")
    scores = {"ACDEFGHIK": 0.9, "KIHGFEDCA": 0.8}
    provenance, realizations = map_airr_peptides(
        airr,
        PeptideSearcher(_queries(scores)),
        _query_scores(scores),
        "sample-a",
    )

    assert set(provenance["pattern"]) == {"ACDEFGHIK"}
    labels = set(realizations.loc[realizations["is_decoy"], "pattern"])
    assert labels == {"KIHGFEDCA"}


def test_airr_track_resolves_anchor_bag_patterns(tmp_path):
    airr = tmp_path / "sample.tsv"
    airr.write_text("productive\tsequence_alignment_aa\tlocus\nT\t--MACKPEPTIDEK.X\tIGK\n")
    pattern = "MACKPE[IPT]DEK"
    query_sequence = "MACKPEIPTDEK"
    provenance, _realizations = map_airr_peptides(
        airr,
        PeptideSearcher({pattern: (query_sequence,)}),
        {(pattern, query_sequence): 0.9},
        "sample-a",
    )

    assert provenance.loc[0, "pattern"] == pattern
    assert provenance.loc[0, "query_sequence"] == query_sequence
    assert provenance.loc[0, "resolved_seq"] == "MACKPEPTIDEK"
    assert provenance.loc[0, "match_mode"] in {"bag_resolved", "both"}


def test_airr_track_requires_airr_columns(tmp_path):
    airr = tmp_path / "invalid.tsv"
    airr.write_text("sequence_id\tsequence_alignment_aa\nrecord-1\tACDEFGHIK\n")

    with pytest.raises(ValueError, match="missing required columns"):
        map_airr_peptides(
            airr,
            PeptideSearcher({"p": ("ACDEFGHIK",)}),
            {("p", "ACDEFGHIK"): 0.9},
            "sample-a",
        )
