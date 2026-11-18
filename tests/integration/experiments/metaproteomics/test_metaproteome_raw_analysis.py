"""Discovery screening and the pooled clustering population."""

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.cli import extend_fasta
from experiments.metaproteomics_explorations import metaproteome_clustering as clustering
from experiments.metaproteomics_explorations import metaproteome_screening as discovery
from experiments.metaproteomics_explorations import uhgp_clustering_report as clustering_report


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_discovery_screen_preserves_bags_chemistry_and_heldout_split(tmp_path, reverse):
    records = [
        ("shared", "ACDEFGHLMNPQRST", "ACDEFGHLMNPQRST", "ACDEFGHLMNPQRST"),
        ("shared", "ACDEFGHIMNPQRST", "ACDEFGHIMNPQRST", "ACDEFGHIMNPQRST"),
        ("bag_hit", "ACDEFGHIMNPQRSN", "ACDEFGHIMNPQRSN", "ACDEF[GHIMNP]QRSN"),
        ("bag_hit", "ACDEFGHIMNPQRSN", "ACDEFGHIMNPQRSN", "ACDEFGHIMNPQRSN"),
        ("deamidated", "PEPTDDEK", "PEPTDDEK", "PEPTDDEK"),
        ("cam", "PEPCIDE", "PEP[Carbamidomethyl@C]IDE", "PEPCIDE"),
        ("novel", "VVVVVVVK", "VVVVVVVK", "VVVVVVVK"),
    ]
    if reverse:
        records.reverse()
    runs, predictions = [], {}
    for run, values in [
        ("discovery", records),
        ("heldout", [("shared", "ACDEFGHIMNPQRST", "ACDEFGHIMNPQRST", "ACDEF[GHIMNP]QRST")]),
    ]:
        frame = pd.DataFrame(values, columns=["label", "sequence", "modified", "bags"])
        frame["normalized_sequence"] = frame["sequence"].str.replace("L", "I")
        frame[extend_fasta.PREDICTION_COLUMN_PEPTIDE_UNMODIFIED] = frame["sequence"]
        frame[extend_fasta.PREDICTION_COLUMN_PEPTIDE_MODIFIED] = frame["modified"]
        frame[extend_fasta.PREDICTION_COLUMN_BAGS] = frame["bags"]
        frame[extend_fasta.PREDICTION_COLUMN_SCORE] = 0.95
        observations = tmp_path / f"{run}.parquet"
        frame.to_parquet(observations, index=False)
        runs.append({"run": run, "observations": str(observations)})
        predictions[run] = tmp_path / f"{run}.csv"
        frame.to_csv(predictions[run], index=False)
    fasta = {
        "shared_bag": "ACDEFPNMIHGQRST",
        "bag_hit": "ACDEFPNMIHGQRSN",
        "deamidated": "PEPTNNEK",
        "cam": "PEPCGIDE",
    }
    options = extend_fasta.FilterOptions(score_min=0.9)
    normalized = {label: sequence.replace("L", "I") for label, sequence, _, _ in records}
    selected, stats = discovery.population_candidates(runs, predictions, {"discovery"}, fasta, options, 1)
    selected = selected.set_index("normalized_sequence").rename(index={value: key for key, value in normalized.items()})
    assert stats.rows_total == len(records) == selected.observation_count.sum()
    assert (stats.match_exact, stats.match_bag, stats.match_mass_equiv, stats.appended) == (0, 1, 2, 2)
    assert stats.appended == selected.retained.sum()
    assert selected.loc["shared", "retained"]
    assert selected.loc["shared", "observation_count"] == 2
    assert json.loads(selected.loc["shared", "literal_sequences"]) == ["ACDEFGHIMNPQRST", "ACDEFGHLMNPQRST"]
    assert selected.loc["novel", "retained"]
    assert not selected.loc[["bag_hit", "deamidated", "cam"], "retained"].any()
    pooled, pooled_stats = discovery.population_candidates(
        runs, predictions, {"discovery", "heldout"}, fasta, options, 2
    )
    pooled = pooled.set_index("normalized_sequence").rename(index={value: key for key, value in normalized.items()})
    assert pooled_stats.rows_total == len(records) + 1 == pooled.observation_count.sum()
    assert pooled_stats.appended == pooled.retained.sum() == 1
    assert not pooled.loc["shared", "retained"]
    assert pooled.loc["shared", "observation_count"] == 3


def _pooled_row(search="augmented", *, appended=None):
    appended = search == "augmented" if appended is None else appended
    protein = "a|alphanovo_parent" if appended else "reference"
    return {
        "search": search,
        "sequence": "PEPTLDEK",
        "normalized_sequence": "PEPTIDEK",
        "protein_ids": json.dumps([protein]),
        "appended_assignment": appended,
    }


def _population(tmp_path, rows, parent="PEPTIDEK"):
    source = tmp_path / "source.parquet"
    table = pa.Table.from_pylist(rows or [_pooled_row()])
    pq.write_table(table if rows else table.slice(0, 0), source)
    candidates = pd.DataFrame(
        {"protein_id": ["a|alphanovo_parent", "a|alphanovo_other"], "normalized_sequence": [parent, "AAAK"]}
    )
    output = tmp_path / "population"
    output.mkdir()
    clustering.pooled_population(source, candidates, output)
    return pd.read_parquet(output / "peptides.parquet")


def test_pooled_population_of_no_matches_is_empty(tmp_path):
    assert _population(tmp_path, []).empty


@pytest.mark.parametrize("subsequence", [False, True])
def test_pooled_population_classifies_appended_recovery(tmp_path, subsequence):
    rows = [_pooled_row(), _pooled_row("standard")]
    (peptide,) = _population(tmp_path, rows, "PEPTIDEKAAK" if subsequence else "PEPTIDEK").to_dict("records")
    assert peptide["full_length_appended_normalized"] is not subsequence
    assert peptide["appended_subsequence"] is subsequence
    assert not peptide["full_length_appended_literal"]
    assert peptide["norm"] == "PEPTIDEK"
    assert peptide["accepted_psms_an_plus"] == peptide["accepted_psms_an_minus"] == 1
    assert peptide["accepted_an_plus"]
    assert peptide["accepted_an_minus"]
    assert not peptide["an_plus_exclusive"]
    assert list(peptide["literal_sequences"]) == ["PEPTLDEK"]


@pytest.mark.parametrize("reference_in_expanded", [False, True])
def test_pooled_population_gives_reference_matches_precedence(tmp_path, reference_in_expanded):
    rows = [_pooled_row(), _pooled_row("standard")]
    if reference_in_expanded:
        rows.append(_pooled_row(appended=False))
    peptides = _population(tmp_path, rows)
    assert bool(peptides.iloc[0]["appended_assignment"]) is not reference_in_expanded


def test_peptide_flags_count_mechanisms_only_on_verified_omissions():
    loci = pd.DataFrame(
        [
            {"norm": "ACDEFGK", "verified_omission": True},
            {"norm": "ACDEFGK", "verified_omission": False},
            {"norm": "VCDEFGK", "verified_omission": False},
        ]
    ).assign(
        valid_link=True,
        direct_member_assignment=True,
        interpretable=True,
        local_substitution=True,
        local_indel=False,
        terminal_missing=False,
    )
    peptides = pd.DataFrame(index=pd.Index(["ACDEFGK", "VCDEFGK", "WCDEFGK"], name="norm"))
    flags = clustering_report.summarize_peptides(peptides, loci)
    assert flags.locus_count.to_dict() == {"ACDEFGK": 2, "VCDEFGK": 1, "WCDEFGK": 0}
    assert flags.valid_cluster_link.to_dict() == {"ACDEFGK": True, "VCDEFGK": True, "WCDEFGK": False}
    assert flags.any_verified_omission.to_dict() == {"ACDEFGK": True, "VCDEFGK": False, "WCDEFGK": False}
    assert not flags.all_verified_omission.any()
    assert flags.any_local_substitution.to_dict() == {"ACDEFGK": True, "VCDEFGK": False, "WCDEFGK": False}
    assert not flags.all_local_substitution.any()
    assert loci.local_substitution.all()
