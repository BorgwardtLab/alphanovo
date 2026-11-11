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
        frame = pd.DataFrame(values, columns=["candidate_id", "sequence", "modified", "bags"])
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
    selected, stats = discovery.population_candidates(runs, predictions, {"discovery"}, fasta, options, 1)
    selected = selected.set_index("candidate_id")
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
    pooled = pooled.set_index("candidate_id")
    assert pooled_stats.rows_total == len(records) + 1 == pooled.observation_count.sum()
    assert pooled_stats.appended == pooled.retained.sum() == 1
    assert not pooled.loc["shared", "retained"]
    assert pooled.loc["shared", "observation_count"] == 3


def _pooled_row(search="augmented", *, scan=1, appended=None):
    appended = search == "augmented" if appended is None else appended
    protein = "a|alphanovo_parent" if appended else "reference"
    return {
        "observation_id": f"pooled_{search}:run:{scan}",
        "search": search,
        "run": "run",
        "scan": scan,
        "charge": 2,
        "spectrum": f"run.{scan}.{scan}.2",
        "sequence": "PEPTLDEK",
        "normalized_sequence": "PEPTIDEK",
        "assigned_modifications": "",
        "calculated_mass": 927.4549,
        "observed_mass": 927.4549,
        "precursor_mz": 464.7347,
        "retention": 1200.25,
        "protein_ids": json.dumps([protein]),
        "appended_assignment": appended,
    }


def _population(tmp_path, rows, parent="PEPTIDEK"):
    source = tmp_path / "source.parquet"
    table = pa.Table.from_pylist(rows or [_pooled_row()])
    pq.write_table(table if rows else table.slice(0, 0), source)
    candidates = pd.DataFrame({"protein_id": ["a|alphanovo_parent", "a|alphanovo_other"], "sequence": [parent, "AAAK"]})
    output = tmp_path / "population"
    output.mkdir()
    clustering.pooled_population(source, candidates, output)
    return pd.read_parquet(output / "observations.parquet"), pd.read_parquet(output / "peptides.parquet")


def test_pooled_population_of_no_matches_is_empty(tmp_path):
    observations, peptides = _population(tmp_path, [])
    assert observations.empty
    assert peptides.empty


@pytest.mark.parametrize("subsequence", [False, True])
def test_pooled_population_classifies_appended_recovery(tmp_path, subsequence):
    rows = [_pooled_row(), _pooled_row("standard", scan=2)]
    observations, peptides = _population(tmp_path, rows, "PEPTIDEKAAK" if subsequence else "PEPTIDEK")
    assert observations["search"].tolist() == ["AN+", "AN-"]
    assert observations["retention"].tolist() == [row["retention"] for row in rows]
    assert observations["protein_ids"].map(list).tolist() == [["a|alphanovo_parent"], ["reference"]]
    assert bool(observations.iloc[0]["full_length_appended_normalized"]) is not subsequence
    assert bool(observations.iloc[0]["appended_subsequence"]) is subsequence
    assert not observations.iloc[0]["full_length_appended_literal"]
    assert not observations.iloc[1][list(clustering.FLAGS)].any()
    (peptide,) = peptides.to_dict("records")
    assert peptide["norm"] == "PEPTIDEK"
    assert peptide["accepted_psms_an_plus"] == peptide["accepted_psms_an_minus"] == 1
    assert peptide["accepted_an_plus"]
    assert peptide["accepted_an_minus"]
    assert not peptide["an_plus_exclusive"]
    assert list(peptide["literal_sequences"]) == ["PEPTLDEK"]


@pytest.mark.parametrize("reference_in_expanded", [False, True])
def test_pooled_population_gives_reference_matches_precedence(tmp_path, reference_in_expanded):
    rows = [_pooled_row(), _pooled_row("standard", scan=2)]
    if reference_in_expanded:
        rows.append(_pooled_row(scan=3, appended=False))
    _, peptides = _population(tmp_path, rows)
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
