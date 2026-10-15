"""Observation evidence joins must fail closed before reference screening."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.metaproteomics_explorations.reinjection_screen_workflow import (
    OWNER_INPUT_SCHEMA,
    OWNER_SCHEMA,
    _publish_owner_blocks,
    assign_owner_blocks,
    project_shared_results,
    shared_observations,
    source_observation,
)


@pytest.fixture
def source_evidence():
    alphabet = Alphabet()
    sequence = "PEPTIDEAA"
    row = {
        "peptide_prediction": str(alphabet.encode(sequence, "", "")),
        "modified_sequence": sequence,
        "sequence": sequence,
        "spec_idx": 42,
        "charge": 2,
        "precursor_mz": float(np.float32(500.123456)),
        "observation_id": "A:run2:4",
        "fold": "A",
        "run": "run2",
    }
    raw = {
        "scan": 42,
        "charge": 2,
        "precursor_mz": 500.123456,
        "peak_mz": np.array([100.0, 200.0]),
        "peak_intensity": np.array([5.0, 8.0]),
    }
    return alphabet, row, raw


def test_raw_observation_keeps_owner_and_actual_peak_evidence(source_evidence):
    alphabet, row, raw = source_evidence
    observed = source_observation(row, raw, alphabet)
    assert (observed.observation_id, observed.fold, observed.run, observed.scan) == ("A:run2:4", "A", "run2", 42)
    assert observed.precursor_mz == raw["precursor_mz"]
    assert observed.peak_mz is raw["peak_mz"]
    assert observed.peak_intensity is raw["peak_intensity"]


@pytest.mark.parametrize(("field", "value"), [("scan", 43), ("charge", 3), ("precursor_mz", 500.625)])
def test_source_cannot_borrow_scan_charge_or_isotope_corrected_precursor(source_evidence, field, value):
    alphabet, row, raw = source_evidence
    raw[field] = value
    with pytest.raises(ValueError, match="disagree"):
        source_observation(row, raw, alphabet)


def test_changed_prediction_vocabulary_is_not_chemical_ineligibility(source_evidence):
    alphabet, row, raw = source_evidence
    row["modified_sequence"] = "PEPTIDEAG"
    with pytest.raises(ValueError, match="vocabulary or modified form"):
        source_observation(row, raw, alphabet)


def test_saved_modification_names_override_stale_numeric_vocabulary(source_evidence):
    alphabet, row, raw = source_evidence
    row["sequence"] = "ASVHENDMHGK"
    row["modified_sequence"] = "ASVHEND[Oxidation@M]HGK"
    row["peptide_prediction"] = str(alphabet.encode("ASVHENDKHGK", "Benzyl@K", "8"))
    observed = source_observation(row, raw, alphabet)
    assert (observed.sequence, observed.mods, observed.mod_sites) == ("ASVHENDMHGK", "Oxidation@M", "8")


def test_native_charge_above_guess_range_keeps_physical_ownership(source_evidence):
    alphabet, row, raw = source_evidence
    row["charge"] = raw["charge"] = 5
    observed = source_observation(row, raw, alphabet)
    assert observed.charge == 5
    assert (observed.observation_id, observed.scan, observed.precursor_mz) == (
        row["observation_id"],
        raw["scan"],
        raw["precursor_mz"],
    )


@pytest.fixture
def discovery_pair():
    rows = [
        {
            "run": "run2",
            "prediction_row": i,
            "candidate_id": f"candidate{i}",
            "spec_idx": 42 + i,
            "sequence": "PEPTIDEAA",
            "modified_sequence": "PEPTIDEAA",
            "precursor_mz": 500.0,
            "charge": 2,
            "mzml_path": "/raw/run2.mzML",
        }
        for i in (4, 8)
    ]
    return [
        pd.DataFrame([dict(row, fold=fold, observation_id=f"{fold}:run2:{row['prediction_row']}") for row in rows])
        for fold in ("A", "C")
    ]


def test_identical_physical_evidence_reuses_without_losing_fold_ownership(discovery_pair):
    canonical = shared_observations([discovery_pair[0].iloc[::-1], discovery_pair[1]], "run2")
    results = canonical[["run", "prediction_row", "candidate_id", "observation_id", "fold"]].copy()
    results["scan"] = canonical["spec_idx"]
    results["status"] = ["complete_no_hit", "complete_hit"]
    results["witnesses"] = [[], [{"protein_id": "reference", "start": 7, "end": 16}]]
    projected = project_shared_results(discovery_pair[1], results)
    assert projected["observation_id"].tolist() == ["C:run2:4", "C:run2:8"]
    assert projected["fold"].tolist() == ["C", "C"]
    assert projected["status"].tolist() == ["complete_no_hit", "complete_hit"]
    assert projected["witnesses"].tolist() == results["witnesses"].tolist()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("modified_sequence", "PEPTIDEAG"),
        ("precursor_mz", 500.001),
        ("charge", 3),
        ("spec_idx", 99),
        ("mzml_path", "/raw/heldout.mzML"),
    ],
)
def test_crossfold_reuse_rejects_different_physical_or_scientific_inputs(discovery_pair, field, value):
    discovery_pair[1].loc[0, field] = value
    with pytest.raises(ValueError, match="physical observation or scientific input differs"):
        shared_observations(discovery_pair, "run2")


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "foreign_candidate", "wrong_scan"])
def test_projection_requires_exact_candidate_observation_coverage(discovery_pair, mutation):
    observations = discovery_pair[1]
    results = discovery_pair[0].rename(columns={"spec_idx": "scan"})
    if mutation == "missing":
        results = results.iloc[:1]
    elif mutation == "duplicate":
        results = pd.concat([results, results.iloc[:1]])
    elif mutation == "foreign_candidate":
        results.loc[0, "candidate_id"] = "another"
    else:
        results.loc[0, "scan"] = 999
    with pytest.raises(ValueError, match=r"coverage|observation owner"):
        project_shared_results(observations, results)


def test_blocks_are_globally_mass_contiguous_and_keep_every_physical_owner():
    owners = pa.table(
        {
            "owner": [1, 2, 3, 4, 5, 6, 7],
            "mass": [900.0, 100.0, 500.0, 100.0, None, 1200.0, 600.0],
            "run": ["runA", "runA", "runB", "runB", "runC", "runC", "runA"],
            "prediction_row": [0, 1, 0, 1, 0, 1, 2],
        }
    )
    blocks = assign_owner_blocks(owners, 3)
    assert list(zip(blocks["owner"].to_pylist(), blocks["block"].to_pylist(), strict=True)) == [
        (5, 0),
        (2, 0),
        (4, 0),
        (3, 1),
        (7, 1),
        (1, 1),
        (6, 2),
    ]


def test_published_owner_blocks_read_directly_with_exact_whole_owner_evidence(tmp_path):
    rows = [
        {
            "owner": index,
            "mass": float(100 - index),
            "run": "r",
            "prediction_row": index,
            "candidate_id": str(index),
            "observation": "{}",
            "fold_owners": "[]",
            "peak_mz": np.asarray([index], dtype="<f8").tobytes(),
            "peak_intensity": np.asarray([1], dtype="<f8").tobytes(),
        }
        for index in range(11)
    ]
    source, output = tmp_path / "staged.parquet", tmp_path / "owners.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=OWNER_INPUT_SCHEMA), source, row_group_size=2)
    assert _publish_owner_blocks(source, output, 3) == len(rows)
    with pq.ParquetFile(output) as reader:
        assert reader.schema_arrow == OWNER_SCHEMA
        assert reader.num_row_groups == 4
        result = []
        for block in range(reader.num_row_groups):
            physical = reader.read_row_group(block).to_pylist()
            assert all(row["block"] == block for row in physical)
            result.extend(physical)
    assert [row["owner"] for row in result] == list(reversed(range(11)))
    assert [row["rank"] for row in result] == list(range(11))
    assert {row["owner"]: row["peak_mz"] for row in result} == {row["owner"]: row["peak_mz"] for row in rows}
