"""Fresh census contracts retain qualifying memberships and original search reports."""

import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from experiments.metaproteomics_explorations import package_mapping_pooled as pooled
from outputs import anchor_anplus_cohort as freezer
from outputs import anchor_mapping_evidence as evidence
from outputs import anchor_mapping_inputs as inputs


@pytest.fixture
def original_cohort(tmp_path: Path) -> tuple[Path, Path]:
    searches = {}
    for arm in ("uhgp90", "uhgp90_standard", "uhgp100"):
        path = tmp_path / f"{arm}.tsv"
        base = dict.fromkeys(evidence.PSM_COLUMNS, "1")
        base.update(
            {
                "Spectrum File": "interact-run_a.pep.xml",
                "Peptide": "PEPTLDEK",
                "Peptide Length": "8",
                "Charge": "2",
                "Protein": "sp|P1|",
                "Assigned Modifications": "",
                "Mapped Proteins": "",
            }
        )
        rows = [
            {**base, "Spectrum": "run_a.1.1.2", "Probability": "0.989999"},
            {**base, "Spectrum": "run_a.1.1.2", "Probability": "0.99"},
            {**base, "Spectrum": "run_a.2.2.2", "Peptide": "QQQQQQK", "Peptide Length": "7", "Probability": "0.98"},
        ]
        if arm != "uhgp90_standard":
            rows.append({**base, "Spectrum": "run_a.3.3.2", "Protein": "a|alphanovo_1", "Probability": "0.99"})
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(base), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        searches[arm] = {
            "run_a": {
                "run": "run_a",
                "arm": arm,
                "source_identity": {"run": "run_a", "arm": arm},
                "validated_counts": {"background": 2, "prediction": int(arm != "uhgp90_standard")},
                "outputs": {"psm": evidence.file_identity(path)},
            }
        }
    original = tmp_path / "ORIGINAL.json"
    original.write_text(
        json.dumps(
            {
                "schema": "metaproteomics_isobaric_taxonomy/v1",
                "analysis_identity": {"cohort": {"samples": ["run_a"]}},
                "searches": searches,
                "references": {},
            }
        )
    )
    assignments = tmp_path / "historical.csv"
    assignments.write_text("search_arm,arm,basis_spectra\nuhgp90,AN+,2\nuhgp90_standard,AN-,2\n")
    return original, assignments


@pytest.mark.parametrize("search_arm", ["uhgp90", "uhgp90_standard"])
def test_freezer_counts_qualifying_psms_in_all_conditions_and_supports_both_populations(
    original_cohort: tuple[Path, Path], tmp_path: Path, search_arm: str
) -> None:
    original, assignments = original_cohort
    original_bytes, assignment_bytes = original.read_bytes(), assignments.read_bytes()
    output = tmp_path / "filtered"
    result = CliRunner().invoke(
        freezer.app,
        [
            "--original-inputs",
            str(original),
            "--assignments",
            str(assignments),
            "--output",
            str(output),
            "--search-arm",
            search_arm,
        ],
    )
    assert result.exit_code == 0, result.exception
    frozen = inputs.load_manifest(output / "INPUTS.json")
    assert frozen["population"]["search_arm"] == search_arm
    assert frozen["population"]["peptide_count"] == 1
    assert frozen["population"]["accepted_psms"] == 1 + int(search_arm == "uhgp90")
    assert frozen["acceptance"]["reported_psm_probability_minimum"] == 0.99
    assert frozen["acceptance"]["probability_comparator"] == ">="
    assert frozen["accepted_counts"] == {
        arm: {"run_a": {"catalogue": 1, "appended": int(arm != "uhgp90_standard")}}
        for arm in ("uhgp90", "uhgp90_standard", "uhgp100")
    }
    assert frozen["searches"]["uhgp90"]["run_a"]["validated_counts"]["background"] == 2
    assert pq.read_table(output / "queries.parquet").to_pylist() == [
        {"norm": "PEPTIDEK", "catalogue": True, "appended": search_arm == "uhgp90"}
    ]
    assert original.read_bytes() == original_bytes
    assert assignments.read_bytes() == assignment_bytes
    assert Path(frozen["historical_assignments"]["path"]) == assignments
    assert Path(frozen["published_assignments"]["path"]) == output / "assignments.csv"
    assert not list(output.glob("*.partial"))
    frozen["run_memberships"]["run_a"]["catalogue"]["accepted"] += 1
    (output / "INPUTS.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="membership count"):
        inputs.load_manifest(output / "INPUTS.json")


def test_pooled_census_keeps_zero_qualifying_run_and_separates_original_counts(
    original_cohort: tuple[Path, Path], tmp_path: Path
) -> None:
    original_path, _ = original_cohort
    original = json.loads(original_path.read_text())
    source = Path(original["searches"]["uhgp90"]["run_a"]["outputs"]["psm"]["path"])
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fields = reader.fieldnames
        rows = list(reader)
    for row in rows:
        row["Probability"] = "0.98"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    # The filter leaves this acquisition explicitly empty; every original row remains bound.
    identity = evidence.file_identity(source)
    split = tmp_path / "split"
    assignment, by_run, counts, decoys = pooled._stream_search(
        identity, ["run_a"], arm="AN+", search_arm="uhgp90", split_directory=split, progress_seconds=60
    )
    assert assignment["accepted_spectra"] == 0
    assert assignment["basis_sequences"] == assignment["appended_sequences"] == 0
    assert assignment["raw_report_counts"] == {"psms": 4, "background": 3, "prediction": 1, "decoy": 0}
    assert decoys == 0
    assert len(by_run) == 1
    assert by_run[0]["accepted_spectra"] == 0
    assert all(counts["run_a"][source]["accepted"] == 0 for source in inputs.SOURCES)
    assert (split / "run_a.tsv").read_text().count("\n") == 1
    output = tmp_path / "memberships"
    output.mkdir()
    cohort = {source: {"accepted": 0, "members": set()} for source in inputs.SOURCES}
    membership, queries = pooled._write_memberships(output, ["run_a"], counts, cohort)
    assert pq.read_table(membership["path"]).num_rows == pq.read_table(queries["path"]).num_rows == 0
    assert pq.read_schema(membership["path"]) == pooled.MEMBERSHIP_SCHEMA
    assert pq.read_schema(queries["path"]) == pooled.QUERY_SCHEMA
    empty_evidence = tmp_path / "run_a.parquet"
    pq.write_table(pa.Table.from_pylist([], schema=evidence.SCHEMA), empty_evidence)
    graph_directory = tmp_path / "graph"
    graph_directory.mkdir()
    graph_files, measured, forms, query_counts = pooled._build_graph(
        graph_directory,
        [{"sample": "run_a", "evidence": evidence.file_identity(empty_evidence)}],
        {},
        {"accepted_psms": 0, "peptide_count": 0, "catalogue_psms": 0, "appended_psms": 0},
        60,
    )
    assert measured["owners"] == measured["norms"] == forms == query_counts["searchable"] == 0
    assert measured["population_coverage_complete"]
    assert pq.read_table(graph_files["owners.parquet"]["path"]).num_rows == 0
    assert pq.read_table(graph_files["norm_queries.parquet"]["path"]).num_rows == 0
