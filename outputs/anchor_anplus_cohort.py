"""Freeze a qualifying identification census from immutable DDA completions."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import typer

from alphanovo.utils import entrapment
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT
from outputs import anchor_mapping_evidence as evidence
from outputs import anchor_mapping_inputs as inputs
from outputs.anchor_mapping_inputs import ACCEPTANCE, MODEL, SCHEMA, SEARCH_ARM, SEARCH_ARMS, SOURCES

app = typer.Typer(add_completion=False)


def _run_membership(original: dict, sample: str, search_arm: str, accepted_counts: dict) -> tuple[dict, dict]:
    chosen = None
    for arm, searches in original["searches"].items():
        if sample not in searches:
            continue
        completion = searches[sample]
        origin = completion["source_identity"]
        if any(record["run"] != sample or record["arm"] != arm for record in (completion, origin)):
            raise ValueError(f"Search completion identity mismatch: {arm}/{sample}")
        psm = completion["outputs"]["psm"]
        evidence.check_identity(psm)
        counts = {source: {"accepted": 0} for source in SOURCES}
        members = {source: set() for source in SOURCES}
        for _ in evidence.accepted_rows(psm["path"], sample, counts, members, psm["sha256"], search_arm=arm):
            pass
        evidence.check_identity(psm)
        expected = completion["validated_counts"]
        accepted_counts[arm][sample] = {source: counts[source]["accepted"] for source in SOURCES}
        if any(counts[source]["accepted"] > expected[key] for source, key in SOURCES.items()):
            raise ValueError(f"Filtered source count exceeds its original completion: {arm}/{sample}")
        if arm == search_arm:
            chosen = counts, members
    if chosen is None:
        raise ValueError(f"AN+ census has no complete search for {sample}")
    return chosen


def _write_memberships(original: dict, samples: list[str], search_arm: str, partial: Path, schema: pa.Schema) -> tuple:
    union = {source: set() for source in SOURCES}
    totals = dict.fromkeys(SOURCES, 0)
    run_memberships = {}
    accepted_counts = {arm: {} for arm in original["searches"]}
    with pq.ParquetWriter(partial, schema, compression="zstd") as writer:
        for sample in samples:
            counts, members = _run_membership(original, sample, search_arm, accepted_counts)
            run_memberships[sample] = {}
            for source in SOURCES:
                totals[source] += counts[source]["accepted"]
                union[source].update(members[source])
                run_memberships[sample][source] = {
                    "accepted": counts[source]["accepted"],
                    "unique_normalized_peptides": len(members[source]),
                    "normalized_membership_sha256": evidence.membership_hash(members[source]),
                }
            rows = [
                {"sample": sample, "norm": norm, **{source: norm in members[source] for source in SOURCES}}
                for norm in sorted(members["catalogue"] | members["appended"])
            ]
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    return union, totals, run_memberships, accepted_counts


def _write_queries(path: Path, schema: pa.Schema, union: dict) -> None:
    query_schema = pa.schema(list(schema)[1:])
    queries = [
        {"norm": norm, **{source: norm in union[source] for source in SOURCES}}
        for norm in sorted(union["catalogue"] | union["appended"])
    ]
    pq.write_table(pa.Table.from_pylist(queries, schema=query_schema), path, compression="zstd")


@app.command()
def main(
    original_inputs: Path = typer.Option(..., exists=True, dir_okay=False),
    assignments: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(OUTPUT_ROOT / "anchor_mapping_anplus"),
    search_arm: str = typer.Option(SEARCH_ARM),
) -> None:
    """Freeze qualifying PSM counts in all conditions and memberships in the selected search."""
    if search_arm not in SEARCH_ARMS:
        raise ValueError("Select uhgp90 or uhgp90_standard for the frozen population")
    original_identity = evidence.file_identity(original_inputs)
    assignment_identity = evidence.file_identity(assignments)
    original = json.loads(original_inputs.read_text())
    if original.get("schema") != "metaproteomics_isobaric_taxonomy/v1":
        raise ValueError("--original-inputs must be the immutable original INPUTS.json")
    samples = original["analysis_identity"]["cohort"]["samples"]
    if len(samples) != len(set(samples)) or set(samples) != set(original["searches"][search_arm]):
        raise ValueError("Original AN+ searches do not cover exactly the analysis cohort")
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        name: output / name for name in ("INPUTS.json", "evidence_by_run.parquet", "queries.parquet", "assignments.csv")
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Refusing to replace an existing AN+ cohort freeze")
    with assignments.open(newline="") as stream:
        published = [row for row in csv.DictReader(stream) if row["search_arm"] == search_arm]
    if len(published) != 1:
        raise ValueError("Published assignment table must contain exactly one selected search row")
    schema = pa.schema(
        [("sample", pa.string()), ("norm", pa.string()), ("catalogue", pa.bool_()), ("appended", pa.bool_())]
    )
    with TemporaryDirectory(prefix="identification-census-") as temporary:
        staged = Path(temporary) / "evidence.parquet"
        union, totals, run_memberships, accepted_counts = _write_memberships(
            original, samples, search_arm, staged, schema
        )
        relations._publish(staged, paths["evidence_by_run.parquet"], exclusive=True)
    measured = {
        "basis_spectra": totals["catalogue"],
        "appended_spectra": totals["appended"],
        "accepted_spectra": sum(totals.values()),
        "basis_sequences": len(union["catalogue"] - union["appended"]),
        "appended_sequences": len(union["appended"]),
        "distinct_normalized_sequences": len(union["catalogue"] | union["appended"]),
    }
    population = {
        "kind": "identifications",
        "search_arm": search_arm,
        "peptide_count": measured["distinct_normalized_sequences"],
        "accepted_psms": measured["accepted_spectra"],
        "catalogue_psms": totals["catalogue"],
        "appended_psms": totals["appended"],
        "acceptance": ACCEPTANCE,
    }
    filtered_assignment = dict(published[0]) | measured
    with paths["assignments.csv"].open("x", newline="") as stream:
        assignment_writer = csv.DictWriter(stream, fieldnames=list(filtered_assignment))
        assignment_writer.writeheader()
        assignment_writer.writerow(filtered_assignment)
    _write_queries(paths["queries.parquet"], schema, union)
    evidence.check_identity(original_identity, with_hash=True)
    evidence.check_identity(assignment_identity, with_hash=True)
    frozen = {key: original[key] for key in ("analysis_identity", "searches", "references")}
    frozen.update(
        schema=SCHEMA,
        scientific_model=MODEL,
        population=population,
        acceptance=ACCEPTANCE,
        accepted_counts=accepted_counts,
        original_inputs=original_identity,
        published_assignments=evidence.file_identity(paths["assignments.csv"]),
        historical_assignments=assignment_identity,
        probability_filter=evidence.file_identity(entrapment.__file__),
        file_relations=evidence.file_identity(relations.__file__),
        assignment_counts=measured,
        evidence=evidence.file_identity(paths["evidence_by_run.parquet"]),
        queries=evidence.file_identity(paths["queries.parquet"]),
        run_memberships=run_memberships,
        producer=evidence.file_identity(__file__),
        accepted_row_parser=evidence.file_identity(evidence.__file__),
        input_contract=evidence.file_identity(inputs.__file__),
        membership_semantics="Any qualifying assignment in the selected search per sample/norm and cohort norm; appended precedence partitions counts only. Filtered assignment table binds counts; original accepted TSVs bind membership and the additional probability filter.",
    )
    relations.atomic_complete(paths["INPUTS.json"], frozen, exclusive=True)
    print(json.dumps({"manifest": str(paths["INPUTS.json"].resolve()), "population": population}), flush=True)


if __name__ == "__main__":
    app()
