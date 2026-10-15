"""Reaggregate immutable observation-local mapping for an exact filtered cohort."""

import json
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils import entrapment
from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import figure5_search_results as results
from experiments.metaproteomics_explorations import figure5_taxonomy as taxonomy
from experiments.metaproteomics_explorations import figure_sources, isobaric_taxonomy, species_contribution
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import package_mapping_figures as figure_data
from experiments.metaproteomics_explorations import package_mapping_queries as queries
from experiments.metaproteomics_explorations import package_mapping_reduce as reduction
from experiments.metaproteomics_explorations import taxonomy_summary as taxonomy_io
from outputs import anchor_figure_data as figure_tables
from outputs import anchor_mapping_runner as runner

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
_KEYS = ("sample", "spectrum")
_SIGNATURES = ("norm", "form_id", "bag_query_id", "bag_status")
_MEMBERSHIP = reduction.MEMBERSHIP_SCHEMA
SUBSET_SCHEMA = "figure5_taxonomy_subset_preparation/v1"


def _producers() -> dict:
    return {
        name: runner.identity(path)
        for name, path in {
            "refresh": __file__,
            "reporting": results.__file__,
            "file_relations": files.__file__,
            "reduction": reduction.__file__,
            "taxonomy_summary": taxonomy_io.__file__,
            "figure_data": figure_data.__file__,
            "taxonomy": taxonomy.__file__,
            "psm_probability": entrapment.__file__,
            "queries": queries.__file__,
            "native_runner": runner.__file__,
            "figure_tables": figure_tables.__file__,
            "isobaric_taxonomy": isobaric_taxonomy.__file__,
            "species_contribution": species_contribution.__file__,
            "figure_sources": figure_sources.__file__,
        }.items()
    }


def _checked_producers(checks: reduction._Identities) -> dict:
    producers = _producers()
    for record in producers.values():
        checks.check(record, digest=True)
    return producers


def _recheck(checks: reduction._Identities) -> None:
    checks.recheck()
    for record, _, _physical in checks.checked.values():
        runner.check_identity(record, digest=True)
    checks.recheck()


def _relation(path: Path, keys: tuple[str, ...] = ()) -> files.Relation:
    with pq.ParquetFile(path) as parquet:
        return files.Relation((path,), parquet.schema_arrow, keys, parquet.metadata.num_rows)


def _unique(path: Path, keys: tuple[str, ...], output: Path, memory_bytes: int) -> files.Relation:
    result = files.external_sort(path, output, keys, memory_bytes=memory_bytes, unique=True)
    if result.rows != _relation(path).rows:
        raise ValueError(f"Duplicated exact identity in {path}")
    return result


def _selected_observations(path: Path, output: Path, *, qualifying: bool) -> int:
    def batches() -> Iterator[pa.Table]:
        with pq.ParquetFile(path) as parquet:
            if not parquet.schema_arrow.equals(results.OBS_SCHEMA):
                raise ValueError("Historical and refreshed observations must use the exact typed report schema")
            for batch in parquet.iter_batches(batch_size=8192):
                selected = pa.Table.from_batches([batch]).filter(
                    pc.equal(batch.column("search_name"), "pooled_augmented")
                )
                for row in selected.select(["accepted", "target", "psm_raw"]).to_pylist():
                    if row["accepted"] is not True or row["target"] is not True:
                        raise ValueError("Pooled observations contain an unaccepted or decoy owner")
                    if qualifying and not entrapment.passes_percolator_probability(
                        json.loads(row["psm_raw"])["Probability"]
                    ):
                        raise ValueError("Refreshed taxonomy contains a PSM below Probability >= 0.99")
                yield selected

    return files.write_batches(output, results.OBS_SCHEMA, batches())


def _exact_subset(current: Path, previous: Path) -> int:
    """Compare ordered complete rows while retaining only two Arrow batches."""
    old_batches = iter(files.scan_batches(previous, batch_size=8192))
    old_batch, matched = next(old_batches, None), 0
    for batch in files.scan_batches(current, batch_size=8192):
        ids = batch.column("observation_id")
        if ids.null_count or pc.any(pc.equal(ids, "")).as_py():
            raise ValueError("Missing exact observation identity")
        offset = 0
        while offset < len(batch):
            if old_batch is None:
                raise ValueError("Refreshed observation differs from its exact immutable historical row")
            old_ids = old_batch.column("observation_id")
            if old_ids.null_count:
                raise ValueError("Historical observation has a missing exact identity")
            last = old_ids[-1]
            count = pc.sum(pc.cast(pc.less_equal(ids.slice(offset), last), pa.int64())).as_py() or 0
            if count:
                portion = batch.slice(offset, count)
                positions = pc.index_in(portion.column("observation_id"), value_set=old_ids)
                if positions.null_count or not portion.equals(old_batch.take(positions)):
                    raise ValueError("Refreshed observation differs from its exact immutable historical row")
                offset += count
                matched += count
            if offset < len(batch):
                old_batch = next(old_batches, None)
    return matched


def _owner_keys(path: Path, output: Path) -> int:
    schema = pa.schema(
        [("sample", pa.string()), ("spectrum", pa.string()), ("new_norm", pa.string()), ("new_source", pa.string())]
    )

    def batches() -> Iterator[pa.Table]:
        for batch in files.scan_batches(path, batch_size=8192):
            reference = batch.column("primary_reference_assignment")
            appended = batch.column("primary_appended_assignment")
            unresolved = batch.column("primary_unresolved_assignment")
            if (
                reference.null_count
                or appended.null_count
                or unresolved.null_count
                or pc.any(unresolved).as_py()
                or not pc.all(pc.xor(reference, appended)).as_py()
            ):
                raise ValueError("Refreshed owner has ambiguous or unresolved primary source")
            yield pa.table(
                {
                    "sample": batch.column("run"),
                    "spectrum": batch.column("spectrum"),
                    "new_norm": batch.column("normalized_sequence"),
                    "new_source": pc.if_else(appended, "appended", "catalogue"),
                },
                schema=schema,
            )

    return files.write_batches(output, schema, batches())


def _retain_owners(current: Path, previous: Path, output: Path, work: Path, memory_bytes: int) -> int:
    left = _unique(current, _KEYS, work / "current.keys.parquet", memory_bytes)
    right = _unique(previous, _KEYS, work / "historical.owners.parquet", memory_bytes)
    if not right.schema.equals(reduction.OWNER_SCHEMA):
        raise ValueError("Historical owner outcomes have a different scientific schema")
    schema = pa.schema([*reduction.OWNER_SCHEMA, ("new_norm", pa.string()), ("new_source", pa.string())])
    joined = files.merge_join(left, right, _KEYS, _KEYS, schema, how="inner", memory_bytes=memory_bytes)

    def checked() -> Iterator[pa.Table]:
        for batch in joined:
            if (
                not pc.all(pc.equal(batch.column("norm"), batch.column("new_norm"))).as_py()
                or not pc.all(pc.equal(batch.column("source"), batch.column("new_source"))).as_py()
            ):
                raise ValueError("Retained owner changed its exact sequence or primary source")
            yield pa.Table.from_batches([batch]).select(reduction.OWNER_SCHEMA.names)

    rows = files.write_batches(output, reduction.OWNER_SCHEMA, checked())
    if rows != left.rows:
        raise ValueError("Historical mapping does not cover every qualifying owner")
    return rows


def _signature_changes(previous: Path, current: Path, output: Path, work: Path, memory_bytes: int) -> None:
    signature_schema = pa.schema([reduction.OWNER_SCHEMA.field(name) for name in _SIGNATURES])
    relations = []
    for name, source in (("old", previous), ("new", current)):
        relations.append(
            files.external_sort(
                source,
                work / f"{name}.signatures.parquet",
                _SIGNATURES,
                schema=signature_schema,
                memory_bytes=memory_bytes,
                unique=True,
            )
        )
    missing = files.merge_join(
        relations[0],
        relations[1],
        _SIGNATURES,
        _SIGNATURES,
        signature_schema,
        how="left_anti",
        nulls_equal=True,
        memory_bytes=memory_bytes,
    )
    files.sort_relation(
        (pa.Table.from_batches([batch]).select(["norm"]) for batch in missing),
        pa.schema([("norm", pa.string())]),
        ("norm",),
        output,
        memory_bytes=memory_bytes,
        unique=True,
    )


def _invalid_bounds(  # noqa: PLR0913 -- explicit finite source and sort resources
    owners: Path, previous_peptides: Path, changes: Path, output: Path, work: Path, memory_bytes: int
) -> dict:
    selected_schema = pa.schema([("norm", pa.string()), ("invalid_taxid_count", pa.int64())])
    selected = files.external_sort(
        owners, work / "invalid.owners.parquet", ("norm",), schema=selected_schema, memory_bytes=memory_bytes
    )
    max_schema = pa.schema([("norm", pa.string()), ("invalid_max", pa.int64())])
    maxima = reduction._aggregate_batches(
        files.scan_batches(selected), ("norm",), selected_schema, {"invalid_taxid_count": "max"}
    )
    files.write_batches(
        work / "invalid.max.parquet", max_schema, (batch.rename_columns(max_schema.names) for batch in maxima)
    )
    old = queries.project(
        previous_peptides, work / "invalid.old.raw.parquet", {"norm": "old_norm", "invalid_taxid_count": "old_invalid"}
    )
    old = _unique(old, ("old_norm",), work / "invalid.old.parquet", memory_bytes)
    schema = pa.schema([*max_schema, ("old_invalid", pa.int64())])
    joined = files.merge_join(
        _relation(work / "invalid.max.parquet", ("norm",)),
        old,
        ("norm",),
        ("old_norm",),
        schema,
        how="left",
        memory_bytes=memory_bytes,
    )
    files.write_batches(work / "invalid.joined.parquet", schema, joined)
    changed = queries.project(changes, work / "changed.keys.parquet", {"norm": "changed_norm"})
    changed_schema = pa.schema([*schema, ("changed_norm", pa.string())])
    joined = files.merge_join(
        _relation(work / "invalid.joined.parquet", ("norm",)),
        _relation(changed, ("changed_norm",)),
        ("norm",),
        ("changed_norm",),
        changed_schema,
        how="left",
        memory_bytes=memory_bytes,
    )
    final_schema = pa.schema(
        [("norm", pa.string()), ("invalid_taxid_count", pa.int64()), ("requires_raw_taxids", pa.bool_())]
    )
    totals = {"norms": 0, "invalid_exception_norms": 0, "changed_query_union_norms": 0}

    def rows() -> Iterator[dict]:
        for batch in joined:
            for row in batch.to_pylist():
                lower, upper = row["invalid_max"], row["old_invalid"]
                if type(lower) is not int or type(upper) is not int or not 0 <= lower <= upper:
                    raise ValueError("Retained invalid-taxonomy bound contradicts historical peptide union")
                changed = row["changed_norm"] is not None
                ambiguous = bool(lower and lower < upper and changed)
                totals["norms"] += 1
                totals["invalid_exception_norms"] += ambiguous
                totals["changed_query_union_norms"] += changed
                yield {
                    "norm": row["norm"],
                    "invalid_taxid_count": 0 if lower == 0 else upper,
                    "requires_raw_taxids": ambiguous,
                }

    files.write_rows(output, final_schema, rows())
    return totals


def _source(source: Path, checks: reduction._Identities) -> tuple[dict, dict, dict, dict]:
    complete_path = source / "COMPLETE.json"
    checks.check(runner.identity(complete_path), digest=True)
    complete = runner.read_json(complete_path)
    if complete["schema"] != "figure5_intact_taxonomy/v1" or complete["status"] != "complete":
        raise ValueError("Historical taxonomy is not a completed scientific result")
    records = {}
    for name in ("preparation", "reduction", "native_results", "scan"):
        records[name] = runner.read_json(checks.check(complete["inputs"][name], digest=True))
    preparation, reduced, reporting, scan = (
        records[name] for name in ("preparation", "reduction", "native_results", "scan")
    )
    if (
        any(
            item["scientific_model"] != queries.MODEL or item["policy"] != queries.POLICY
            for item in (preparation, reduced, scan)
        )
        or preparation["complete"] is not True
        or any(reduced[name] is not True for name in ("complete", "execution_complete"))
        or any(scan[name] is not True for name in ("complete", "execution_complete", "queries_consumed"))
        or reduced["preparation"] != complete["inputs"]["preparation"]
        or reduced["scan"] != complete["inputs"]["scan"]
    ):
        raise ValueError("Historical owner mapping has inconsistent or incomplete scientific provenance")
    inputs = runner.read_json(checks.check(preparation["cohort_input_manifest"], digest=True))
    if inputs["native_results"] != complete["inputs"]["native_results"]:
        raise ValueError("Historical annotated owners bind another accepted observation population")
    return complete, preparation, reduced, reporting


def audit(run_root: Path, source_taxonomy: Path, output: Path, *, memory_gb: int = 8) -> dict:
    """Prove exact retained owners and measure non-composable invalid TaxID unions.

    Parameters
    ----------
    run_root : pathlib.Path
        Completed confidence-filtered reporting generation.
    source_taxonomy : pathlib.Path
        Immutable complete original observation-local mapping and evidence.
    output : pathlib.Path
        Fresh private audit directory, never a historical bundle.
    memory_gb : int
        Maximum memory per bounded external sort.

    Returns
    -------
    dict
        Exact subset proof, typed retained owner rows and invalid-count bounds.
    """
    started = time.perf_counter()
    if memory_gb < 1:
        raise ValueError("Taxonomy refresh requires a positive sort memory budget")
    results.validate_refresh_preparation(run_root)
    results.validate_refreshed_report(run_root, "pooled_augmented")
    output.mkdir(parents=True, exist_ok=False)
    configure_logging(output / "audit.log")
    checks = reduction._Identities()
    producers = _checked_producers(checks)
    _complete, preparation, reduced, historical_reporting = _source(source_taxonomy, checks)
    current_path = run_root / "reporting/pooled/COMPLETE.json"
    current = runner.read_json(checks.check(runner.identity(current_path), digest=True))
    if current["status"] != "complete" or current["schema"] != results.RESULTS_SCHEMA:
        raise ValueError("Fresh pooled reporting is incomplete")
    if current["inputs"]["prepared"] != runner.identity(run_root / "PREPARED.json"):
        raise ValueError("Fresh pooled reporting belongs to another preparation")
    memory_bytes = memory_gb * 1024**3
    with TemporaryDirectory(prefix="figure5-taxonomy-audit-") as temporary:
        work = Path(temporary)
        for label, reporting, qualifying in (("old", historical_reporting, False), ("new", current, True)):
            source = checks.check(reporting["outputs"]["pooled_observations"], digest=True)
            selected = work / f"{label}.observations.parquet"
            _selected_observations(source, selected, qualifying=qualifying)
            _unique(selected, ("observation_id",), work / f"{label}.ordered.parquet", memory_bytes)
        retained = _exact_subset(work / "new.ordered.parquet", work / "old.ordered.parquet")
        _owner_keys(work / "new.ordered.parquet", work / "current.keys.raw.parquet")
        original = checks.check(reduced["files"]["owner_outcomes.parquet"], digest=True)
        peptides = checks.check(reduced["files"]["peptide_maps.parquet"], digest=True)
        if _relation(original).rows != preparation["population"]["owners"]:
            raise ValueError("Historical owner rows disagree with the complete prepared census")
        owners = output / "retained_owners.parquet"
        measured = _retain_owners(work / "current.keys.raw.parquet", original, owners, work, memory_bytes)
        if measured != retained:
            raise ValueError("Filtered observations and retained mapped owners disagree")
        _signature_changes(original, owners, work / "changed.norms.parquet", work, memory_bytes)
        totals = _invalid_bounds(
            owners, peptides, work / "changed.norms.parquet", output / "invalid_bounds.parquet", work, memory_bytes
        )
        _recheck(checks)
    record = {
        "schema": "figure5_taxonomy_subset_audit/v1",
        "status": "complete",
        "scientific_model": queries.MODEL,
        "policy": queries.POLICY,
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
        "inputs": {
            "historical_taxonomy": runner.identity(source_taxonomy / "COMPLETE.json"),
            "current_results": runner.identity(current_path),
            "current_prepared": runner.identity(run_root / "PREPARED.json"),
        },
        "owners": retained,
        **totals,
        "outputs": {
            name: runner.identity(output / name) for name in ("retained_owners.parquet", "invalid_bounds.parquet")
        },
        "reuse": "Exact full observation rows; immutable observation-local norm/form/bag mapping; no peptide-name-only reuse.",
        "producers": producers,
        "consumed_inputs": [record for record, _, _physical in checks.checked.values()],
        "elapsed_seconds": time.perf_counter() - started,
    }
    files.atomic_complete(output / "COMPLETE.json", record)
    logger.info(
        "Exact retained mapping: {:,} owners, {:,} peptides, {:,} invalid-taxonomy exceptions",
        retained,
        totals["norms"],
        totals["invalid_exception_norms"],
    )
    return record


def _aggregate_owners(  # noqa: C901, PLR0913 -- exact bounded union and completeness checks
    owners: Path, bounds: Path, preparation: dict, output: Path, work: Path, memory_bytes: int
) -> int:
    taxa = work / "owner_lca_taxa.parquet"
    taxa_schema = pa.schema([("taxid", pa.int64())])
    files.write_batches(
        taxa,
        taxa_schema,
        (
            pa.Table.from_batches([batch]).filter(pc.is_valid(batch.column(0))).rename_columns(["taxid"])
            for batch in files.scan_batches(owners, columns=["known_hit_lca"])
        ),
    )
    ordered_owners = files.external_sort(owners, work / "owners.norm.parquet", ("norm",), memory_bytes=memory_bytes)
    aggregate_schema = pa.schema(
        [
            ("norm", pa.string()),
            ("owner_count", pa.int64()),
            ("catalogue", pa.bool_()),
            ("appended", pa.bool_()),
            ("search_complete", pa.bool_()),
            ("uniref_hit", pa.bool_()),
            ("uhgp90_hit", pa.bool_()),
            ("host_crap_present", pa.bool_()),
            ("min_rank", pa.int64()),
            ("max_rank", pa.int64()),
            ("valid_owner_lcas", pa.int64()),
        ]
    )
    with taxonomy_io.TaxonomySummary(preparation, [taxa], work, memory_bytes) as attribution:

        def ranked() -> Iterator[pa.Table]:
            for batch in files.scan_batches(ordered_owners, batch_size=8192):
                for name in figure_data.BOOLEAN_COLUMNS:
                    if name in batch.schema.names and batch.column(name).null_count:
                        raise ValueError("Historical owner has a missing scientific completion field")
                if not pc.all(batch.column("population_coverage_complete")).as_py():
                    raise ValueError("Historical owner mapping has incomplete population coverage")
                known = batch.column("known_hit_lca")
                valid = pc.is_valid(known).to_numpy(zero_copy_only=False)
                ranks = np.zeros(len(batch), dtype=np.int64)
                selected = known.filter(pa.array(valid))
                if len(selected):
                    mapped = attribution.ranks(selected)
                    if mapped.null_count:
                        raise ValueError("Historical known LCA is invalid in its frozen taxonomy")
                    ranks[valid] = mapped.to_numpy(zero_copy_only=True)
                rank_array = pa.array(ranks, mask=~valid)
                yield pa.table(
                    {
                        "norm": batch.column("norm"),
                        "owner_count": pa.repeat(1, len(batch)),
                        "catalogue": pc.equal(batch.column("source"), "catalogue"),
                        "appended": pc.equal(batch.column("source"), "appended"),
                        **{
                            name: batch.column(name)
                            for name in ("search_complete", "uniref_hit", "uhgp90_hit", "host_crap_present")
                        },
                        "min_rank": rank_array,
                        "max_rank": rank_array,
                        "valid_owner_lcas": pa.array(valid.astype(np.int64)),
                    },
                    schema=aggregate_schema,
                )

        operations = dict.fromkeys(("catalogue", "appended", "uniref_hit", "uhgp90_hit", "host_crap_present"), "max")
        operations.update(
            owner_count="sum", search_complete="min", min_rank="min", max_rank="max", valid_owner_lcas="sum"
        )
        aggregated = work / "peptide_owner_summaries.parquet"
        files.write_batches(
            aggregated,
            aggregate_schema,
            reduction._aggregate_batches(ranked(), ("norm",), aggregate_schema, operations),
        )
        schema = pa.schema(
            [*aggregate_schema, ("invalid_taxid_count", pa.int64()), ("requires_raw_taxids", pa.bool_())]
        )
        joined = files.merge_join(
            _relation(aggregated, ("norm",)),
            _relation(bounds, ("norm",)),
            ("norm",),
            ("norm",),
            schema,
            how="left",
            memory_bytes=memory_bytes,
        )

        def rows() -> Iterator[dict]:
            for batch in joined:
                for row in batch.to_pylist():
                    if row["requires_raw_taxids"] is not False or row["invalid_taxid_count"] is None:
                        raise ValueError("A retained invalid TaxID union requires complete raw evidence")
                    invalid = row["invalid_taxid_count"]
                    assessed = attribution.assessment(
                        row["min_rank"], row["max_rank"], invalid, row["valid_owner_lcas"] + invalid
                    )
                    if assessed["uniref_hit"] != row["uniref_hit"]:
                        raise ValueError("Historical owner LCAs do not exhaust the declared UniRef evidence")
                    references = {
                        name
                        for name, enabled in (("uhgp90", row["uhgp90_hit"]), ("human", row["host_crap_present"]))
                        if enabled
                    }
                    outcome = reduction._outcome(assessed, references, search_complete=row["search_complete"])
                    yield {**{name: row[name] for name in ("norm", "catalogue", "appended", "owner_count")}, **outcome}

        return files.write_rows(output, reduction.PEPTIDE_SCHEMA, rows(), batch_size=8192)


def _memberships(owners: Path, output: Path, work: Path, memory_bytes: int) -> int:
    def values() -> Iterator[pa.Table]:
        for batch in files.scan_batches(owners, columns=["sample", "norm", "source"]):
            yield pa.table(
                {
                    "sample": batch.column("sample"),
                    "norm": batch.column("norm"),
                    "catalogue": pc.equal(batch.column("source"), "catalogue"),
                    "appended": pc.equal(batch.column("source"), "appended"),
                },
                schema=_MEMBERSHIP,
            )

    ordered = files.sort_relation(
        values(), _MEMBERSHIP, ("sample", "norm"), work / "membership.ordered.parquet", memory_bytes=memory_bytes
    )
    return files.write_batches(
        output,
        _MEMBERSHIP,
        reduction._aggregate_batches(
            files.scan_batches(ordered), ("sample", "norm"), _MEMBERSHIP, {"catalogue": "max", "appended": "max"}
        ),
    )


def _population(owners: Path, peptides: Path) -> tuple[dict, dict]:
    counts = Counter()
    for batch in files.scan_batches(owners, columns=["source"]):
        for row in pc.value_counts(batch.column(0)).to_pylist():
            counts[row["values"]] += row["counts"]
    norms = Counter()
    for batch in files.scan_batches(peptides, columns=["catalogue", "appended"]):
        norms["total"] += len(batch)
        for name in ("catalogue", "appended"):
            norms[name] += pc.sum(pc.cast(batch.column(name), pa.int64())).as_py() or 0
    population = {
        "kind": "anplus_identifications",
        "search_arm": "uhgp90",
        "peptide_count": norms["total"],
        "accepted_psms": sum(counts.values()),
        "catalogue_psms": counts["catalogue"],
        "appended_psms": counts["appended"],
    }
    prepared = {
        "norms": norms["total"],
        "owners": sum(counts.values()),
        "population_coverage_complete": True,
        "sources": {name: {"norms": norms[name], "owners": counts[name]} for name in ("catalogue", "appended")},
    }
    return population, prepared


def refresh(
    run_root: Path,
    source_taxonomy: Path,
    output: Path,
    *,
    memory_gb: int = 8,
    food_catalogue: Path = taxonomy.DEFAULT_FOOD_CATALOGUE,
) -> dict:
    """Publish fresh cohort taxonomy from exact immutable owner-local evidence.

    Parameters
    ----------
    run_root, source_taxonomy, output : pathlib.Path
        Refreshed report generation, complete immutable original mapping, and a
        fresh private working destination. Publication to shared storage follows
        successful completion of the whole directory.
    memory_gb : int
        Bound for each external-sort stage and additional taxonomy caching.
    food_catalogue : pathlib.Path
        Frozen reviewed finite food species selection.

    Returns
    -------
    dict
        Figure-compatible complete taxonomy and its explicit subset derivation.
    """
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    audit_record = audit(run_root, source_taxonomy, output / "audit", memory_gb=memory_gb)
    if audit_record["invalid_exception_norms"]:
        raise ValueError("Filtered taxonomy has ambiguous invalid TaxID unions; complete raw evidence is required")
    checks = reduction._Identities()
    producers = _checked_producers(checks)
    complete, historical, _reduced, _reporting = _source(source_taxonomy, checks)
    audit_path = output / "audit/COMPLETE.json"
    checks.check(runner.identity(audit_path), digest=True)
    owners = checks.check(audit_record["outputs"]["retained_owners.parquet"], digest=True)
    bounds = checks.check(audit_record["outputs"]["invalid_bounds.parquet"], digest=True)
    for record in audit_record["consumed_inputs"]:
        checks.check(record, digest=True)
    for name in ("nodes", "names"):
        checks.check(historical["references"][name], digest=True)
    for record in historical["auxiliary_taxonomy"].values():
        checks.check(record, digest=True)
    prepared, reduced, data = output / "preparation", output / "reduction", output / "data"
    prepared.mkdir()
    reduced.mkdir()
    memory_bytes = memory_gb * 1024**3
    with TemporaryDirectory(prefix="figure5-taxonomy-refresh-") as temporary:
        work = Path(temporary)
        peptides = reduced / "peptide_maps.parquet"
        _aggregate_owners(owners, bounds, historical, peptides, work, memory_bytes)
        memberships = reduced / "memberships.parquet"
        membership_count = _memberships(owners, memberships, work, memory_bytes)
        owner_destination = reduced / "owner_outcomes.parquet"
        files.external_sort(owners, owner_destination, ("owner_id",), memory_bytes=memory_bytes)
    population, prepared_population = _population(owner_destination, peptides)
    query_membership = output / "queries.parquet"
    files.write_batches(
        query_membership,
        pa.schema([("norm", pa.string()), ("catalogue", pa.bool_()), ("appended", pa.bool_())]),
        files.scan_batches(peptides, columns=["norm", "catalogue", "appended"]),
    )
    current_results = runner.identity(run_root / "reporting/pooled/COMPLETE.json")
    inputs = {
        "schema": "figure5_taxonomy_subset_inputs/v1",
        "scientific_model": queries.MODEL,
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
        "population": population,
        "queries": runner.identity(query_membership),
        "evidence": runner.identity(memberships),
        "native_results": current_results,
        "prepared_searches": runner.identity(run_root / "PREPARED.json"),
        "coverage_audit": runner.identity(audit_path),
        "historical_taxonomy": audit_record["inputs"]["historical_taxonomy"],
    }
    runner.write_json(output / "INPUTS.json", inputs)
    preparation = {
        "schema": SUBSET_SCHEMA,
        "scientific_model": queries.MODEL,
        "policy": queries.POLICY,
        "complete": True,
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
        "population": prepared_population,
        "cohort_input_manifest": runner.identity(output / "INPUTS.json"),
        "references": historical["references"],
        "auxiliary_taxonomy": historical["auxiliary_taxonomy"],
        "historical_preparation": complete["inputs"]["preparation"],
        "coverage_audit": runner.identity(audit_path),
        "producers": producers,
    }
    runner.write_json(prepared / "PREPARATION.json", preparation)
    owner_summary, peptide_summary = Counter(), Counter()
    owner_count = reduction._summarize_file(owner_destination, owner_summary)
    peptide_count = reduction._summarize_file(peptides, peptide_summary)
    reduction_record = {
        "schema": "package_mapping_reduction/v1",
        "scientific_model": queries.MODEL,
        "policy": queries.POLICY,
        "complete": True,
        "execution_complete": True,
        "method": "exact_retained_owner_lca_union/v1",
        "population": prepared_population,
        "preparation": runner.identity(prepared / "PREPARATION.json"),
        "scan": complete["inputs"]["scan"],
        "coverage_audit": runner.identity(audit_path),
        "historical_reduction": complete["inputs"]["reduction"],
        "files": {
            name: runner.identity(reduced / name)
            for name in ("owner_outcomes.parquet", "peptide_maps.parquet", "memberships.parquet")
        },
        "owners": owner_count,
        "peptides": peptide_count,
        "memberships": membership_count,
        "owner_summary": dict(owner_summary),
        "peptide_summary": dict(peptide_summary),
        "producers": producers,
    }
    runner.write_json(reduced / "REDUCTION.json", reduction_record)
    figure_data.build_figure_data(prepared, reduced, data)
    local = pd.read_parquet(data / "peptides_by_run.parquet", columns=["sample", "norm", "catalogue", "appended"])
    local.to_parquet(data / "fig5_identifications_by_run.parquet", index=False)
    food = taxonomy._food_counts(data, food_catalogue)
    results.validate_refresh_preparation(run_root)
    results.validate_refreshed_report(run_root, "pooled_augmented")
    _recheck(checks)
    record = {
        "schema": "figure5_intact_taxonomy/v1",
        "status": "complete",
        "complete": True,
        "execution_complete": True,
        "scientific_model": queries.MODEL,
        "policy": queries.POLICY,
        "acceptance": audit_record["acceptance"],
        "method": reduction_record["method"],
        "qualification": "Exact retained observation-local mapping reaggregated; incomplete search and invalid taxonomy remain explicit.",
        "inputs": {
            "prepared": runner.identity(run_root / "PREPARED.json"),
            "native_results": current_results,
            "preparation": runner.identity(prepared / "PREPARATION.json"),
            "scan": complete["inputs"]["scan"],
            "reduction": runner.identity(reduced / "REDUCTION.json"),
            "data": runner.identity(data / "DATA.json"),
            "historical_taxonomy": audit_record["inputs"]["historical_taxonomy"],
            "coverage_audit": runner.identity(audit_path),
            "food": food,
        },
        "outputs": {label: runner.identity(data / name) for label, name in taxonomy.OUTPUTS.items()},
        "population": population,
        "producers": producers,
        "elapsed_seconds": time.perf_counter() - started,
    }
    files.atomic_complete(output / "COMPLETE.json", record)
    return record


@app.command("refresh")
def refresh_cli(  # noqa: PLR0913 -- explicit scientific inputs, resources and publication destination
    run_root: Path = typer.Option(..., exists=True),
    source_taxonomy: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
    memory_gb: int = typer.Option(8, min=1),
    food_catalogue: Path = typer.Option(taxonomy.DEFAULT_FOOD_CATALOGUE, exists=True),
    publish_to: Path | None = typer.Option(None),
) -> None:
    """Reaggregate the full qualifying cohort in fresh private storage."""
    refresh(run_root, source_taxonomy, output, memory_gb=memory_gb, food_catalogue=food_catalogue)
    if publish_to is not None:
        files.publish_completed_directory(output, publish_to)


@app.command("audit")
def audit_cli(
    run_root: Path = typer.Option(..., exists=True),
    source_taxonomy: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
    memory_gb: int = typer.Option(8, min=1),
) -> None:
    """Audit the exact accepted-observation subset without reading a database."""
    audit(run_root, source_taxonomy, output, memory_gb=memory_gb)


if __name__ == "__main__":
    app()
