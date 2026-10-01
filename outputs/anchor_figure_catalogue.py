"""Bound human/cRAP exclusion using the completed spectrum-constrained queries."""

import csv
import fcntl
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger

from experiments.metaproteomics_explorations import figure_sources, species_contribution
from experiments.metaproteomics_explorations.dda_verification import REFERENCE_BASES
from outputs import anchor_mapping_runner as runner
from outputs.anchor_mapping_inputs import POPULATION

SCHEMA = "anchor_figure_catalogue/v2"
TABLE = "peptide_catalogue_presence.parquet"
COMPILER = Path("/mpcdf/soft/SLE_15/packages/x86_64/gcc/12.1.0/bin/g++")
SHARDS = 32
app = typer.Typer(no_args_is_help=True)


def _validate_mapping_manifests(scan: dict, reduction: dict, identities: dict) -> None:
    for record, schema in ((scan, "anchor_mapping_scan/v1"), (reduction, "anchor_mapping_reduction/v2")):
        if (
            record.get("schema") != schema
            or record.get("scientific_model") != runner.MODEL
            or record.get("execution_complete") is not True
        ):
            raise ValueError(f"Incomplete or incompatible mapping manifest: {schema}")
        if record.get("preparation_sha256") != identities["preparation"]["sha256"]:
            raise ValueError("Mapping completion is not bound to this preparation")


def _validate_mapping_reference(preparation: dict, scan: dict, reduction: dict, kind: str) -> None:
    entry = scan["references"][kind]
    if (
        not entry.get("execution_complete")
        or not entry.get("complete")
        or reduction["reference_search_completeness"].get(kind) is not True
    ):
        raise ValueError(f"Incomplete mapping reference: {kind}")
    if entry["identity"] != preparation["references"][kind]:
        raise ValueError("Mapping scan reference differs from preparation")
    records = entry["shard_files"]
    if len(records) != scan["shards"] or records != reduction["consumed_shards"][kind]:
        raise ValueError("Reduction did not consume every completed mapping shard")
    expected_paths = {
        str((Path(entry["directory"]) / f"shard_{index}.tsv").resolve()) for index in range(scan["shards"])
    }
    if {record["path"] for record in records} != expected_paths:
        raise ValueError("Duplicate or missing mapping shard identity")
    # The completed reduction binds the huge raw inputs; do not read them again.
    for record in records:
        runner.check_identity(record)
    stats_path = runner.check_identity(entry["stats_identity"], digest=True)
    if runner.read_json(stats_path) != entry["stats"] or entry["stats"].get("complete") is not True:
        raise ValueError("Mapping reference statistics disagree with completion")


def _bound_mapping(mapping: Path) -> tuple[dict, dict, dict, dict]:
    preparation = runner.checked_preparation(mapping)
    identities = {name: runner.identity(mapping / f"{name}.json") for name in ("preparation", "scan", "reduction")}
    scan = runner.read_json(mapping / "scan.json")
    reduction = runner.read_json(mapping / "reduction.json")
    _validate_mapping_manifests(scan, reduction, identities)
    if (
        reduction.get("scan_sha256") != identities["scan"]["sha256"]
        or scan.get("complete") is not True
        or scan.get("sample_fraction") != 1.0
    ):
        raise ValueError("Mapping requires the bound full-reference scan")
    if any(record.get("population") != POPULATION for record in (preparation, scan, reduction)):
        raise ValueError("Catalogue exclusion requires the full AN+ identification population")
    if (
        type(scan["shards"]) is not int
        or scan["shards"] < 1
        or set(scan["references"]) != {"uniref100", "uhgp90"}
        or set(reduction["consumed_shards"]) != {"uniref100", "uhgp90"}
        or preparation["owners"] != POPULATION["accepted_psms"]
        or sum(reduction["psm_counts"].values()) != preparation["owners"]
        or sum(reduction["peptide_counts"].values()) != POPULATION["peptide_count"]
    ):
        raise ValueError("AN+ mapping population or reference coverage differs")
    for kind in ("uniref100", "uhgp90"):
        _validate_mapping_reference(preparation, scan, reduction, kind)
    for name in ("mapping.sqlite", "queries.tsv", "mass_profile.tsv"):
        record = preparation["files"][name]
        runner.check_identity(record, digest=True)
        if name == "mapping.sqlite" and (mapping / name).resolve() != Path(record["path"]).resolve():
            raise ValueError("Mapping database is not the bound prepared database")
        identities[name] = record
    for name in ("peptide_maps.tsv", "psm_maps.tsv"):
        record = reduction["files"][name]
        if (mapping / name).resolve() != Path(record["path"]).resolve():
            raise ValueError(f"Unbound reduction output: {name}")
        runner.check_identity(record, digest=name == "peptide_maps.tsv")
        identities[name] = record
    if preparation["profile"] != runner.mass_profile():
        raise ValueError("Prepared chemistry differs from the current engine profile")
    return preparation, scan, reduction, identities


def _canonical_catalogue(original_root: Path, inputs: dict) -> tuple[dict, list[dict], str, dict]:
    partitions, filename = REFERENCE_BASES["uhgp90"]
    if tuple(partitions) != ("microbial.faa", "human.faa", "contaminant.faa"):
        raise ValueError("Canonical catalogue is not UHGP90 + human + cRAP")
    canonical = inputs["searches"]["uhgp90_standard"]
    if not canonical or set(canonical) != set(inputs["searches"]["uhgp90"]):
        raise ValueError("Canonical and AN searches must bind the same nonempty cohort")
    if set(canonical) != set(inputs["analysis_identity"]["cohort"]["samples"]):
        raise ValueError("Catalogue cohort differs from frozen analysis")
    backgrounds = [run["source_identity"]["files"]["background_fasta"] for run in canonical.values()]
    catalogue = backgrounds[0]
    if any(record != catalogue for record in backgrounds):
        raise ValueError("Canonical searches do not bind one identical catalogue")
    if Path(catalogue["path"]).resolve() != (original_root / "verification" / filename).resolve():
        raise ValueError("Canonical search catalogue is outside the original source")
    runner.check_identity(catalogue)
    components, concatenation = figure_sources._component_identities(
        [original_root / "reference" / name for name in partitions]
    )
    if components[0] != inputs["references"]["uhgp90"]:
        raise ValueError("Original microbial component differs from the frozen UHGP90")
    if sum(part["size"] for part in components) != catalogue["size"] or concatenation != catalogue["sha256"]:
        raise ValueError("Original components do not reconstruct the search background catalogue")
    return catalogue, components, concatenation, canonical


def _bound_catalogue(original_root: Path, preparation: dict) -> dict:
    # The new AN+ census and immutable original catalogue have distinct identities.
    manifest_path = runner.check_identity(preparation["input_manifest"], digest=True)
    cohort = runner.read_json(manifest_path)
    if cohort.get("schema") != "anplus_identification_inputs/v1" or cohort.get("population") != POPULATION:
        raise ValueError("Catalogue exclusion requires the new AN+ census manifest")
    original_path = runner.check_identity(cohort["original_inputs"], digest=True)
    if original_path.resolve() != (original_root / species_contribution.ORIGINAL_DIRECTORY / "INPUTS.json").resolve():
        raise ValueError("AN+ census does not bind the requested immutable original root")
    inputs = runner.read_json(original_path)
    species_contribution.validate_original_inputs(inputs)
    for key in ("references", "searches", "analysis_identity"):
        if cohort[key] != inputs[key]:
            raise ValueError(f"AN+ census changes the original provenance graph: {key}")
    if inputs["references"] != preparation["references"] or cohort["evidence"] != preparation["population_census"]:
        raise ValueError("Census or original references differ from completed preparation")
    catalogue, components, concatenation, canonical = _canonical_catalogue(original_root, inputs)
    return {
        "cohort_input_manifest": preparation["input_manifest"],
        "original_input_manifest": cohort["original_inputs"],
        "catalogue": catalogue,
        "components": components,
        "concatenation_sha256": concatenation,
        "canonical_runs": sorted(canonical),
        "component_checker": runner.identity(figure_sources.__file__),
    }


@dataclass(frozen=True)
class _CatalogueScanContext:
    threads: int
    state: dict
    completion: Path


def _scan_reference(
    binary: Path, preparation: dict, reference: dict, directory: Path, context: _CatalogueScanContext
) -> list[dict]:
    threads, state, completion = context.threads, context.state, context.completion
    directory.mkdir(parents=True)
    command = [
        str(binary),
        "--queries",
        preparation["files"]["queries.tsv"]["path"],
        "--mass-profile",
        preparation["files"]["mass_profile.tsv"]["path"],
        "--reference",
        reference["path"],
        "--reference-kind",
        "uhgp90",
        "--output",
        str(directory),
        "--threads",
        str(threads),
        "--shards",
        str(SHARDS),
        "--sample-fraction",
        "1.0",
    ]
    entry = {
        "identity": reference,
        "command": command,
        "directory": str(directory),
        "execution_complete": False,
        "complete": False,
    }
    state["references"][Path(reference["path"]).name] = entry
    runner.write_json(completion, state)
    runner.check_identity(reference, digest=True)
    started = time.perf_counter()
    with subprocess.Popen(  # noqa: S603 -- execute the source-hashed native engine with explicit file arguments
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    ) as process:
        for line in process.stdout:
            logger.info("catalogue {}: {}", Path(reference["path"]).name, line.rstrip())
        entry["returncode"] = process.wait()
    entry["wall_seconds"] = time.perf_counter() - started
    if entry["returncode"]:
        raise subprocess.CalledProcessError(entry["returncode"], command)
    stats = runner.read_json(directory / "stats.json")
    expected = {
        "reference_kind": "uhgp90",
        "size": reference["size"],
        "query_count": preparation["searchable_patterns"],
        "threads": threads,
        "shards": SHARDS,
        "sample_fraction": 1.0,
        "scan_mode": "full",
        "complete": True,
    }
    if (
        any(stats.get(key) != value for key, value in expected.items())
        or Path(stats["path"]).resolve() != Path(reference["path"]).resolve()
    ):
        raise ValueError("Human/cRAP engine completion does not match the requested full scan")
    records = [runner.identity(directory / f"shard_{index}.tsv") for index in range(SHARDS)]
    if list(directory.glob("*.part")):
        raise ValueError("Uncommitted human/cRAP scan products remain")
    runner.check_identity(reference, digest=True)
    entry.update(
        stats=stats,
        stats_identity=runner.identity(directory / "stats.json"),
        shard_files=records,
        execution_complete=True,
        complete=True,
    )
    runner.write_json(completion, state)
    return records


def _boolean(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"Invalid mapping boolean: {value!r}")
    return value == "True"


def _reduce_presence(
    mapping: Path, preparation: dict, reduction: dict, references: dict, database_path: Path
) -> tuple[pa.Table, dict]:
    db = runner.database(database_path, transient=True)
    try:
        db.execute(
            "ATTACH DATABASE ? AS prepared",
            (Path(preparation["files"]["mapping.sqlite"]["path"]).resolve().as_uri() + "?mode=ro",),
        )
        db.execute("PRAGMA prepared.cache_size=-4194304")
        db.execute("PRAGMA prepared.mmap_size=2147418112")
        db.executescript("""
            CREATE TABLE hits(kind TEXT NOT NULL, pattern_id INTEGER NOT NULL, taxid INTEGER NOT NULL,
                mass INTEGER NOT NULL, PRIMARY KEY(kind,pattern_id,taxid,mass));
            CREATE TABLE present(norm TEXT PRIMARY KEY);
        """)
        for entry in references.values():
            runner._ingest_hit_shards(db, "uhgp90", entry["shard_files"], SHARDS)
        if db.execute(
            "SELECT 1 FROM hits h LEFT JOIN prepared.patterns p USING(pattern_id) WHERE p.pattern_id IS NULL OR p.status!='ready' LIMIT 1"
        ).fetchone():
            raise ValueError("Human/cRAP engine emitted an unknown or unseeded pattern hit")
        # Every mass witness is retained. Union query windows never establish owner presence.
        db.executescript("""
            INSERT OR IGNORE INTO present
            SELECT o.norm FROM hits h JOIN prepared.windows w ON w.pattern_id=h.pattern_id
                AND h.mass BETWEEN w.low AND w.high
                JOIN prepared.owners o ON o.owner_id=w.owner_id AND o.pattern_id=w.pattern_id;
            CREATE TEMP TABLE owner_coverage AS
                SELECT o.norm,count(*) AS owners,min(p.status='ready') AS ready,
                    min(o.evidence_complete) AS evidence_complete
                FROM prepared.owners o JOIN prepared.patterns p USING(pattern_id) GROUP BY o.norm;
            CREATE UNIQUE INDEX owner_coverage_norm ON owner_coverage(norm);
            CREATE TEMP TABLE population_coverage AS
                SELECT p.norm,min(COALESCE(s.complete,0)=1 AND EXISTS(
                    SELECT 1 FROM prepared.owners o WHERE o.sample=p.sample AND o.source=p.source AND o.norm=p.norm)) AS complete
                FROM prepared.population p LEFT JOIN prepared.evidence_scope s USING(sample,source) GROUP BY p.norm;
            CREATE UNIQUE INDEX population_coverage_norm ON population_coverage(norm);
        """)
        if db.execute("SELECT count(*) FROM prepared.owners").fetchone()[0] != preparation["owners"]:
            raise ValueError("Prepared owner population differs from preparation completion")
        coverage = iter(
            db.execute("""
            SELECT p.norm,COALESCE(o.owners,0),COALESCE(o.ready,0),COALESCE(o.evidence_complete,0),
                p.complete,h.norm IS NOT NULL
            FROM population_coverage p LEFT JOIN owner_coverage o USING(norm) LEFT JOIN present h USING(norm)
            ORDER BY p.norm
        """)
        )
        rows = []
        counts = {
            "peptides": 0,
            "host_crap_present": 0,
            "host_crap_search_complete": 0,
            "host_crap_search_incomplete": 0,
            "present_search_incomplete": 0,
            "population_coverage_incomplete": 0,
            "owner_count": 0,
        }
        with (mapping / "peptide_maps.tsv").open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                prepared = next(coverage, None)
                if prepared is None or row["norm"] != prepared[0]:
                    raise ValueError("Peptide report does not contain exactly the prepared population in order")
                norm, owners, ready, evidence_complete, population_complete, present = prepared
                if int(row["owner_count"]) != owners or _boolean(row["population_coverage_complete"]) != bool(
                    population_complete
                ):
                    raise ValueError("Peptide report coverage disagrees with the prepared owners/population")
                complete = bool(owners and ready and evidence_complete and population_complete)
                if _boolean(row["search_complete"]) != complete or _boolean(row["uhgp_search_complete"]) != complete:
                    raise ValueError("Peptide report search completeness disagrees with owner eligibility")
                rows.append({"norm": norm, "host_crap_present": bool(present), "host_crap_search_complete": complete})
                counts["peptides"] += 1
                counts["owner_count"] += owners
                counts["host_crap_present"] += bool(present)
                counts["host_crap_search_complete"] += complete
                counts["host_crap_search_incomplete"] += not complete
                counts["present_search_incomplete"] += bool(present) and not complete
                counts["population_coverage_incomplete"] += not population_complete
        if (
            next(coverage, None) is not None
            or counts["peptides"] != sum(reduction["peptide_counts"].values())
            or counts["owner_count"] != preparation["owners"]
        ):
            raise ValueError("Human/cRAP reduction dropped frozen peptides or owners")
        return pa.Table.from_pylist(
            rows,
            schema=pa.schema(
                [
                    pa.field("norm", pa.string(), nullable=False),
                    pa.field("host_crap_present", pa.bool_(), nullable=False),
                    pa.field("host_crap_search_complete", pa.bool_(), nullable=False),
                ]
            ),
        ), counts
    finally:
        db.close()


def build_catalogue_presence(mapping: Path, original_root: Path, output: Path, threads: int = 8) -> dict:
    """Scan only bound human/cRAP components; never modify frozen inputs or mapping."""
    mapping, original_root, output = (Path(path).resolve() for path in (mapping, original_root, output))
    if output.is_relative_to(mapping) or output.is_relative_to(original_root) or mapping.is_relative_to(output):
        raise ValueError("Catalogue output must be separate from the mapping and frozen root")
    if type(threads) is not int or not 1 <= threads <= min(32, len(os.sched_getaffinity(0))):
        raise ValueError("Catalogue threads must be 1..32 and fit the allocated CPU affinity")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "catalogue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        csv.field_size_limit(sys.maxsize)
        completion = output / "CATALOGUE.json"
        # Deliberately no cache shortcut: a completed destination is immutable.
        if completion.exists() and runner.read_json(completion).get("execution_complete"):
            raise ValueError("Catalogue is already committed; use a fresh output directory (no unchecked cache reuse)")
        preparation, scan, reduction, identities = _bound_mapping(mapping)
        source = _bound_catalogue(original_root, preparation)
        binary, build = runner.compile_engine(COMPILER)
        for key in ("source_sha256", "binary_sha256", "flags"):
            if build[key] != scan["build"][key]:
                raise ValueError(f"Catalogue engine differs from the completed mapping engine: {key}")
        token = uuid.uuid4().hex
        state = {
            "schema": SCHEMA,
            "scientific_model": runner.MODEL,
            "population": preparation["population"],
            "execution_complete": False,
            "complete": False,
            "preparation_sha256": identities["preparation"]["sha256"],
            "reduction_sha256": identities["reduction"]["sha256"],
            "inputs": identities,
            "outputs": {},
            "source": source,
            "build": build,
            "engine": runner.identity(binary),
            "engine_source": runner.identity(runner.HERE / "anchor_mapping_engine.cpp"),
            "producer": runner.identity(__file__),
            "runner": runner.identity(runner.__file__),
            "profile": preparation["profile"],
            "references": {},
            "threads": threads,
            "shards": SHARDS,
            "sample_fraction": 1.0,
            "scan_id": token,
            "semantics": {
                "chemistry": "Prepared spectrum_constrained_mass_intervals/v1; fixed C carbamidomethylation, variable M oxidation and protein-N-terminal acetylation, at most three variable modifications; I/L normalized; unknown residues are barriers.",
                "mass": "All protein-compatible mass witnesses retained; prepared owner-specific isotope/ppm windows reapplied inclusively. Engine union windows are pruning only.",
                "presence": "Existential union over every prepared owner and both complete human/cRAP scans; TaxID0 is presence-only, not taxonomy.",
                "completeness": "Every owner must have a ready pattern and complete evidence, and every peptide population membership must be covered. Observed presence remains true for incomplete coverage; an incomplete false presence never certifies absence.",
                "catalogue": "Byte-exact UHGP90+human+cRAP components reconstruct the original canonical search background; only human and cRAP are scanned here.",
            },
        }
        database_path = output / f"catalogue.{token}.building.sqlite"
        temporary = output / f".{TABLE}.{token}.tmp"
        started = time.perf_counter()
        runner.write_json(completion, state)
        try:
            for reference in source["components"][1:]:
                _scan_reference(
                    binary,
                    preparation,
                    reference,
                    output / "scans" / token / Path(reference["path"]).stem,
                    _CatalogueScanContext(threads, state, completion),
                )
            table, counts = _reduce_presence(mapping, preparation, reduction, state["references"], database_path)
            pq.write_table(table, temporary)
            temporary.replace(output / TABLE)
            state.update(
                counts=counts, outputs={TABLE: runner.identity(output / TABLE)}, execution_complete=True, complete=True
            )
        except BaseException as error:
            state["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            state["elapsed_seconds"] = time.perf_counter() - started
            runner.write_json(completion, state)
            temporary.unlink(missing_ok=True)
            database_path.unlink(missing_ok=True)
            runner._remove_sqlite_sidecars(database_path)
        return state


@app.command()
def build(
    mapping: Path = typer.Option(...),
    original_root: Path = typer.Option(...),
    output: Path = typer.Option(...),
    threads: int = typer.Option(8, min=1, max=32),
) -> None:
    build_catalogue_presence(mapping, original_root, output, threads)


if __name__ == "__main__":
    app()
