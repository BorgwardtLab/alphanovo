"""Isolated spectrum-constrained mapping orchestration; never modifies published maps."""

import csv
import fcntl
import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import TextIO

import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alphabase.constants.atom import MASS_H2O
from loguru import logger

from alphanovo.utils.mass_equivalent import AA_MASS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT
from experiments.metaproteomics_explorations.isobaric_taxonomy import _common_ancestor, _load_taxonomy, _Taxonomy
from outputs.anchor_mapping_inputs import POPULATION, SEARCH_ARM, SOURCES, load_manifest

app = typer.Typer(no_args_is_help=True)
HERE = Path(__file__).resolve().parent
BUILD_ROOT = OUTPUT_ROOT
AUDIT = OUTPUT_ROOT / "isobaric_mapping_audit/summary.json"
MODEL = "spectrum_constrained_mass_intervals/v1"
SCALE = 1_000_000_000
QUERY_HEADER = ["pattern_id", "seed", "seed_interval", "interval_mass_units", "precursor_windows"]
HIT_HEADER = [
    "pattern_id",
    "taxid",
    "neutral_mass_units",
    "protein",
    "start",
    "end",
    "oxidations",
    "acetylated",
    "occurrences",
]
REDUCTION_COMMIT_SHARDS = 128
EVIDENCE_FIELDS = {
    "sample": pa.string(),
    "source": pa.string(),
    "spectrum": pa.string(),
    "search_arm": pa.string(),
    "native_scan": pa.int64(),
    "charge": pa.int64(),
    "norm": pa.string(),
    "sequence": pa.string(),
    "mods": pa.string(),
    "mod_sites": pa.string(),
    "pattern": pa.string(),
    "bond_mask": pa.list_(pa.bool_()),
    "interval_sequences": pa.list_(pa.string()),
    "interval_mass_units": pa.list_(pa.int64()),
    "observed_neutral_mass": pa.float64(),
    "calculated_neutral_mass": pa.float64(),
}


def log_to(output: Path, command: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, enqueue=False)
    logger.add(output / f"{command}.log", enqueue=False)


def sha256(path: Path | str) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path: Path | str, *, digest: bool = True) -> dict:
    path = Path(path).resolve()
    stat = path.stat()
    result = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if digest:
        result["sha256"] = sha256(path)
    return result


def check_identity(record: dict, *, digest: bool = False) -> Path:
    path = Path(record["path"])
    stat = path.stat()
    for name, value in (("size", stat.st_size), ("mtime_ns", stat.st_mtime_ns)):
        if name in record and record[name] != value:
            raise ValueError(f"Frozen {name} changed: {path}")
    if digest and sha256(path) != record["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def check_identity_tree(value: object) -> None:
    if isinstance(value, dict):
        if {"path", "size", "mtime_ns"} <= value.keys():
            check_identity(value)
        else:
            for child in value.values():
                check_identity_tree(child)
    elif isinstance(value, list):
        for child in value:
            check_identity_tree(child)


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path | str, value: object) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def mass_profile() -> dict[str, int]:
    profile = {f"AA_{aa}": round(mass * SCALE) for aa, mass in AA_MASS.items() if aa != "L"}
    profile["AA_C"] += round(57.02146 * SCALE)
    profile.update(
        SCALE=SCALE,
        INTERVAL_TOL=round(0.02 * SCALE),
        WATER=round(MASS_H2O * SCALE),
        OXIDATION=round(15.9949 * SCALE),
        ACETYLATION=round(42.0106 * SCALE),
        MAX_VARIABLE_MODS=3,
    )
    return profile


def validate_profile(profile: dict, expected: dict[str, int]) -> None:
    required = {
        "mass_scale": SCALE,
        "water_mass_units": expected["WATER"],
        "cam_mass_units": round(57.02146 * SCALE),
        "oxidation_mass_units": expected["OXIDATION"],
        "acetylation_mass_units": expected["ACETYLATION"],
        "max_variable_mods": 3,
        "interval_tolerance_da": 0.02,
        "precursor_ppm": 20,
        "isotope_errors": [0, 1, 2, 3],
    }
    for key, value in required.items():
        if profile.get(key) != value:
            raise ValueError(f"Evidence profile mismatch for {key}: {profile.get(key)!r} != {value!r}")
    for aa, mass in AA_MASS.items():
        if profile["aa_mass_units"].get(aa) != round(mass * SCALE):
            raise ValueError(f"Evidence residue mass mismatch: {aa}")
    tolerance = profile.get("calculated_mass_tolerance_da")
    if not isinstance(tolerance, (int, float)) or not 0 < tolerance <= 0.01:
        raise ValueError("Evidence must declare a positive numerical calculated-mass tolerance <=0.01 Da")


def precursor_windows(observed: Decimal | str | float) -> list[tuple[int, int]]:
    observed = Decimal(str(observed))
    isotope = Decimal("1.00335483507")
    ppm = Decimal("0.000020")
    result = []
    for offset in range(4):
        center = observed - offset * isotope
        if center <= 0:
            raise ValueError("Nonpositive isotope-corrected precursor mass")
        low = int((center * (1 - ppm) * SCALE).to_integral_value(rounding=ROUND_CEILING))
        high = int((center * (1 + ppm) * SCALE).to_integral_value(rounding=ROUND_FLOOR))
        result.append((low, high))
    return sorted(result)


def encode_windows(windows: Iterable[tuple[int, int] | list[int]]) -> str:
    return ";".join(f"{low}:{high}" for low, high in windows)


def invariant_prover(profile: dict[str, int]) -> Callable[[str, int], dict]:
    alphabet = [(key[3:], value) for key, value in profile.items() if key.startswith("AA_")]
    minimum = min(mass for _, mass in alphabet)

    @lru_cache(maxsize=1024)
    def prove(residue: str, target: int) -> dict:
        # Positive masses bound the recursion: all ordered strings and every legal
        # oxidation count below target+tolerance are visited. Acetylation is not
        # applicable: the first interval is never eligible for a seed.
        upper = target + profile["INTERVAL_TOL"]
        lower = target - profile["INTERVAL_TOL"]
        matches = {}

        def visit(sequence: str, total: int, oxidations: int) -> None:
            if sequence and lower <= total <= upper:
                matches.setdefault(sequence, set()).add(oxidations)
            if total + minimum > upper:
                return
            for aa, mass in alphabet:
                if total + mass <= upper:
                    visit(sequence + aa, total + mass, oxidations)
                if aa == "M" and oxidations < profile["MAX_VARIABLE_MODS"]:
                    modified = total + mass + profile["OXIDATION"]
                    if modified <= upper:
                        visit(sequence + aa, modified, oxidations + 1)

        visit("", 0, 0)
        return {
            "residue": residue,
            "mass_units": target,
            "maximum_target_length": upper // minimum,
            "compatible_sequences": {key: sorted(value) for key, value in sorted(matches.items())},
            "invariant": set(matches) == {residue} and residue not in "NQRW",
        }

    return prove


def choose_seed(
    sequences: list[str], masses: list[int], prove: Callable[[str, int], dict], minimum: int, proofs: dict
) -> tuple[str, int, list[list[int]]]:
    best = []
    current = []
    for index, (sequence, mass) in enumerate(zip(sequences, masses, strict=True)):
        proof = None
        if index > 0 and len(sequence) == 1:
            proof = prove(sequence, mass)
            proofs[f"{sequence}:{mass}"] = proof
        if proof and proof["invariant"]:
            current.append((index, sequence, proof["compatible_sequences"][sequence]))
            if len(current) > len(best):
                best = current.copy()
        else:
            current = []
    if len(best) < minimum:
        return "", -1, []
    return "".join(row[1] for row in best), best[0][0], [row[2] for row in best]


def database(path: Path | str, *, transient: bool = False) -> sqlite3.Connection:
    connection = sqlite3.connect(path, uri=True)
    if transient:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-4194304")
    return connection


def compatible_type(actual: pa.DataType, expected: pa.DataType) -> bool:
    if pa.types.is_integer(expected):
        return pa.types.is_integer(actual)
    if pa.types.is_floating(expected):
        return pa.types.is_floating(actual)
    if pa.types.is_string(expected):
        return pa.types.is_string(actual) or pa.types.is_large_string(actual)
    if pa.types.is_list(expected):
        return (pa.types.is_list(actual) or pa.types.is_large_list(actual)) and compatible_type(
            actual.value_type, expected.value_type
        )
    return actual == expected


def _validate_evidence_mass(row: dict, profile: dict) -> None:
    for field in ("observed_neutral_mass", "calculated_neutral_mass"):
        if not math.isfinite(row[field]) or row[field] <= 0:
            raise ValueError(f"Invalid {field}")
    reconstructed = (sum(row["interval_mass_units"]) + profile["water_mass_units"]) / SCALE
    if abs(reconstructed - row["calculated_neutral_mass"]) > profile["calculated_mass_tolerance_da"]:
        raise ValueError("Interval masses do not reconstruct accepted calculated neutral mass")


def validate_evidence_row(row: dict, run: str, profile: dict) -> None:
    if any(row[field] is None for field in EVIDENCE_FIELDS):
        raise ValueError(f"Null evidence field: {run} {row.get('spectrum')}")
    if row["sample"] != run or row["source"] not in SOURCES or row["search_arm"] != SEARCH_ARM:
        raise ValueError("Evidence run/source identity mismatch")
    parts = row["spectrum"].rsplit(".", 3)
    if (
        len(parts) != 4
        or parts[0] != run
        or int(parts[1]) != int(parts[2])
        or int(parts[1]) != row["native_scan"]
        or int(parts[3]) != row["charge"]
    ):
        raise ValueError(f"Evidence scan/charge mismatch: {row['spectrum']}")
    norm = normalize_peptide_sequence(row["sequence"])
    if not norm or norm != row["norm"] or set(norm) - (set(AA_MASS) - {"L"}):
        raise ValueError("Invalid normalized evidence sequence")
    mask = row["bond_mask"]
    if len(mask) != len(norm) - 1 or any(type(value) is not bool for value in mask):
        raise ValueError("Invalid observed bond mask")
    cuts = [0] + [index + 1 for index, covered in enumerate(mask) if covered] + [len(norm)]
    intervals = [norm[start:end] for start, end in pairwise(cuts)]
    if intervals != row["interval_sequences"] or len(intervals) != len(row["interval_mass_units"]):
        raise ValueError("Intervals do not preserve this spectrum's observed boundaries")
    if any(type(mass) is not int or mass <= 0 for mass in row["interval_mass_units"]):
        raise ValueError("Invalid interval mass")
    _validate_evidence_mass(row, profile)


def _prepare_auxiliary_taxonomy(references: dict) -> dict:
    for record in references.values():
        check_identity(record)
    auxiliary = read_json(AUDIT)["auxiliary_taxonomy"]
    for key in ("nodes", "names"):
        if auxiliary["archive_member_validation"][f"{key}.dmp"] != references[key]["sha256"]:
            raise ValueError("Cached auxiliary taxonomy belongs to another snapshot")
    bound_auxiliary = {}
    for name in ("merged.dmp", "delnodes.dmp"):
        record = auxiliary[name]
        if auxiliary["archive_member_validation"][name] != record["sha256"]:
            raise ValueError("Inconsistent cached taxdump member digest")
        check_identity(record, digest=True)
        bound_auxiliary[name] = {**identity(record["path"], digest=False), "sha256": record["sha256"]}
    return bound_auxiliary


def _prepare_evidence_paths(evidence_dir: Path) -> list[Path]:
    files = sorted(evidence_dir.glob("*.parquet"))
    if not files:
        raise ValueError(f"No per-run evidence parquet files in {evidence_dir}")
    orphan_sidecars = {path.stem for path in evidence_dir.glob("*.json")} - {path.stem for path in files}
    if orphan_sidecars:
        logger.warning("Sidecars without evidence files are not completed evidence: {}", sorted(orphan_sidecars))
    return files


def _prepare_mapping_database(output: Path) -> sqlite3.Connection:
    db = database(output / "mapping.sqlite")
    db.executescript("""
        CREATE TABLE patterns(pattern_id INTEGER PRIMARY KEY, signature TEXT UNIQUE NOT NULL,
            interval_sequences TEXT NOT NULL, interval_mass_units TEXT NOT NULL, seed TEXT NOT NULL,
            seed_interval INTEGER NOT NULL, seed_oxidations TEXT NOT NULL, status TEXT NOT NULL);
        CREATE TABLE owners(owner_id INTEGER PRIMARY KEY, sample TEXT NOT NULL, source TEXT NOT NULL,
            spectrum TEXT NOT NULL, norm TEXT NOT NULL, pattern_id INTEGER NOT NULL REFERENCES patterns,
            evidence_complete INTEGER NOT NULL, status TEXT NOT NULL, evidence TEXT NOT NULL,
            search_arm TEXT NOT NULL CHECK(search_arm='uhgp90'),
            CHECK(source IN ('catalogue','appended')), UNIQUE(sample,search_arm,spectrum));
        CREATE TABLE windows(owner_id INTEGER NOT NULL REFERENCES owners, pattern_id INTEGER NOT NULL,
            low INTEGER NOT NULL, high INTEGER NOT NULL, PRIMARY KEY(owner_id,low,high));
        CREATE TABLE population(sample TEXT NOT NULL, norm TEXT NOT NULL, source TEXT NOT NULL,
            PRIMARY KEY(sample,norm,source));
        CREATE TABLE evidence_scope(sample TEXT NOT NULL, source TEXT NOT NULL, complete INTEGER NOT NULL,
            accepted INTEGER NOT NULL, emitted INTEGER NOT NULL, missing INTEGER NOT NULL, sampled INTEGER NOT NULL,
            PRIMARY KEY(sample,source));
    """)
    return db


def _prepare_census(db: sqlite3.Connection, manifest: dict, runs: set[str]) -> None:
    # The census retains every accepted AN+ norm, including incomplete evidence.
    census_path = check_identity(manifest["evidence"], digest=True)
    for batch in pq.ParquetFile(census_path).iter_batches(
        batch_size=32768, columns=["sample", "norm", "catalogue", "appended"]
    ):
        population = []
        for row in batch.to_pylist():
            if row["sample"] not in runs or not (row["catalogue"] or row["appended"]):
                raise ValueError("Invalid AN+ census membership")
            population.extend((row["sample"], row["norm"], source) for source in SOURCES if row[source])
        db.executemany("INSERT INTO population VALUES(?,?,?)", population)
    if db.execute("SELECT count(DISTINCT norm) FROM population").fetchone()[0] != POPULATION["peptide_count"]:
        raise ValueError("AN+ census has an unexpected norm count")
    query_path = check_identity(manifest["queries"], digest=True)
    db.execute(
        "CREATE TEMP TABLE cohort_queries(norm TEXT PRIMARY KEY,catalogue INTEGER NOT NULL,appended INTEGER NOT NULL)"
    )
    for batch in pq.ParquetFile(query_path).iter_batches(batch_size=32768, columns=["norm", "catalogue", "appended"]):
        db.executemany(
            "INSERT INTO cohort_queries VALUES(?,?,?)",
            ((row["norm"], row["catalogue"], row["appended"]) for row in batch.to_pylist()),
        )
    db.execute("""CREATE TEMP TABLE census_queries AS
        SELECT norm,max(source='catalogue') AS catalogue,max(source='appended') AS appended
        FROM population GROUP BY norm""")
    for query in (
        "SELECT * FROM cohort_queries EXCEPT SELECT * FROM census_queries LIMIT 1",
        "SELECT * FROM census_queries EXCEPT SELECT * FROM cohort_queries LIMIT 1",
    ):
        if db.execute(query).fetchone():
            raise ValueError("AN+ query memberships differ from the per-run census")
    partitions = db.execute("SELECT sum(catalogue AND NOT appended),sum(appended) FROM cohort_queries").fetchone()
    if partitions != (237346, 166379):
        raise ValueError("AN+ assignment partitions differ from the published population")
    db.execute("DROP TABLE cohort_queries")
    db.execute("DROP TABLE census_queries")


def _prepare_evidence_sidecar(path: Path, manifest_info: tuple[dict, dict], seeds: dict, counters: dict) -> dict:
    manifest, manifest_identity = manifest_info
    run = path.stem
    if run not in manifest["analysis_identity"]["cohort"]["samples"]:
        raise ValueError(f"Evidence run is outside frozen cohort: {run}")
    sidecar_path = path.with_suffix(".json")
    sidecar = read_json(sidecar_path)
    if (
        sidecar.get("schema") != "anchor_mapping_evidence/v2"
        or sidecar.get("population") != POPULATION
        or sidecar.get("scientific_model") != MODEL
        or sidecar.get("sample") != run
    ):
        raise ValueError(f"Invalid evidence sidecar schema/model/sample: {sidecar_path}")
    complete, sampled = sidecar.get("complete"), sidecar.get("sampled")
    if type(complete) is not bool or type(sampled) is not bool or complete == sampled:
        raise ValueError("Only explicitly completed or explicitly sampled evidence is accepted")
    validate_profile(sidecar["profile"], seeds["profile"])
    if sidecar.get("manifest", {}).get("sha256") != manifest_identity["sha256"]:
        raise ValueError("Evidence belongs to a different frozen input manifest")
    if counters["evidence_profile"] is None:
        counters["evidence_profile"] = sidecar["profile"]
    elif counters["evidence_profile"] != sidecar["profile"]:
        raise ValueError("Evidence annotation/search profiles differ between runs")
    return sidecar


def _validate_evidence_sources(sidecar: dict, manifest: dict, run: str) -> None:
    for source, count_key in SOURCES.items():
        arm = SEARCH_ARM
        frozen = manifest["searches"][arm][run]
        actual = sidecar["source_identities"][source]
        expected = {
            "arm": arm,
            "psm": frozen["outputs"]["psm"],
            "mzml": frozen["source_identity"]["files"]["mzml"],
            "completion_input_digest": frozen["input_digest"],
            "completion_producer_digest": frozen["producer_digest"],
        }
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Evidence source is not the frozen accepted population: {run}/{source}")
        accepted = frozen["validated_counts"][count_key]
        if sidecar["counts"][source]["accepted"] != accepted:
            raise ValueError(f"Evidence accepted count differs from frozen completion: {run}/{source}")
        membership = manifest["run_memberships"][run][source]
        for key in ("unique_normalized_peptides", "normalized_membership_sha256"):
            if sidecar["counts"][source][key] != membership[key]:
                raise ValueError(f"Evidence membership differs from AN+ census: {run}/{source}")


def _prepare_evidence_parquet(path: Path, sidecar: dict) -> pq.ParquetFile:
    check_identity_tree(sidecar["source_identities"])
    recorded_output = sidecar["output"]
    if path.stat().st_size != recorded_output["size"] or sha256(path) != recorded_output["sha256"]:
        raise ValueError(f"Evidence output identity mismatch: {path}")
    parquet = pq.ParquetFile(path)
    for field, expected in EVIDENCE_FIELDS.items():
        if field not in parquet.schema_arrow.names or not compatible_type(
            parquet.schema_arrow.field(field).type, expected
        ):
            raise ValueError(f"Invalid evidence column type {field}: {path}")
    return parquet


def _prepare_evidence_pattern(
    db: sqlite3.Connection, row: dict, seeds: dict, next_pattern: int
) -> tuple[int, str, int]:
    sequences, masses = row["interval_sequences"], row["interval_mass_units"]
    signature = compact([sequences, masses])
    found = db.execute("SELECT pattern_id,status FROM patterns WHERE signature=?", (signature,)).fetchone()
    if found is None:
        seed, seed_interval, seed_oxidations = choose_seed(
            sequences, masses, seeds["prove"], seeds["minimum"], seeds["proofs"]
        )
        status = "ready" if seed else "no_seed"
        pattern_id = next_pattern
        next_pattern += 1
        db.execute(
            "INSERT INTO patterns VALUES(?,?,?,?,?,?,?,?)",
            (
                pattern_id,
                signature,
                compact(sequences),
                compact(masses),
                seed,
                seed_interval,
                compact(seed_oxidations),
                status,
            ),
        )
    else:
        pattern_id, status = found
    return pattern_id, status, next_pattern


def _insert_evidence_owner(
    db: sqlite3.Connection, row: dict, pattern: tuple[int, str], owner_id: int, *, complete: bool
) -> None:
    run = row["sample"]
    pattern_id, status = pattern
    owner_status = status if complete else f"sampled_evidence:{status}"
    db.execute(
        "INSERT INTO owners VALUES(?,?,?,?,?,?,?,?,?,?)",
        (
            owner_id,
            run,
            row["source"],
            row["spectrum"],
            row["norm"],
            pattern_id,
            int(complete),
            owner_status,
            compact(row),
            SEARCH_ARM,
        ),
    )
    db.executemany(
        "INSERT INTO windows VALUES(?,?,?,?)",
        ((owner_id, pattern_id, low, high) for low, high in precursor_windows(row["observed_neutral_mass"])),
    )
    if (
        db.execute(
            "SELECT 1 FROM population WHERE sample=? AND norm=? AND source=?",
            (run, row["norm"], row["source"]),
        ).fetchone()
        is None
    ):
        raise ValueError(f"Annotated peptide is outside its frozen population: {run}/{row['source']}/{row['norm']}")


def _ingest_evidence_rows(
    db: sqlite3.Connection, path: Path, sidecar: dict, seeds: dict, counters: dict
) -> Counter[str]:
    run = path.stem
    parquet = _prepare_evidence_parquet(path, sidecar)
    emitted = Counter()
    for batch in parquet.iter_batches(batch_size=8192, columns=list(EVIDENCE_FIELDS)):
        for row in batch.to_pylist():
            validate_evidence_row(row, run, sidecar["profile"])
            pattern_id, status, counters["patterns"] = _prepare_evidence_pattern(db, row, seeds, counters["patterns"])
            owner_id = counters["owners"]
            counters["owners"] += 1
            _insert_evidence_owner(db, row, (pattern_id, status), owner_id, complete=sidecar["complete"])
            owner_status = status if sidecar["complete"] else f"sampled_evidence:{status}"
            emitted[row["source"]] += 1
            counters["coverage"][f"{row['source']}:{owner_status}"] += 1
        db.commit()
    return emitted


def _prepare_evidence_counts(db: sqlite3.Connection, sidecar: dict, emitted: Counter[str], run: str) -> None:
    complete = sidecar["complete"]
    for source in SOURCES:
        counts = sidecar["counts"][source]
        accepted, written, missing, omitted = (counts[key] for key in ("accepted", "emitted", "missing", "sampled"))
        if any(type(count) is not int or count < 0 for count in (accepted, written, missing, omitted)):
            raise ValueError("Invalid evidence population counts")
        if written != emitted[source] or accepted != written + missing + omitted or (complete and (missing or omitted)):
            raise ValueError(f"Evidence count/completeness disagreement: {run}/{source}")
        db.execute(
            "INSERT INTO evidence_scope VALUES(?,?,?,?,?,?,?)",
            (run, source, int(complete), accepted, written, missing, omitted),
        )


def _prepare_evidence_file(
    db: sqlite3.Connection, path: Path, manifest_info: tuple[dict, dict], seeds: dict, counters: dict
) -> dict:
    manifest, _ = manifest_info
    sidecar = _prepare_evidence_sidecar(path, manifest_info, seeds, counters)
    run = path.stem
    _validate_evidence_sources(sidecar, manifest, run)
    emitted = _ingest_evidence_rows(db, path, sidecar, seeds, counters)
    _prepare_evidence_counts(db, sidecar, emitted, run)
    record = {
        "evidence": identity(path, digest=False) | {"sha256": sidecar["output"]["sha256"]},
        "sidecar": identity(path.with_suffix(".json")),
        "counts": sidecar["counts"],
        "complete": sidecar["complete"],
        "sampled": sidecar["sampled"],
        "profile": sidecar["profile"],
        "source_identities": sidecar["source_identities"],
    }
    db.commit()
    logger.info("Prepared {}: {} owners, {} total distinct patterns", run, dict(emitted), counters["patterns"])
    return record


def _prepare_missing_runs(
    db: sqlite3.Connection, manifest: dict, missing_runs: set[str], coverage: Counter[str]
) -> None:
    for run in sorted(missing_runs):
        for source, count_key in SOURCES.items():
            accepted = manifest["searches"][SEARCH_ARM][run]["validated_counts"][count_key]
            db.execute("INSERT INTO evidence_scope VALUES(?,?,?,?,?,?,?)", (run, source, 0, accepted, 0, accepted, 0))
            coverage[f"{source}:missing_evidence"] += accepted
    db.commit()


def _publish_preparation_files(db: sqlite3.Connection, output: Path, profile: dict[str, int]) -> None:
    # Engine IDs are dense over seeded rows; unsearchable patterns remain in
    # the persistent owner table after them, rather than being discarded.
    db.execute("PRAGMA foreign_keys=OFF")
    db.executescript("""
        CREATE TEMP TABLE renumber AS SELECT pattern_id AS old_id,
            row_number() OVER (ORDER BY status='ready' DESC,pattern_id)-1 AS new_id FROM patterns;
        CREATE UNIQUE INDEX renumber_old ON renumber(old_id);
        UPDATE owners SET pattern_id=-(SELECT new_id+1 FROM renumber WHERE old_id=owners.pattern_id);
        UPDATE windows SET pattern_id=-(SELECT new_id+1 FROM renumber WHERE old_id=windows.pattern_id);
        UPDATE patterns SET pattern_id=-(SELECT new_id+1 FROM renumber WHERE old_id=patterns.pattern_id);
        UPDATE owners SET pattern_id=-pattern_id-1;
        UPDATE windows SET pattern_id=-pattern_id-1;
        UPDATE patterns SET pattern_id=-pattern_id-1;
        DROP TABLE renumber;
    """)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE INDEX owners_pattern ON owners(pattern_id);
        CREATE INDEX owners_norm ON owners(norm);
        CREATE INDEX owners_population ON owners(sample,source,norm);
        CREATE INDEX windows_pattern ON windows(pattern_id,low,high);
        CREATE INDEX population_norm ON population(norm);
    """)
    with (output / "queries.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(QUERY_HEADER)
        for pattern_id, seed, seed_interval, masses in db.execute(
            "SELECT pattern_id,seed,seed_interval,interval_mass_units FROM patterns WHERE status='ready' ORDER BY pattern_id"
        ):
            merged = []
            for low, high in db.execute(
                "SELECT low,high FROM windows WHERE pattern_id=? ORDER BY low,high", (pattern_id,)
            ):
                if merged and low <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], high)
                else:
                    merged.append([low, high])
            writer.writerow(
                [pattern_id, seed, seed_interval, ",".join(map(str, json.loads(masses))), encode_windows(merged)]
            )
    with (output / "mass_profile.tsv").open("w") as stream:
        for key, value in profile.items():
            stream.write(f"{key}\t{value}\n")


@app.command()
def prepare(
    evidence_dir: Path = typer.Option(...),
    output: Path = typer.Option(...),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    min_seed_length: int = typer.Option(1, min=1),
) -> None:
    """Validate evidence; persist all owners, interval patterns and proven seeds."""
    log_to(output, "prepare")
    started = time.perf_counter()
    cpu_started = time.process_time()
    if (output / "mapping.sqlite").exists() or (output / "preparation.json").exists():
        raise ValueError("Preparation output already exists; use a fresh output directory")
    manifest_path = manifest
    manifest = load_manifest(manifest_path)
    manifest_identity = identity(manifest_path)
    references = manifest["references"]
    bound_auxiliary = _prepare_auxiliary_taxonomy(references)
    profile = mass_profile()
    proofs = {}
    seeds = {"profile": profile, "prove": invariant_prover(profile), "minimum": min_seed_length, "proofs": proofs}
    runs = set(manifest["analysis_identity"]["cohort"]["samples"])
    files = _prepare_evidence_paths(evidence_dir)
    db = _prepare_mapping_database(output)
    _prepare_census(db, manifest, runs)
    counters = {"patterns": 0, "owners": 0, "coverage": Counter(), "evidence_profile": None}
    inputs = [_prepare_evidence_file(db, path, (manifest, manifest_identity), seeds, counters) for path in files]
    next_owner, next_pattern, coverage = counters["owners"], counters["patterns"], counters["coverage"]
    _prepare_missing_runs(db, manifest, runs - {path.stem for path in files}, coverage)
    population_complete = len(files) == len(runs) and all(item["complete"] for item in inputs)
    if population_complete and next_owner != POPULATION["accepted_psms"]:
        raise ValueError("Complete AN+ evidence must contain exactly 3,249,001 owners")
    # This same-ingestion checkpoint, never an old pilot, certifies recovery.
    report = {
        "schema": "anchor_mapping_preparation/v2",
        "scientific_model": MODEL,
        "population": POPULATION,
        "complete": False,
        "input_manifest": identity(manifest_path),
        "runner": identity(__file__),
        "references": references,
        "auxiliary_taxonomy": bound_auxiliary,
        "auxiliary_audit": identity(AUDIT),
        "reference_identity_policy": "frozen size/mtime plus recorded SHA256; references not rehashed",
        "population_census": manifest["evidence"],
        "evidence": inputs,
        "profile": profile,
        "minimum_seed_length": min_seed_length,
        "seed_proofs": proofs,
        "seed_proof_method": "Exhaustive positive-mass-bounded ordered strings, every M oxidation state, <=3 variable modifications; first interval excluded",
        "owners": next_owner,
        "patterns": next_pattern,
        "coverage": dict(coverage),
        "missing_runs": sorted(runs - {path.stem for path in files}),
        "population_complete": population_complete,
    }
    write_json(output / "preparation.ingested.json", report)
    _publish_preparation_files(db, output, profile)
    searched = db.execute("SELECT count(*) FROM patterns WHERE status='ready'").fetchone()[0]
    missing_population = db.execute(
        "SELECT count(*) FROM population p WHERE NOT EXISTS(SELECT 1 FROM owners o WHERE o.sample=p.sample AND o.source=p.source AND o.norm=p.norm)"
    ).fetchone()[0]
    db.commit()
    db.close()
    report.update(
        complete=True,
        searchable_patterns=searched,
        missing_population_memberships=missing_population,
        population_complete=population_complete and missing_population == 0,
        elapsed_seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu_started,
        files={name: identity(output / name) for name in ("mapping.sqlite", "queries.tsv", "mass_profile.tsv")},
    )
    write_json(output / "preparation.json", report)
    logger.info(
        "Prepared {} owners / {} patterns ({} seeded); elapsed {:.1f}s",
        next_owner,
        next_pattern,
        searched,
        report["elapsed_seconds"],
    )


def checked_preparation(output: Path) -> dict:
    preparation = read_json(output / "preparation.json")
    if (
        preparation.get("schema") != "anchor_mapping_preparation/v2"
        or preparation.get("population") != POPULATION
        or preparation.get("scientific_model") != MODEL
        or not preparation.get("complete")
    ):
        raise ValueError("Preparation is absent, incomplete or incompatible")
    check_identity(preparation["input_manifest"], digest=True)
    load_manifest(preparation["input_manifest"]["path"])
    for record in preparation["references"].values():
        check_identity(record)
    for record in preparation["auxiliary_taxonomy"].values():
        check_identity(record)
    for name in ("queries.tsv", "mass_profile.tsv"):
        check_identity(preparation["files"][name], digest=True)
    return preparation


def compile_engine(compiler: Path | str, build_root: Path = BUILD_ROOT) -> tuple[Path, dict]:
    source = HERE / "anchor_mapping_engine.cpp"
    build_root.mkdir(parents=True, exist_ok=True)
    binary = build_root / "anchor_mapping_engine"
    stamp = build_root / "anchor_mapping_engine.build.json"
    source_hash = sha256(source)
    flags = ["-O3", "-DNDEBUG", "-std=c++17", "-pthread", "-static-libstdc++", "-static-libgcc"]
    compiler = Path(compiler).resolve(strict=True)
    if not compiler.is_file() or not os.access(compiler, os.X_OK):
        raise ValueError(f"Compiler is not an executable file: {compiler}")
    compiler_identity = identity(compiler)
    with (build_root / "anchor_mapping_engine.build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build = read_json(stamp) if stamp.exists() else {}
        if (
            not binary.exists()
            or build.get("source_sha256") != source_hash
            or build.get("flags") != flags
            or build.get("compiler_identity") != compiler_identity
            or build.get("binary_sha256") != sha256(binary)
        ):
            temporary = binary.with_name(binary.name + f".{os.getpid()}.tmp")
            command = [str(compiler), *flags, str(source), "-o", str(temporary)]
            logger.info("Compiling engine: {}", command)
            subprocess.run(command, check=True)  # noqa: S603 -- compiler executable is validated above.
            temporary.replace(binary)
            build = {
                "source_sha256": source_hash,
                "flags": flags,
                "binary_sha256": sha256(binary),
                "compiler_identity": compiler_identity,
                "compiler": subprocess.run(  # noqa: S603 -- compiler executable is validated above.
                    [str(compiler), "--version"], check=True, capture_output=True, text=True
                ).stdout,
                "command": command,
            }
            write_json(stamp, build)
    return binary, build


def _check_engine_returncode(code: int, command: list[str]) -> None:
    if code:
        raise subprocess.CalledProcessError(code, command)


def _validate_engine_stats(stats: dict, expected: dict, kind: str, reference: dict) -> None:
    for key, value in expected.items():
        if stats.get(key) != value:
            raise ValueError(f"Engine completion mismatch {kind}/{key}: {stats.get(key)!r} != {value!r}")
    if Path(stats["path"]).resolve() != Path(reference["path"]).resolve():
        raise ValueError("Engine reference path mismatch")


@app.command()
def scan(
    output: Path = typer.Option(...),
    threads: int = typer.Option(1, min=1),
    shards: int = typer.Option(64, min=1),
    sample_fraction: float = typer.Option(1.0, min=0.000000001, max=1.0),
    compiler: Path = typer.Option(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        resolve_path=True,
        help="Explicit C++17 compiler executable; no toolchain fallback",
    ),
) -> None:
    """Compile by source hash and scan both references in the caller's allocation."""
    log_to(output, "scan")
    preparation = checked_preparation(output)
    if threads > len(os.sched_getaffinity(0)):
        raise ValueError("Requested threads exceed the caller's allowed CPU affinity")
    started = time.perf_counter()
    binary, build = compile_engine(compiler)
    scan_id = uuid.uuid4().hex
    state = {
        "schema": "anchor_mapping_scan/v1",
        "scientific_model": MODEL,
        "population": POPULATION,
        "scan_id": scan_id,
        "preparation_sha256": sha256(output / "preparation.json"),
        "build": build,
        "threads": threads,
        "shards": shards,
        "sample_fraction": sample_fraction,
        "complete": False,
        "execution_complete": False,
        "references": {},
    }
    state["runner"] = identity(__file__)
    write_json(output / "scan.json", state)
    try:
        for kind in ("uniref100", "uhgp90"):
            reference = preparation["references"][kind]
            check_identity(reference)
            directory = (output / "scans" / scan_id / kind).resolve()
            directory.mkdir(parents=True)
            command = [
                str(binary),
                "--queries",
                str((output / "queries.tsv").resolve()),
                "--mass-profile",
                str((output / "mass_profile.tsv").resolve()),
                "--reference",
                reference["path"],
                "--reference-kind",
                kind,
                "--output",
                str(directory),
                "--threads",
                str(threads),
                "--shards",
                str(shards),
                "--sample-fraction",
                str(sample_fraction),
            ]
            entry = {
                "directory": str(directory),
                "identity": reference,
                "command": command,
                "execution_complete": False,
                "complete": False,
            }
            state["references"][kind] = entry
            write_json(output / "scan.json", state)
            before = time.perf_counter()
            with subprocess.Popen(  # noqa: S603 -- binary is compiled and verified from the bound native source.
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            ) as process:
                for line in process.stdout:
                    logger.info("{}: {}", kind, line.rstrip())
                code = process.wait()
            entry["wall_seconds"] = time.perf_counter() - before
            entry["returncode"] = code
            _check_engine_returncode(code, command)
            stats = read_json(directory / "stats.json")
            expected = {
                "reference_kind": kind,
                "size": reference["size"],
                "query_count": preparation["searchable_patterns"],
                "threads": threads,
                "shards": shards,
                "sample_fraction": sample_fraction,
            }
            _validate_engine_stats(stats, expected, kind, reference)
            entry["shard_files"] = [identity(directory / f"shard_{index}.tsv") for index in range(shards)]
            entry.update(
                stats=stats,
                stats_identity=identity(directory / "stats.json"),
                execution_complete=True,
                complete=sample_fraction == 1.0,
            )
            check_identity(reference)
            write_json(output / "scan.json", state)
        state["execution_complete"] = True
        state["complete"] = sample_fraction == 1.0
    except BaseException as error:
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "scan.json", state)


def _taxonomy_sources(preparation: dict) -> tuple[_Taxonomy, dict[int, int], set[int]]:
    for record in preparation["auxiliary_taxonomy"].values():
        check_identity(record, digest=True)
    taxonomy = _load_taxonomy(
        Path(preparation["references"]["nodes"]["path"]), Path(preparation["references"]["names"]["path"])
    )
    auxiliary = preparation["auxiliary_taxonomy"]
    aliases = {}
    with Path(auxiliary["merged.dmp"]["path"]).open() as stream:
        for line in stream:
            fields = line.split("|")
            aliases[int(fields[0])] = int(fields[1])
    with Path(auxiliary["delnodes.dmp"]["path"]).open() as stream:
        deleted = {int(line.split("|", 1)[0]) for line in stream}
    return taxonomy, aliases, deleted


def taxonomy_resolver(preparation: dict) -> Callable[[Iterable[int]], dict]:
    taxonomy, aliases, deleted = _taxonomy_sources(preparation)
    lineage = lru_cache(maxsize=131072)(taxonomy.lineage)

    @lru_cache(maxsize=131072)
    def resolve(raw: int) -> tuple[int, str]:
        current = raw
        seen = set()
        while current in aliases:
            if current in seen:
                return 0, "merge_cycle"
            seen.add(current)
            current = aliases[current]
        if current in deleted:
            return 0, "deleted"
        if current not in taxonomy.parent:
            return 0, "unknown"
        if lineage(current) is None:
            return 0, "broken_ancestry"
        return current, "merged" if raw != current else "valid"

    def attribution(raw_taxids: Iterable[int]) -> dict:
        known_lca = 0
        resolved = set()
        invalid = []
        for raw in raw_taxids:
            taxid, reason = resolve(raw)
            if not taxid:
                invalid.append({"raw_taxid": raw, "reason": reason})
                continue
            resolved.add(taxid)
            known_lca = taxid if not known_lca else _common_ancestor(lineage(known_lca), lineage(taxid))
        return {
            "raw_taxids": sorted(raw_taxids),
            "resolved_taxids": sorted(resolved),
            "invalid_taxids": invalid,
            "taxonomy_complete": not invalid,
            "known_hit_lca": known_lca or None,
            "known_hit_name": taxonomy.name.get(known_lca),
            "known_hit_rank": taxonomy.rank.get(known_lca, "root" if known_lca == 1 else None),
        }

    return attribution


def result_status(*, search_complete: bool, taxonomy_complete: bool, has_hits: bool) -> str:
    if not search_complete:
        return "incomplete_search_known_hits" if has_hits else "incomplete_search_no_known_hits"
    if not taxonomy_complete:
        return "incomplete_taxonomy"
    return "complete_hit" if has_hits else "complete_no_hit"


def result_writer(path: Path | str, columns: list[str]) -> tuple[TextIO, csv.DictWriter]:
    stream = Path(path).open("w", newline="")  # noqa: SIM115 -- callers close the returned stream in finally.
    writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    return stream, writer


def serializable_row(row: dict) -> dict:
    return {key: compact(value) if isinstance(value, (list, dict)) else value for key, value in row.items()}


def _remove_sqlite_sidecars(path: Path | str) -> None:
    for suffix in ("-journal", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def _fresh_reduction_database(path: Path | str) -> sqlite3.Connection:
    path = Path(path)
    path.unlink(missing_ok=True)
    _remove_sqlite_sidecars(path)
    return database(path, transient=True)


def _ingest_hit_shards(db: sqlite3.Connection, kind: str, records: list[dict], commit_shards: int) -> None:
    if commit_shards < 1:
        raise ValueError("Reduction commit batch must contain at least one shard")
    for shard_index, record in enumerate(records, start=1):
        path = check_identity(record, digest=True)
        pending = []
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if reader.fieldnames != HIT_HEADER:
                raise ValueError(f"Invalid hit header: {path}")
            for row in reader:
                pattern_id, taxid, mass = (int(row[key]) for key in ("pattern_id", "taxid", "neutral_mass_units"))
                if mass <= 0 or (kind == "uniref100" and taxid <= 0) or (kind == "uhgp90" and taxid != 0):
                    raise ValueError(f"Invalid hit mass/TaxID: {path}")
                start, end, ox, acetyl, occurrences = (
                    int(row[key]) for key in ("start", "end", "oxidations", "acetylated", "occurrences")
                )
                if start < 0 or end <= start or ox < 0 or acetyl not in (0, 1) or ox + acetyl > 3 or occurrences < 1:
                    raise ValueError(f"Invalid hit witness: {path}")
                pending.append((kind, pattern_id, taxid, mass))
                if len(pending) >= 32768:
                    db.executemany("INSERT OR IGNORE INTO hits VALUES(?,?,?,?)", pending)
                    pending.clear()
        db.executemany("INSERT OR IGNORE INTO hits VALUES(?,?,?,?)", pending)
        if shard_index % commit_shards == 0:
            db.commit()
        logger.info("Ingested {}", path)
    db.commit()


def _prepare_reduction_database(output: Path) -> tuple[sqlite3.Connection, Path, Path]:
    final_database = output / "reduction.sqlite"
    building_database = output / "reduction.building.sqlite"
    _remove_sqlite_sidecars(final_database)
    db = _fresh_reduction_database(building_database)
    db.execute("ATTACH DATABASE ? AS prepared", ((output / "mapping.sqlite").resolve().as_uri() + "?mode=ro",))
    # Keep query B-trees resident instead of repeating small GPFS reads for every PSM.
    db.execute("PRAGMA prepared.cache_size=-4194304")
    db.execute("PRAGMA prepared.mmap_size=2147418112")
    db.executescript("""
        DROP TABLE IF EXISTS hits;
        DROP TABLE IF EXISTS owner_taxa;
        DROP TABLE IF EXISTS owner_presence;
        DROP TABLE IF EXISTS owner_result;
        CREATE TABLE hits(kind TEXT NOT NULL,pattern_id INTEGER NOT NULL,taxid INTEGER NOT NULL,
            mass INTEGER NOT NULL,PRIMARY KEY(kind,pattern_id,taxid,mass));
        CREATE TABLE owner_taxa(owner_id INTEGER NOT NULL,taxid INTEGER NOT NULL,PRIMARY KEY(owner_id,taxid));
        CREATE TABLE owner_presence(owner_id INTEGER PRIMARY KEY);
        CREATE TABLE owner_result(owner_id INTEGER PRIMARY KEY, search_complete INTEGER NOT NULL,
            uniref_complete INTEGER NOT NULL, uhgp_complete INTEGER NOT NULL, taxonomy_complete INTEGER NOT NULL);
    """)
    return db, final_database, building_database


def _reduce_scan_hits(
    db: sqlite3.Connection, scan_state: dict, preparation: dict, commit_shards: int
) -> tuple[dict, dict]:
    completeness = {}
    consumed = {}
    for kind in ("uniref100", "uhgp90"):
        entry = scan_state.get("references", {}).get(kind)
        records = []
        complete = False
        if entry:
            if entry["identity"] != preparation["references"][kind]:
                raise ValueError("Scan reference identity disagrees with preparation")
            directory = Path(entry["directory"])
            if entry.get("execution_complete"):
                records = entry["shard_files"]
                complete = bool(entry.get("complete")) and scan_state.get("sample_fraction") == 1.0
                if len(records) != scan_state["shards"]:
                    raise ValueError("Completed scan is missing shard files")
                check_identity(entry["stats_identity"], digest=True)
            else:
                # The engine only publishes shard_N.tsv after that shard finishes;
                # a missing final stats file can never certify a full search.
                records = [identity(path) for path in sorted(directory.glob("shard_*.tsv"))]
        completeness[kind] = complete
        consumed[kind] = records
        _ingest_hit_shards(db, kind, records, commit_shards)
    invalid_patterns = db.execute(
        "SELECT count(*) FROM hits h LEFT JOIN patterns p USING(pattern_id) WHERE p.pattern_id IS NULL OR p.status!='ready'"
    ).fetchone()[0]
    if invalid_patterns:
        raise ValueError("Engine emitted a hit for an unknown or unseeded pattern")
    # Pruning windows were unions only. This join reapplies the four exact
    # isotope/ppm windows separately to EVERY spectrum owner.
    db.executescript("""
        INSERT OR IGNORE INTO owner_taxa
        SELECT w.owner_id,h.taxid FROM hits h JOIN windows w ON w.pattern_id=h.pattern_id
        AND h.mass BETWEEN w.low AND w.high WHERE h.kind='uniref100';
        INSERT OR IGNORE INTO owner_presence
        SELECT w.owner_id FROM hits h JOIN windows w ON w.pattern_id=h.pattern_id
        AND h.mass BETWEEN w.low AND w.high WHERE h.kind='uhgp90';
    """)
    return completeness, consumed


def _reduce_psm_maps(
    db: sqlite3.Connection,
    output: Path,
    completeness: dict,
    attribution: Callable[[Iterable[int]], dict],
    common_columns: list[str],
) -> Counter[str]:
    psm_stream, psm_writer = result_writer(
        output / "psm_maps.tsv",
        [
            "owner_id",
            "sample",
            "search_arm",
            "source",
            "spectrum",
            "norm",
            "pattern_id",
            "evidence_status",
            *common_columns,
        ],
    )
    psm_counts = Counter()
    try:
        for (
            owner_id,
            sample,
            source,
            spectrum,
            norm,
            pattern_id,
            _evidence_complete,
            status,
            pattern_status,
        ) in db.execute(
            "SELECT o.owner_id,o.sample,o.source,o.spectrum,o.norm,o.pattern_id,o.evidence_complete,o.status,p.status FROM owners o JOIN patterns p USING(pattern_id) ORDER BY owner_id"
        ):
            raw = [
                row[0]
                for row in db.execute("SELECT taxid FROM owner_taxa WHERE owner_id=? ORDER BY taxid", (owner_id,))
            ]
            values = attribution(raw)
            # Sampling other observations does not make this fully annotated PSM
            # incomplete; cohort coverage is accounted for at peptide reduction.
            eligible = pattern_status == "ready"
            uniref_complete = eligible and completeness["uniref100"]
            uhgp_complete = eligible and completeness["uhgp90"]
            search_complete = uniref_complete and uhgp_complete
            present = db.execute("SELECT 1 FROM owner_presence WHERE owner_id=?", (owner_id,)).fetchone() is not None
            values.update(
                owner_id=owner_id,
                sample=sample,
                search_arm=SEARCH_ARM,
                source=source,
                spectrum=spectrum,
                norm=norm,
                pattern_id=pattern_id,
                evidence_status=status,
                search_complete=search_complete,
                uniref_search_complete=uniref_complete,
                uhgp_search_complete=uhgp_complete,
                status=result_status(
                    search_complete=search_complete, taxonomy_complete=values["taxonomy_complete"], has_hits=bool(raw)
                ),
                all_hit_lca=values["known_hit_lca"] if search_complete and values["taxonomy_complete"] else None,
                uhgp_present=present,
                uhgp_presence_status="present" if present else "absent" if uhgp_complete else "unknown",
            )
            psm_writer.writerow(serializable_row(values))
            db.execute(
                "INSERT INTO owner_result VALUES(?,?,?,?,?)",
                (
                    owner_id,
                    int(search_complete),
                    int(uniref_complete),
                    int(uhgp_complete),
                    int(values["taxonomy_complete"]),
                ),
            )
            psm_counts[f"{source}:{values['status']}"] += 1
    finally:
        psm_stream.close()
    db.commit()
    return psm_counts


def _reduce_peptide_maps(
    db: sqlite3.Connection, output: Path, attribution: Callable[[Iterable[int]], dict], common_columns: list[str]
) -> Counter[str]:
    peptide_stream, peptide_writer = result_writer(
        output / "peptide_maps.tsv",
        [
            "norm",
            "catalogue",
            "appended",
            "catalogue_only",
            "shared_assignments",
            "owner_count",
            "population_memberships",
            "population_coverage_complete",
            *common_columns,
        ],
    )
    peptide_counts = Counter()
    try:
        for (norm,) in db.execute("SELECT DISTINCT norm FROM population ORDER BY norm"):
            memberships = []
            population_complete = True
            sources = set()
            for sample, source, complete, sampled_count in db.execute(
                "SELECT p.sample,p.source,s.complete,s.sampled FROM population p LEFT JOIN evidence_scope s USING(sample,source) WHERE p.norm=? ORDER BY p.sample,p.source",
                (norm,),
            ):
                sources.add(source)
                nowners = db.execute(
                    "SELECT count(*) FROM owners WHERE sample=? AND source=? AND norm=?", (sample, source, norm)
                ).fetchone()[0]
                covered = bool(complete) and nowners > 0
                population_complete &= covered
                memberships.append(
                    {
                        "sample": sample,
                        "source": source,
                        "owners": nowners,
                        "evidence_complete": bool(complete),
                        "status": "observed"
                        if covered
                        else "sampled_evidence"
                        if sampled_count
                        else "missing_evidence",
                    }
                )
            count, full, uniref, uhgp = db.execute(
                "SELECT count(*),min(r.search_complete),min(r.uniref_complete),min(r.uhgp_complete) FROM owners o JOIN owner_result r USING(owner_id) WHERE o.norm=?",
                (norm,),
            ).fetchone()
            search_complete = population_complete and bool(full)
            uniref_complete = population_complete and bool(uniref)
            uhgp_complete = population_complete and bool(uhgp)
            raw = [
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT t.taxid FROM owners o JOIN owner_taxa t USING(owner_id) WHERE o.norm=? ORDER BY t.taxid",
                    (norm,),
                )
            ]
            values = attribution(raw)
            present = (
                db.execute(
                    "SELECT 1 FROM owners o JOIN owner_presence h USING(owner_id) WHERE o.norm=? LIMIT 1", (norm,)
                ).fetchone()
                is not None
            )
            values.update(
                norm=norm,
                catalogue="catalogue" in sources,
                appended="appended" in sources,
                catalogue_only="catalogue" in sources and "appended" not in sources,
                shared_assignments="catalogue" in sources and "appended" in sources,
                owner_count=count,
                population_memberships=memberships,
                population_coverage_complete=population_complete,
                search_complete=search_complete,
                uniref_search_complete=uniref_complete,
                uhgp_search_complete=uhgp_complete,
                status=result_status(
                    search_complete=search_complete, taxonomy_complete=values["taxonomy_complete"], has_hits=bool(raw)
                ),
                all_hit_lca=values["known_hit_lca"] if search_complete and values["taxonomy_complete"] else None,
                uhgp_present=present,
                uhgp_presence_status="present" if present else "absent" if uhgp_complete else "unknown",
            )
            peptide_writer.writerow(serializable_row(values))
            peptide_counts[values["status"]] += 1
    finally:
        peptide_stream.close()
    return peptide_counts


def _measured_scan_scaling(scan_state: dict) -> dict:
    scaling = {}
    for kind, entry in scan_state.get("references", {}).items():
        stats = entry.get("stats")
        # Composite coverage is not a newly measured full-query native scan.
        if not stats or stats.get("scan_mode") == "composite":
            continue
        seconds = stats["elapsed_seconds"]
        fraction = stats["sample_fraction"]
        scaling[kind] = {
            "threads": stats["threads"],
            "shards": stats["shards"],
            "sample_fraction": fraction,
            "observed_elapsed_seconds": seconds,
            "cpu_seconds": stats["cpu_seconds"],
            "effective_cpu_cores": stats["cpu_seconds"] / seconds if seconds else None,
            "records_per_second": stats["records"] / seconds if seconds else None,
            "bases_per_second": stats["bases"] / seconds if seconds else None,
            "linear_full_reference_seconds_estimate": seconds / fraction,
            "estimate_caveat": "Linear fraction extrapolation only; not measured strong scaling and no claim of overnight feasibility",
            "peak_rss_kib": stats["peak_rss_kib"],
        }
    return scaling


@app.command()
def reduce(output: Path = typer.Option(...)) -> None:
    """Reduce all completed shard hits, preserving partial knowledge and coverage."""
    log_to(output, "reduce")
    started = time.perf_counter()
    cpu_started = time.process_time()
    preparation = checked_preparation(output)
    scan_state = (
        read_json(output / "scan.json") if (output / "scan.json").exists() else {"references": {}, "complete": False}
    )
    if scan_state.get("references") and (
        scan_state.get("population") != POPULATION
        or scan_state.get("scientific_model") != MODEL
        or scan_state.get("preparation_sha256") != sha256(output / "preparation.json")
    ):
        raise ValueError("Scan was produced from another preparation or population")
    check_identity(preparation["files"]["mapping.sqlite"], digest=True)
    write_json(
        output / "reduction.json",
        {
            "schema": "anchor_mapping_reduction/v2",
            "population": POPULATION,
            "scientific_model": MODEL,
            "execution_complete": False,
            "search_complete": False,
        },
    )
    commit_shards = int(os.environ.get("ANCHOR_REDUCTION_COMMIT_SHARDS", REDUCTION_COMMIT_SHARDS))
    db, final_database, building_database = _prepare_reduction_database(output)
    completeness, consumed = _reduce_scan_hits(db, scan_state, preparation, commit_shards)
    attribution = taxonomy_resolver(preparation)
    common_columns = [
        "search_complete",
        "uniref_search_complete",
        "uhgp_search_complete",
        "taxonomy_complete",
        "status",
        "raw_taxids",
        "resolved_taxids",
        "invalid_taxids",
        "known_hit_lca",
        "known_hit_name",
        "known_hit_rank",
        "all_hit_lca",
        "uhgp_present",
        "uhgp_presence_status",
    ]
    psm_counts = _reduce_psm_maps(db, output, completeness, attribution, common_columns)
    peptide_counts = _reduce_peptide_maps(db, output, attribution, common_columns)
    db.close()
    if sum(peptide_counts.values()) != POPULATION["peptide_count"] or sum(psm_counts.values()) != preparation["owners"]:
        raise ValueError("Reduction lost AN+ census norms or spectral owners")
    _remove_sqlite_sidecars(final_database)
    building_database.replace(final_database)
    scaling = _measured_scan_scaling(scan_state)
    report = {
        "schema": "anchor_mapping_reduction/v2",
        "scientific_model": MODEL,
        "population": POPULATION,
        "execution_complete": True,
        "runner": identity(__file__),
        "search_complete": all(completeness.values())
        and preparation["population_complete"]
        and not any("no_seed" in key for key in preparation["coverage"]),
        "reference_search_completeness": completeness,
        "preparation_sha256": sha256(output / "preparation.json"),
        "scan_sha256": sha256(output / "scan.json") if (output / "scan.json").exists() else None,
        "consumed_shards": consumed,
        "psm_counts": dict(psm_counts),
        "peptide_counts": dict(peptide_counts),
        "timing": {"elapsed_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu_started},
        "measured_scaling": scaling,
        "files": {name: identity(output / name) for name in ("psm_maps.tsv", "peptide_maps.tsv")},
        "semantics": "All-hit LCA is null unless search AND taxonomy are complete. Known-hit LCA excludes unresolved TaxIDs and is never a completed attribution. UHGP is presence only. Peptide taxa are unions across every observation, never stitched masks.",
    }
    write_json(output / "reduction.json", report)
    logger.info(
        "Reduced PSM outcomes {}; peptide outcomes {}; elapsed {:.1f}s",
        dict(psm_counts),
        dict(peptide_counts),
        report["timing"]["elapsed_seconds"],
    )


if __name__ == "__main__":
    app()
