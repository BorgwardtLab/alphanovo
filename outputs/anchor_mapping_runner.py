"""Isolated spectrum-constrained mapping orchestration; never modifies published maps."""

import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from functools import lru_cache
from itertools import groupby, pairwise, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv_io
import pyarrow.parquet as pq
import typer
from alphabase.constants.atom import MASS_H2O
from loguru import logger

from alphanovo.utils.mass_equivalent import AA_MASS
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import pattern_mass
from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT
from experiments.metaproteomics_explorations.isobaric_taxonomy import _common_ancestor, _load_taxonomy, _Taxonomy
from experiments.metaproteomics_explorations.pattern_mass import PatternMassIndex
from outputs.anchor_mapping_inputs import SEARCH_ARM, SOURCES, load_manifest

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
    relations.atomic_complete(Path(path), value)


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


def validate_evidence_row(row: dict, run: str, profile: dict, *, search_arm: str = SEARCH_ARM) -> None:
    if any(row[field] is None for field in EVIDENCE_FIELDS):
        raise ValueError(f"Null evidence field: {run} {row.get('spectrum')}")
    if row["sample"] != run or row["source"] not in SOURCES or row["search_arm"] != search_arm:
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


PATTERN_SCHEMA = pa.schema(
    [
        ("pattern_id", pa.int64()),
        ("signature", pa.string()),
        ("interval_sequences", pa.string()),
        ("interval_mass_units", pa.string()),
        ("seed", pa.string()),
        ("seed_interval", pa.int64()),
        ("seed_oxidations", pa.string()),
        ("status", pa.string()),
    ]
)
NATIVE_OWNER_SCHEMA = pa.schema(
    [
        ("owner_id", pa.int64()),
        ("sample", pa.string()),
        ("source", pa.string()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("pattern_id", pa.int64()),
        ("evidence_complete", pa.bool_()),
        ("status", pa.string()),
        ("evidence", pa.string()),
        ("search_arm", pa.string()),
    ]
)
WINDOW_SCHEMA = pa.schema(
    [("owner_id", pa.int64()), ("pattern_id", pa.int64()), ("low", pa.int64()), ("high", pa.int64())]
)
POPULATION_SCHEMA = pa.schema([("sample", pa.string()), ("norm", pa.string()), ("source", pa.string())])
SCOPE_SCHEMA = pa.schema(
    [
        ("sample", pa.string()),
        ("source", pa.string()),
        ("complete", pa.bool_()),
        ("accepted", pa.int64()),
        ("emitted", pa.int64()),
        ("missing", pa.int64()),
        ("sampled", pa.int64()),
    ]
)
NATIVE_SCHEMAS = {
    "patterns": PATTERN_SCHEMA,
    "owners": NATIVE_OWNER_SCHEMA,
    "windows": WINDOW_SCHEMA,
    "population": POPULATION_SCHEMA,
    "evidence_scope": SCOPE_SCHEMA,
}
NATIVE_FILES = tuple(f"{name}.parquet" for name in NATIVE_SCHEMAS)
RAW_NATIVE_SCHEMA = pa.schema(
    [
        ("sample", pa.string()),
        ("source", pa.string()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("signature", pa.string()),
        ("evidence_complete", pa.bool_()),
        ("evidence", pa.string()),
        ("search_arm", pa.string()),
        ("observed_neutral_mass", pa.float64()),
    ]
)


def file_relation(path: Path, keys: tuple[str, ...]) -> relations.Relation:
    with pq.ParquetFile(path) as reader:
        return relations.Relation((path,), reader.schema_arrow, keys, reader.metadata.num_rows)


def project_file(path: Path, output: Path, columns: dict[str, str]) -> Path:
    original = pq.read_schema(path)
    schema = pa.schema(
        [pa.field(new, original.field(old).type, nullable=original.field(old).nullable) for old, new in columns.items()]
    )
    relations.write_batches(
        output,
        schema,
        (
            pa.Table.from_batches([batch]).rename_columns(list(columns.values()))
            for batch in relations.scan_batches(path, columns=list(columns))
        ),
    )
    return output


def sort_file(path: Path, output: Path, keys: tuple[str, ...], memory_bytes: int, *, unique: bool = False) -> Path:
    relations.external_sort(path, output, keys, memory_bytes=memory_bytes, unique=unique)
    return output


def number_file(path: Path, output: Path, schema: pa.Schema, name: str, *, start: int = 0) -> None:
    def batches() -> Iterator[pa.RecordBatch | pa.Table]:
        offset = start
        for batch in relations.scan_batches(path):
            table = pa.Table.from_batches([batch]).add_column(
                0, name, pa.array(np.arange(offset, offset + len(batch), dtype=np.int64))
            )
            offset += len(batch)
            yield table.select(schema.names)

    relations.write_batches(output, schema, batches())


def _prepare_census(output: Path, manifest: dict, runs: set[str], memory_bytes: int) -> None:  # noqa: C901 -- explicit bounded scientific stages
    def rows() -> Iterator[dict]:
        for batch in relations.scan_batches(
            check_identity(manifest["evidence"], digest=True), columns=["sample", "norm", "catalogue", "appended"]
        ):
            for row in batch.to_pylist():
                if (
                    row["sample"] not in runs
                    or not row["norm"]
                    or any(type(row[source]) is not bool for source in SOURCES)
                    or not any(row[source] for source in SOURCES)
                ):
                    raise ValueError("Invalid census membership")
                for source in SOURCES:
                    if row[source]:
                        yield {"sample": row["sample"], "norm": row["norm"], "source": source}

    relations.write_rows(output / ".population.raw.parquet", POPULATION_SCHEMA, rows())
    sort_file(
        output / ".population.raw.parquet",
        output / "population.parquet",
        ("sample", "norm", "source"),
        memory_bytes,
        unique=True,
    )
    normsource_schema = pa.schema([("norm", pa.string()), ("source", pa.string())])
    project_file(
        output / "population.parquet", output / ".census.members.parquet", {"norm": "norm", "source": "source"}
    )
    sort_file(
        output / ".census.members.parquet",
        output / ".census.unique.parquet",
        ("norm", "source"),
        memory_bytes,
        unique=True,
    )

    def queries() -> Iterator[dict]:
        for batch in relations.scan_batches(
            check_identity(manifest["queries"], digest=True), columns=["norm", "catalogue", "appended"]
        ):
            for row in batch.to_pylist():
                if any(type(row[source]) is not bool for source in SOURCES) or not any(
                    row[source] for source in SOURCES
                ):
                    raise ValueError("Invalid query census assignment")
                for source in SOURCES:
                    if row[source]:
                        yield {"norm": row["norm"], "source": source}

    relations.write_rows(output / ".queries.raw.parquet", normsource_schema, queries())
    sort_file(
        output / ".queries.raw.parquet",
        output / ".queries.unique.parquet",
        ("norm", "source"),
        memory_bytes,
        unique=True,
    )
    if any(
        left != right
        for left, right in zip_longest(
            relations.scan_rows(output / ".census.unique.parquet"),
            relations.scan_rows(output / ".queries.unique.parquet"),
        )
    ):
        raise ValueError("Query memberships differ from the per-run census")
    norms = project_file(output / "population.parquet", output / ".census.norms.raw.parquet", {"norm": "norm"})
    sort_file(norms, output / ".census.norms.parquet", ("norm",), memory_bytes, unique=True)
    if file_relation(output / ".census.norms.parquet", ()).rows != manifest["population"]["peptide_count"]:
        raise ValueError("Census has an unexpected normalized peptide count")


class NativeGraphBuilder:
    """Construct immutable interval-pattern and owner files from raw evidence."""

    def __init__(self, output: Path, seeds: dict, memory_gb: int) -> None:
        self.destination, self.seeds, self.memory_bytes = output, seeds, memory_gb * 1024**3
        self.temporary = TemporaryDirectory(prefix="native-graph-")
        self.output = Path(self.temporary.name)
        output = self.output
        self.writer = pq.ParquetWriter(output / ".native.raw.parquet", RAW_NATIVE_SCHEMA, compression="zstd")
        self.scope = []
        self.owners = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.writer.close()
        self.temporary.cleanup()

    def ingest(self, rows: Iterable[dict], *, complete: bool) -> None:
        pending = []
        for row in rows:
            pending.append(
                {
                    **{
                        name: row[name]
                        for name in ("sample", "source", "spectrum", "norm", "search_arm", "observed_neutral_mass")
                    },
                    "signature": compact([row["interval_sequences"], row["interval_mass_units"]]),
                    "evidence_complete": complete,
                    "evidence": compact(row),
                }
            )
            self.owners += 1
            if len(pending) == 8192:
                self.writer.write_table(pa.Table.from_pylist(pending, schema=RAW_NATIVE_SCHEMA))
                pending.clear()
        if pending:
            self.writer.write_table(pa.Table.from_pylist(pending, schema=RAW_NATIVE_SCHEMA))

    def finish(self, profile: dict) -> dict:  # noqa: C901 -- explicit bounded scientific stages
        self.writer.close()
        root = self.output
        signatures = project_file(
            root / ".native.raw.parquet", root / ".signatures.raw.parquet", {"signature": "signature"}
        )
        sort_file(signatures, root / ".signatures.parquet", ("signature",), self.memory_bytes, unique=True)
        schema = pa.schema([*list(PATTERN_SCHEMA)[1:], ("priority", pa.int64())])

        def patterns() -> Iterator[dict]:
            for row in relations.scan_rows(root / ".signatures.parquet"):
                sequences, masses = json.loads(row["signature"])
                seed, interval, oxidations = choose_seed(
                    sequences, masses, self.seeds["prove"], self.seeds["minimum"], self.seeds["proofs"]
                )
                yield {
                    "signature": row["signature"],
                    "interval_sequences": compact(sequences),
                    "interval_mass_units": compact(masses),
                    "seed": seed,
                    "seed_interval": interval,
                    "seed_oxidations": compact(oxidations),
                    "status": "ready" if seed else "no_seed",
                    "priority": 0 if seed else 1,
                }

        relations.write_rows(root / ".patterns.raw.parquet", schema, patterns())
        sort_file(
            root / ".patterns.raw.parquet",
            root / ".patterns.ordered.parquet",
            ("priority", "signature"),
            self.memory_bytes,
        )
        number_file(root / ".patterns.ordered.parquet", root / "patterns.parquet", PATTERN_SCHEMA, "pattern_id")
        owners = sort_file(
            root / ".native.raw.parquet",
            root / ".native.ordered.parquet",
            ("sample", "search_arm", "spectrum"),
            self.memory_bytes,
        )
        previous = None
        for row in relations.scan_rows(owners, columns=["sample", "search_arm", "spectrum"]):
            key = tuple(row.values())
            if key == previous:
                raise ValueError("Duplicate spectrum owner")
            previous = key
        owner_schema = pa.schema([("owner_id", pa.int64()), *RAW_NATIVE_SCHEMA])
        number_file(owners, root / ".native.numbered.parquet", owner_schema, "owner_id")
        owners = sort_file(
            root / ".native.numbered.parquet", root / ".native.signatures.parquet", ("signature",), self.memory_bytes
        )
        keys = project_file(
            root / "patterns.parquet",
            root / ".patterns.keys.raw.parquet",
            {"signature": "pattern_signature", "pattern_id": "pattern_id", "status": "pattern_status"},
        )
        keys = sort_file(keys, root / ".patterns.keys.parquet", ("pattern_signature",), self.memory_bytes)
        joined_schema = pa.schema([*owner_schema, ("pattern_id", pa.int64()), ("pattern_status", pa.string())])
        relations.write_batches(
            root / ".native.linked.parquet",
            joined_schema,
            relations.merge_join(
                file_relation(owners, ("signature",)),
                file_relation(keys, ("pattern_signature",)),
                ("signature",),
                ("pattern_signature",),
                joined_schema,
                memory_bytes=self.memory_bytes,
            ),
        )
        owners = sort_file(
            root / ".native.linked.parquet", root / ".native.complete.parquet", ("owner_id",), self.memory_bytes
        )
        coverage = Counter()

        def owner_rows() -> Iterator[dict]:
            for row in relations.scan_rows(owners):
                status = (
                    row["pattern_status"] if row["evidence_complete"] else f"sampled_evidence:{row['pattern_status']}"
                )
                coverage[f"{row['source']}:{status}"] += 1
                yield {**row, "status": status}

        relations.write_rows(root / "owners.parquet", NATIVE_OWNER_SCHEMA, owner_rows())

        def windows() -> Iterator[dict]:
            for row in relations.scan_rows(owners, columns=["owner_id", "pattern_id", "observed_neutral_mass"]):
                for low, high in precursor_windows(row["observed_neutral_mass"]):
                    yield {"owner_id": row["owner_id"], "pattern_id": row["pattern_id"], "low": low, "high": high}

        relations.write_rows(root / ".windows.raw.parquet", WINDOW_SCHEMA, windows())
        sort_file(
            root / ".windows.raw.parquet",
            root / "windows.parquet",
            ("owner_id", "low", "high"),
            self.memory_bytes,
            unique=True,
        )
        relations.write_rows(root / "evidence_scope.parquet", SCOPE_SCHEMA, self.scope)
        observed = project_file(
            root / "owners.parquet",
            root / ".observed.members.raw.parquet",
            {"sample": "sample", "norm": "norm", "source": "source"},
        )
        observed = sort_file(
            observed, root / ".observed.members.parquet", ("sample", "norm", "source"), self.memory_bytes, unique=True
        )
        expected = file_relation(root / "population.parquet", ("sample", "norm", "source"))
        schema = POPULATION_SCHEMA
        outside = sum(
            len(batch)
            for batch in relations.merge_join(
                file_relation(observed, expected.keys),
                expected,
                expected.keys,
                expected.keys,
                schema,
                how="left_anti",
                memory_bytes=self.memory_bytes,
            )
        )
        if outside:
            raise ValueError("Annotated peptide is outside its frozen population")
        missing = sum(
            len(batch)
            for batch in relations.merge_join(
                expected,
                file_relation(observed, expected.keys),
                expected.keys,
                expected.keys,
                schema,
                how="left_anti",
                memory_bytes=self.memory_bytes,
            )
        )
        _publish_preparation_files(root, profile, self.memory_bytes)
        for path in root.glob(".*.parquet"):
            path.unlink()
        searchable = sum(
            row["status"] == "ready" for row in relations.scan_rows(root / "patterns.parquet", columns=["status"])
        )
        for name in (*NATIVE_FILES, "queries.tsv", "mass_profile.tsv"):
            shutil.copyfile(root / name, self.destination / name)
        return {
            "owners": self.owners,
            "patterns": file_relation(root / "patterns.parquet", ()).rows,
            "coverage": dict(coverage),
            "searchable_patterns": searchable,
            "missing_population_memberships": missing,
        }


def _prepare_evidence_sidecar(path: Path, manifest_info: tuple[dict, dict], seeds: dict, counters: dict) -> dict:
    manifest, manifest_identity = manifest_info
    run = path.stem
    if run not in manifest["analysis_identity"]["cohort"]["samples"]:
        raise ValueError(f"Evidence run is outside frozen cohort: {run}")
    sidecar_path = path.with_suffix(".json")
    sidecar = read_json(sidecar_path)
    if (
        sidecar.get("schema") != "anchor_mapping_evidence/v2"
        or sidecar.get("population") != manifest["population"]
        or sidecar.get("acceptance") != manifest["acceptance"]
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
    for source in SOURCES:
        arm = manifest["population"]["search_arm"]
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
        accepted = manifest["accepted_counts"][manifest["population"]["search_arm"]][run][source]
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


def _ingest_evidence_rows(
    graph: NativeGraphBuilder, path: Path, sidecar: dict, seeds: dict, counters: dict
) -> Counter[str]:
    run = path.stem
    parquet = _prepare_evidence_parquet(path, sidecar)
    emitted = Counter()
    for batch in parquet.iter_batches(batch_size=8192, columns=list(EVIDENCE_FIELDS)):
        rows = batch.to_pylist()
        for row in rows:
            validate_evidence_row(row, run, sidecar["profile"], search_arm=sidecar["population"]["search_arm"])
            emitted[row["source"]] += 1
        graph.ingest(rows, complete=sidecar["complete"])
    return emitted


def _prepare_evidence_file(
    graph: NativeGraphBuilder, path: Path, manifest_info: tuple[dict, dict], seeds: dict, counters: dict
) -> dict:
    manifest, _ = manifest_info
    sidecar = _prepare_evidence_sidecar(path, manifest_info, seeds, counters)
    run = path.stem
    _validate_evidence_sources(sidecar, manifest, run)
    emitted = _ingest_evidence_rows(graph, path, sidecar, seeds, counters)
    for source in SOURCES:
        counts = sidecar["counts"][source]
        accepted, written, missing, omitted = (counts[key] for key in ("accepted", "emitted", "missing", "sampled"))
        if (
            any(type(value) is not int or value < 0 for value in (accepted, written, missing, omitted))
            or written != emitted[source]
            or accepted != written + missing + omitted
            or (sidecar["complete"] and (missing or omitted))
        ):
            raise ValueError(f"Evidence count/completeness disagreement: {run}/{source}")
        graph.scope.append(
            {
                "sample": run,
                "source": source,
                "complete": sidecar["complete"],
                **{key: counts[key] for key in ("accepted", "emitted", "missing", "sampled")},
            }
        )
    return {
        "evidence": identity(path, digest=False) | {"sha256": sidecar["output"]["sha256"]},
        "sidecar": identity(path.with_suffix(".json")),
        "counts": sidecar["counts"],
        "complete": sidecar["complete"],
        "sampled": sidecar["sampled"],
        "profile": sidecar["profile"],
        "source_identities": sidecar["source_identities"],
    }


def _publish_preparation_files(output: Path, profile: dict, memory_bytes: int) -> None:
    windows = sort_file(
        output / "windows.parquet", output / ".windows.pattern.parquet", ("pattern_id", "low", "high"), memory_bytes
    )
    groups = iter(groupby(relations.scan_rows(windows), key=lambda row: row["pattern_id"]))
    next_windows = next(groups, None)
    with (output / "queries.tsv").open("w") as stream:
        stream.write("\t".join(QUERY_HEADER) + "\n")
        for row in relations.scan_rows(output / "patterns.parquet"):
            if row["status"] != "ready":
                continue
            pattern = row["pattern_id"]
            if next_windows is None or next_windows[0] != pattern:
                raise ValueError("Seeded pattern has no precursor windows")
            stream.write(
                f"{pattern}\t{row['seed']}\t{row['seed_interval']}\t{','.join(map(str, json.loads(row['interval_mass_units'])))}\t"
            )
            merged = None
            first = True
            for window in next_windows[1]:
                low, high = window["low"], window["high"]
                if merged is not None and low <= merged[1] + 1:
                    merged[1] = max(merged[1], high)
                else:
                    if merged is not None:
                        stream.write(("" if first else ";") + f"{merged[0]}:{merged[1]}")
                        first = False
                    merged = [low, high]
            if merged is not None:
                stream.write(("" if first else ";") + f"{merged[0]}:{merged[1]}")
            stream.write("\n")
            next_windows = next(groups, None)
    with (output / "mass_profile.tsv").open("w") as stream:
        for key, value in profile.items():
            stream.write(f"{key}\t{value}\n")


@app.command()
def prepare(
    evidence_dir: Path = typer.Option(...),
    output: Path = typer.Option(...),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    min_seed_length: int = typer.Option(1, min=1),
    memory_gb: int = 4,
) -> None:
    """Validate evidence; persist all owners, interval patterns and proven seeds."""
    log_to(output, "prepare")
    started = time.perf_counter()
    cpu_started = time.process_time()
    if (output / "preparation.json").exists() or any((output / name).exists() for name in NATIVE_FILES):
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
    with NativeGraphBuilder(output, seeds, memory_gb) as graph:
        _prepare_census(graph.output, manifest, runs, graph.memory_bytes)
        counters = {"evidence_profile": None}
        inputs = [_prepare_evidence_file(graph, path, (manifest, manifest_identity), seeds, counters) for path in files]
        missing_runs = runs - {path.stem for path in files}
        missing_coverage = Counter()
        for run in sorted(missing_runs):
            for source in SOURCES:
                accepted = manifest["accepted_counts"][manifest["population"]["search_arm"]][run][source]
                graph.scope.append(
                    {
                        "sample": run,
                        "source": source,
                        "complete": False,
                        "accepted": accepted,
                        "emitted": 0,
                        "missing": accepted,
                        "sampled": 0,
                    }
                )
                missing_coverage[f"{source}:missing_evidence"] += accepted
        graph_result = graph.finish(profile)
    next_owner, next_pattern = graph_result["owners"], graph_result["patterns"]
    coverage = Counter(graph_result["coverage"]) + missing_coverage
    population_complete = len(files) == len(runs) and all(item["complete"] for item in inputs)
    if population_complete and next_owner != manifest["population"]["accepted_psms"]:
        raise ValueError("Complete evidence owner count differs from the accepted population")
    # This same-ingestion checkpoint, never an old pilot, certifies recovery.
    report = {
        "schema": "anchor_mapping_preparation/v2",
        "scientific_model": MODEL,
        "population": manifest["population"],
        "acceptance": manifest["acceptance"],
        "complete": False,
        "input_manifest": identity(manifest_path),
        "runner": identity(__file__),
        "producers": {"runner": identity(__file__), "file_relations": identity(relations.__file__)},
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
        "files": {name: identity(output / name) for name in NATIVE_FILES},
    }
    write_json(output / "preparation.ingested.json", report)
    searched = graph_result["searchable_patterns"]
    missing_population = graph_result["missing_population_memberships"]
    report.update(
        complete=True,
        searchable_patterns=searched,
        missing_population_memberships=missing_population,
        population_complete=population_complete and missing_population == 0,
        elapsed_seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu_started,
        files={name: identity(output / name) for name in (*NATIVE_FILES, "queries.tsv", "mass_profile.tsv")},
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
        or preparation.get("population") is None
        or preparation.get("scientific_model") != MODEL
        or not preparation.get("complete")
    ):
        raise ValueError("Preparation is absent, incomplete or incompatible")
    check_identity(preparation["input_manifest"], digest=True)
    frozen = load_manifest(preparation["input_manifest"]["path"])
    if preparation["population"] != frozen["population"] or preparation["acceptance"] != frozen["acceptance"]:
        raise ValueError("Preparation acceptance or population differs from its frozen inputs")
    for record in preparation["references"].values():
        check_identity(record)
    for record in preparation["auxiliary_taxonomy"].values():
        check_identity(record)
    for name in (*NATIVE_FILES, "queries.tsv", "mass_profile.tsv"):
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
            with TemporaryDirectory(prefix="anchor-engine-build-") as directory:
                temporary = Path(directory) / binary.name
                command = [str(compiler), *flags, str(source), "-o", str(temporary)]
                logger.info("Compiling engine: {}", command)
                subprocess.run(command, check=True)  # noqa: S603 -- compiler executable is validated above.
                relations._publish(temporary, binary)
            binary.chmod(0o755)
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
        "population": preparation["population"],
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


def _local_preparation(preparation: dict, root: Path) -> dict:
    """Verify staged bytes and keep source identities in the published manifest."""
    localized = dict(preparation["files"])
    for name in NATIVE_FILES:
        source = preparation["files"][name]
        check_identity(source)
        local = identity(root / name)
        if local["sha256"] != source["sha256"] or local["size"] != source["size"]:
            raise ValueError(f"Staged prepared file differs from frozen source: {name}")
        localized[name] = local
    return {**preparation, "files": localized}


NATIVE_HIT_SCHEMA = pa.schema(
    [("kind", pa.string()), ("pattern_id", pa.int64()), ("taxid", pa.int64()), ("mass", pa.int64())]
)
OWNER_TAXA_SCHEMA = pa.schema([("owner_id", pa.int64()), ("taxid", pa.int64())])
OWNER_PRESENCE_SCHEMA = pa.schema([("owner_id", pa.int64())])
OWNER_RESULT_SCHEMA = pa.schema(
    [
        ("owner_id", pa.int64()),
        ("search_complete", pa.bool_()),
        ("uniref_complete", pa.bool_()),
        ("uhgp_complete", pa.bool_()),
        ("taxonomy_complete", pa.bool_()),
    ]
)


def _ingest_hit_shards(kind: str, records: list[dict], output: Path, memory_gb: int) -> Path:
    """Validate and reduce native TSV evidence with bounded Arrow decoding."""
    if memory_gb < 1:
        raise ValueError("Hit ingestion requires a positive memory budget")
    raw_types = {name: pa.string() if name == "protein" else pa.int64() for name in HIT_HEADER}

    def batches() -> Iterator[pa.RecordBatch | pa.Table]:
        for record in records:
            path = check_identity(record, digest=True)
            with path.open("rb") as stream:
                reader = csv_io.open_csv(
                    stream,
                    read_options=csv_io.ReadOptions(block_size=8 * 1024**2),
                    parse_options=csv_io.ParseOptions(delimiter="\t"),
                    convert_options=csv_io.ConvertOptions(column_types=raw_types),
                )
                if reader.schema.names != HIT_HEADER:
                    raise ValueError("Incorrect native hit TSV header")
                for batch in reader:
                    if (
                        any(batch.column(name).null_count for name in HIT_HEADER)
                        or pc.any(pc.equal(batch.column("protein"), "")).as_py()
                    ):
                        raise ValueError("Invalid native protein-hit provenance")
                    table = (
                        pa.Table.from_batches([batch])
                        .select(["pattern_id", "taxid", "neutral_mass_units"])
                        .rename_columns(["pattern_id", "taxid", "mass"])
                    )
                    yield table.add_column(0, "kind", pa.repeat(kind, len(table)))

    relations.sort_relation(
        batches(),
        NATIVE_HIT_SCHEMA,
        ("pattern_id", "mass", "taxid", "kind"),
        output,
        memory_bytes=memory_gb * 1024**3,
        unique=True,
    )
    return output


def _reduce_scan_hits(work: Path, scan_state: dict, preparation: dict, memory_gb: int) -> tuple[dict, dict, dict]:  # noqa: C901 -- explicit bounded scientific stages
    completeness, consumed, evidence = {}, {}, {}
    memory_bytes = memory_gb * 1024**3
    pattern_path = Path(preparation["files"]["patterns.parquet"]["path"])
    keys = project_file(
        pattern_path,
        work / "pattern.keys.raw.parquet",
        {"pattern_id": "prepared_pattern_id", "status": "pattern_status"},
    )
    keys = sort_file(keys, work / "pattern.keys.parquet", ("prepared_pattern_id",), memory_bytes)
    window_path = sort_file(
        Path(preparation["files"]["windows.parquet"]["path"]),
        work / "windows.pattern_mass.parquet",
        ("pattern_id", "low", "high"),
        memory_bytes,
    )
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
                records = [identity(path) for path in sorted(directory.glob("shard_*.tsv"))]
        completeness[kind], consumed[kind] = complete, records
        hits = _ingest_hit_shards(kind, records, work / f"{kind}.hits.parquet", memory_gb)
        observed = project_file(hits, work / f"{kind}.observed.raw.parquet", {"pattern_id": "pattern_id"})
        observed = sort_file(observed, work / f"{kind}.observed.parquet", ("pattern_id",), memory_bytes, unique=True)
        schema = pa.schema(
            [("pattern_id", pa.int64()), ("prepared_pattern_id", pa.int64()), ("pattern_status", pa.string())]
        )
        joined = relations.merge_join(
            file_relation(observed, ("pattern_id",)),
            file_relation(keys, ("prepared_pattern_id",)),
            ("pattern_id",),
            ("prepared_pattern_id",),
            schema,
            how="left",
            memory_bytes=memory_bytes,
        )
        if any(
            row["prepared_pattern_id"] is None or row["pattern_status"] != "ready"
            for batch in joined
            for row in batch.to_pylist()
        ):
            raise ValueError("Engine emitted a hit for an unknown or unseeded pattern")
        index_root = work / f"{kind}.index"
        index_root.mkdir()
        hit_index = PatternMassIndex(file_relation(hits, ("pattern_id", "mass")), index_root, memory_bytes)
        schema = OWNER_TAXA_SCHEMA if kind == "uniref100" else OWNER_PRESENCE_SCHEMA

        def matched_batches() -> Iterator[pa.RecordBatch | pa.Table]:
            for window in relations.scan_rows(window_path):
                for batch in hit_index.batches(window["pattern_id"], window["low"], window["high"]):
                    columns = {"owner_id": pa.repeat(window["owner_id"], len(batch))}
                    if kind == "uniref100":
                        columns["taxid"] = batch.column("taxid")
                    yield pa.table(columns, schema=schema)

        target = work / ("owner_taxa.parquet" if kind == "uniref100" else "owner_presence.parquet")
        relations.sort_relation(
            matched_batches(), schema, tuple(schema.names), target, memory_bytes=memory_bytes, unique=True
        )
        evidence["owner_taxa" if kind == "uniref100" else "owner_presence"] = target
        hit_index.close()
    return evidence, completeness, consumed


def _reduce_psm_maps(  # noqa: PLR0913 -- explicit scientific input files
    preparation: dict,
    evidence: dict,
    output: Path,
    work: Path,
    completeness: dict,
    attribution: Callable,
    common_columns: list[str],
) -> Counter:
    stream, writer = result_writer(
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
    taxa = iter(groupby(relations.scan_rows(evidence["owner_taxa"]), key=lambda row: row["owner_id"]))
    presence = iter(relations.scan_rows(evidence["owner_presence"]))
    next_taxa, next_presence = next(taxa, None), next(presence, None)
    counts = Counter()

    def results() -> Iterator[dict]:
        nonlocal next_taxa, next_presence
        for owner in relations.scan_rows(Path(preparation["files"]["owners.parquet"]["path"])):
            owner_id = owner["owner_id"]
            raw = []
            if next_taxa is not None and next_taxa[0] == owner_id:
                raw = [row["taxid"] for row in next_taxa[1]]
                next_taxa = next(taxa, None)
            present = next_presence is not None and next_presence["owner_id"] == owner_id
            if present:
                next_presence = next(presence, None)
            values = attribution(raw)
            eligible = owner["status"].split(":")[-1] == "ready"
            uniref_complete = eligible and completeness["uniref100"]
            uhgp_complete = eligible and completeness["uhgp90"]
            search_complete = uniref_complete and uhgp_complete
            values.update(
                {
                    **owner,
                    "evidence_status": owner["status"],
                    "search_complete": search_complete,
                    "uniref_search_complete": uniref_complete,
                    "uhgp_search_complete": uhgp_complete,
                    "status": result_status(
                        search_complete=search_complete,
                        taxonomy_complete=values["taxonomy_complete"],
                        has_hits=bool(raw),
                    ),
                    "all_hit_lca": values["known_hit_lca"] if search_complete and values["taxonomy_complete"] else None,
                    "uhgp_present": present,
                    "uhgp_presence_status": "present" if present else "absent" if uhgp_complete else "unknown",
                }
            )
            writer.writerow(serializable_row({name: values[name] for name in writer.fieldnames}))
            counts[f"{owner['source']}:{values['status']}"] += 1
            yield {
                "owner_id": owner_id,
                "search_complete": search_complete,
                "uniref_complete": uniref_complete,
                "uhgp_complete": uhgp_complete,
                "taxonomy_complete": values["taxonomy_complete"],
            }
        if next_taxa is not None or next_presence is not None:
            raise ValueError("Evidence is outside the prepared owners")

    try:
        relations.write_rows(work / "owner_result.parquet", OWNER_RESULT_SCHEMA, results())
    finally:
        stream.close()
    return counts


def _native_aggregate(
    path: Path, output: Path, keys: tuple[str, ...], schema: pa.Schema, aggregates: dict[str, str]
) -> Path:
    def rows() -> Iterator[dict]:
        for key, values in groupby(relations.scan_rows(path), key=lambda row: tuple(row[name] for name in keys)):
            result = dict(zip(keys, key, strict=True))
            for name, op in aggregates.items():
                result[name] = 0 if op == "sum" else True
            for row in values:
                for name, op in aggregates.items():
                    result[name] = result[name] + row[name] if op == "sum" else result[name] and bool(row[name])
            yield result

    relations.write_rows(output, schema, rows())
    return output


def _native_join(  # noqa: PLR0913 -- explicit relation columns and resource bounds
    left: Path,
    right: Path,
    left_keys: tuple,
    right_keys: tuple,
    schema: pa.Schema,
    output: Path,
    memory_bytes: int,
    *,
    how: str = "inner",
) -> Path:
    relations.write_batches(
        output,
        schema,
        relations.merge_join(
            file_relation(left, left_keys),
            file_relation(right, right_keys),
            left_keys,
            right_keys,
            schema,
            how=how,
            memory_bytes=memory_bytes,
        ),
    )
    return output


def _native_peptide_evidence(preparation: dict, evidence: dict, work: Path, memory_bytes: int) -> dict:
    mapping = project_file(
        Path(preparation["files"]["owners.parquet"]["path"]),
        work / "owner.norm.keys.parquet",
        {"owner_id": "mapped_owner_id", "norm": "norm"},
    )
    result = {}
    for name in ("taxa", "presence"):
        schema = pa.schema([("norm", pa.string()), *([("taxid", pa.int64())] if name == "taxa" else [])])
        joined = relations.merge_join(
            file_relation(evidence[f"owner_{name}"], ("owner_id",)),
            file_relation(mapping, ("mapped_owner_id",)),
            ("owner_id",),
            ("mapped_owner_id",),
            schema,
            memory_bytes=memory_bytes,
        )
        target = work / f"peptide_{name}.parquet"
        relations.sort_relation(joined, schema, tuple(schema.names), target, memory_bytes=memory_bytes, unique=True)
        result[name] = target
    return result


def _native_memberships(preparation: dict, work: Path, memory_bytes: int) -> Path:
    owners = Path(preparation["files"]["owners.parquet"]["path"])
    count_schema = pa.schema(
        [("sample", pa.string()), ("source", pa.string()), ("norm", pa.string()), ("owners", pa.int64())]
    )

    def counts() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in relations.scan_batches(owners, columns=["sample", "source", "norm"]):
            yield pa.Table.from_batches([batch]).append_column("owners", pa.repeat(1, len(batch)))

    relations.sort_relation(
        counts(),
        count_schema,
        ("sample", "source", "norm"),
        work / "owner.count.values.parquet",
        memory_bytes=memory_bytes,
    )
    counts = _native_aggregate(
        work / "owner.count.values.parquet",
        work / "owner.counts.parquet",
        ("sample", "source", "norm"),
        count_schema,
        {"owners": "sum"},
    )
    counts = project_file(
        counts,
        work / "owner.count.keys.parquet",
        {"sample": "owner_sample", "source": "owner_source", "norm": "owner_norm", "owners": "owners"},
    )
    population = sort_file(
        Path(preparation["files"]["population.parquet"]["path"]),
        work / "population.ordered.parquet",
        ("sample", "source", "norm"),
        memory_bytes,
    )
    schema = pa.schema([*POPULATION_SCHEMA, ("owners", pa.int64())])
    members = _native_join(
        population,
        counts,
        ("sample", "source", "norm"),
        ("owner_sample", "owner_source", "owner_norm"),
        schema,
        work / "members.counts.parquet",
        memory_bytes,
        how="left",
    )
    scope = project_file(
        Path(preparation["files"]["evidence_scope.parquet"]["path"]),
        work / "scope.keys.raw.parquet",
        {"sample": "scope_sample", "source": "scope_source", "complete": "complete", "sampled": "sampled"},
    )
    scope = sort_file(scope, work / "scope.keys.parquet", ("scope_sample", "scope_source"), memory_bytes)
    schema = pa.schema([*schema, ("complete", pa.bool_()), ("sampled", pa.int64())])
    members = _native_join(
        members,
        scope,
        ("sample", "source"),
        ("scope_sample", "scope_source"),
        schema,
        work / "members.scope.parquet",
        memory_bytes,
        how="left",
    )
    return sort_file(members, work / "memberships.parquet", ("norm", "sample", "source"), memory_bytes)


def _reduce_peptide_maps(  # noqa: PLR0913, PLR0915 -- exhaustive coverage and attribution
    preparation: dict,
    evidence: dict,
    output: Path,
    work: Path,
    attribution: Callable,
    common_columns: list[str],
    memory_gb: int,
) -> Counter:
    memory_bytes = memory_gb * 1024**3
    peptide_evidence = _native_peptide_evidence(preparation, evidence, work, memory_bytes)
    memberships = _native_memberships(preparation, work, memory_bytes)
    owners = Path(preparation["files"]["owners.parquet"]["path"])
    schema = pa.schema([*NATIVE_OWNER_SCHEMA, *list(OWNER_RESULT_SCHEMA)[1:]])
    result_keys = project_file(
        work / "owner_result.parquet",
        work / "result.keys.parquet",
        {"owner_id": "result_owner_id", **{name: name for name in OWNER_RESULT_SCHEMA.names[1:]}},
    )
    linked = _native_join(
        owners, result_keys, ("owner_id",), ("result_owner_id",), schema, work / "owners.result.parquet", memory_bytes
    )
    count_schema = pa.schema(
        [
            ("norm", pa.string()),
            ("owner_count", pa.int64()),
            ("search_complete", pa.bool_()),
            ("uniref_complete", pa.bool_()),
            ("uhgp_complete", pa.bool_()),
        ]
    )

    def counts() -> Iterator[pa.RecordBatch | pa.Table]:
        for batch in relations.scan_batches(
            linked, columns=["norm", "search_complete", "uniref_complete", "uhgp_complete"]
        ):
            yield pa.Table.from_batches([batch]).add_column(1, "owner_count", pa.repeat(1, len(batch)))

    relations.sort_relation(
        counts(), count_schema, ("norm",), work / "peptide.count.values.parquet", memory_bytes=memory_bytes
    )
    _native_aggregate(
        work / "peptide.count.values.parquet",
        work / "peptide.counts.parquet",
        ("norm",),
        count_schema,
        {"owner_count": "sum", "search_complete": "min", "uniref_complete": "min", "uhgp_complete": "min"},
    )
    counters = iter(relations.scan_rows(work / "peptide.counts.parquet"))
    next_count = next(counters, None)
    taxa = iter(groupby(relations.scan_rows(peptide_evidence["taxa"]), key=lambda row: row["norm"]))
    next_taxa = next(taxa, None)
    presence = iter(relations.scan_rows(peptide_evidence["presence"]))
    next_presence = next(presence, None)
    stream, writer = result_writer(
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
    statuses = Counter()
    try:
        for norm, records in groupby(relations.scan_rows(memberships), key=lambda row: row["norm"]):
            members = []
            sources = set()
            population_complete = True
            for row in records:
                sources.add(row["source"])
                n_owners = row["owners"] or 0
                covered = bool(row["complete"]) and n_owners > 0
                population_complete &= covered
                members.append(
                    {
                        "sample": row["sample"],
                        "source": row["source"],
                        "owners": n_owners,
                        "evidence_complete": bool(row["complete"]),
                        "status": "observed"
                        if covered
                        else "sampled_evidence"
                        if row["sampled"]
                        else "missing_evidence",
                    }
                )
            count = (
                next_count
                if next_count is not None and next_count["norm"] == norm
                else {"owner_count": 0, "search_complete": False, "uniref_complete": False, "uhgp_complete": False}
            )
            if next_count is not None and next_count["norm"] == norm:
                next_count = next(counters, None)
            raw = []
            if next_taxa is not None and next_taxa[0] == norm:
                raw = [row["taxid"] for row in next_taxa[1]]
                next_taxa = next(taxa, None)
            present = next_presence is not None and next_presence["norm"] == norm
            if present:
                next_presence = next(presence, None)
            values = attribution(raw)
            search_complete = population_complete and count["search_complete"]
            uniref_complete = population_complete and count["uniref_complete"]
            uhgp_complete = population_complete and count["uhgp_complete"]
            values.update(
                norm=norm,
                catalogue="catalogue" in sources,
                appended="appended" in sources,
                catalogue_only="catalogue" in sources and "appended" not in sources,
                shared_assignments="catalogue" in sources and "appended" in sources,
                owner_count=count["owner_count"],
                population_memberships=members,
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
            writer.writerow(serializable_row(values))
            statuses[values["status"]] += 1
    finally:
        stream.close()
    if next_taxa is not None or next_presence is not None or next_count is not None:
        raise ValueError("Peptide evidence is outside the accepted census")
    return statuses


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
def reduce(output: Path = typer.Option(...), memory_gb: int = 4) -> None:
    """Reduce all completed shard hits, preserving partial knowledge and coverage."""
    log_to(output, "reduce")
    started = time.perf_counter()
    cpu_started = time.process_time()
    preparation = checked_preparation(output)
    scan_state = (
        read_json(output / "scan.json") if (output / "scan.json").exists() else {"references": {}, "complete": False}
    )
    if scan_state.get("references") and (
        scan_state.get("population") != preparation["population"]
        or scan_state.get("scientific_model") != MODEL
        or scan_state.get("preparation_sha256") != sha256(output / "preparation.json")
    ):
        raise ValueError("Scan was produced from another preparation or population")
    local_preparation = _local_preparation(preparation, output)
    write_json(
        output / "reduction.json",
        {
            "schema": "anchor_mapping_reduction/v2",
            "population": preparation["population"],
            "scientific_model": MODEL,
            "execution_complete": False,
            "search_complete": False,
        },
    )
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
    with TemporaryDirectory(prefix="native-mapping-reduce-") as temporary:
        work = Path(temporary)
        evidence, completeness, consumed = _reduce_scan_hits(work, scan_state, local_preparation, memory_gb)
        attribution = taxonomy_resolver(preparation)
        psm_counts = _reduce_psm_maps(
            local_preparation, evidence, output, work, completeness, attribution, common_columns
        )
        peptide_counts = _reduce_peptide_maps(
            local_preparation, evidence, output, work, attribution, common_columns, memory_gb
        )
    if (
        sum(peptide_counts.values()) != preparation["population"]["peptide_count"]
        or sum(psm_counts.values()) != preparation["owners"]
    ):
        raise ValueError("Reduction lost census norms or spectral owners")
    scaling = _measured_scan_scaling(scan_state)
    report = {
        "schema": "anchor_mapping_reduction/v2",
        "scientific_model": MODEL,
        "population": preparation["population"],
        "execution_complete": True,
        "runner": identity(__file__),
        "producers": {
            "runner": identity(__file__),
            "file_relations": identity(relations.__file__),
            "pattern_mass": identity(pattern_mass.__file__),
        },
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
