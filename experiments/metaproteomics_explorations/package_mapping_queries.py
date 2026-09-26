"""Prepare package sequence/composition queries from immutable spectrum evidence."""

import hashlib
import math
import sqlite3
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

import pyarrow.parquet as pq
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils import anchor_bag_matcher, mass_equivalent, peptides
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern, parse_pattern
from alphanovo.utils.mass_equivalent import (
    AA_MASS,
    CAM_MODIFICATION,
    build_swap_table,
    generate_modified_mass_equivalent_variants,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence
from outputs import anchor_figure_catalogue, anchor_mapping_inputs
from outputs import anchor_mapping_runner as runner

MODEL = "package_sequence_composition/v1"
POLICY = {
    "normalization": "normalize_peptide_sequence (I/L)",
    "aggregation": "all-mode, all-observation union; no exact-first suppression",
    "unmodified_swap_depth": 1,
    "bag_expand_mass_equivalents": False,
    "modified_variants": "generate_modified_mass_equivalent_variants for CAM-bearing forms; parallel union",
    "precursor_filter": False,
    "native_mass_interval_filter": False,
    "protein_hit_cap": None,
}
EXPECTED_OWNERS = 3249001
EXPECTED_NORMS = 403725
SOURCES = ("catalogue", "appended")
BATCH_SIZE = 8192
QUERY_BATCH_SIZE = 32768
RESIDUES = frozenset(AA_MASS)


class _Progress:
    def __init__(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("progress_seconds must be finite and positive")
        self.seconds = seconds
        self.last = time.monotonic()

    def emit(self, message: str, *args: object, stage: bool = False) -> None:
        now = time.monotonic()
        if stage or now - self.last >= self.seconds:
            logger.info(message, *args)
            self.last = now

    @contextmanager
    def blocking(self, description: str) -> Iterator[None]:
        stopped = Event()

        def heartbeat() -> None:
            while not stopped.wait(self.seconds):
                self.emit("Preparing package queries: {}", description)

        thread = Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()


class _Identities:
    def __init__(self) -> None:
        self.hashed = {}
        self.observed = {}

    def checked(self, record: dict, *, digest: bool = True) -> Path:
        if not {"path", "size", "mtime_ns", "sha256"} <= record.keys():
            raise ValueError("Incomplete bound file identity")
        path = runner.check_identity(record)
        key = str(path.resolve())
        if key in self.observed and self.observed[key] != record:
            raise ValueError(f"Conflicting frozen identities for {path}")
        self.observed[key] = record
        if digest and self.hashed.get(key) != record:
            runner.check_identity(record, digest=True)
            self.hashed[key] = record
        return path

    def remember(self, record: dict) -> None:
        key = str(Path(record["path"]).resolve())
        if key in self.observed and self.observed[key] != record:
            raise ValueError(f"Conflicting frozen identities for {key}")
        self.observed[key] = record
        self.hashed[key] = record

    def unchanged(self) -> None:
        for record in self.observed.values():
            runner.check_identity(record)


def _create_database(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-262144")
    db.executescript("""
        CREATE TABLE evidence_files(file_id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL);
        CREATE TABLE forms(form_id INTEGER PRIMARY KEY, norm TEXT NOT NULL, sequence TEXT NOT NULL,
            mods TEXT NOT NULL, mod_sites TEXT NOT NULL, modified TEXT NOT NULL,
            UNIQUE(sequence,mods,mod_sites));
        CREATE TABLE queries(query_id INTEGER PRIMARY KEY,
            kind TEXT NOT NULL CHECK(kind IN ('sequence','bag')), value TEXT NOT NULL,
            searchable INTEGER NOT NULL CHECK(searchable IN (0,1)), UNIQUE(kind,value));
        CREATE TABLE owners(owner_id INTEGER PRIMARY KEY,
            sample TEXT NOT NULL, source TEXT NOT NULL CHECK(source IN ('catalogue','appended')),
            spectrum TEXT NOT NULL, norm TEXT NOT NULL, form_id INTEGER NOT NULL REFERENCES forms,
            bag_query_id INTEGER REFERENCES queries,
            bag_status TEXT NOT NULL CHECK(bag_status IN ('searchable','unsearchable','not_applicable')),
            evidence_file_id INTEGER NOT NULL REFERENCES evidence_files,
            evidence_row INTEGER NOT NULL CHECK(evidence_row>=0), UNIQUE(sample,spectrum),
            UNIQUE(evidence_file_id,evidence_row),
            CHECK((bag_status='not_applicable')=(bag_query_id IS NULL)));
        CREATE TABLE norm_queries(norm TEXT NOT NULL, query_id INTEGER NOT NULL REFERENCES queries,
            mode TEXT NOT NULL CHECK(mode IN ('exact','mass_swap')), PRIMARY KEY(norm,query_id,mode));
        CREATE TABLE form_queries(form_id INTEGER NOT NULL REFERENCES forms,
            query_id INTEGER NOT NULL REFERENCES queries, PRIMARY KEY(form_id,query_id));
        CREATE INDEX forms_norm ON forms(norm);
        CREATE INDEX owners_population ON owners(sample,source,norm);
        CREATE TEMP TABLE population(sample TEXT NOT NULL,source TEXT NOT NULL,
            norm TEXT NOT NULL,PRIMARY KEY(sample,source,norm));
        CREATE TEMP TABLE batch_owners(sample TEXT,source TEXT,spectrum TEXT,norm TEXT,
            sequence TEXT,mods TEXT,mod_sites TEXT,bag TEXT,bag_status TEXT,evidence_row INTEGER);
        CREATE TEMP TABLE batch_queries(norm TEXT,form_id INTEGER,value TEXT,mode TEXT);
    """)
    return db


def _modified_sequence(alphabet: Alphabet, sequence: str, mods: str, mod_sites: str) -> str:
    if not isinstance(sequence, str) or not sequence or set(sequence) - RESIDUES:
        raise ValueError("Invalid evidence sequence")
    if not isinstance(mods, str) or not isinstance(mod_sites, str):
        raise TypeError("Modification fields must be nonnull strings")
    names = mods.split(";") if mods else []
    sites = [int(site) for site in mod_sites.split(";")] if mod_sites else []
    if len(names) != len(sites) or len(set(sites)) != len(sites):
        raise ValueError("Modification/site count mismatch or duplicate localization")
    for name, site in zip(names, sites, strict=True):
        if name in (CAM_MODIFICATION, "Oxidation@M"):
            valid = 1 <= site <= len(sequence) and sequence[site - 1] == name.rsplit("@", 1)[1]
        else:
            valid = name == "Acetyl@Any_N-term" and site == 0
        if not valid:
            raise ValueError(f"Unsupported evidence modification/localization: {name}@{site}")
    return "".join(alphabet.apply_modifications(sequence, mods, mod_sites))


def _bag_query(pattern: str, norm: str) -> tuple[str | None, str]:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Empty bag pattern in complete evidence")
    elements = parse_pattern(pattern, normalizer=normalize_peptide_sequence)
    parts = []
    cursor = 0
    contains_bag = False
    for element in elements:
        if isinstance(element, str):
            if not element or set(element) - RESIDUES or norm[cursor : cursor + len(element)] != element:
                raise ValueError("Bag anchor does not preserve its evidence sequence")
            cursor += len(element)
            parts.append(element)
        else:
            length = sum(element.values())
            if not length or set(element) - RESIDUES or Counter(norm[cursor : cursor + length]) != element:
                raise ValueError("Bag composition does not preserve its evidence sequence")
            cursor += length
            parts.append("[" + "".join(sorted(element.elements())) + "]")
            contains_bag = True
    if cursor != len(norm):
        raise ValueError("Bag pattern does not cover its complete evidence sequence")
    canonical = "".join(parts)
    if not contains_bag:
        return None, "not_applicable"
    return canonical, "searchable" if is_searchable_pattern(canonical) else "unsearchable"


def _ingest_rows(db: sqlite3.Connection, file_id: int, rows: Iterable[tuple[int, dict]], alphabet: Alphabet) -> None:
    """Insert one bounded batch of (absolute row index, accepted evidence) pairs."""
    staged = []
    for row_index, row in rows:
        sequence, norm = row["sequence"], row["norm"]
        if not isinstance(sequence, str) or not sequence or set(sequence) - RESIDUES:
            raise ValueError("Invalid evidence sequence")
        if normalize_peptide_sequence(sequence) != norm:
            raise ValueError("Evidence normalized peptide differs from its sequence")
        bag, status = _bag_query(row["pattern"], norm)
        staged.append(
            (
                row["sample"],
                row["source"],
                row["spectrum"],
                norm,
                sequence,
                row["mods"],
                row["mod_sites"],
                bag,
                status,
                row_index,
            )
        )
    with db:
        db.execute("DELETE FROM batch_owners")
        db.executemany("INSERT INTO batch_owners VALUES(?,?,?,?,?,?,?,?,?,?)", staged)
        new_forms = db.execute("""SELECT DISTINCT b.norm,b.sequence,b.mods,b.mod_sites FROM batch_owners b
            LEFT JOIN forms f ON f.sequence=b.sequence AND f.mods=b.mods AND f.mod_sites=b.mod_sites
            WHERE f.form_id IS NULL""").fetchall()
        db.executemany(
            "INSERT INTO forms(norm,sequence,mods,mod_sites,modified) VALUES(?,?,?,?,?)",
            ((*form, _modified_sequence(alphabet, *form[1:])) for form in new_forms),
        )
        db.execute("""INSERT OR IGNORE INTO queries(kind,value,searchable)
            SELECT DISTINCT 'bag',bag,bag_status='searchable' FROM batch_owners WHERE bag IS NOT NULL""")
        db.execute(
            """INSERT INTO owners(sample,source,spectrum,norm,form_id,bag_query_id,
                bag_status,evidence_file_id,evidence_row)
            SELECT b.sample,b.source,b.spectrum,b.norm,f.form_id,q.query_id,b.bag_status,?,b.evidence_row
            FROM batch_owners b JOIN forms f ON f.sequence=b.sequence AND f.mods=b.mods AND f.mod_sites=b.mod_sites
            LEFT JOIN queries q ON q.kind='bag' AND q.value=b.bag""",
            (file_id,),
        )


def _flush_queries(db: sqlite3.Connection, links: list[tuple[str | None, int | None, str, str]]) -> None:
    with db:
        db.execute("DELETE FROM batch_queries")
        db.executemany("INSERT INTO batch_queries VALUES(?,?,?,?)", links)
        db.execute("""INSERT OR IGNORE INTO queries(kind,value,searchable)
            SELECT DISTINCT 'sequence',value,1 FROM batch_queries""")
        db.execute("""INSERT OR IGNORE INTO norm_queries
            SELECT b.norm,q.query_id,b.mode FROM batch_queries b
            JOIN queries q ON q.kind='sequence' AND q.value=b.value WHERE b.form_id IS NULL""")
        db.execute("""INSERT OR IGNORE INTO form_queries
            SELECT b.form_id,q.query_id FROM batch_queries b
            JOIN queries q ON q.kind='sequence' AND q.value=b.value WHERE b.form_id IS NOT NULL""")
    links.clear()


def _generate_queries(db: sqlite3.Connection, progress: _Progress) -> None:
    swaps = build_swap_table()
    links = []
    count = 0
    for (norm,) in db.execute("SELECT DISTINCT norm FROM forms ORDER BY norm"):
        links.append((norm, None, norm, "exact"))
        for variant in sorted(generate_variants(norm, swaps)):
            links.append((norm, None, variant, "mass_swap"))
            if len(links) >= QUERY_BATCH_SIZE:
                _flush_queries(db, links)
        count += 1
        progress.emit("Generated exact/one-swap queries for {:,} normalized peptides", count)
    if links:
        _flush_queries(db, links)
    progress.emit("Completed exact/one-swap query generation for {:,} normalized peptides", count, stage=True)
    count = 0
    for form_id, modified in db.execute(
        "SELECT form_id,modified FROM forms WHERE instr(mods,?)>0 ORDER BY form_id", (CAM_MODIFICATION,)
    ):
        for variant in sorted(generate_modified_mass_equivalent_variants(modified)):
            links.append((None, form_id, normalize_peptide_sequence(variant), "modified_mass_swap"))
            if len(links) >= QUERY_BATCH_SIZE:
                _flush_queries(db, links)
        count += 1
        progress.emit("Generated parallel CAM queries for {:,} peptidoforms", count)
    if links:
        _flush_queries(db, links)
    progress.emit("Completed parallel CAM query generation for {:,} peptidoforms", count, stage=True)


def _check_preparation(record: dict) -> None:
    if (
        record.get("schema") != "anchor_mapping_preparation/v2"
        or record.get("scientific_model") != runner.MODEL
        or record.get("complete") is not True
        or record.get("population_complete") is not True
        or record.get("missing_runs") != []
        or record.get("missing_population_memberships") != 0
    ):
        raise ValueError("AN+ requires a complete unsampled native evidence preparation")
    if record.get("population") != anchor_mapping_inputs.POPULATION:
        raise ValueError("AN+ preparation does not describe the complete accepted cohort")
    if not record.get("evidence"):
        raise ValueError("Preparation has no bound per-run evidence")
    if sum(item["counts"][source]["accepted"] for item in record["evidence"] for source in SOURCES) != EXPECTED_OWNERS:
        raise ValueError("Prepared evidence owner total differs from the complete AN+ population")
    if sum(counts["accepted"] for item in record["evidence"] for counts in item["counts"].values()) != record["owners"]:
        raise ValueError("Native preparation owner total disagrees with its evidence files")
    for source in SOURCES:
        total = sum(item["counts"][source]["accepted"] for item in record["evidence"])
        if total != anchor_mapping_inputs.POPULATION[f"{source}_psms"]:
            raise ValueError(f"Prepared {source} owner count differs from the complete AN+ population")


def _assigned_sources(row: dict) -> tuple[str, ...]:
    if any(type(row[source]) is not bool for source in SOURCES):
        raise ValueError("Census assignment must be a nonnull boolean")
    sources = tuple(source for source in SOURCES if row[source])
    if not sources:
        raise ValueError("Unassigned peptide in the AN+ census")
    return sources


def _load_population(
    db: sqlite3.Connection, preparation: dict, inputs: dict, runs: set[str], identities: _Identities
) -> None:
    if preparation["population_census"] != inputs["evidence"]:
        raise ValueError("Prepared census differs from the bound input manifest")
    path = identities.checked(inputs["evidence"])
    columns = ["sample", "norm", *SOURCES]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE, columns=columns):
        records = []
        for row in batch.to_pylist():
            if row["sample"] not in runs or not row["norm"] or normalize_peptide_sequence(row["norm"]) != row["norm"]:
                raise ValueError("Invalid frozen census membership")
            records.extend((row["sample"], source, row["norm"]) for source in _assigned_sources(row))
        with db:
            db.executemany("INSERT INTO population VALUES(?,?,?)", records)
    db.execute("CREATE TEMP TABLE census_queries(norm TEXT,source TEXT,PRIMARY KEY(norm,source))")
    query_path = identities.checked(inputs["queries"])
    for batch in pq.ParquetFile(query_path).iter_batches(batch_size=BATCH_SIZE, columns=["norm", *SOURCES]):
        records = []
        for row in batch.to_pylist():
            records.extend((row["norm"], source) for source in _assigned_sources(row))
        with db:
            db.executemany("INSERT INTO census_queries VALUES(?,?)", records)
    left = "SELECT norm,source FROM population"
    right = "SELECT norm,source FROM census_queries"
    for first, second in ((left, right), (right, left)):
        if db.execute(f"{first} EXCEPT {second} LIMIT 1").fetchone():
            raise ValueError("Prepared run census differs from the frozen peptide census")
    norms = db.execute("SELECT count(DISTINCT norm) FROM census_queries").fetchone()[0]
    db.execute("DROP TABLE census_queries")
    if norms != EXPECTED_NORMS:
        raise ValueError("AN+ census normalized peptide count differs from the complete population")


def _validate_source_metadata(source: str, sidecar: dict, inputs: dict, identities: _Identities) -> None:
    run = sidecar["sample"]
    search = anchor_mapping_inputs.SEARCH_ARM
    frozen = inputs["searches"][search][run]
    actual = sidecar["source_identities"][source]
    expected = {
        "arm": search,
        "psm": frozen["outputs"]["psm"],
        "mzml": frozen["source_identity"]["files"]["mzml"],
        "completion_input_digest": frozen["input_digest"],
        "completion_producer_digest": frozen["producer_digest"],
    }
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Evidence source is outside the frozen search scope: {run}/{source}")
    counts = sidecar["counts"][source]
    accepted = frozen["validated_counts"][anchor_mapping_inputs.SOURCES[source]]
    if (
        any(type(counts[key]) is not int or counts[key] < 0 for key in ("accepted", "emitted", "missing", "sampled"))
        or counts["accepted"] != accepted
        or counts["emitted"] != accepted
        or counts["missing"]
        or counts["sampled"]
        or counts["normalized_membership_sha256"] != counts["emitted_normalized_membership_sha256"]
        or counts["unique_normalized_peptides"] != counts["emitted_unique_normalized_peptides"]
    ):
        raise ValueError(f"Incomplete evidence population: {run}/{source}")
    member = inputs["run_memberships"][run][source]
    if any(counts[key] != member[key] for key in ("normalized_membership_sha256", "unique_normalized_peptides")):
        raise ValueError("Evidence membership differs from the AN+ census")
    for name in ("psm", "mzml", "workflow", "fragger_params"):
        identities.checked(actual[name], digest=False)


def _validate_sidecar(  # noqa: PLR0913
    entry: dict, sidecar: dict, preparation: dict, inputs: dict, runs: set[str], identities: _Identities
) -> str:
    run = sidecar["sample"]
    if (
        sidecar.get("schema") != "anchor_mapping_evidence/v2"
        or sidecar.get("scientific_model") != runner.MODEL
        or run not in runs
        or set(sidecar.get("cohort_runs", ())) != runs
        or sidecar.get("manifest") != preparation["input_manifest"]
        or sidecar.get("complete") is not True
        or sidecar.get("sampled") is not False
        or entry.get("complete") is not True
        or entry.get("sampled") is not False
        or sidecar.get("sampling", {}).get("max_psms_per_run") != 0
    ):
        raise ValueError(f"Incomplete or differently bound evidence sidecar: {run}")
    if sidecar.get("population") != anchor_mapping_inputs.POPULATION:
        raise ValueError("Evidence sidecar population is not the complete AN+ cohort")
    runner.validate_profile(sidecar["profile"], runner.mass_profile())
    for field in ("counts", "source_identities", "profile"):
        if sidecar[field] != entry[field]:
            raise ValueError(f"Evidence sidecar differs from preparation: {run}/{field}")
    if set(sidecar["counts"]) != set(SOURCES) or set(sidecar["source_identities"]) != set(SOURCES):
        raise ValueError("Evidence source scope differs from its cohort")
    for source in SOURCES:
        _validate_source_metadata(source, sidecar, inputs, identities)
    for key in ("path", "size", "sha256"):
        if sidecar["output"][key] != entry["evidence"][key]:
            raise ValueError("Parquet output differs from its frozen sidecar")
    return run


def _validate_retained_run(db: sqlite3.Connection, run: str, source_counts: dict, emitted: Counter[str]) -> None:
    for source, counts in source_counts.items():
        if emitted[source] != counts["emitted"]:
            raise ValueError(f"Evidence consumption count mismatch: {run}/{source}")
        digest = hashlib.sha256()
        count = 0
        for (norm,) in db.execute(
            "SELECT DISTINCT norm FROM owners WHERE sample=? AND source=? ORDER BY norm", (run, source)
        ):
            digest.update((norm + "\n").encode())
            count += 1
        if (
            digest.hexdigest() != counts["normalized_membership_sha256"]
            or count != counts["unique_normalized_peptides"]
        ):
            raise ValueError(f"Retained evidence peptide membership mismatch: {run}/{source}")


def _owner_population(db: sqlite3.Connection) -> dict:
    left = "SELECT sample,source,norm FROM owners"
    right = "SELECT sample,source,norm FROM population"
    for first, second in ((left, right), (right, left)):
        if db.execute(f"{first} EXCEPT {second} LIMIT 1").fetchone():
            raise ValueError("AN+ owners do not exactly cover the original accepted census")
    owners, norms = db.execute("SELECT count(*),count(DISTINCT norm) FROM owners").fetchone()
    if owners != EXPECTED_OWNERS or norms != EXPECTED_NORMS:
        raise ValueError("AN+ owner/peptide coverage differs from the full expected population")
    sources = {
        source: {"owners": count, "norms": distinct}
        for source, count, distinct in db.execute(
            "SELECT source,count(*),count(DISTINCT norm) FROM owners GROUP BY source"
        )
    }
    return {"owners": owners, "norms": norms, "sources": sources, "population_coverage_complete": True}


def _ingest_evidence(  # noqa: PLR0913
    db: sqlite3.Connection,
    preparation: dict,
    inputs: dict,
    runs: set[str],
    identities: _Identities,
    alphabet: Alphabet,
    progress: _Progress,
) -> dict:
    seen_runs = set()
    for entry in preparation["evidence"]:
        sidecar = runner.read_json(identities.checked(entry["sidecar"]))
        run = _validate_sidecar(entry, sidecar, preparation, inputs, runs, identities)
        if run in seen_runs:
            raise ValueError(f"Duplicate prepared evidence run: {run}")
        seen_runs.add(run)
        path = identities.checked(entry["evidence"])
        record = entry["evidence"]
        with db:
            file_id = db.execute(
                "INSERT INTO evidence_files(path,sha256,size,mtime_ns) VALUES(?,?,?,?)",
                (record["path"], record["sha256"], record["size"], record["mtime_ns"]),
            ).lastrowid
        parquet = pq.ParquetFile(path)
        for field, expected in runner.EVIDENCE_FIELDS.items():
            if field not in parquet.schema_arrow.names or not runner.compatible_type(
                parquet.schema_arrow.field(field).type, expected
            ):
                raise ValueError(f"Invalid evidence column type: {path}/{field}")
        emitted = Counter()
        offset = 0
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=list(runner.EVIDENCE_FIELDS)):
            accepted = []
            for local_index, row in enumerate(batch.to_pylist()):
                runner.validate_evidence_row(row, run, sidecar["profile"])
                source = row["source"]
                if (
                    row["sample"] != run
                    or source not in SOURCES
                    or row["search_arm"] != anchor_mapping_inputs.SEARCH_ARM
                ):
                    raise ValueError("Evidence row sample/source/search-arm identity differs from its sidecar")
                emitted[source] += 1
                accepted.append((offset + local_index, row))
            _ingest_rows(db, file_id, accepted, alphabet)
            offset += batch.num_rows
            progress.emit("Ingesting {} row {:,}; retained {:,} owners", run, offset, sum(emitted.values()))
        if offset != parquet.metadata.num_rows:
            raise ValueError("Evidence Parquet was not completely consumed")
        _validate_retained_run(db, run, sidecar["counts"], emitted)
    if seen_runs != runs:
        raise ValueError("AN+ evidence does not cover every frozen sample")
    population = _owner_population(db)
    progress.emit(
        "Completed AN+: {:,} owners, {:,} normalized peptides",
        population["owners"],
        population["norms"],
        stage=True,
    )
    return population


def _finalize_database(db: sqlite3.Connection) -> tuple[dict, int]:
    db.executescript("""
        CREATE INDEX owners_norm ON owners(norm);
        CREATE INDEX owners_form ON owners(form_id);
        CREATE INDEX owners_bag ON owners(bag_query_id) WHERE bag_query_id IS NOT NULL;
        CREATE INDEX norm_queries_query ON norm_queries(query_id,norm);
        CREATE INDEX form_queries_query ON form_queries(query_id,form_id);
        CREATE INDEX searchable_queries ON queries(kind,query_id) WHERE searchable=1;
    """)
    if db.execute("""SELECT 1 FROM forms f WHERE NOT EXISTS
            (SELECT 1 FROM norm_queries n JOIN queries q USING(query_id)
             WHERE n.norm=f.norm AND n.mode='exact' AND q.value=f.norm AND q.kind='sequence') LIMIT 1""").fetchone():
        raise ValueError("A retained normalized peptide has no exact query")
    if db.execute(
        """SELECT 1 FROM forms f WHERE instr(f.mods,?)>0 AND NOT EXISTS
            (SELECT 1 FROM form_queries q WHERE q.form_id=f.form_id) LIMIT 1""",
        (CAM_MODIFICATION,),
    ).fetchone():
        raise ValueError("A CAM-bearing peptidoform has no package modified variants")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Prepared ownership graph has invalid foreign keys")
    counts = dict(db.execute("SELECT kind,count(*) FROM queries GROUP BY kind"))
    searchable, total = db.execute("SELECT sum(searchable),count(*) FROM queries").fetchone()
    query_counts = {
        "sequence": counts.get("sequence", 0),
        "bag": counts.get("bag", 0),
        "searchable": searchable,
        "unsearchable": total - searchable,
        "total": total,
    }
    form_count = db.execute("SELECT count(*) FROM forms").fetchone()[0]
    db.commit()
    return query_counts, form_count


def prepare(anplus_preparation: Path, original_root: Path, output: Path, progress_seconds: float = 60.0) -> dict:
    """Prepare all catalogue and appended owners of the complete augmented AN+ search.

    Parameters
    ----------
    anplus_preparation : pathlib.Path
        Completed native AN+ preparation JSON binding all per-run evidence.
    original_root : pathlib.Path
        Immutable original cohort root containing the canonical search catalogue.
    output : pathlib.Path
        Fresh or empty directory for ``mapping.sqlite`` and ``PREPARATION.json``.
    progress_seconds : float, default=60.0
        Minimum interval between progress messages, apart from completed stages.

    Returns
    -------
    dict
        Complete provenance manifest, also published last as ``PREPARATION.json``.

    Raises
    ------
    ValueError
        If provenance, ownership, chemistry, census coverage or output safety fails.
    """
    started, cpu_started = time.perf_counter(), time.process_time()
    progress = _Progress(progress_seconds)
    output, original_root = Path(output).resolve(), Path(original_root).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Preparation requires a fresh or empty output directory; partial outputs cannot be reused")
    identities = _Identities()
    producers = {
        "queries": runner.identity(__file__),
        "mass_equivalent": runner.identity(mass_equivalent.__file__),
        "anchor_bag_matcher": runner.identity(anchor_bag_matcher.__file__),
        "peptides": runner.identity(peptides.__file__),
        "alphabet": runner.identity(Path(__file__).resolve().parents[2] / "alphanovo/tokenizers/tokenizers.py"),
        "native_catalogue": runner.identity(anchor_figure_catalogue.__file__),
        "native_runner": runner.identity(runner.__file__),
    }
    for record in producers.values():
        identities.remember(record)
    input_preparation = runner.identity(anplus_preparation)
    identities.remember(input_preparation)
    plus = runner.read_json(anplus_preparation)
    _check_preparation(plus)
    # The immutable helper proves that these human/cRAP components reconstruct
    # the original canonical search catalogue; no baseline evidence is mapped.
    with progress.blocking("binding original catalogue components"):
        catalogue = anchor_figure_catalogue._bound_catalogue(original_root, plus)
    for record in (catalogue["cohort_input_manifest"], catalogue["original_input_manifest"], *catalogue["components"]):
        identities.remember(record)
    inputs = runner.read_json(identities.checked(plus["input_manifest"]))
    samples = inputs["analysis_identity"]["cohort"]["samples"]
    runs = set(samples)
    if (
        not runs
        or len(runs) != len(samples)
        or set(inputs["run_memberships"]) != runs
        or set(inputs["searches"]["uhgp90"]) != runs
    ):
        raise ValueError("Input manifest does not declare the complete AN+ cohort")
    identities.checked(inputs["input_contract"])
    references = {**plus["references"], "human": catalogue["components"][1], "crap": catalogue["components"][2]}
    for record in references.values():
        identities.checked(record, digest=False)
    for record in plus["auxiliary_taxonomy"].values():
        identities.checked(record)
    progress.emit("Validated complete AN+ preparation and original catalogue", stage=True)
    output.mkdir(parents=True, exist_ok=True)
    database_path = output / "mapping.sqlite"
    db = _create_database(database_path)
    try:
        alphabet = Alphabet()
        with progress.blocking("checking frozen census and ingesting complete evidence"):
            _load_population(db, plus, inputs, runs, identities)
            population = _ingest_evidence(db, plus, inputs, runs, identities, alphabet, progress)
        with progress.blocking("generating package sequence and CAM variants"):
            _generate_queries(db, progress)
        with progress.blocking("indexing completed ownership graph"):
            query_counts, form_count = _finalize_database(db)
    finally:
        db.close()
    identities.unchanged()
    with progress.blocking("hashing completed query database"):
        database_identity = runner.identity(database_path)
    manifest = {
        "schema": "package_mapping_preparation/v1",
        "complete": True,
        "scientific_model": MODEL,
        "policy": POLICY,
        "database": database_identity,
        "input_preparation": input_preparation,
        "cohort_input_manifest": plus["input_manifest"],
        "original_root": str(original_root),
        "references": references,
        "auxiliary_taxonomy": plus["auxiliary_taxonomy"],
        "catalogue_binding": catalogue,
        "population": population,
        "query_counts": query_counts,
        "forms": form_count,
        "producers": producers,
        "reference_identity_policy": "bound SHA256 and current size/mtime; full FASTA consumption belongs to scan",
        "evidence_identity_policy": "each complete Parquet SHA256 verified once; absolute zero-based row identities retained",
        "elapsed_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started,
    }
    runner.write_json(output / "PREPARATION.json", manifest)
    progress.emit(
        "Published complete preparation: {:,} owners, {:,} queries",
        population["owners"],
        query_counts["total"],
        stage=True,
    )
    return manifest
