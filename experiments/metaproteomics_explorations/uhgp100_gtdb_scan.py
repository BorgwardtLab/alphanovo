"""Scan the frozen full AN+ peptide queries against UHGP-100, independently of the original map."""

import os
import subprocess
import sys
from pathlib import Path

import typer
from loguru import logger

from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT
from outputs import anchor_mapping_runner as runner
from outputs.anchor_mapping_inputs import POPULATION

app = typer.Typer(no_args_is_help=True)
DEFAULT_PREPARATION = OUTPUT_ROOT / "anchor_mapping_anplus/mapping"
DEFAULT_REFERENCE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/databases/uhgp-100.faa")
DEFAULT_OUTPUT = OUTPUT_ROOT / "uhgp100_gtdb/scan"
DEFAULT_ENGINE = runner.BUILD_ROOT / "anchor_mapping_engine"


def checked_engine(engine: Path) -> Path:
    """Use only a binary matching the source-verified native build, without rebuilding it."""
    engine = engine.resolve(strict=True)
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise ValueError(f"Native engine is not executable: {engine}")
    build = runner.read_json(engine.with_name("anchor_mapping_engine.build.json"))
    if build.get("source_sha256") != runner.sha256(runner.HERE / "anchor_mapping_engine.cpp"):
        raise ValueError("Native engine build stamp does not match the current source")
    if build.get("binary_sha256") != runner.sha256(engine):
        raise ValueError("Native engine does not match the source-verified build stamp")
    return engine


def verify_shards(directory: Path, count: int) -> list[dict]:
    """Require every completed native output, including header-only no-hit shards."""
    records = []
    header = ("\t".join(runner.HIT_HEADER) + "\n").encode()
    for index in range(count):
        shard = directory / f"shard_{index}.tsv"
        with shard.open("rb") as stream:
            if stream.readline() != header:
                raise ValueError(f"Incomplete or invalid native shard header: {shard}")
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                raise ValueError(f"Truncated native shard: {shard}")
        records.append(runner.identity(shard))
    if any(directory.glob("*.part")):
        raise ValueError("Native scan left partial files")
    return records


@app.command()
def scan(  # noqa: C901, PLR0913, PLR0912, PLR0915 -- full cohort/engine provenance checks
    preparation: Path = typer.Option(DEFAULT_PREPARATION, help="Frozen full AN+ preparation directory"),
    reference: Path = typer.Option(DEFAULT_REFERENCE, help="UHGP-100 protein FASTA"),
    output: Path = typer.Option(DEFAULT_OUTPUT, help="Fresh directory for this UHGP-100 scan"),
    engine: Path = typer.Option(DEFAULT_ENGINE, help="Source-verified native engine binary"),
    threads: int = typer.Option(1, min=1),
    shards: int = typer.Option(64, min=1),
) -> None:
    """Run full, spectrum-constrained native mapping in UHGP protein-header mode."""
    preparation = preparation.resolve(strict=True)
    reference = reference.resolve(strict=True)
    output = output.resolve()
    if not reference.is_file() or not reference.stat().st_size:
        raise ValueError(f"Missing or empty UHGP-100 FASTA: {reference}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use a fresh output directory: {output}")
    if output == preparation or output in preparation.parents or preparation in output.parents:
        raise ValueError("Scan output must be independent of the frozen preparation")
    if threads < 1 or shards < 1 or threads > len(os.sched_getaffinity(0)):
        raise ValueError("Threads/shards must be positive and threads within allowed CPU affinity")

    prepared = runner.checked_preparation(preparation)
    if not prepared.get("population_complete") or prepared.get("missing_population_memberships") != 0:
        raise ValueError("Frozen AN+ preparation does not cover its complete peptide population")
    if prepared.get("owners") != POPULATION["accepted_psms"] or prepared.get("searchable_patterns", 0) < 1:
        raise ValueError("Frozen AN+ preparation has an incomplete owner or searchable-pattern census")
    for name in ("queries.tsv", "mass_profile.tsv"):
        if Path(prepared["files"][name]["path"]).resolve() != preparation / name:
            raise ValueError(f"Prepared {name} is not in the requested preparation directory")
    engine = checked_engine(engine)
    preparation_file = preparation / "preparation.json"
    preparation_identity = runner.identity(preparation_file)
    query_identity = runner.identity(preparation / "queries.tsv")
    profile_identity = runner.identity(preparation / "mass_profile.tsv")
    reference_identity = runner.identity(reference)
    engine_identity = runner.identity(engine)

    if not output.exists():
        output.mkdir(parents=True)
    logger.remove()
    logger.add(sys.stdout, enqueue=False)
    logger.add(output / "scan.log", enqueue=False)
    directory = output / "shards"
    directory.mkdir()
    command = [
        str(engine),
        "--queries",
        query_identity["path"],
        "--mass-profile",
        profile_identity["path"],
        "--reference",
        reference_identity["path"],
        # The engine's 'uhgp90' switch selects taxid-free protein-header mode,
        # not a UHGP-90 reference; the FASTA and science metadata are UHGP-100.
        "--reference-kind",
        "uhgp90",
        "--output",
        str(directory),
        "--threads",
        str(threads),
        "--shards",
        str(shards),
        "--sample-fraction",
        "1.0",
    ]
    logger.info(
        "Scanning full AN+ query set against UHGP-100: {} patterns, {} shards, {} threads",
        prepared["searchable_patterns"],
        shards,
        threads,
    )
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:  # noqa: S603 -- source-verified native engine
        assert process.stdout is not None
        for line in process.stdout:
            logger.info("UHGP-100 native: {}", line.rstrip())
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)

    stats_file = directory / "stats.json"
    stats = runner.read_json(stats_file)
    expected = {
        "reference_kind": "uhgp90",  # Native header mode only.
        "size": reference_identity["size"],
        "query_count": prepared["searchable_patterns"],
        "threads": threads,
        "shards": shards,
        "sample_fraction": 1.0,
        "scan_mode": "full",
        "complete": True,
    }
    for key, value in expected.items():
        if stats.get(key) != value:
            raise ValueError(f"Incomplete UHGP-100 native scan ({key}): {stats.get(key)!r} != {value!r}")
    if Path(stats["path"]).resolve() != reference:
        raise ValueError("Native scan used a different FASTA reference")
    shard_identities = verify_shards(directory, shards)
    for original in (preparation_identity, query_identity, profile_identity, reference_identity, engine_identity):
        runner.check_identity(original, digest=True)
    report = {
        "schema": "uhgp100_native_scan/v1",
        "complete": True,
        "preparation": preparation_identity,
        "reference": reference_identity,
        "query": query_identity,
        "profile": profile_identity,
        "native_engine": engine_identity,
        "stats": runner.identity(stats_file),
        "shards": shard_identities,
        "scientific_model": runner.MODEL,
        "shard_count": shards,
        "threads": threads,
    }
    runner.write_json(output / "SCAN.json", report)
    logger.info("Completed full UHGP-100 scan: {} native shards; manifest {}", shards, output / "SCAN.json")


if __name__ == "__main__":
    app()
