"""Observation-local UHGP clustering spectral evidence using package chemistry."""

import json
import resource
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import asdict
from itertools import groupby, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Annotated, Self

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from loguru import logger
from pyteomics import fasta

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import reinjection_index
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations.reinjection_screen_workflow import settings as workflow_settings
from experiments.metaproteomics_explorations.reinjection_spectra import MzMLParser, read_observations
from experiments.metaproteomics_explorations.validation import require as _require
from outputs import anchor_mapping_evidence as evidence

app = typer.Typer(add_completion=False)


@app.callback()
def main() -> None:
    """Profile and assess accepted observation-owned spectral evidence."""


def record(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def setup(root: Path) -> Path:
    stage = root / "spectra"
    stage.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout)
    logger.add(stage / "spectra.log")
    return stage


@app.command()
def profile(
    root: Annotated[Path, typer.Option()],
    reference: Annotated[Path, typer.Option()],
    native_digest: Annotated[Path, typer.Option()],
    proteins: int = 10000,
) -> None:
    """Measure the current package index on a deterministic real input prefix."""
    stage = setup(root)
    subset = stage / "profile.fasta"
    with fasta.read(str(reference)) as reader, subset.open("w") as output:
        for number, (description, sequence) in enumerate(reader):
            if number == proteins:
                break
            output.write(f">{description}\n{sequence}\n")
    started = time.monotonic()
    metadata = screen.build_reference_index([subset], stage / "profile.json", native_digest=native_digest)
    result = {
        "status": "complete",
        "reference": str(reference.resolve()),
        "metadata": metadata,
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    record(stage / "PROFILE.json", result)
    logger.info("Profile: {}", result)


@app.command()
def profile_current(root: Annotated[Path, typer.Option()], native_digest: Annotated[Path, typer.Option()]) -> None:
    """Compare every real probe occurrence/mass after package index optimization."""
    _profile_index(root, "profile_current.json", "PROFILE_CURRENT.json", native_digest)


@app.command()
def profile_bulk(root: Annotated[Path, typer.Option()], native_digest: Annotated[Path, typer.Option()]) -> None:
    """Prove private bulk publication preserves every real reference occurrence."""
    _profile_index(root, "profile_bulk.json", "PROFILE_BULK.json", native_digest)


@app.command()
def profile_ram(root: Annotated[Path, typer.Option()], native_digest: Annotated[Path, typer.Option()]) -> None:
    """Compare RAM-built publication with every retained real-prefix occurrence."""
    _profile_index(root, "profile_ram.json", "PROFILE_RAM.json", native_digest)


def _occurrence_relation(anchor: Path, scratch: Path, label: str) -> files.Relation:
    metadata = screen.reference_index_metadata(anchor)
    peptide_schema = pa.schema([("peptide_id", pa.int64()), ("sequence", pa.string()), ("base_mass", pa.float64())])
    occurrence_schema = pa.schema(
        [
            ("peptide_id", pa.int64()),
            ("reference_id", pa.string()),
            ("start0", pa.int64()),
            ("end0", pa.int64()),
            ("protein_nterm", pa.bool_()),
        ]
    )
    peptide_path = Path(metadata["files"]["peptides"]["path"])
    occurrence_path = Path(metadata["files"]["occurrences"]["path"])
    budget = 256 * 1024**2
    peptides = files.sort_relation(
        files.scan_batches(peptide_path, columns=peptide_schema.names),
        peptide_schema,
        ("peptide_id",),
        scratch / f"{label}-peptides.parquet",
        memory_bytes=budget,
    )
    occurrences = files.sort_relation(
        files.scan_batches(occurrence_path, columns=occurrence_schema.names),
        occurrence_schema,
        ("peptide_id",),
        scratch / f"{label}-occurrences.parquet",
        memory_bytes=budget,
    )
    schema = pa.schema([*list(peptide_schema)[1:], *list(occurrence_schema)[1:]])
    return files.sort_relation(
        files.merge_join(peptides, occurrences, ("peptide_id",), ("peptide_id",), schema, memory_bytes=budget),
        schema,
        tuple(schema.names),
        scratch / f"{label}.parquet",
        memory_bytes=budget,
    )


def _occurrence_counts(relation: files.Relation) -> Iterator[tuple]:
    for key, rows in groupby(files.scan_rows(relation), key=lambda row: tuple(row.values())):
        yield key, sum(1 for _ in rows)


def _profile_index(root: Path, database_name: str, manifest_name: str, native_digest: Path) -> None:
    stage = setup(root)
    started = time.monotonic()
    producers = scientific_producers()
    metadata = screen.build_reference_index(
        [stage / "profile.fasta"], stage / database_name, max_index_bytes=4 * 1024**3, native_digest=native_digest
    )
    build_seconds = time.monotonic() - started
    reopened_metadata = screen.reference_index_metadata(stage / database_name)
    _require(
        reopened_metadata == metadata,
        "Published index metadata differs from completed builder output",
        error=AssertionError,
    )
    with TemporaryDirectory(prefix="reference-occurrence-comparison-") as temporary:
        directory = Path(temporary)
        first = _occurrence_relation(stage / database_name, directory, "current")
        previous = _occurrence_relation(stage / "profile.json", directory, "previous")
        differences = {"current_minus_previous": 0, "previous_minus_current": 0}
        for left, right in zip_longest(_occurrence_counts(first), _occurrence_counts(previous)):
            if left != right:
                differences["current_minus_previous"] += left is not None
                differences["previous_minus_current"] += right is not None
        if any(differences.values()):
            raise AssertionError(f"Package index changed complete occurrence/mass records: {differences}")
    record(
        stage / manifest_name,
        {
            "complete": True,
            "metadata": metadata,
            "final_path_reopened_metadata": reopened_metadata,
            "build_elapsed_seconds": build_seconds,
            "total_elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "complete_occurrence_multiset_differences": differences,
            "scientific_producers": producers,
            "reference_definition": reference_definition(screen.ScreenSettings()),
            "previous_measurement": json.loads((stage / "PROFILE.json").read_text()),
        },
    )


def inputs_and_settings(root: Path) -> tuple[dict, screen.ScreenSettings]:
    inputs = json.loads((root / "population" / "INPUTS.json").read_text())
    values = evidence.read_settings(inputs["search_settings"]["anplus_workflow"]["path"])
    return inputs, workflow_settings({"settings": {"workflow": values}})


def scientific_producers() -> dict:
    return {path: screen._file_identity(path) for path in screen.scientific_producer_paths()}


def reference_definition(settings: screen.ScreenSettings) -> dict:
    return {
        "settings": asdict(settings),
        **screen.reference_index_scientific_definitions(screen.current_scientific_definitions()),
    }


@app.command()
def partition(root: Annotated[Path, typer.Option()], shards: int = 64) -> None:
    """Partition every baseline protein exactly once before package indexing."""
    stage = setup(root)
    inputs, settings = inputs_and_settings(root)
    reference = inputs["references"]["baseline"]
    evidence.check_identity(reference, with_hash=True)
    directory = stage / "index"
    directory.mkdir(exist_ok=True)
    paths = [directory / f"reference_{i:03d}.fasta" for i in range(shards)]
    handles = [path.open("x") for path in paths]
    counts = [0] * shards
    try:
        with fasta.read(reference["path"]) as proteins:
            for ordinal, (description, sequence) in enumerate(proteins):
                part = ordinal % shards
                handles[part].write(f">{description}\n{sequence}\n")
                counts[part] += 1
    finally:
        for handle in handles:
            handle.close()
    record(
        stage / "PARTITION.json",
        {
            "complete": True,
            "reference": reference,
            "settings": asdict(settings),
            "shards": shards,
            "proteins": sum(counts),
            "scientific_producers": scientific_producers(),
            "partition": "zero-based FASTA record ordinal modulo shards",
            "parts": [{"path": str(path), "proteins": count} for path, count in zip(paths, counts, strict=True)],
        },
    )


@app.command()
def index(
    root: Annotated[Path, typer.Option()],
    shard: Annotated[int, typer.Option()],
    native_digest: Annotated[Path, typer.Option()],
    max_index_bytes: Annotated[int, typer.Option()] = 4 * 1024**3,
) -> None:
    """Build one complete package reference index, preserving all occurrences."""
    stage = setup(root)
    directory = stage / "native_index"
    directory.mkdir(exist_ok=True)
    partitioned = json.loads((stage / "PARTITION.json").read_text())
    settings = screen.ScreenSettings(**partitioned["settings"])
    part = partitioned["parts"][shard]
    started = time.monotonic()
    producers = scientific_producers()
    metadata = screen.build_reference_index(
        [Path(part["path"])],
        directory / f"{shard:03d}.index.json",
        settings,
        max_index_bytes=max_index_bytes,
        native_digest=native_digest,
    )
    _require(metadata["proteins"] == part["proteins"], "Reference partition coverage mismatch")
    # Loaded module functions remain owned by this worker if unrelated source edits occur.
    # Reuse checks the numerical index domain and measured complete-record equivalence.
    record(
        directory / f"{shard:03d}.json",
        {
            "complete": True,
            "coverage": metadata,
            "scientific_producers": producers,
            "elapsed_seconds": time.monotonic() - started,
            "scientific_producers_at_finish": scientific_producers(),
            "reference_definition": reference_definition(settings),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "max_index_bytes": max_index_bytes,
        },
    )


def translated_source(row: dict, translator: Callable) -> dict:
    """Reuse the accepted-MSFragger translation and mass/localization checks."""
    raw = json.loads(row["psm_raw"])
    candidate = {
        "sequence": row["sequence"],
        "_tmp_mods": raw["Assigned Modifications"],
        "spectrum": row["spectrum"],
        "observed_neutral_mass": float(raw["Calibrated Observed Mass"]),
        "calculated_neutral_mass": float(raw["Calculated Peptide Mass"]),
        "precursor_mz": float(raw["Observed M/Z"]),
        "rt": float(raw["Retention"]) / 60,
    }
    translated = next(evidence.translate_batch([candidate], translator))
    return row | {key: translated[key] for key in ("mods", "mod_sites", "precursor_mz")}


def _validate_owned_source(row: dict, spectrum: dict, source: dict, settings: screen.ScreenSettings) -> None:
    _require(int(row["scan"]) == int(spectrum["scan"]), "Accepted and raw native scan ownership differ")
    _require(int(row["charge"]) == int(spectrum["charge"]), "Accepted precursor charge disagrees with raw scan")
    bounds = screen._precursor_bounds(observation(source), settings)
    source_mass = screen.form_neutral_mass(
        screen.ReferenceForm(
            "source", source["sequence"], source["mods"], source["mod_sites"], protein_nterm=source["protein_nterm"]
        ),
        settings,
    )
    source_mz = source_mass / source["charge"] + screen.MASS_PROTON
    _require(
        bool(any(low <= source["reported_precursor_mz"] <= high for low, high in bounds)),
        "Reported precursor outside frozen raw precursor/isotope windows",
    )
    _require(
        bool(any(low <= source_mz <= high for low, high in bounds)),
        "Accepted source form outside frozen raw precursor/isotope windows",
    )


def owned_source(row: dict, spectrum: dict, translator: Callable, settings: screen.ScreenSettings) -> dict:
    """Validate native ownership and frozen precursor bounds, preserving discrepant metadata."""
    source = row | {
        "raw_precursor_mz": float(spectrum["precursor_mz"]),
        "raw_charge": int(spectrum["charge"]),
        "peak_mz": np.asarray(spectrum["peak_mz"]).tolist(),
        "peak_intensity": np.asarray(spectrum["peak_intensity"]).tolist(),
        "native_id": spectrum["native_id"],
        "status": "invalid",
        "reason": "",
    }
    try:
        translated = translated_source(row, translator)
        source.update({key: translated[key] for key in ("mods", "mod_sites", "precursor_mz")})
        source["reported_precursor_mz"] = source["precursor_mz"]
        source["precursor_mz"] = float(spectrum["precursor_mz"])
        source["precursor_delta_mz"] = source["precursor_mz"] - source["reported_precursor_mz"]
        source["protein_nterm"] = evidence.ACETYLATION in source["mods"]
        _validate_owned_source(row, spectrum, source, settings)
        source.update(status="ready", reason="")
    except (ValueError, KeyError) as error:
        source.update(status="invalid", reason=str(error))
    return source


@app.command()
def raw(root: Annotated[Path, typer.Option()], run_index: Annotated[int, typer.Option()]) -> None:
    """Retrieve only eligible AN+ observations, with physical scan ownership."""
    stage = setup(root)
    inputs, settings = inputs_and_settings(root)
    _require(bool((root / "mapping" / "COMPLETE.json").is_file()), "Exact scans are not complete")
    eligible = set(pd.read_parquet(root / "mapping" / "eligible.parquet")["norm"])
    run = sorted(inputs["mzml"])[run_index]
    rows = pd.read_parquet(
        root / "population" / "observations.parquet",
        filters=[("arm", "==", "AN+"), ("accepted", "==", True), ("run", "==", run)],
    )
    rows = rows[rows["norm"].isin(eligible)].sort_values("observation_id")
    evidence.check_identity(inputs["mzml"][run])
    requested = {int(row["scan"]): row for row in rows.to_dict("records")}
    _require(len(requested) == len(rows), "One physical acquisition scan has multiple AN+ accepted owners")
    results = []
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    try:
        for spectrum in read_observations(Path(inputs["mzml"][run]["path"]), set(requested)):
            row = requested[spectrum["scan"]]
            results.append(owned_source(row, spectrum, translator, settings))
    except (ValueError, OSError, KeyError) as error:
        # A failed or duplicate raw-owner scan invalidates the entire acquisition read.
        results = [
            row | {"status": "incomplete", "reason": f"raw_acquisition_not_exhausted: {error}"}
            for row in rows.to_dict("records")
        ]
    directory = stage / "raw"
    directory.mkdir(exist_ok=True)
    pd.DataFrame(
        results,
        columns=list(
            dict.fromkeys(
                [
                    *rows.columns,
                    "mods",
                    "mod_sites",
                    "precursor_mz",
                    "peak_mz",
                    "peak_intensity",
                    "protein_nterm",
                    "native_id",
                    "status",
                    "reason",
                    "raw_precursor_mz",
                    "raw_charge",
                    "reported_precursor_mz",
                    "precursor_delta_mz",
                ]
            )
        ),
    ).to_parquet(directory / f"{run_index:03d}.parquet", index=False)
    record(
        directory / f"{run_index:03d}.json",
        {
            "complete": True,
            "run": run,
            "observations": len(results),
            "states": pd.Series([row["status"] for row in results]).value_counts().to_dict(),
            "raw": inputs["mzml"][run],
            "settings": asdict(settings),
        },
    )


@app.command()
def repair_raw(root: Annotated[Path, typer.Option()]) -> None:
    """Reconcile only invalid same-owner scans by indexed lookup; retain ready evidence verbatim."""
    stage = setup(root)
    inputs, settings = inputs_and_settings(root)
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    audit = []
    for run_index in range(len(inputs["runs"])):
        path = stage / "raw" / f"{run_index:03d}.parquet"
        frame = pd.read_parquet(path)
        invalid = frame[frame["status"].eq("invalid")]
        if not len(invalid):
            continue
        run = invalid.iloc[0]["run"]
        evidence.check_identity(inputs["mzml"][run])
        with evidence.StrictIndexedMzML(inputs["mzml"][run]["path"]) as reader:
            native = evidence.native_index(reader)
            for index_, row in invalid.iterrows():
                raw_spectrum = reader.get_by_id(native[int(row["scan"])])
                _require(
                    raw_spectrum["id"] == native[int(row["scan"])] and raw_spectrum["ms level"] == 2,
                    "Indexed raw scan ownership changed",
                )
                precursor = MzMLParser._extract_precursor_info(raw_spectrum, int(row["scan"]))
                physical = precursor | {
                    "scan": int(row["scan"]),
                    "native_id": raw_spectrum["id"],
                    "peak_mz": raw_spectrum["m/z array"],
                    "peak_intensity": raw_spectrum["intensity array"],
                }
                repaired = owned_source(row.to_dict(), physical, translator, settings)
                for key in (
                    "mods",
                    "mod_sites",
                    "precursor_mz",
                    "raw_precursor_mz",
                    "reported_precursor_mz",
                    "raw_charge",
                    "precursor_delta_mz",
                    "peak_mz",
                    "peak_intensity",
                    "native_id",
                    "protein_nterm",
                    "status",
                    "reason",
                ):
                    value = repaired.get(key)
                    if key not in frame:
                        frame[key] = pd.Series([None] * len(frame), dtype=object)
                    frame.loc[index_, key] = value
                audit.append(
                    {
                        key: repaired.get(key)
                        for key in (
                            "observation_id",
                            "run",
                            "scan",
                            "status",
                            "reason",
                            "raw_precursor_mz",
                            "reported_precursor_mz",
                            "raw_charge",
                            "charge",
                            "precursor_delta_mz",
                        )
                    }
                )
        with TemporaryDirectory(prefix="uhgp-raw-reconciliation-") as temporary:
            staged = Path(temporary) / path.name
            frame.to_parquet(staged, index=False)
            files._publish(staged, path)
        metadata = json.loads((stage / "raw" / f"{run_index:03d}.json").read_text())
        metadata.update(original_states=metadata["states"], states=frame["status"].value_counts().to_dict())
        record(stage / "raw" / f"{run_index:03d}.json", metadata)
    pd.DataFrame(audit).to_parquet(stage / "RAW_RECONCILIATION.parquet", index=False)
    record(
        stage / "RAW_RECONCILIATION.json",
        {
            "complete": True,
            "reassessed": len(audit),
            "states": pd.Series([row["status"] for row in audit]).value_counts().to_dict(),
            "criterion": "Strict native scan and charge; reported and theoretical source m/z must fit package raw precursor/isotope windows.",
            "rationale": "Initial ten discrepancies were only0.000103-0.000128Th (<0.18ppm), far below frozen20ppm, not isotope shifts.",
            "ready_rows_preserved": True,
            "retrieval": "embedded mzML index; only previously invalid native spectra read",
        },
    )


@app.command()
def ownership_proof(root: Annotated[Path, typer.Option()]) -> None:
    """Exercise a measured precision discrepancy and reject incompatible/foreign owners."""
    stage = setup(root)
    _, settings = inputs_and_settings(root)
    audited = pd.read_parquet(stage / "RAW_PRECURSOR_AUDIT.parquet").iloc[0]
    row = (
        pd.read_parquet(stage / "raw" / "000.parquet", filters=[("observation_id", "==", audited["observation_id"])])
        .iloc[0]
        .to_dict()
    )
    physical = {
        "scan": row["scan"],
        "charge": row["raw_charge"],
        "precursor_mz": row["raw_precursor_mz"],
        "native_id": row["native_id"],
        "peak_mz": row["peak_mz"],
        "peak_intensity": row["peak_intensity"],
    }
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MOD_UNITS), 0.0001, {})
    positive = owned_source(row, physical, translator, settings)
    negative = {
        name: owned_source(row, physical | change, translator, settings)
        for name, change in {
            "foreign_scan": {"scan": row["scan"] + 1},
            "foreign_charge": {"charge": row["charge"] + 1},
            "outside_precursor_windows": {"precursor_mz": row["raw_precursor_mz"] + 100},
        }.items()
    }
    _require(
        positive["status"] == "ready" and (not any(item["status"] != "invalid" for item in negative.values())),
        "Raw ownership/frozen precursor-bound regression",
        error=AssertionError,
    )
    record(
        stage / "OWNERSHIP_PROOF.json",
        {
            "complete": True,
            "observation_id": row["observation_id"],
            "measured_delta_mz": positive["precursor_delta_mz"],
            "positive_status": positive["status"],
            "negative_reasons": {name: item["reason"] for name, item in negative.items()},
            "settings": asdict(settings),
        },
    )


def observation(row: dict) -> screen.ScreenObservation:
    return screen.ScreenObservation(
        row["observation_id"],
        "accepted_AN+",
        row["run"],
        int(row["scan"]),
        row["sequence"],
        row["mods"],
        row["mod_sites"],
        float(row["precursor_mz"]),
        int(row["charge"]),
        row["peak_mz"],
        row["peak_intensity"],
        bool(row["protein_nterm"]),
    )


def theoretical_ions(sequence: str, mods: str, sites: str, charge: int) -> list[dict]:
    """Keep package fragment identities and cleavage positions, not sorted-only masses."""
    names = {screen.PACKAGE_FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}
    rows = screen._flat_fragments(sequence, mods, sites, charge).to_dict("records")
    return [
        {
            "ion_type": f"{names[row['type']]}_z{int(row['charge'])}",
            "cut0": int(row["number"]) if names[row["type"]] == "b" else len(sequence) - int(row["number"]),
            "mz": float(row["mz"]),
            "ion_number": int(row["number"]),
        }
        for row in rows
    ]


def annotated_owners(observed: np.ndarray, flat: pd.DataFrame, ppm: float) -> dict:
    types, _, charges, numbers, _, _ = screen._annotate(observed, flat, ppm)
    names = {screen.PACKAGE_FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}
    owners = {}
    for kind, charge, number, peak in zip(types, charges, numbers, observed, strict=True):
        if kind != screen.UNANNOTATED_TYPE:
            owners.setdefault((f"{names[int(kind)]}_z{int(charge)}", int(number)), []).append(float(peak))
    return owners


@app.command()
def prepare_local(root: Annotated[Path, typer.Option()], native_digest: Annotated[Path, typer.Option()]) -> None:
    """Annotate aligned intervals with the actual package frozen digestion domain."""
    stage = setup(root)
    _, settings = inputs_and_settings(root)
    native_definition = json.loads(native_digest.read_text())
    screen.validate_native_digest(native_definition, settings)
    alternatives = pd.read_parquet(root / "alignments" / "alternatives.parquet")
    pairs = pd.read_parquet(root / "alignments" / "pairs.parquet", columns=["pair_id", "representative_sequence"])
    sequences = dict(zip(pairs["pair_id"], pairs["representative_sequence"], strict=True))
    loci = pd.read_parquet(root / "alignments" / "loci.parquet", columns=["locus_id", "verified_omission"])
    verified = dict(zip(loci["locus_id"], loci["verified_omission"], strict=True))
    rows = []
    for pair_id, frame in alternatives.groupby("pair_id", sort=True):
        sequence = sequences[pair_id]
        intervals = {
            (start, start + len(peptide))
            for start, peptide in screen.parser.icleave(
                sequence,
                screen.parser.psims_rules[settings.enzyme_rule],
                missed_cleavages=settings.missed_cleavages,
                min_length=settings.min_length,
                max_length=settings.max_length,
            )
        }
        if sequence.startswith("M"):
            intervals.update(
                (1, 1 + len(peptide))
                for start, peptide in screen.parser.icleave(
                    sequence[1:],
                    screen.parser.psims_rules[settings.enzyme_rule],
                    missed_cleavages=settings.missed_cleavages,
                    min_length=settings.min_length,
                    max_length=settings.max_length,
                )
                if start == 0
            )
        for row in frame.to_dict("records"):
            _require(
                sequence[row["start0"] : row["end0"]] == row["sequence"],
                "Aligned alternative differs from its literal representative substring",
            )
            row["searchable_interval"] = (row["start0"], row["end0"]) in intervals and not (
                set(row["sequence"]) - set(screen.PHYSICAL_AA_MASS)
            )
            row["native_digest_eligible"] = not (
                set(row["sequence"]) - set(screen.PHYSICAL_AA_MASS)
            ) and screen.native_digest_eligible(row["sequence"], settings, native_definition)
            row["searchable_interval"] &= row["native_digest_eligible"]
            row["protein_nterm"] = row["start0"] == 0 or (row["start0"] == 1 and sequence.startswith("M"))
            row["digestion_reason"] = (
                "allowed_frozen_digest_interval" if row["searchable_interval"] else "outside_frozen_digest_domain"
            )
            row["verified_omission"] = bool(verified[row["locus_id"]])
            rows.append(row)
    pd.DataFrame(
        rows,
        columns=[
            *alternatives.columns,
            "searchable_interval",
            "digestion_reason",
            "verified_omission",
            "native_digest_eligible",
        ],
    ).to_parquet(stage / "native_alternatives.parquet", index=False)
    record(
        stage / "NATIVE_LOCAL_INPUTS.json",
        {
            "complete": True,
            "intervals": len(rows),
            "searchable_intervals": sum(row["searchable_interval"] for row in rows),
            "native_digest": native_definition,
            "native_digest_input": dda._file_identity(native_digest),
            "settings": asdict(settings),
            "scientific_producers": scientific_producers(),
        },
    )


def _allowed_linked_forms(*, alternative: dict, native_digest: Path, settings: screen.ScreenSettings) -> tuple:
    supported = not (set(alternative["sequence"]) - set(screen.PHYSICAL_AA_MASS))
    forms = (
        list(
            screen.enumerate_reference_forms(
                alternative["reference_id"],
                alternative["sequence"],
                start0=int(alternative["start0"]),
                protein_nterm=bool(alternative["protein_nterm"]),
                settings=settings,
            )
        )
        if supported
        else []
    )
    allowed = (
        forms
        if (
            supported
            and alternative["searchable_interval"]
            and screen.native_digest_eligible(alternative["sequence"], settings, native_digest)
        )
        else []
    )
    return supported, forms, allowed


def _local_source_ions(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    source: list[dict],
    alternative: dict,
    mods: str,
    obs: screen.ScreenObservation,
    settings: screen.ScreenSettings,
    sites: str,
) -> tuple:
    positions = list(alternative["distinguishing_member_positions0"])
    boundaries = list(alternative["distinguishing_member_boundaries0"])
    local_cuts = {cut for position in positions for cut in (int(position), int(position) + 1)}
    local_cuts.update(int(boundary) for boundary in boundaries)
    peaks = np.asarray(obs.peak_mz)
    intensity = np.asarray(obs.peak_intensity)
    observed = np.sort(peaks[intensity > 0])
    local = []
    flat = screen._flat_fragments(obs.sequence, mods, sites, obs.charge)
    owned = annotated_owners(observed, flat, settings.fragment_ppm)
    source = [
        ion | {"observed_mz": peak}
        for ion in source
        for peak in owned.get((ion["ion_type"], ion["ion_number"]), [None])
    ]
    local = [ion for ion in source if ion["observed_mz"] is not None and ion["cut0"] in local_cuts]
    return (source, local, observed, local_cuts)


def _assess_local_forms(  # noqa: PLR0913 -- explicit immutable inputs and stage state
    *,
    all_excluded: bool,
    all_constraints: tuple[tuple[str, float], ...],
    allowed_set: set[screen.ReferenceForm],
    alternative: dict,
    bounds: tuple[tuple[float, float], ...],
    forms: list[screen.ReferenceForm],
    local: list[dict],
    obs: screen.ScreenObservation,
    observed: np.ndarray,
    reference_forms: list[dict],
    relevant_forms: set[screen.ReferenceForm],
    result: dict,
    settings: screen.ScreenSettings,
) -> bool:
    for form in forms:
        mass = screen.form_neutral_mass(form, settings)
        compatible = any(low <= mass / obs.charge + screen.MASS_PROTON <= high for low, high in bounds)
        target_mods, target_sites, _ = screen._chemistry(
            form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm
        )
        ions = theoretical_ions(form.sequence, target_mods, target_sites, obs.charge)
        reference_cuts = set(alternative["distinguishing_reference_boundaries0"])
        reference_owners = annotated_owners(
            observed,
            screen._flat_fragments(form.sequence, target_mods, target_sites, obs.charge),
            settings.fragment_ppm,
        )
        for ion in ions:
            ion["relevant_to_difference"] = ion["cut0"] in reference_cuts
        ions = [
            ion | {"observed_mz": peak}
            for ion in ions
            for peak in reference_owners.get((ion["ion_type"], ion["ion_number"]), [None])
        ]
        excluded = []
        searchable = form in allowed_set
        if compatible and searchable:
            result["precursor_forms"] += 1
            if (
                all_constraints
                and screen._fragment_differences(
                    all_constraints, form.sequence, target_mods, target_sites, obs.charge, settings.fragment_ppm
                )
                is not None
            ):
                result["chemical_reference_compatible"] = True
        if form in relevant_forms:
            for ion in local:
                differences = screen._fragment_differences(
                    [(ion["ion_type"], ion["observed_mz"])],
                    form.sequence,
                    target_mods,
                    target_sites,
                    obs.charge,
                    settings.fragment_ppm,
                )
                if differences is None:
                    alternatives = [item["mz"] for item in ions if item["ion_type"] == ion["ion_type"]]
                    nearest = (
                        min(alternatives, key=lambda value: abs(value - ion["observed_mz"])) if alternatives else None
                    )
                    excluded.append(ion | {"reference_nearest_mz": nearest})
            all_excluded &= bool(excluded)
            result["local_distinguishing_ions"].append(
                {"mods": target_mods, "mod_sites": target_sites, "ions": excluded}
            )
        reference_forms.append(
            {
                "sequence": form.sequence,
                "mods": target_mods,
                "mod_sites": target_sites,
                "neutral_mass": mass,
                "precursor_compatible": compatible,
                "searchable": searchable,
                "digestion_reason": alternative["digestion_reason"],
                "ions": ions,
            }
        )
    return all_excluded


def local_assessment(
    obs: screen.ScreenObservation, alternative: dict, settings: screen.ScreenSettings, native_digest: dict
) -> tuple[dict, dict]:
    """Require measured local discriminating ions against every mass-compatible form."""
    supported, forms, allowed = _allowed_linked_forms(
        alternative=alternative, native_digest=native_digest, settings=settings
    )
    compared = screen.screen_pairwise(obs, allowed, settings)
    result = {key: alternative[key] for key in ("norm", "pair_id", "locus_id", "classification")}
    result.update(
        observation_id=obs.observation_id,
        run=obs.run,
        scan=obs.scan,
        status="insufficient",
        reason="",
        precursor_compatible=False,
        distinguishes_reference=False,
        local_distinguishing_ions=[],
        allowed_forms=len(allowed),
        precursor_forms=0,
        searchable_interval=bool(alternative["searchable_interval"]),
        digestion_reason=alternative["digestion_reason"],
    )
    result.update(package_status=compared["status"], chemical_reference_compatible=False)
    mods, sites, _ = screen._chemistry(obs.sequence, obs.mods, obs.mod_sites, settings, protein_nterm=obs.protein_nterm)
    all_constraints = screen._constraints(obs, mods, sites, settings)
    source = theoretical_ions(obs.sequence, mods, sites, obs.charge)
    (source, local, observed, local_cuts) = _local_source_ions(
        source=source, alternative=alternative, mods=mods, obs=obs, settings=settings, sites=sites
    )
    reference_forms = []
    bounds = screen._precursor_bounds(obs, settings)
    allowed_set = set(allowed)
    precursor_forms = {
        form
        for form in allowed
        if any(
            low <= screen.form_neutral_mass(form, settings) / obs.charge + screen.MASS_PROTON <= high
            for low, high in bounds
        )
    }
    relevant_forms = precursor_forms or allowed_set
    all_excluded = bool(relevant_forms)
    all_excluded = _assess_local_forms(
        all_excluded=all_excluded,
        all_constraints=all_constraints,
        allowed_set=allowed_set,
        alternative=alternative,
        bounds=bounds,
        forms=forms,
        local=local,
        obs=obs,
        observed=observed,
        reference_forms=reference_forms,
        relevant_forms=relevant_forms,
        result=result,
        settings=settings,
    )
    result["precursor_compatible"] = result["precursor_forms"] > 0
    result["distinguishes_reference"] = bool(
        relevant_forms and local and all_excluded and compared["status"].startswith("complete")
    )
    result["status"] = (
        "reference_compatible"
        if result["chemical_reference_compatible"]
        else "precursor_incompatible"
        if not result["precursor_compatible"]
        else "distinguishing"
        if result["distinguishes_reference"]
        else "ambiguous"
        if local
        else "insufficient"
    )
    if compared["status"] in ("invalid", "incomplete"):
        result.update(status=compared["status"], reason=compared["reason"], distinguishes_reference=False)
    if not allowed:
        result.update(
            status="aligned_region_context",
            reason="No searchable frozen reference form at this aligned interval",
            distinguishes_reference=False,
        )
    if not supported:
        result.update(status="invalid", reason="unsupported_reference_residue", distinguishes_reference=False)
    example = {
        "norm": alternative["norm"],
        "observation_id": obs.observation_id,
        "run": obs.run,
        "scan": obs.scan,
        "pair_id": alternative["pair_id"],
        "locus_id": alternative["locus_id"],
        "classification": alternative["classification"],
        "local_status": result["status"],
        "distinguishes_reference": result["distinguishes_reference"],
        "searchable_interval": bool(alternative["searchable_interval"]),
        "digestion_reason": alternative["digestion_reason"],
        "peak_mz": np.asarray(obs.peak_mz).tolist(),
        "peak_intensity": np.asarray(obs.peak_intensity).tolist(),
        "precursor_mz": obs.precursor_mz,
        "charge": obs.charge,
        "source_sequence": obs.sequence,
        "source_mods": mods,
        "source_mod_sites": sites,
        "source_ions": source,
        "reference_forms": reference_forms,
        "distinguishing_cuts0": sorted(local_cuts),
    }
    example["local_distinguishing_ions"] = result["local_distinguishing_ions"]
    result["local_distinguishing_ions"] = json.dumps(result["local_distinguishing_ions"], sort_keys=True)
    return result, example


class ReferenceContexts:
    """Retain validated package readers with an explicit bounded per-shard cache."""

    def __init__(
        self,
        paths: list[Path],
        settings: screen.ScreenSettings,
        *,
        require_manifest: bool = False,
        fragment_prefilter: bool = True,
        require_fragment_cache: bool = False,
    ) -> None:
        self.paths, self.settings, self.require_manifest = paths, settings, require_manifest
        self.fragment_prefilter = fragment_prefilter
        self.require_fragment_cache = require_fragment_cache
        self.fragment_descriptors = {}
        self.stack = ExitStack()
        self.contexts, self.failures = [], []

    def _open_context(self, path: Path, expected_definition: dict | None) -> tuple[screen.ReferenceIndex, dict | None]:
        manifest = (
            json.loads(path.with_name(path.name.removesuffix(".index.json") + ".json").read_text())
            if self.require_manifest
            else None
        )
        _require(
            manifest is None
            or (
                manifest["complete"]
                and manifest["reference_definition"]["settings"] == asdict(self.settings)
                and (
                    screen.reference_index_scientific_definitions(manifest["reference_definition"])
                    == screen.reference_index_scientific_definitions(expected_definition)
                )
            ),
            "Reference partition numerical domain is incomplete or changed",
        )
        fragment_indexes = None
        if self.require_fragment_cache:
            report = json.loads(
                (path.parent.parent / "fragment_index" / (path.name.removesuffix(".index.json") + ".json")).read_text()
            )
            _require(report["coverage"]["status"] == "complete", "Required fragment cache is incomplete")
            fragment_indexes = {str(path.resolve()): report["output"]}
        context = self.stack.enter_context(screen.ReferenceIndex(path, fragment_indexes=fragment_indexes))
        _require(context.metadata["settings"] == asdict(self.settings), "Reference partition settings differ")
        _require(
            manifest is None or context.metadata == manifest["coverage"],
            "Reference partition completion metadata changed",
        )
        return context, fragment_indexes

    def __enter__(self) -> Self:
        expected_definition = reference_definition(self.settings) if self.require_manifest else None
        if not self.paths:
            self.failures.append("empty_reference_partition_list")
        for path in self.paths:
            try:
                context, fragment_indexes = self._open_context(path, expected_definition)
                self.contexts.append(context)
                if fragment_indexes is not None:
                    self.fragment_descriptors.update(fragment_indexes)
            except (ValueError, KeyError, OSError, MemoryError) as error:
                self.failures.append(f"reference_index_unavailable: {path}: {error}")
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> bool | None:
        return self.stack.__exit__(exc_type, exc_value, traceback)

    def forms(self, obs: screen.ScreenObservation, failures: list[str]) -> Iterator[screen.ReferenceForm]:
        constraints = None
        if self.fragment_prefilter:
            mods, sites, _ = screen._chemistry(
                obs.sequence, obs.mods, obs.mod_sites, self.settings, protein_nterm=obs.protein_nterm
            )
            constraints = screen._constraints(obs, mods, sites, self.settings)
        for context in self.contexts:
            try:
                yield from context.forms(obs, self.settings, fragment_constraints=constraints)
            except (ValueError, TypeError, KeyError, OverflowError, MemoryError, OSError) as error:
                failures.append(f"reference_partition_interrupted: {context.path}: {error}")


def global_assessment(
    obs: screen.ScreenObservation, reference: ReferenceContexts, settings: screen.ScreenSettings
) -> dict:
    """Screen one owner once across persistent, independently validated reference parts."""
    matched = []
    chemical_coverage = {"domain_exhausted": False}
    failures = list(reference.failures)
    attempted = False

    def compatible_forms() -> Iterator[screen.ReferenceForm]:
        nonlocal matched, chemical_coverage, attempted
        attempted = True
        matched, chemical_coverage = screen.chemical_candidates(obs, reference.forms(obs, failures), settings)
        yield from (form for form, _ in matched)

    result = screen.screen_pairwise(obs, compatible_forms(), settings)
    witnesses = result["witnesses"]
    keys = {(hit["reference_id"], hit["start0"], hit["end0"], hit["mods"], hit["mod_sites"]) for hit in witnesses}
    chemical_witnesses = [
        hit
        | {
            "package_reachable": True
            if (hit["reference_id"], hit["start0"], hit["end0"], hit["mods"], hit["mod_sites"]) in keys
            else False
            if result["status"].startswith("complete")
            else None
        }
        for _, hit in matched
    ]
    chemical_witnesses.sort(
        key=lambda hit: (hit["reference_id"], hit["start0"], hit["end0"], hit["mods"], hit["mod_sites"])
    )
    chemical_coverage["domain_exhausted"] &= not failures
    if chemical_coverage.get("failure_reason"):
        failures.append(chemical_coverage["failure_reason"])
    chemical_status = (
        result["status"]
        if not attempted
        else "complete_hit"
        if chemical_coverage["domain_exhausted"] and chemical_witnesses
        else "complete_no_hit"
        if chemical_coverage["domain_exhausted"]
        else "invalid"
        if result["status"] == "invalid"
        else "incomplete"
    )
    coverage = result["coverage"]
    cache_coverage = {
        "fragment_cache_required": reference.require_fragment_cache,
        "fragment_partitions_attached": len(reference.fragment_descriptors),
    }
    coverage.update(cache_coverage)
    coverage["domain_exhausted"] &= chemical_coverage["domain_exhausted"]
    coverage.update(
        reference_proteins=sum(item.metadata["proteins"] for item in reference.contexts),
        reference_occurrences=sum(item.metadata["occurrences"] for item in reference.contexts),
        reference_partitions_expected=len(reference.paths),
        reference_partitions_available=len(reference.contexts),
    )
    chemical_coverage.update(
        cache_coverage,
        fragment_prefilter=reference.fragment_prefilter,
        candidate_count_scope="physical_forms_after_broad_fragment_route_prefilter"
        if reference.fragment_prefilter
        else "precursor_compatible_physical_forms",
        reference_proteins=coverage["reference_proteins"],
        reference_occurrences=coverage["reference_occurrences"],
        reference_partitions_expected=len(reference.paths),
        reference_partitions_available=len(reference.contexts),
    )
    status = result["status"] if result["status"] == "invalid" or coverage["domain_exhausted"] else "incomplete"
    if result["reason"]:
        failures.append(result["reason"])

    def variable_sites(mods: str, sites: str) -> tuple[tuple[str, int], ...]:
        return tuple(
            (name, int(site))
            for name, site in zip(mods.split(";") if mods else [], sites.split(";") if sites else [], strict=True)
            if name != screen.CAM_MODIFICATION
        )

    all_witnesses = witnesses + chemical_witnesses
    source_mods, source_sites = (
        screen._chemistry(obs.sequence, obs.mods, obs.mod_sites, settings, protein_nterm=obs.protein_nterm)[:2]
        if all_witnesses
        else ("", "")
    )
    for hit in all_witnesses:
        hit["modification_present"] = bool(hit["mods"] or source_mods)
        hit["modification_mediated"] = bool(
            hit.get("source_seed", screen.normalize_peptide_sequence(obs.sequence))
            != screen.normalize_peptide_sequence(obs.sequence)
            or variable_sites(source_mods, source_sites) != variable_sites(hit["mods"], hit["mod_sites"])
        )
    return {
        "norm": screen.normalize_peptide_sequence(obs.sequence),
        "observation_id": obs.observation_id,
        "run": obs.run,
        "scan": obs.scan,
        "status": status,
        "reason": "; ".join(sorted(set(failures))),
        "coverage": json.dumps(coverage, sort_keys=True),
        "witnesses": json.dumps(witnesses, sort_keys=True),
        "chemical_status": chemical_status,
        "chemical_witnesses": json.dumps(chemical_witnesses, sort_keys=True),
        "chemical_reference_compatible": bool(chemical_witnesses),
        "chemical_coverage": json.dumps(chemical_coverage, sort_keys=True),
        "chemical_domain_exhausted": chemical_coverage["domain_exhausted"],
        "modification_mediated": any(hit["modification_mediated"] for hit in all_witnesses),
        "modified_form_explanation": any(hit["modification_present"] for hit in all_witnesses),
        "unmodified_equivalence": any(not hit["modification_present"] for hit in all_witnesses),
    }


def io_snapshot() -> dict:
    return {
        key: int(value) for line in Path("/proc/self/io").read_text().splitlines() for key, value in [line.split(":")]
    }


def scientific_result(result: dict) -> dict:
    result = dict(result)
    counters = {
        "graph_states",
        "forms_examined",
        "forms_compatible_precursor",
        "forms_compatible_nominal",
        "candidate_count_scope",
        "fragment_prefilter",
        "fragment_cache_required",
        "fragment_partitions_attached",
    }
    for field in ("coverage", "chemical_coverage"):
        result[field] = {key: value for key, value in json.loads(result[field]).items() if key not in counters}
    return result


@app.command()
def profile_read_cache(
    root: Annotated[Path, typer.Option()],
    observations: int = 8,
    *,
    compare_prefilter: bool = False,
    compare_fragment_cache: bool = False,
) -> None:
    """Measure full-shard reads and prove persistent-cache/order scientific equality."""
    stage = setup(root)
    producers_at_start = scientific_producers()
    runner_at_start = screen._file_identity(Path(__file__))
    _, settings = inputs_and_settings(root)
    indexes = [stage / "index" / "000.json"]
    owners = pd.read_parquet(stage / "owners" / "000.parquet")
    owners = owners[owners["status"] == "ready"].copy()
    owners["neutral_mass"] = (owners["precursor_mz"] - screen.MASS_PROTON) * owners["charge"]
    ranked = owners.sort_values(["neutral_mass", "observation_id"])
    selected = ranked.iloc[np.unique(np.linspace(0, len(ranked) - 1, min(observations, len(ranked)), dtype=int))]
    selected = selected.sort_index()
    sources = [observation(row) for row in selected.to_dict("records")]
    ordered = sorted(
        sources, key=lambda obs: ((obs.precursor_mz - screen.MASS_PROTON) * obs.charge, obs.observation_id)
    )

    # Warm package compilation only; each measured phase opens its own memory-mapped file indexes.
    for require_cache in (False, True) if compare_fragment_cache else (False,):
        with ReferenceContexts(
            indexes, settings, require_manifest=True, require_fragment_cache=require_cache
        ) as reference:
            if reference.failures:
                raise ValueError("; ".join(reference.failures))
            global_assessment(sources[0], reference, settings)
    measurements, results = [], {}
    modes = [
        ("reopen_each_owner", sources, False, not compare_prefilter, False),
        ("persistent_input_order", sources, True, True, compare_fragment_cache),
        ("persistent_neutral_mass_order", ordered, True, True, compare_fragment_cache),
    ]
    if compare_prefilter:
        modes.insert(1, ("fragment_prefilter_reopen", sources, False, True, False))
    if compare_fragment_cache:
        modes.insert(1, ("fragment_cache_reopen", sources, False, True, True))
    for mode, sequence, persistent, prefilter, require_cache in modes:
        before, started, cpu_started = io_snapshot(), time.monotonic(), time.process_time()
        measured = {}
        with ExitStack() as stack:
            reference = (
                stack.enter_context(
                    ReferenceContexts(
                        indexes,
                        settings,
                        require_manifest=True,
                        fragment_prefilter=prefilter,
                        require_fragment_cache=require_cache,
                    )
                )
                if persistent
                else None
            )
            if persistent and reference.failures:
                raise ValueError("; ".join(reference.failures))
            for obs in sequence:
                if persistent:
                    result = global_assessment(obs, reference, settings)
                else:
                    with ReferenceContexts(
                        indexes,
                        settings,
                        require_manifest=True,
                        fragment_prefilter=prefilter,
                        require_fragment_cache=require_cache,
                    ) as single:
                        if single.failures:
                            raise ValueError("; ".join(single.failures))
                        result = global_assessment(obs, single, settings)
                measured[obs.observation_id] = scientific_result(result)
        after = io_snapshot()
        measurements.append(
            {
                "mode": mode,
                "elapsed_seconds": time.monotonic() - started,
                "cpu_seconds": time.process_time() - cpu_started,
                "process_io_deltas": {key: after[key] - before[key] for key in after},
            }
        )
        results[mode] = measured
        logger.info("Full-shard read measurement {}", measurements[-1])
    baseline = results["reopen_each_owner"]
    _require(
        not any(result != baseline for result in results.values()),
        "Persistent readers or neutral-mass ordering changed scientific outcomes",
        error=AssertionError,
    )
    manifest = (
        "PROFILE_FRAGMENT_CACHE.json"
        if compare_fragment_cache
        else "PROFILE_READ_PREFILTER.json"
        if compare_prefilter
        else "PROFILE_READ_CACHE.json"
    )
    record(
        stage / manifest,
        {
            "complete": True,
            "scientific_results_equal": True,
            "compared_prefilter": compare_prefilter,
            "compared_fragment_cache": compare_fragment_cache,
            "scientific_definitions": screen.current_scientific_definitions(),
            "settings": asdict(settings),
            "fragment_indexes": reference.fragment_descriptors,
            "comparison_domain": "Completed reference shard 0 only, not the full baseline.",
            "source_selection": "Eight neutral-mass quantiles within balanced owner chunk 000; no spectral pooling.",
            "cached_row_groups_per_relation": 2,
            "immutable_readers": True,
            "identity_barriers": "Package constructor/entry/exit dev,ino,size,mtime_ns,ctime_ns; publication after exit.",
            "measurements": measurements,
            "scientific_results": baseline,
            "comparison_exclusion": "Computational candidate/graph counters, cache attachment bookkeeping and prefilter count-scope labels; exact statuses, owners, witnesses, completeness and reference totals retained.",
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "scientific_producers": producers_at_start,
            "scientific_producers_at_finish": scientific_producers(),
            "runner_at_start": runner_at_start,
            "runner_at_finish": screen._file_identity(Path(__file__)),
        },
    )


def _representative_profile_owners(*, candidates: pd.DataFrame, observations: int) -> tuple:
    selected, reasons = {}, {}

    def include(row: pd.Series, reason: str) -> None:
        identifier = row["observation_id"]
        selected[identifier] = row.to_dict()
        reasons.setdefault(identifier, []).append(reason)

    include(candidates.sort_values(["length", "observation_id"]).iloc[0], "shortest_sequence")
    include(candidates.sort_values(["length", "observation_id"], ascending=[False, True]).iloc[0], "longest_sequence")
    for charge, group in candidates.groupby("charge", sort=True):
        include(group.iloc[len(group) // 2], f"charge_{charge}_median_neutral_mass")
    for modification in ("Acetyl", "Oxidation"):
        group = candidates[candidates["mods"].str.contains(modification, regex=False)]
        if len(group):
            include(group.iloc[len(group) // 2], f"{modification}_median_neutral_mass")
    unmodified = candidates[(candidates["mods"] == "") & ~candidates["sequence"].str.contains("C", regex=False)]
    if len(unmodified):
        include(unmodified.iloc[len(unmodified) // 2], "strictly_unmodified")
    for index_ in np.unique(np.linspace(0, len(candidates) - 1, min(observations, len(candidates)), dtype=int)):
        if len(selected) >= observations:
            break
        include(candidates.iloc[index_], "neutral_mass_quantile")
    return selected, reasons


@app.command()
def profile_assessment(
    *, root: Annotated[Path, typer.Option()], observations: int = 8, require_fragment_cache: bool = True
) -> None:
    """Measure real observations spanning precursor range against the full reference."""
    stage = setup(root)
    producers_at_start = scientific_producers()
    runner_at_start = screen._file_identity(Path(__file__))
    scientific_definitions = screen.current_scientific_definitions()
    inputs, settings = inputs_and_settings(root)
    partitioned = json.loads((stage / "PARTITION.json").read_text())
    indexes = [stage / "index" / f"{part:03d}.index.json" for part in range(partitioned["shards"])]
    metadata = []
    for index_ in range(len(inputs["runs"])):
        path = stage / "raw" / f"{index_:03d}.parquet"
        frame = pd.read_parquet(
            path, columns=["observation_id", "precursor_mz", "status", "charge", "sequence", "mods"]
        )
        frame["path"] = str(path)
        metadata.append(frame[frame["status"] == "ready"])
    candidates = pd.concat(metadata, ignore_index=True)
    candidates["neutral_mass"] = (candidates["precursor_mz"] - screen.MASS_PROTON) * candidates["charge"]
    candidates["length"] = candidates["sequence"].str.len()
    candidates = candidates.sort_values(["neutral_mass", "observation_id"])
    selected, reasons = _representative_profile_owners(candidates=candidates, observations=observations)
    sources = [
        observation(pd.read_parquet(item["path"], filters=[("observation_id", "==", identifier)]).iloc[0].to_dict())
        for identifier, item in selected.items()
    ]
    ordered = sorted(
        sources, key=lambda obs: ((obs.precursor_mz - screen.MASS_PROTON) * obs.charge, obs.observation_id)
    )
    measurements, phase_measurements, baseline = [], [], {}
    for mode, sequence, persistent in (
        ("fresh_file_contexts", sources, False),
        ("persistent_neutral_mass_order", ordered, True),
    ):
        before, phase_started, cpu_started = io_snapshot(), time.monotonic(), time.process_time()
        with ExitStack() as stack:
            reference = (
                stack.enter_context(
                    ReferenceContexts(
                        indexes, settings, require_manifest=True, require_fragment_cache=require_fragment_cache
                    )
                )
                if persistent
                else None
            )
            if persistent and reference.failures:
                raise ValueError("; ".join(reference.failures))
            for obs in sequence:
                started = time.monotonic()
                logger.info("Profiling full-reference owner {} ({})", obs.observation_id, mode)
                if persistent:
                    result = global_assessment(obs, reference, settings)
                else:
                    with ReferenceContexts(
                        indexes, settings, require_manifest=True, require_fragment_cache=require_fragment_cache
                    ) as single:
                        if single.failures:
                            raise ValueError("; ".join(single.failures))
                        result = global_assessment(obs, single, settings)
                semantic = scientific_result(result)
                _require(
                    not persistent or semantic == baseline[obs.observation_id],
                    "Whole-baseline persistent readers/order changed scientific outcomes",
                    error=AssertionError,
                )
                baseline[obs.observation_id] = semantic
                measurements.append(
                    {
                        "mode": mode,
                        "observation_id": obs.observation_id,
                        "precursor_mz": obs.precursor_mz,
                        "sequence": obs.sequence,
                        "mods": obs.mods,
                        "charge": obs.charge,
                        "selection_reasons": reasons[obs.observation_id],
                        "status": result["status"],
                        "coverage": json.loads(result["coverage"]),
                        "chemical_status": result["chemical_status"],
                        "chemical_coverage": json.loads(result["chemical_coverage"]),
                        "chemical_witnesses": len(json.loads(result["chemical_witnesses"])),
                        "witnesses": len(json.loads(result["witnesses"])),
                        "elapsed_seconds": time.monotonic() - started,
                    }
                )
                record(stage / "PROFILE_ASSESSMENT_PROGRESS.json", {"measurements": measurements})
        after = io_snapshot()
        phase_measurements.append(
            {
                "mode": mode,
                "elapsed_seconds": time.monotonic() - phase_started,
                "cpu_seconds": time.process_time() - cpu_started,
                "process_io_deltas": {key: after[key] - before[key] for key in after},
            }
        )
    record(
        stage / "PROFILE_ASSESSMENT.json",
        {
            "complete": True,
            "observations": len(candidates),
            "sample_selection": "Shortest/longest, each observed charge, acetylation/oxidation when present, strictly unmodified, then mass quantiles; retain all mandatory cases.",
            "selected_owners": len(sources),
            "measurements": measurements,
            "phases": phase_measurements,
            "settings": asdict(settings),
            "scientific_definitions": scientific_definitions,
            "fragment_cache_required": require_fragment_cache,
            "scientific_results_equal": True,
            "scientific_results": baseline,
            "cache_scope": "Cold versus persistent memory-mapped file readers; filesystem caches were not flushed.",
            "scientific_producers": producers_at_start,
            "scientific_producers_at_finish": scientific_producers(),
            "runner_at_start": runner_at_start,
            "runner_at_finish": screen._file_identity(Path(__file__)),
            "single_cpu_extrapolated_seconds": len(candidates)
            * phase_measurements[-1]["elapsed_seconds"]
            / len(sources),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


@app.command()
def owners(root: Annotated[Path, typer.Option()], block_size: int = 2048) -> None:
    """Place every owner in one globally native-mass-contiguous computational block."""
    stage = setup(root)
    inputs, _ = inputs_and_settings(root)
    _require(
        not block_size < 1 and (stage / "RAW_RECONCILIATION.json").is_file(),
        "Positive block size and complete raw reconciliation are required",
    )
    paths = [stage / "raw" / f"{run_index:03d}.parquet" for run_index in range(len(inputs["runs"]))]
    identities = [screen._file_identity(path) for path in paths]
    # Sort only compact metadata globally; stream each full acquisition exactly once.
    frames = []
    for run_index, path in enumerate(paths):
        frame = pd.read_parquet(path, columns=["observation_id", "status", "precursor_mz", "charge"])
        frame["run_index"] = run_index
        frame["row_index"] = np.arange(len(frame))
        frame["neutral_mass"] = (frame["precursor_mz"] - screen.MASS_PROTON) * frame["charge"]
        frame.loc[frame["status"] != "ready", "neutral_mass"] = np.inf
        frames.append(frame)
    owners_ = pd.concat(frames, ignore_index=True)
    _require(not owners_["observation_id"].duplicated().any(), "Duplicate native observation ownership")
    eligible = set(pd.read_parquet(root / "mapping" / "eligible.parquet", columns=["norm"])["norm"])
    expected = pd.read_parquet(
        root / "population" / "observations.parquet",
        columns=["norm", "observation_id"],
        filters=[("arm", "==", "AN+"), ("accepted", "==", True)],
    )
    expected = expected[expected["norm"].isin(eligible)]
    _require(
        set(owners_["observation_id"]) == set(expected["observation_id"]),
        "Raw observations do not cover the full accepted eligible denominator",
    )
    _require(
        bool(np.isfinite(owners_.loc[owners_["status"] == "ready", "neutral_mass"]).all()),
        "Ready owner has no finite native precursor mass",
    )
    owners_ = owners_.sort_values(["neutral_mass", "observation_id"], kind="stable")
    owners_["block"] = np.arange(len(owners_)) // block_size
    shards = (len(owners_) + block_size - 1) // block_size
    directory = stage / "mass_owners"
    directory.mkdir(exist_ok=False)
    writers = {}
    try:
        for run_index, path in enumerate(paths):
            table = pq.read_table(path)
            assigned = owners_[owners_["run_index"] == run_index]
            for block, group in assigned.groupby("block", sort=True):
                if block not in writers:
                    writers[block] = pq.ParquetWriter(
                        directory / f"{block:03d}.parquet", table.schema, compression="zstd"
                    )
                writers[block].write_table(table.take(pa.array(group["row_index"].to_numpy())))
    finally:
        for writer in writers.values():
            writer.close()
    _require(
        identities == [screen._file_identity(path) for path in paths],
        "Raw owner inputs changed during repartitioning",
    )
    record(
        stage / "MASS_OWNER_INPUTS.json",
        {
            "complete": True,
            "shards": shards,
            "block_size": block_size,
            "observations": len(owners_),
            "raw_inputs": identities,
            "owner_counts": owners_.groupby("block").size().tolist(),
            "states": owners_["status"].value_counts().to_dict(),
            "blocks": [
                {
                    "shard": int(block),
                    "minimum_mass": float(group.loc[group["status"] == "ready", "neutral_mass"].min())
                    if (group["status"] == "ready").any()
                    else None,
                    "maximum_mass": float(group.loc[group["status"] == "ready", "neutral_mass"].max())
                    if (group["status"] == "ready").any()
                    else None,
                    "input": screen._file_identity(directory / f"{block:03d}.parquet"),
                }
                for block, group in owners_.groupby("block", sort=True)
            ],
            "partition": "global native neutral precursor mass then observation_id; invalid owners retained at end",
            "constraints": "One block per owner, full native arrays unchanged; no sampling or evidence pooling.",
        },
    )


@app.command()
def catalog_reference(root: Annotated[Path, typer.Option()]) -> None:
    """Bind all original occurrence partitions and completed covering catalogs."""
    stage = setup(root)
    inputs, settings = inputs_and_settings(root)
    source_path = stage / "PARTITION.json"
    source_identity = dda._file_identity(source_path)
    source = json.loads(source_path.read_text())
    _require(
        source["complete"]
        and source["settings"] == asdict(settings)
        and (source["reference"] == inputs["references"]["baseline"])
        and (len(source["parts"]) == source["shards"]),
        "Frozen reference partition ownership is incomplete or changed",
    )
    evidence.check_identity(source["reference"], with_hash=True)
    parts, fasta_parts = [], []
    definitions = screen.reference_index_scientific_definitions(screen.current_scientific_definitions())
    for shard, original in enumerate(source["parts"]):
        marker = stage / "native_index" / f"{shard:03d}.json"
        report_path = stage / "catalog" / f"{shard:03d}.json"
        report_identity = dda._file_identity(report_path)
        report = json.loads(report_path.read_text())
        completion = dda._file_identity(marker)
        value = json.loads(marker.read_text())
        path = stage / "native_index" / f"{shard:03d}.index.json"
        before = screen._index_file_state(path)
        metadata = screen.reference_index_metadata(path)
        _require(
            metadata["native_digest"]["status"] == "complete"
            and (not parts or metadata["native_digest"] == parts[0]["metadata"]["native_digest"]),
            "Native digest definition is incomplete or differs across reference partitions",
        )
        fasta_identity = screen._file_identity(Path(original["path"]))
        coverage = report["coverage"]
        # Device IDs differ between GPFS clients; published artifacts bind the remaining fields.
        if (
            not value["complete"]
            or metadata != value["coverage"]
            or metadata["settings"] != asdict(settings)
            or metadata["proteins"] != original["proteins"]
            or metadata["inputs"] != [fasta_identity]
            or screen.reference_index_scientific_definitions(value["reference_definition"]) != definitions
            or report["status"] != "complete"
            or coverage["source_completion"] != metadata
            or coverage["source_physical_state"][1:] != list(before[1:])
            or coverage["settings"] != asdict(settings)
            or coverage["scientific_definitions"] != definitions
        ):
            raise ValueError(f"Reference/catalog scientific or physical binding differs: {shard}")
        identity = dda._file_identity(path)
        _require(
            coverage["source"] == {key: identity[key] for key in ("path", "size", "sha256")},
            "Catalog occurrence source digest differs",
        )
        dda._validate_file_identity(report["output"], "covering peptide catalog")
        _require(
            list(screen._index_file_state(Path(report["output"]["path"]))[1:]) == report["output_physical_state"][1:],
            "Catalog physical publication changed",
        )
        _require(screen._index_file_state(path) == before, "Occurrence reference changed during descriptor publication")
        parts.append(
            {
                "shard": shard,
                "index": identity,
                "metadata": metadata,
                "completion": completion,
                "physical_state": dict(zip(("inode", "size", "mtime_ns", "ctime_ns"), before[1:], strict=True)),
                "catalog": report["output"],
                "catalog_completion": report_identity,
                "catalog_state": dict(
                    zip(("inode", "size", "mtime_ns", "ctime_ns"), report["output_physical_state"][1:], strict=True)
                ),
            }
        )
        fasta_parts.append({"shard": shard, "records": metadata["proteins"], "fasta": fasta_identity})
    partitioning = {
        "status": "complete",
        "input": screen._file_identity(Path(source["reference"]["path"])),
        "shards": source["shards"],
        "records": source["proteins"],
        "partitions": fasta_parts,
        "source_partitioning": source_identity,
    }
    _require(
        sum(part["metadata"]["proteins"] for part in parts) == source["proteins"],
        "Reference protein denominator differs",
    )
    partition_path = stage / "catalog_partitioning.json"
    reinjection_index._record(partition_path, partitioning)
    descriptor = {
        "status": "complete",
        "inputs": [partitioning["input"]],
        "settings": asdict(settings),
        "partitions": parts,
        "partitioning": dda._file_identity(partition_path),
        "native_digest": parts[0]["metadata"]["native_digest"],
        "declared_alphabet": parts[0]["metadata"]["declared_alphabet"],
        "unsupported_reference_residues": sorted(
            {residue for part in parts for residue in part["metadata"]["unsupported_reference_residues"]}
        ),
        **{
            field: sum(part["metadata"][field] for part in parts)
            for field in ("proteins", "occurrences", "nonstandard_proteins", "excluded_nonstandard_intervals")
        },
    }
    for part in parts:
        dda._validate_file_identity(part["completion"], "occurrence completion")
        dda._validate_file_identity(part["catalog_completion"], "catalog completion")
    dda._validate_file_identity(source_identity, "original reference ownership")
    reinjection_index._record(stage / "catalog_reference.json", descriptor)


def cohort_global_result(obs: screen.ScreenObservation, result: dict, settings: screen.ScreenSettings) -> dict:
    """Project cohort chemistry and separate package evidence onto frozen report fields."""
    witnesses, chemical_witnesses = result["package_witnesses"], result["witnesses"]
    all_witnesses = witnesses + chemical_witnesses
    source_mods, source_sites = (
        screen._chemistry(obs.sequence, obs.mods, obs.mod_sites, settings, protein_nterm=obs.protein_nterm)[:2]
        if all_witnesses
        else ("", "")
    )

    def variable_sites(mods: str, sites: str) -> tuple[tuple[str, int], ...]:
        return tuple(
            (name, int(site))
            for name, site in zip(mods.split(";") if mods else [], sites.split(";") if sites else [], strict=True)
            if name != screen.CAM_MODIFICATION
        )

    for hit in all_witnesses:
        hit["modification_present"] = bool(hit["mods"] or source_mods)
        hit["modification_mediated"] = bool(
            hit.get("source_seed", screen.normalize_peptide_sequence(obs.sequence))
            != screen.normalize_peptide_sequence(obs.sequence)
            or variable_sites(source_mods, source_sites) != variable_sites(hit["mods"], hit["mod_sites"])
        )
    return {
        "norm": screen.normalize_peptide_sequence(obs.sequence),
        "observation_id": obs.observation_id,
        "run": obs.run,
        "scan": obs.scan,
        "status": result["package_status"],
        "reason": result["reason"],
        "coverage": json.dumps(result["package_coverage"], sort_keys=True),
        "witnesses": json.dumps(witnesses, sort_keys=True),
        "chemical_status": result["status"],
        "chemical_witnesses": json.dumps(chemical_witnesses, sort_keys=True),
        "chemical_reference_compatible": bool(chemical_witnesses),
        "chemical_coverage": json.dumps(result["coverage"], sort_keys=True),
        "chemical_domain_exhausted": result["coverage"]["domain_exhausted"],
        "modification_mediated": any(hit["modification_mediated"] for hit in all_witnesses),
        "modified_form_explanation": any(hit["modification_present"] for hit in all_witnesses),
        "unmodified_equivalence": any(not hit["modification_present"] for hit in all_witnesses),
    }


def _owned_linked_alternatives(
    *, reference_path: Path, settings: screen.ScreenSettings, sources: list[screen.ScreenObservation], stage: Path
) -> tuple:
    local_input_identity = dda._file_identity(stage / "NATIVE_LOCAL_INPUTS.json")
    local_inputs = json.loads((stage / "NATIVE_LOCAL_INPUTS.json").read_text())
    reference_metadata = reinjection_index.reference_metadata(reference_path)
    _require(
        local_inputs["complete"]
        and local_inputs["settings"] == asdict(settings)
        and (
            not any(
                part["metadata"]["native_digest"] != local_inputs["native_digest"]
                for part in reference_metadata["partitions"]
            )
        ),
        "Local/reference native digest definitions differ",
    )
    alternatives_identity = dda._file_identity(stage / "native_alternatives.parquet")
    alternatives = pd.read_parquet(
        stage / "native_alternatives.parquet", filters=[("norm", "in", sources["norm"].unique().tolist())]
    )
    by_norm = (
        {norm: frame.to_dict("records") for norm, frame in alternatives.groupby("norm")} if len(alternatives) else {}
    )
    return (local_input_identity, alternatives_identity, by_norm, local_inputs)


def _mass_owned_sources(*, shard: int, stage: Path) -> tuple:
    owner_identity = dda._file_identity(stage / "MASS_OWNER_INPUTS.json")
    owner_inputs = json.loads((stage / "MASS_OWNER_INPUTS.json").read_text())
    _require(bool(owner_inputs["complete"]), "Mass owner partitioning is incomplete")
    source_identity = owner_inputs["blocks"][shard]["input"]
    _require(
        screen._file_identity(source_identity["path"]) == source_identity,
        "Mass-contiguous owner block identity changed",
    )
    sources = pd.read_parquet(source_identity["path"])
    sources["_native_mass"] = (sources["precursor_mz"] - screen.MASS_PROTON) * sources["charge"]
    sources = sources.sort_values(["_native_mass", "observation_id"], kind="stable")
    return owner_identity, source_identity, sources


@app.command()
def assess(root: Annotated[Path, typer.Option()], shard: Annotated[int, typer.Option()]) -> None:
    """Finish global and linked-locus comparisons for one balanced observation partition."""
    stage = setup(root)
    _inputs, settings = inputs_and_settings(root)
    producers_at_start = scientific_producers()
    runner_at_start = screen._file_identity(Path(__file__))
    scientific_definitions = screen.current_scientific_definitions()
    numerical_reference_definition = reference_definition(settings)
    reference_path = stage / "catalog_reference.json"
    reference_identity = dda._file_identity(reference_path)
    owner_identity, source_identity, sources = _mass_owned_sources(shard=shard, stage=stage)
    (local_input_identity, alternatives_identity, by_norm, local_inputs) = _owned_linked_alternatives(
        reference_path=reference_path, settings=settings, sources=sources, stage=stage
    )
    results, local_results, examples = [], [], {}
    started = time.monotonic()
    ready = [observation(row) for row in sources.to_dict("records") if row["status"] == "ready"]
    try:
        assessed, counters = reinjection_index.screen_complete_cohort(ready, reference_path, settings)
        _require(len(assessed) == len(ready), "Cohort did not return every owned observation")
        global_results = {
            obs.observation_id: cohort_global_result(obs, result, settings)
            for obs, result in zip(ready, assessed, strict=True)
        }
        for row in sources.to_dict("records"):
            if row["status"] != "ready":
                results.append(
                    {key: row[key] for key in ("norm", "observation_id", "run", "scan", "status", "reason")}
                    | {
                        "coverage": json.dumps({"domain_exhausted": False}),
                        "witnesses": "[]",
                        "chemical_status": row["status"],
                        "chemical_witnesses": "[]",
                        "chemical_reference_compatible": False,
                        "chemical_domain_exhausted": False,
                        "chemical_coverage": json.dumps({"domain_exhausted": False}),
                        "modification_mediated": False,
                        "modified_form_explanation": False,
                        "unmodified_equivalence": False,
                    }
                )
                continue
            obs = observation(row)
            result = global_results[obs.observation_id]
            results.append(result)
            for alternative in by_norm.get(row["norm"], []):
                local, example = local_assessment(obs, alternative, settings, local_inputs["native_digest"])
                local_results.append(local)
                if not alternative["verified_omission"]:
                    continue
                key = alternative["classification"]
                rank = (
                    not local["distinguishes_reference"],
                    result["chemical_status"] != "complete_no_hit",
                    row["norm"],
                    alternative["locus_id"],
                    row["observation_id"],
                )
                if key not in examples or rank < examples[key][0]:
                    example["package_global_status"] = result["status"]
                    example["global_status"] = result["chemical_status"]
                    example["chemical_reference_compatible"] = result["chemical_reference_compatible"]
                    examples[key] = (rank, example)
            logger.info("Assessed {}: {} in {:.2f}s", obs.observation_id, result["status"], time.monotonic() - started)
    finally:
        reinjection_index.finalize_reference(reference_path)
    dda._validate_file_identity(reference_identity, "catalog reference")
    dda._validate_file_identity(owner_identity, "mass owner partition")
    _require(
        screen._file_identity(source_identity["path"]) == source_identity,
        "Mass owner arrays changed during assessment",
    )
    dda._validate_file_identity(local_input_identity, "local native digest inputs")
    dda._validate_file_identity(alternatives_identity, "owned linked alternatives")
    directory = stage / "catalog_assess"
    directory.mkdir(exist_ok=True)
    pd.DataFrame(
        results,
        columns=[
            "norm",
            "observation_id",
            "run",
            "scan",
            "status",
            "reason",
            "coverage",
            "witnesses",
            "modification_mediated",
            "modified_form_explanation",
            "unmodified_equivalence",
            "chemical_status",
            "chemical_witnesses",
            "chemical_reference_compatible",
            "chemical_domain_exhausted",
            "chemical_coverage",
        ],
    ).to_parquet(directory / f"{shard:03d}.parquet", index=False)
    pd.DataFrame(
        local_results,
        columns=[
            "norm",
            "pair_id",
            "locus_id",
            "classification",
            "observation_id",
            "run",
            "scan",
            "status",
            "reason",
            "precursor_compatible",
            "distinguishes_reference",
            "local_distinguishing_ions",
            "allowed_forms",
            "precursor_forms",
            "searchable_interval",
            "digestion_reason",
            "package_status",
            "chemical_reference_compatible",
        ],
    ).to_parquet(directory / f"{shard:03d}_local.parquet", index=False)
    record(directory / f"{shard:03d}_examples.json", {"examples": [item[1] for item in examples.values()]})
    record(
        directory / f"{shard:03d}.json",
        {
            "complete": True,
            "observations": len(results),
            "local_assessments": len(local_results),
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "settings": asdict(settings),
            "reference_definition": numerical_reference_definition,
            "scientific_definitions": scientific_definitions,
            "catalogs_required": True,
            "reference": reference_identity,
            "owner_partition": owner_identity,
            "owner_input": source_identity,
            "resource_counters": counters,
            "reference_failures": [],
            "local_inputs": local_input_identity,
            "alternatives": alternatives_identity,
            "scientific_producers_at_start": producers_at_start,
            "scientific_producers_at_finish": scientific_producers(),
            "runner_at_start": runner_at_start,
            "runner_at_finish": screen._file_identity(Path(__file__)),
        },
    )


@app.command()
def merge(root: Annotated[Path, typer.Option()]) -> None:
    """Publish explicit states for the complete eligible observation denominator."""
    stage = setup(root)
    inputs, settings = inputs_and_settings(root)
    scientific_definitions = screen.current_scientific_definitions()
    eligible = set(pd.read_parquet(root / "mapping" / "eligible.parquet")["norm"])
    expected = pd.read_parquet(
        root / "population" / "observations.parquet",
        columns=["norm", "observation_id", "run"],
        filters=[("arm", "==", "AN+"), ("accepted", "==", True)],
    )
    expected = expected[expected["norm"].isin(eligible)]
    chunks, locals_, examples = [], [], []
    owner_identity = dda._file_identity(stage / "MASS_OWNER_INPUTS.json")
    owner_inputs = json.loads((stage / "MASS_OWNER_INPUTS.json").read_text())
    reference_path = stage / "catalog_reference.json"
    reference_identity = dda._file_identity(reference_path)
    reference = reinjection_index.reference_metadata(reference_path)
    reinjection_index._validate_published_parts(reference)
    _require(bool(owner_inputs["complete"]), "Mass owner inputs are incomplete")
    for shard in range(owner_inputs["shards"]):
        directory = stage / "catalog_assess"
        completed = json.loads((directory / f"{shard:03d}.json").read_text())
        _require(bool(completed["complete"]), "Unfinished spectral observation partition")
        _require(
            completed["settings"] == asdict(settings) and completed["scientific_definitions"] == scientific_definitions,
            "Spectral observation partition scientific definitions or settings differ",
        )
        _require(
            completed["catalogs_required"] is True
            and completed["reference"] == reference_identity
            and (completed["owner_partition"] == owner_identity)
            and (completed["owner_input"] == owner_inputs["blocks"][shard]["input"]),
            "Spectral partition catalog/owner binding differs",
        )
        _require(
            screen._file_identity(completed["owner_input"]["path"]) == completed["owner_input"],
            "Spectral owner block identity changed",
        )
        dda._validate_file_identity(completed["local_inputs"], "local native digest inputs")
        dda._validate_file_identity(completed["alternatives"], "owned linked alternatives")
        _require(
            completed["observations"] == owner_inputs["owner_counts"][shard],
            "Spectral partition lost owned observation states",
        )
        chunks.append(pd.read_parquet(directory / f"{shard:03d}.parquet"))
        locals_.append(pd.read_parquet(directory / f"{shard:03d}_local.parquet"))
        examples.extend(json.loads((directory / f"{shard:03d}_examples.json").read_text())["examples"])
    observations = pd.concat(chunks, ignore_index=True)
    _require(
        not observations["observation_id"].duplicated().any()
        and set(observations["observation_id"]) == set(expected["observation_id"]),
        "Spectral assessment observation ownership is incomplete or duplicated",
    )
    _require(set(observations["norm"]) == eligible, "Eligible peptides lack supporting spectral observation states")
    ownership = ["norm", "observation_id", "run"]
    _require(
        set(map(tuple, observations[ownership].to_numpy())) == set(map(tuple, expected[ownership].to_numpy())),
        "Spectral observation peptide/run ownership changed",
    )
    for part in reference["partitions"]:
        dda._validate_file_identity(part["completion"], "occurrence completion")
        dda._validate_file_identity(part["catalog_completion"], "catalog completion")
    reinjection_index._validate_published_parts(reference)
    observations.sort_values(["norm", "observation_id"]).to_parquet(stage / "observations.parquet", index=False)
    local = pd.concat(locals_, ignore_index=True)
    local.to_parquet(stage / "local.parquet", index=False)
    selected, norms, mechanisms = [], set(), set()
    for example in sorted(
        examples,
        key=lambda item: (
            not item["distinguishes_reference"],
            item["global_status"] != "complete_no_hit",
            item["norm"],
            item["locus_id"],
            item["observation_id"],
        ),
    ):
        if example["classification"] not in mechanisms and example["norm"] not in norms:
            selected.append(example)
            norms.add(example["norm"])
            mechanisms.add(example["classification"])
    record(stage / "examples.json", {"examples": selected})
    record(
        stage / "COMPLETE.json",
        {
            "complete": True,
            "observations": len(observations),
            "eligible_peptides": len(eligible),
            "states": observations["status"].value_counts().to_dict(),
            "local_states": local["status"].value_counts().to_dict(),
            "settings": asdict(settings),
            "scientific_definitions": scientific_definitions,
            "catalogs_required": True,
            "catalog_reference": reference_identity,
            "owner_partition": owner_identity,
            "catalog_policy": "Every physical reference partition requires a completed covering peptide catalog bound to source, frozen scientific definitions and physical state; missing catalogs never permit fallback absence.",
            "reference": inputs["references"]["baseline"],
            "reference_partition": json.loads((stage / "PARTITION.json").read_text()),
            "coverage": "all AN+ accepted observations of every eligible norm; no constraint borrowing; all reference partitions",
            "absence_policy": "Only complete_no_hit means exhausted allowed reference domain; invalid/incomplete remain separate.",
            "modification_flags": {
                "modified_form_explanation": "Any modification in accepted source or compatible reference form.",
                "modification_mediated": "Selected modified-token source seed differs from normalized source, or variable modification names/localizations differ. Shared fixed CAM alone is not mediated.",
                "unmodified_equivalence": "A compatible witness with neither source nor reference modifications; shared fixed-CAM equivalence is retained separately as modified_form_explanation.",
            },
            "rewrite_domain": "Current package CompositionReachability, depth-free; precursor and all observed source fragment constraints.",
            "reference_domain": "Frozen Trypsin/P, two missed cleavages, initiator-M clipping, every frozen modification placement; unsupported residue intervals excluded as outside frozen alphabet.",
            "chemical_domain": "Every frozen reference peptidoform passing package precursor/isotope and all owned source-fragment constraints, without the package backbone-rewrite nominal/graph restriction; complete finite domain.",
            "chemical_domain_exhausted_observations": int(observations["chemical_domain_exhausted"].sum()),
            "chemical_states": observations["chemical_status"].value_counts().to_dict(),
            "local_policy": "Retain every package-annotated measured peak, including multiple peaks per theoretical ion. Local observed ions must exclude every searchable precursor-compatible linked form; when none is precursor-compatible, independently require exclusion of every frozen searchable form. Precursor incompatibility alone never establishes local distinction.",
            "mass_units": "neutral daltons, m/z Th; isotope and ppm bounds from package",
            "coordinates": "zero-based half-open protein occurrences; cut0 is number of source residues before cleavage",
            "outputs": {name: str(stage / name) for name in ("observations.parquet", "local.parquet", "examples.json")},
        },
    )


def _smoke_context_reuse(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    alternative: dict,
    native_definition: dict,
    obs: screen.ScreenObservation,
    partitions: list[Path],
    resolved: screen.ScreenObservation,
    settings: screen.ScreenSettings,
    source: str,
    stage: Path,
) -> tuple:
    with ReferenceContexts(partitions, settings) as reference:
        cached_hit = global_assessment(obs, reference, settings)
        cached_no_hit = global_assessment(resolved, reference, settings)
        cached_hit_again = global_assessment(obs, reference, settings)
    with ReferenceContexts([stage / "absent_reference.json"], settings) as reference:
        unavailable = global_assessment(obs, reference, settings)
    with ReferenceContexts(partitions, settings, require_fragment_cache=True) as reference:
        missing_cache = global_assessment(obs, reference, settings)
    _require(
        missing_cache["status"] == "incomplete"
        and (not missing_cache["chemical_domain_exhausted"])
        and (not missing_cache["chemical_reference_compatible"])
        and (not reference.contexts),
        "Required missing fragment cache silently fell back to uncached reference screening",
        error=AssertionError,
    )
    _require(
        cached_hit["status"] == "complete_hit"
        and cached_no_hit["status"] == "complete_no_hit"
        and (cached_hit_again["witnesses"] == cached_hit["witnesses"]),
        "Persistent index readers mixed independently owned fragment constraints",
        error=AssertionError,
    )
    _require(
        unavailable["status"] == "incomplete"
        and (not unavailable["chemical_domain_exhausted"])
        and (not unavailable["chemical_reference_compatible"]),
        "Unavailable reference context became an exhaustive negative",
        error=AssertionError,
    )
    record(
        stage / "CONTEXT_REUSE.json",
        {
            "complete": True,
            "owned_observation_states": [cached_hit["status"], cached_no_hit["status"], cached_hit_again["status"]],
            "repeated_owner_witnesses_equal": cached_hit_again["witnesses"] == cached_hit["witnesses"],
            "missing_reference_status": unavailable["status"],
            "missing_required_fragment_cache_status": missing_cache["status"],
            "cached_row_groups_per_relation": 2,
        },
    )
    uninformative = screen.ScreenObservation(
        "smoke:3", "smoke", "smoke", 3, source, "", "", obs.precursor_mz, 2, [9999.0], [1.0]
    )
    with ReferenceContexts(partitions, settings) as reference:
        insufficient = global_assessment(uninformative, reference, settings)
    _require(
        insufficient["status"] == "incomplete",
        "Precursor-only evidence was interpreted as a complete explanation",
        error=AssertionError,
    )
    context_only, _ = local_assessment(
        resolved,
        alternative | {"searchable_interval": False, "digestion_reason": "outside_frozen_digest_domain"},
        settings,
        native_definition,
    )
    _require(
        not context_only["distinguishes_reference"] and context_only["status"] == "aligned_region_context",
        "An unsearchable aligned region was treated as an allowed reference explanation",
        error=AssertionError,
    )
    shifted, _ = local_assessment(
        resolved, alternative | {"sequence": "EEEEAAAAK", "end0": 9}, settings, native_definition
    )
    _require(
        shifted["status"] == "precursor_incompatible" and shifted["distinguishes_reference"],
        "Genuine local fragment distinction was discarded because precursor mass differs",
        error=AssertionError,
    )
    return insufficient, context_only, shifted


def _smoke_local_boundaries(
    *, shifted: dict, alternative: dict, native_definition: dict, settings: screen.ScreenSettings, stage: Path
) -> None:
    crowded_sequence, crowded_target = "A" * 11 + "M" + "A" * 13 + "K", "A" * 11 + "F" + "A" * 13 + "K"
    crowded_mods, crowded_sites = screen.OXIDATION, "12"
    theoretical = next(
        ion["mz"]
        for ion in theoretical_ions(crowded_sequence, crowded_mods, crowded_sites, 2)
        if ion["ion_type"] == "b_z1" and ion["ion_number"] == 12
    )
    twin_peaks = [
        theoretical * (1 - settings.fragment_ppm * 0.99e-6),
        theoretical * (1 + settings.fragment_ppm * 0.99e-6),
    ]
    crowded_mass = screen.form_neutral_mass(
        screen.ReferenceForm("source", crowded_sequence, crowded_mods, crowded_sites)
    )
    crowded = screen.ScreenObservation(
        "two_peaks_one_ion",
        "smoke",
        "smoke",
        4,
        crowded_sequence,
        crowded_mods,
        crowded_sites,
        crowded_mass / 2 + screen.MASS_PROTON,
        2,
        twin_peaks,
        [1.0, 1.0],
    )
    _require(
        screen._fragment_differences([("b_z1", twin_peaks[0])], crowded_target, "", "", 2, settings.fragment_ppm)
        is None,
        "Lower boundary peak should exclude the alternative",
        error=AssertionError,
    )
    _require(
        screen._fragment_differences([("b_z1", twin_peaks[1])], crowded_target, "", "", 2, settings.fragment_ppm)
        is not None,
        "Upper boundary peak should be reference-compatible",
        error=AssertionError,
    )
    crowded_alt = alternative | {
        "norm": crowded_sequence,
        "sequence": crowded_target,
        "end0": len(crowded_target),
        "distinguishing_member_positions0": [11],
        "distinguishing_reference_boundaries0": [12],
    }
    crowded_local, crowded_example = local_assessment(crowded, crowded_alt, settings, native_definition)
    retained = [
        ion["observed_mz"]
        for ion in crowded_example["source_ions"]
        if ion["ion_type"] == "b_z1" and ion["ion_number"] == 12 and ion["observed_mz"] is not None
    ]
    _require(
        sorted(retained) == twin_peaks and crowded_local["distinguishes_reference"],
        "Multiple measured peaks assigned to one ion were collapsed",
        error=AssertionError,
    )
    record(
        stage / "LOCAL_BOUNDARIES.json",
        {
            "complete": True,
            "same_ion_measured_peaks": retained,
            "source_constraints": screen._constraints(crowded, crowded_mods, crowded_sites, settings),
            "local_status": crowded_local["status"],
            "precursor_incompatible_local_distinction": shifted["distinguishes_reference"],
        },
    )


def _smoke_full_chemistry(
    *, alternative: dict, native_definition: dict, native_digest: Path, settings: screen.ScreenSettings, stage: Path
) -> None:
    bridges = []
    cases = [
        ("acetyl", "SAAAAAAK", screen.ACETYL, "0", "EAAAAAAK", True),
        ("oxidized_source", "M" + "A" * 24 + "K", screen.OXIDATION, "1", "F" + "A" * 24 + "K", False),
        ("oxidized_reference", "F" + "A" * 24 + "K", "", "", "M" + "A" * 24 + "K", False),
    ]
    for label, sequence, mods_, sites_, target_, terminal in cases:
        source_form = screen.ReferenceForm("source", sequence, mods_, sites_, protein_nterm=terminal)
        neutral = screen.form_neutral_mass(source_form)
        ions = theoretical_ions(sequence, mods_, sites_, 2)
        measured = (
            [ion["mz"] for ion in ions]
            if label == "acetyl"
            else [min(ion["mz"] for ion in ions if ion["ion_type"] == "y_z1")]
        )
        owned = screen.ScreenObservation(
            label,
            "smoke",
            "smoke",
            10,
            sequence,
            mods_,
            sites_,
            neutral / 2 + screen.MASS_PROTON,
            2,
            measured,
            np.ones(len(measured)),
            terminal,
        )
        forms = list(screen.enumerate_reference_forms(f"0:{label}", target_, protein_nterm=True))
        batched, coverage = screen.chemical_candidates(owned, forms, settings)
        source_mods, source_sites, _ = screen._chemistry(sequence, mods_, sites_, settings, protein_nterm=terminal)
        constraints = screen._constraints(owned, source_mods, source_sites, settings)
        scalar = []
        for form in forms:
            tm, ts, mass_ = screen._chemistry(
                form.sequence, form.mods, form.mod_sites, settings, protein_nterm=form.protein_nterm
            )
            mz_ = mass_ / 2 + screen.MASS_PROTON
            if (
                settings.min_length <= len(form.sequence) <= settings.max_length
                and settings.min_mass <= mass_ <= settings.max_mass
                and any(low <= mz_ <= high for low, high in screen._precursor_bounds(owned, settings))
                and screen._fragment_differences(constraints, form.sequence, tm, ts, 2, settings.fragment_ppm)
                is not None
            ):
                scalar.append((form.reference_id, form.start0, form.end0, tm, ts))
        actual = [
            (hit["reference_id"], hit["start0"], hit["end0"], hit["mods"], hit["mod_sites"]) for _, hit in batched
        ]
        if not scalar or scalar != actual or not coverage["domain_exhausted"]:
            raise AssertionError(f"Chemical batch differs from exhaustive scalar forms: {label}")
        path = stage / f"{label}.fasta"
        database = stage / f"{label}.json"
        if not database.exists():
            path.write_text(f">{label}\n{target_}\n")
            screen.build_reference_index([path], database, native_digest=native_digest)
        with ReferenceContexts([database], settings) as reference:
            result = global_assessment(owned, reference, settings)
        bridge_direct = screen.screen_pairwise(owned, forms, settings)
        _require(
            result["status"] == bridge_direct["status"]
            and (not json.loads(result["witnesses"]))
            and (not bridge_direct["witnesses"]),
            "Package rewrite decision changed for a modification bridge",
            error=AssertionError,
        )
        _require(
            result["chemical_reference_compatible"] and result["chemical_domain_exhausted"],
            "Frozen-chemistry modification bridge was missed",
            error=AssertionError,
        )
        _require(
            result["modification_mediated"]
            and result["modified_form_explanation"]
            and (not result["unmodified_equivalence"]),
            "Chemical-only modification bridge lost its explanation classification",
            error=AssertionError,
        )
        with ReferenceContexts([database, stage / "absent_reference.json"], settings) as reference:
            partial = global_assessment(owned, reference, settings)
        _require(
            not partial["chemical_domain_exhausted"]
            and partial["chemical_reference_compatible"]
            and partial["modification_mediated"],
            "Positive modification evidence was discarded with incomplete coverage",
            error=AssertionError,
        )
        bridge_alt = alternative | {
            "sequence": target_,
            "end0": len(target_),
            "norm": sequence,
            "distinguishing_member_positions0": [0],
            "distinguishing_reference_boundaries0": [1],
        }
        local_bridge, _ = local_assessment(owned, bridge_alt, settings, native_definition)
        _require(
            local_bridge["status"] == "reference_compatible" and (not local_bridge["distinguishes_reference"]),
            "Chemical linked-reference explanation was rejected by bare rewrite filter",
            error=AssertionError,
        )
        bridges.append(
            {
                "case": label,
                "package_status": result["status"],
                "chemical_status": result["chemical_status"],
                "scalar_witnesses": scalar,
                "chemical_witnesses": json.loads(result["chemical_witnesses"]),
                "modification_mediated": result["modification_mediated"],
                "positive_with_incomplete_coverage": partial["modification_mediated"],
            }
        )
    record(
        stage / "CHEMICAL_DOMAIN.json",
        {
            "complete": True,
            "cases": bridges,
            "scientific_producers": scientific_producers(),
            "exhaustive_form_enumeration": True,
        },
    )


def _smoke_fixed_cam(*, native_digest: Path, settings: screen.ScreenSettings, stage: Path) -> None:
    fixed_sequence = "CAAAAAAK"
    fixed_form = screen.ReferenceForm("fixed", fixed_sequence, screen.CAM_MODIFICATION, "1")
    fixed_mass = screen.form_neutral_mass(fixed_form)
    fixed_ions = theoretical_ions(fixed_sequence, screen.CAM_MODIFICATION, "1", 2)
    fixed_peaks = [ion["mz"] for ion in fixed_ions]
    fixed_observation = screen.ScreenObservation(
        "shared_fixed_cam",
        "smoke",
        "smoke",
        20,
        fixed_sequence,
        screen.CAM_MODIFICATION,
        "1",
        fixed_mass / 2 + screen.MASS_PROTON,
        2,
        fixed_peaks,
        np.ones(len(fixed_peaks)),
    )
    fixed_database, fixed_fasta = stage / "shared_fixed_cam.json", stage / "shared_fixed_cam.fasta"
    if not fixed_database.exists():
        fixed_fasta.write_text(f">fixed\n{fixed_sequence}\n")
        screen.build_reference_index([fixed_fasta], fixed_database, native_digest=native_digest)
    with ReferenceContexts([fixed_database], settings) as reference:
        fixed_result = global_assessment(fixed_observation, reference, settings)
    _require(
        fixed_result["chemical_reference_compatible"]
        and (not fixed_result["modification_mediated"])
        and fixed_result["modified_form_explanation"]
        and (not fixed_result["unmodified_equivalence"]),
        "Shared fixed CAM was incorrectly labeled causal or unmodified",
        error=AssertionError,
    )
    record(
        stage / "SHARED_FIXED_CAM.json",
        {
            key: fixed_result[key]
            for key in (
                "status",
                "chemical_status",
                "modification_mediated",
                "modified_form_explanation",
                "unmodified_equivalence",
            )
        },
    )


@app.command()
def smoke(root: Annotated[Path, typer.Option()], native_digest: Annotated[Path, typer.Option()]) -> None:
    """Exercise depth-free witnesses, package equivalence and sharding invariance."""
    stage = setup(root) / "native_smoke"
    stage.mkdir(exist_ok=True)
    settings = screen.ScreenSettings()
    native_definition = json.loads(native_digest.read_text())
    source, target = "GGGGGGAAAAK", "NNNAAAAK"
    source_ions = theoretical_ions(source, "", "", 2)
    peaks = [min(ion["mz"] for ion in source_ions if ion["ion_type"] == "y_z1")]
    mass = screen.form_neutral_mass(screen.ReferenceForm("source", source))
    obs = screen.ScreenObservation(
        "smoke:1", "smoke", "smoke", 1, source, "", "", mass / 2 + screen.MASS_PROTON, 2, peaks, np.ones(len(peaks))
    )
    proteins = [("p1", target), ("p2", "AAAAAAAK")]
    whole = stage / "whole.fasta"
    if not (stage / "whole.json").exists():
        whole.write_text("".join(f">{name}\n{sequence}\n" for name, sequence in proteins))
        screen.build_reference_index([whole], stage / "whole.json", settings, native_digest=native_digest)
    partitions = []
    for index_, (name, sequence) in enumerate(proteins):
        path = stage / f"part{index_}.fasta"
        indexed = stage / f"part{index_}.json"
        if not indexed.exists():
            path.write_text(f">{name}\n{sequence}\n")
            screen.build_reference_index([path], indexed, settings, native_digest=native_digest)
        partitions.append(indexed)
    direct = screen.screen_pairwise(
        obs,
        [
            form
            for name, sequence in proteins
            for form in screen.enumerate_reference_forms(f"0:{name}", sequence, protein_nterm=True)
        ],
        settings,
    )
    indexed = screen.screen_index(obs, stage / "whole.json", settings)
    with ReferenceContexts(partitions, settings) as reference:
        sharded = global_assessment(obs, reference, settings)
    with ReferenceContexts(partitions[::-1], settings) as reference:
        reverse = global_assessment(obs, reference, settings)

    def canonical(rows: list[dict]) -> list[str]:
        return sorted(json.dumps(row, sort_keys=True) for row in rows)

    _require(
        direct["status"] == "complete_hit" and direct["witnesses"] == indexed["witnesses"],
        "Exhaustive supplied forms differ from package reference index",
        error=AssertionError,
    )
    stripped = [
        {key: value for key, value in row.items() if key not in ("modification_mediated", "modification_present")}
        for row in json.loads(sharded["witnesses"])
    ]
    _require(
        canonical(stripped) == canonical(direct["witnesses"])
        and canonical(json.loads(sharded["witnesses"])) == canonical(json.loads(reverse["witnesses"])),
        "Witnesses change with sharding or input ordering",
        error=AssertionError,
    )
    alternative = {
        "norm": source,
        "pair_id": "pair",
        "locus_id": "locus",
        "classification": "local_indel",
        "reference_id": "p1",
        "sequence": target,
        "start0": 0,
        "end0": len(target),
        "protein_nterm": True,
        "distinguishing_member_positions0": list(range(6)),
        "distinguishing_member_boundaries0": [],
        "distinguishing_reference_boundaries0": [1, 2, 3],
        "searchable_interval": True,
        "digestion_reason": "allowed_frozen_digest_interval",
    }
    local, _example = local_assessment(obs, alternative, settings, native_definition)
    _require(
        not local["distinguishes_reference"] and local["status"] == "reference_compatible",
        "Ambiguous shared ions were incorrectly called distinguishing",
        error=AssertionError,
    )
    resolved_peaks = [ion["mz"] for ion in source_ions]
    resolved = screen.ScreenObservation(
        "smoke:2",
        "smoke",
        "smoke",
        2,
        source,
        "",
        "",
        obs.precursor_mz,
        2,
        resolved_peaks,
        np.ones(len(resolved_peaks)),
    )
    local_resolved, _ = local_assessment(resolved, alternative, settings, native_definition)
    _require(
        local_resolved["distinguishes_reference"] and local_resolved["status"] == "distinguishing",
        "Measured local ion differences did not distinguish the reference",
        error=AssertionError,
    )
    insufficient, context_only, shifted = _smoke_context_reuse(
        alternative=alternative,
        native_definition=native_definition,
        obs=obs,
        partitions=partitions,
        resolved=resolved,
        settings=settings,
        source=source,
        stage=stage,
    )
    _smoke_local_boundaries(
        shifted=shifted, alternative=alternative, native_definition=native_definition, settings=settings, stage=stage
    )
    _smoke_full_chemistry(
        alternative=alternative,
        native_definition=native_definition,
        native_digest=native_digest,
        settings=settings,
        stage=stage,
    )
    _smoke_fixed_cam(native_digest=native_digest, settings=settings, stage=stage)
    record(
        stage / "COMPLETE.json",
        {
            "complete": True,
            "direct_package_witnesses": direct["witnesses"],
            "depth_free_composition": asdict(screen._engine().compare(source, target)),
            "sharding_and_order_invariant": True,
            "local_status": local["status"],
            "source_peaks": peaks,
            "local_distinguishing_status": local_resolved["status"],
            "precursor_only_status": insufficient["status"],
            "unsearchable_aligned_interval_status": context_only["status"],
            "independent_observation_constraints": True,
            "scientific_producers": scientific_producers(),
            "exhaustive_domain": "Every package form of both full tryptic protein peptides; 3 composed GG->N replacements",
        },
    )


if __name__ == "__main__":
    app()
