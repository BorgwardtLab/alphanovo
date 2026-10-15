"""SLURM-ready fold orchestration around the validated complete screening APIs."""

import json
import re
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
from alphabase.constants.atom import MASS_PROTON

from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.metaproteomics_explorations import file_relations as relations
from experiments.metaproteomics_explorations import reinjection_crossfit as workflow
from experiments.metaproteomics_explorations import reinjection_raw_cache as raw_cache
from experiments.metaproteomics_explorations.reinjection_catalog import validate_catalog
from experiments.metaproteomics_explorations.reinjection_index import (
    build_partition,
    finalize_reference,
    merge_partitions,
    prepare_partitions,
    screen_complete_cohort,
)
from experiments.metaproteomics_explorations.reinjection_provenance import start_workspace, validate_screen_proof
from experiments.metaproteomics_explorations.reinjection_screen import (
    ScreenObservation,
    ScreenSettings,
    current_scientific_definitions,
    reference_index_metadata,
    reference_index_scientific_definitions,
)
from experiments.metaproteomics_explorations.validation import require as _require

app = typer.Typer(add_completion=False)


def settings(inputs: dict) -> ScreenSettings:
    values = inputs["settings"]["workflow"]
    expected = {
        "msfragger.precursor_mass_units": "1",
        "msfragger.fragment_mass_units": "1",
        "msfragger.fragment_ion_series": "b,y",
        "msfragger.max_fragment_charge": "2",
        "msfragger.isotope_error": "0/1/2/3",
        "msfragger.num_enzyme_termini": "2",
        "msfragger.search_enzyme_cut_1": "KR",
        "msfragger.search_enzyme_nocut_1": "",
        "msfragger.search_enzyme_sense_1": "C",
        "msfragger.search_enzyme_cut_2": "",
        "msfragger.clip_nTerm_M": "true",
        "msfragger.calibrate_mass": "0",
        "msfragger.max_variable_mods_per_peptide": "3",
        "msfragger.override_charge": "false",
        "msfragger.misc.fragger.precursor-charge-lo": "1",
        "msfragger.misc.fragger.precursor-charge-hi": "4",
    }
    _require(
        not any((values[key] != value for key, value in expected.items())),
        "Frozen search chemistry or enzyme is unsupported by validated screen",
    )
    _require(
        float(values["msfragger.precursor_mass_lower"]) == -float(values["msfragger.precursor_mass_upper"]),
        "Screen requires symmetric frozen precursor bounds",
    )
    fixed = {
        parts[1].strip(): float(parts[0])
        for term in values["msfragger.table.fix-mods"].split(";")
        for parts in [term.strip().split(",")]
        if parts[2] == "true" and float(parts[0]) != 0
    }
    variable = {
        (float(parts[0]), parts[1], int(parts[3]))
        for term in values["msfragger.table.var-mods"].split(";")
        for parts in [term.strip().split(",")]
        if parts[2] == "true"
    }
    _require(
        fixed == {"C (cysteine)": 57.02146} and variable == {(15.9949, "M", 3), (42.0106, "[^", 1)},
        "Enabled search modifications differ from validated package chemistry",
    )
    return ScreenSettings(
        precursor_ppm=float(values["msfragger.precursor_mass_upper"]),
        fragment_ppm=float(values["msfragger.fragment_mass_tolerance"]),
        isotope_min=min(map(int, values["msfragger.isotope_error"].split("/"))),
        isotope_max=max(map(int, values["msfragger.isotope_error"].split("/"))),
        min_length=int(values["msfragger.digest_min_length"]),
        max_length=int(values["msfragger.digest_max_length"]),
        min_mass=float(values["msfragger.misc.fragger.digest-mass-lo"]),
        max_mass=float(values["msfragger.misc.fragger.digest-mass-hi"]),
        missed_cleavages=int(values["msfragger.allowed_missed_cleavage_1"]),
        max_variable_mods=int(values["msfragger.max_variable_mods_per_peptide"]),
    )


def validated_cache_bindings(root: Path, inputs: dict) -> tuple[dict, dict]:
    """Require globally hashed acquisitions plus a current native-byte comparison."""
    marker = root / "provenance" / "RAW_CACHE_BINDINGS.json"
    proof = workflow.load(marker)
    comparison = proof["direct_native_comparison"]
    _require(
        proof["status"] == "complete"
        and comparison["passed"] is True
        and (not comparison["cases"] < 1)
        and (proof["preflight"] == workflow.identity(root / "preflight" / "COMPLETE.json"))
        and (set(proof["caches"]) == {row["run"] for row in inputs["runs"]}),
        "Global raw cache validation or acquisition coverage is incomplete",
    )
    for item in (proof["producer"], proof["extraction_equivalence"]):
        workflow.validate(item)
    for run, identity in proof["cache_markers"].items():
        workflow.validate(identity)
        _require(
            Path(identity["path"]) == (root / "screen" / "raw" / run / "COMPLETE.json").resolve(),
            "Global raw cache binding names another acquisition marker",
        )
    return proof["caches"], workflow.identity(marker)


@app.command("cache-prepare")
def cache_prepare(
    *, root: Annotated[Path, typer.Option()], run: Annotated[str, typer.Option()], resume: bool = False
) -> None:
    """Materialize one acquisition's eligible raw evidence without transferring ownership."""
    inputs = workflow.frozen(root)
    owners = [row for row in inputs["runs"] if row["run"] == run]
    _require(len(owners) == 1, "Raw cache requires one frozen technical acquisition")
    scans = set()
    discoveries = []
    for fold, split in inputs["folds"].items():
        if run not in split["discovery"]:
            continue
        marker = root / "discovery" / fold / "COMPLETE.json"
        discovery = workflow.load(marker)
        _require(
            discovery["binding"]["preflight"] == workflow.identity(root / "preflight" / "COMPLETE.json"),
            "Raw cache eligibility belongs to another input freeze",
        )
        workflow.validate(discovery["outputs"]["observations"])
        frame = pd.read_parquet(
            discovery["outputs"]["observations"]["path"], columns=["run", "spec_idx"], filters=[("run", "==", run)]
        )
        _require(
            bool(frame["spec_idx"].eq(frame["spec_idx"].astype("int64")).all()),
            "Prediction native scan identity is not integral",
        )
        scans.update(map(int, frame["spec_idx"]))
        discoveries.append(workflow.identity(marker))
    binding = {
        "preflight": workflow.identity(root / "preflight" / "COMPLETE.json"),
        "run": run,
        "source": owners[0]["mzml"],
        "scan_digest": raw_cache._scan_digest(scans),
        "discoveries": discoveries,
        "producers": [workflow.identity(Path(path)) for path in raw_cache.scientific_producer_paths()],
    }
    stage = root / "screen" / "raw" / run
    if (stage / "COMPLETE.json").exists():
        completed = workflow.load(stage / "COMPLETE.json")
        _require(
            {key: value for key, value in completed["binding"].items() if key != "producers"}
            == {key: value for key, value in binding.items() if key != "producers"},
            "Completed raw cache belongs to different acquisition or discovery evidence",
        )
        global_bindings, _ = validated_cache_bindings(root, inputs)
        cached = completed["outputs"]["cache"]
        raw_cache.cache_metadata(Path(cached["path"]), cached, validated_binding=global_bindings[run])
        return
    start_workspace(stage, root, binding, resume=resume)
    workflow.validate(owners[0]["mzml"])
    metadata = raw_cache.build_cache(Path(owners[0]["mzml"]["path"]), scans, stage / "spectra.json")
    workflow.record(
        stage / "COMPLETE.json",
        {"binding": binding, "coverage": metadata, "outputs": {"cache": workflow.identity(stage / "spectra.json")}},
    )


@app.command("index-prepare")
def index_prepare(*, root: Annotated[Path, typer.Option()], shards: int = 64, resume: bool = False) -> None:
    """Partition frozen FASTA bytes without evaluating any scientific query."""
    inputs = workflow.frozen(root)
    stage = root / "screen" / "index" / "partitioning"
    binding = {
        "preflight": workflow.identity(root / "preflight" / "COMPLETE.json"),
        "reference": inputs["basis"],
        "shards": shards,
    }
    if workflow.complete(stage, binding):
        return
    start_workspace(stage, root, binding, resume=resume)
    workflow.validate(inputs["basis"])
    coverage = prepare_partitions(Path(inputs["basis"]["path"]), stage, shards)
    workflow.record(
        stage / "COMPLETE.json",
        {
            "binding": binding,
            "coverage": coverage,
            "outputs": {"partitioning": workflow.identity(stage / "PARTITIONS.json")},
        },
    )


def partition_inputs(root: Path, inputs: dict) -> tuple[Path, dict]:
    stage = root / "screen" / "index" / "partitioning"
    prepared = workflow.load(stage / "COMPLETE.json")
    _require(
        prepared["binding"]["preflight"] == workflow.identity(root / "preflight" / "COMPLETE.json")
        and prepared["binding"]["reference"] == inputs["basis"],
        "Reference partitions belong to another input freeze",
    )
    workflow.validate(prepared["outputs"]["partitioning"])
    path = Path(prepared["outputs"]["partitioning"]["path"])
    return path, workflow.load(path)


@app.command("index-build")
def index_build(
    root: Annotated[Path, typer.Option()],
    shard: Annotated[int, typer.Option()],
    native_digest: Annotated[Path, typer.Option()],
    *,
    resume: bool = False,
) -> None:
    """Build one full reference partition after scientific and resource validation."""
    inputs = workflow.frozen(root)
    proof = validate_screen_proof(root)
    partitioning, prepared = partition_inputs(root, inputs)
    _require(bool(0 <= shard < prepared["shards"]), "Invalid reference partition")
    scientific_settings = settings(inputs)
    binding = {
        "preflight": workflow.identity(root / "preflight" / "COMPLETE.json"),
        "validation": proof,
        "partitioning": workflow.identity(partitioning),
        "settings": asdict(scientific_settings),
        "shard": shard,
        "native_digest": workflow.identity(native_digest),
    }
    stage = root / "screen" / "index" / "partitions" / str(shard)
    if workflow.complete(stage, binding):
        return
    start_workspace(stage, root, binding, resume=resume)
    coverage = build_partition(
        partitioning, shard, stage / "reference.json", scientific_settings, native_digest=native_digest
    )
    workflow.validate(binding["native_digest"])
    workflow.record(
        stage / "COMPLETE.json",
        {"binding": binding, "coverage": coverage, "outputs": {"index": workflow.identity(stage / "reference.json")}},
    )


@app.command("index-merge")
def index_merge(root: Annotated[Path, typer.Option()]) -> None:
    """Prepare occurrence-only coverage; this is not a production screen-ready index."""
    inputs = workflow.frozen(root)
    proof = validate_screen_proof(root)
    partitioning, prepared = partition_inputs(root, inputs)
    index_root = root / "screen" / "index"
    scientific_settings = settings(inputs)
    binding = {
        "preflight": workflow.identity(root / "preflight" / "COMPLETE.json"),
        "validation": proof,
        "settings": asdict(scientific_settings),
        "reference": inputs["basis"],
        "partitioning": workflow.identity(partitioning),
    }
    for shard in range(prepared["shards"]):
        completed = workflow.load(index_root / "partitions" / str(shard) / "COMPLETE.json")
        _require(
            completed["binding"]["validation"] == proof and completed["binding"]["preflight"] == binding["preflight"],
            "Reference partition scientific proof or input freeze changed",
        )
    if workflow.complete(index_root, binding):
        return
    reference = merge_partitions(partitioning, index_root, scientific_settings)
    workflow.record(
        index_root / "COMPLETE.json", {"binding": binding, "outputs": {"index": workflow.identity(reference)}}
    )


def physical_index_state(path: Path) -> dict:
    """Capture shared-file invariants without assuming client-local device IDs agree."""
    state = path.stat()
    return {"inode": state.st_ino, "size": state.st_size, "mtime_ns": state.st_mtime_ns, "ctime_ns": state.st_ctime_ns}


def _validated_adopted_parts(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *,
    binding: dict,
    catalog_markers: dict,
    equivalence: dict,
    expected_definition: dict,
    native_definition: dict,
    partition_proof: dict,
    scientific_settings: dict,
    source_index_root: Annotated[Path, typer.Option()],
    source_partitioning: dict,
    verified_parts: dict,
) -> tuple:
    parts, fasta_parts = [], []
    for shard, physical_proof in enumerate(partition_proof["partitions"]):
        _require(
            physical_proof["shard"] == shard
            and physical_proof["ordered_sha256"] == equivalence["partitions"][shard]["ordered_sha256"],
            "Shared reference ordinal ownership changed",
        )
        fasta_identity = physical_proof["files"][1]
        _require(
            Path(fasta_identity["path"]) == Path(source_partitioning["parts"][shard]["path"]).resolve(),
            "Shared physical partition differs from the ordered equivalence proof",
        )
        workflow.validate(fasta_identity)
        marker = source_index_root / f"{shard:03d}.json"
        completed = workflow.load(marker)
        _require(
            completed["complete"] and completed["reference_definition"] == expected_definition,
            "Shared index numerical chemistry or completion differs",
        )
        path = source_index_root / f"{shard:03d}.index.json"
        before = physical_index_state(path)
        if verified_parts is None:
            identity = workflow.identity(path)
        else:
            verified_part = verified_parts[shard]
            identity = verified_part["index"]
            _require(
                verified_part["shard"] == shard
                and Path(identity["path"]) == path.resolve()
                and (verified_part["physical_state"] == before)
                and (verified_part["completion"] == workflow.identity(marker))
                and identity.get("sha256"),
                "Globally hashed reference index identity changed",
            )
        _require(
            before == physical_index_state(path),
            "Shared physical index changed during complete SHA256 verification",
        )
        metadata = reference_index_metadata(path)
        _require(
            metadata == completed["coverage"]
            and metadata["status"] == "complete"
            and (metadata["settings"] == scientific_settings)
            and (metadata["proteins"] == physical_proof["records"])
            and (metadata["inputs"] == [{key: fasta_identity[key] for key in ("path", "size", "sha256")}])
            and (before == physical_index_state(path)),
            "Shared reference index metadata, input or physical coverage differs",
        )
        _require(
            metadata.get("native_digest") == native_definition,
            "Reference partition native digestion differs from the current scientific proof",
        )
        catalog = validate_catalog(path, catalog_markers[shard])
        _require(
            catalog["catalog_completion"] == binding["catalogs"][shard],
            "Covering catalog completion marker changed during adoption",
        )
        parts.append(
            {
                "shard": shard,
                "index": identity,
                "metadata": metadata,
                "completion": workflow.identity(marker),
                "physical_state": before,
                **catalog,
            }
        )
        fasta_parts.append({"shard": shard, "records": metadata["proteins"], "fasta": fasta_identity})
    return parts, fasta_parts


def _adopted_definitions(*, scientific_settings: dict) -> tuple:
    definitions = current_scientific_definitions()
    expected_definition = reference_index_scientific_definitions(definitions)
    expected_definition["settings"] = scientific_settings
    return definitions, expected_definition


def _adoption_scientific_bindings(*, inputs: dict, root: Path) -> tuple:
    proof = validate_screen_proof(root)
    validation = workflow.load(Path(proof["path"]))
    native_definition = workflow.load(Path(validation["native_digest"]["path"]))
    scientific_settings = asdict(settings(inputs))
    return proof, native_definition, scientific_settings


@app.command("index-adopt")
def index_adopt(
    root: Annotated[Path, typer.Option()],
    source_root: Annotated[Path, typer.Option()],
    source_index_root: Annotated[Path, typer.Option()],
    catalog_root: Annotated[Path, typer.Option()],
    verified_reference: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Reuse complete read-only UHGP shards only after ordered physical equivalence."""
    inputs = workflow.frozen(root)
    proof, native_definition, scientific_settings = _adoption_scientific_bindings(inputs=inputs, root=root)
    preflight = workflow.identity(root / "preflight" / "COMPLETE.json")
    equivalence_path = root / "provenance" / "REFERENCE_EQUIVALENCE.json"
    partitions_proof_path = root / "provenance" / "REFERENCE_PARTITION_EQUIVALENCE.json"
    equivalence = workflow.load(equivalence_path)
    partition_proof = workflow.load(partitions_proof_path)
    _require(
        equivalence["status"] == "complete"
        and equivalence["passed"] is True
        and (partition_proof["status"] == "complete")
        and (partition_proof["passed"] is True)
        and (equivalence["inputs"][0] == inputs["basis"]),
        "Reference equivalence is incomplete or belongs to another frozen baseline",
    )
    for item in equivalence["inputs"] + [equivalence["producer"]] + partition_proof["inputs"]:
        workflow.validate(item)
    _require(
        workflow.identity(equivalence_path) in partition_proof["inputs"],
        "Physical partition proof does not bind ordered original reference equivalence",
    )
    source_manifest = source_root / "spectra" / "PARTITION.json"
    source_partitioning = workflow.load(source_manifest)
    _require(
        source_partitioning["complete"]
        and source_partitioning["settings"] == scientific_settings
        and (workflow.identity(source_manifest) in partition_proof["inputs"]),
        "Shared reference settings or physical partition source differs",
    )
    shards = source_partitioning["shards"]
    _require(
        len(partition_proof["partitions"]) == shards and len(equivalence["partitions"]) == shards,
        "Shared reference partition coverage differs",
    )
    stage = root / "screen" / "index"
    binding = {
        "preflight": preflight,
        "validation": proof,
        "settings": scientific_settings,
        "reference": inputs["basis"],
        "source_partitioning": workflow.identity(source_manifest),
        "source_index_root": str(source_index_root.resolve()),
        "reference_equivalence": workflow.identity(equivalence_path),
        "physical_partition_equivalence": workflow.identity(partitions_proof_path),
    }
    verified_parts = None
    if verified_reference is not None:
        verification = workflow.load(verified_reference)
        _require(
            verification["status"] == "complete"
            and verification["reference_equivalence"] == binding["reference_equivalence"]
            and (verification["physical_partition_equivalence"] == binding["physical_partition_equivalence"]),
            "Global physical index verification is incomplete or belongs to another baseline",
        )
        workflow.validate(verification["reference"])
        verified_metadata = workflow.load(Path(verification["reference"]["path"]))
        _require(
            verified_metadata["settings"] == scientific_settings and len(verified_metadata["partitions"]) == shards,
            "Globally verified reference settings or partition count differs",
        )
        verified_parts = verified_metadata["partitions"]
        binding["physical_index_validation"] = workflow.identity(verified_reference)
    catalog_markers = [catalog_root / f"{shard:03d}.json" for shard in range(shards)]
    binding["catalogs"] = [workflow.identity(marker) for marker in catalog_markers]
    if workflow.complete(stage, binding):
        return
    if (stage / "reference.json").exists() or (stage / "shared_partitions.json").exists():
        raise FileExistsError("Refuse to overwrite a previously published shared index descriptor")
    _definitions, expected_definition = _adopted_definitions(scientific_settings=scientific_settings)
    parts, fasta_parts = _validated_adopted_parts(
        binding=binding,
        catalog_markers=catalog_markers,
        equivalence=equivalence,
        expected_definition=expected_definition,
        native_definition=native_definition,
        partition_proof=partition_proof,
        scientific_settings=scientific_settings,
        source_index_root=source_index_root,
        source_partitioning=source_partitioning,
        verified_parts=verified_parts,
    )
    partitioning = {
        "status": "complete",
        "input": inputs["basis"],
        "shards": shards,
        "records": equivalence["records"],
        "partitions": fasta_parts,
        "partition_rule": "zero-based original FASTA record ordinal modulo shards",
        "equivalence": binding["physical_partition_equivalence"],
    }
    partitioning_path = stage / "shared_partitions.json"
    workflow.record(partitioning_path, partitioning)
    descriptor = {
        "status": "complete",
        "inputs": [inputs["basis"]],
        "settings": scientific_settings,
        "partitions": parts,
        "partitioning": workflow.identity(partitioning_path),
        "producer": workflow.identity(Path(__file__)),
        "reference_equivalence": binding["reference_equivalence"],
        "physical_partition_equivalence": binding["physical_partition_equivalence"],
        "declared_alphabet": parts[0]["metadata"]["declared_alphabet"],
        "native_digest": parts[0]["metadata"]["native_digest"],
        "unsupported_reference_residues": sorted(
            {residue for part in parts for residue in part["metadata"]["unsupported_reference_residues"]}
        ),
    }
    if verified_reference is not None:
        descriptor["physical_index_validation"] = binding["physical_index_validation"]
    for field in ("proteins", "occurrences", "nonstandard_proteins", "excluded_nonstandard_intervals"):
        descriptor[field] = sum(part["metadata"][field] for part in parts)
    _require(
        descriptor["proteins"] == equivalence["records"], "Adopted index does not cover the entire frozen baseline"
    )
    for part in parts:
        _require(
            physical_index_state(Path(part["index"]["path"])) == part["physical_state"],
            "Adopted reference index changed before publication",
        )
        _require(
            physical_index_state(Path(part["catalog"]["path"])) == part["catalog_state"],
            "Adopted covering catalog changed before publication",
        )
        workflow.validate(part["catalog_completion"])
    _require(validate_screen_proof(root) == proof, "Scientific validation changed during shared index adoption")
    workflow.record(stage / "reference.json", descriptor)
    workflow.record(
        stage / "COMPLETE.json", {"binding": binding, "outputs": {"index": workflow.identity(stage / "reference.json")}}
    )


def source_observation(row: dict, raw: dict, alphabet: Alphabet) -> ScreenObservation:
    # Numeric modification IDs changed since inference; the saved token names bind chemistry.
    tokens = re.findall(r"\[[^\]]+\]|.", row["modified_sequence"])
    try:
        current_ids = [alphabet.tok_to_idx[token] for token in tokens]
    except KeyError as error:
        raise ValueError(f"Prediction contains a token absent from the current package vocabulary: {error}") from error
    sequence, mods, sites = alphabet.tokens_to_mod_annotations(current_ids)
    roundtrip = "".join(alphabet.apply_modifications(sequence, mods, sites))
    _require(
        roundtrip == row["modified_sequence"] and sequence == row["sequence"],
        "Historical prediction token vocabulary or modified form disagrees with current package",
    )
    _require(
        row["spec_idx"] == raw["scan"] and row["charge"] == raw["charge"],
        "Prediction and physical spectrum identity/charge disagree",
    )
    _require(
        np.float32(row["precursor_mz"]) == np.float32(raw["precursor_mz"]),
        "Prediction and physical spectrum precursor disagree beyond serialization rounding",
    )
    return ScreenObservation(
        row["observation_id"],
        row["fold"],
        row["run"],
        raw["scan"],
        sequence,
        mods,
        sites,
        raw["precursor_mz"],
        raw["charge"],
        raw["peak_mz"],
        raw["peak_intensity"],
    )


def shared_observations(frames: list[pd.DataFrame], run: str) -> pd.DataFrame:
    """Require identical prediction and acquisition evidence before cross-fold reuse."""
    columns = [
        "prediction_row",
        "run",
        "candidate_id",
        "spec_idx",
        "sequence",
        "modified_sequence",
        "precursor_mz",
        "charge",
        "mzml_path",
    ]
    _require(len(frames) == 2, "A technical acquisition must have exactly two discovery owners")
    ordered = []
    for frame in frames:
        _require(
            frame["run"].eq(run).all() and (not frame["prediction_row"].duplicated().any()),
            "Foreign or duplicate physical prediction ownership",
        )
        _require(
            not frame["observation_id"].duplicated().any()
            and (frame.empty or len(frame["fold"].dropna().unique()) == 1),
            "Invalid discovery fold ownership",
        )
        expected = frame["fold"] + ":" + frame["run"] + ":" + frame["prediction_row"].astype(str)
        _require(
            bool(frame["observation_id"].eq(expected).all()),
            "Discovery observation identity differs from physical prediction",
        )
        ordered.append(frame.sort_values("prediction_row").reset_index(drop=True))
    _require(
        ordered[0].empty or ordered[1].empty or ordered[0]["fold"].iloc[0] != ordered[1]["fold"].iloc[0],
        "Repeated discovery fold owner",
    )
    _require(
        bool(ordered[0][columns].equals(ordered[1][columns])),
        "Cross-fold physical observation or scientific input differs",
    )
    return ordered[0]


OWNER_INPUT_SCHEMA = pa.schema(
    [
        ("owner", pa.int64()),
        ("mass", pa.float64()),
        ("run", pa.string()),
        ("prediction_row", pa.int64()),
        ("candidate_id", pa.string()),
        ("observation", pa.string()),
        ("fold_owners", pa.string()),
        ("peak_mz", pa.binary()),
        ("peak_intensity", pa.binary()),
    ]
)
OWNER_SCHEMA = pa.schema([*OWNER_INPUT_SCHEMA, ("rank", pa.int64()), ("block", pa.int64())])


def assign_owner_blocks(owners: pa.Table, block_size: int) -> pa.Table:
    """Return all owners ranked by native mass and physical acquisition identity.

    Parameters
    ----------
    owners : pyarrow.Table
        Owner records with mass, run and prediction-row columns.
    block_size : int
        Maximum physical owners in a screening block.

    Returns
    -------
    pyarrow.Table
        Globally sorted owners with dense rank and block columns.
    """
    _require(block_size > 0, "Owner block size must be positive")
    order = pc.sort_indices(
        owners,
        sort_keys=[("mass", "ascending"), ("run", "ascending"), ("prediction_row", "ascending")],
        null_placement="at_start",
    )
    ranked = owners.take(order)
    ranks = np.arange(len(ranked), dtype=np.int64)
    return ranked.append_column("rank", pa.array(ranks)).append_column("block", pa.array(ranks // block_size))


def _publish_owner_blocks(source: Path, destination: Path, block_size: int) -> int:
    with TemporaryDirectory(prefix="reinjection-owner-sort-") as temporary:
        ordered = relations.external_sort(
            source, Path(temporary) / "ordered.parquet", ["mass", "run", "prediction_row"], memory_bytes=256 * 1024**2
        )
        offset = 0
        with pq.ParquetWriter(destination, OWNER_SCHEMA, compression="zstd") as writer:
            for batch in relations.scan_batches(ordered, batch_size=block_size):
                rank = np.arange(offset, offset + len(batch), dtype=np.int64)
                table = pa.Table.from_batches([batch]).append_column("rank", pa.array(rank))
                table = table.append_column("block", pa.array(rank // block_size))
                writer.write_table(table, row_group_size=block_size)
                offset += len(batch)
    return offset


def _discovery_owner_inputs(*, inputs: dict, preflight: dict, root: Path) -> tuple:
    discoveries, frames, raw_markers = {}, {}, {}
    columns = [
        "observation_id",
        "fold",
        "run",
        "prediction_row",
        "candidate_id",
        "spec_idx",
        "sequence",
        "modified_sequence",
        "precursor_mz",
        "charge",
        "mzml_path",
    ]
    for fold, split in sorted(inputs["folds"].items()):
        marker = root / "discovery" / fold / "COMPLETE.json"
        completed = workflow.load(marker)
        _require(
            completed["binding"]["preflight"] == preflight
            and set(completed["discovery_runs"]) == set(split["discovery"]),
            "Discovery provenance or held-out exclusion changed",
        )
        workflow.validate(completed["outputs"]["observations"])
        path = Path(completed["outputs"]["observations"]["path"])
        count = 0
        for batch in relations.scan_batches(path, columns=["fold", "run"]):
            _require(
                all(value == fold for value in batch.column("fold").to_pylist())
                and set(batch.column("run").to_pylist()).issubset(split["discovery"]),
                "Foreign or held-out discovery observation",
            )
            count += len(batch)
        frames[fold] = {"path": path, "columns": columns, "rows": count}
        discoveries[fold] = workflow.identity(marker)
    for owner in inputs["runs"]:
        raw_markers[owner["run"]] = workflow.identity(root / "screen" / "raw" / owner["run"] / "COMPLETE.json")
    return discoveries, frames, raw_markers


def _physical_owner_rows(inputs: dict, frames: dict, provenance: tuple[dict, dict, dict]) -> Iterator[dict]:
    raw_markers, preflight, global_bindings = provenance
    alphabet = Alphabet()
    owner_index = 0
    for owner in inputs["runs"]:
        run = owner["run"]
        run_frames = [
            pd.read_parquet(frames[fold]["path"], columns=frames[fold]["columns"], filters=[("run", "==", run)])
            for fold, split in sorted(inputs["folds"].items())
            if run in split["discovery"]
        ]
        observations = shared_observations(run_frames, run)
        _require(
            bool(observations["mzml_path"].eq(owner["mzml"]["path"]).all()),
            "Discovery raw acquisition differs from frozen owner",
        )
        _require(
            bool(observations["spec_idx"].eq(observations["spec_idx"].astype("int64")).all()),
            "Prediction native scan identity is not integral",
        )
        cached = workflow.load(Path(raw_markers[run]["path"]))
        cache_identity = cached["outputs"]["cache"]
        _require(
            cached["binding"]["preflight"] == preflight and cached["binding"]["run"] == run,
            "Raw cache belongs to another acquisition or input freeze",
        )
        metadata = raw_cache.cache_metadata(
            Path(cache_identity["path"]), cache_identity, validated_binding=global_bindings[run]
        )
        _require(
            metadata == cached["coverage"] and metadata["source"] == owner["mzml"],
            "Raw cache physical acquisition or coverage changed",
        )
        by_scan = {int(scan): group.to_dict("records") for scan, group in observations.groupby("spec_idx")}
        fold_owners = {
            int(row): group[["fold", "observation_id"]].to_dict("records")
            for row, group in pd.concat(run_frames).groupby("prediction_row")
        }
        seen = set()
        for raw in raw_cache.read_cached(
            Path(cache_identity["path"]),
            set(by_scan),
            expected=cache_identity,
            validated_binding=global_bindings[run],
        ):
            for row in by_scan[raw["scan"]]:
                observation = source_observation(row, raw, alphabet)
                values = {
                    key: value for key, value in vars(observation).items() if key not in ("peak_mz", "peak_intensity")
                }
                mass = (observation.precursor_mz - MASS_PROTON) * observation.charge
                yield {
                    "owner": owner_index,
                    "mass": mass,
                    "run": run,
                    "prediction_row": int(row["prediction_row"]),
                    "candidate_id": row["candidate_id"],
                    "observation": json.dumps(values),
                    "fold_owners": json.dumps(fold_owners[int(row["prediction_row"])]),
                    "peak_mz": np.asarray(observation.peak_mz, dtype="<f8").tobytes(),
                    "peak_intensity": np.asarray(observation.peak_intensity, dtype="<f8").tobytes(),
                }
                owner_index += 1
                seen.add(row["prediction_row"])
        _require(seen == set(observations["prediction_row"]), "Physical raw observation coverage is not exact")
        raw_cache.validate_cache_unchanged(Path(cache_identity["path"]))


@app.command("owners-prepare")
def owners_prepare(*, root: Annotated[Path, typer.Option()], block_size: int = 2048, resume: bool = False) -> None:
    """Materialize native evidence once, with globally mass-contiguous physical ownership."""
    _require(not block_size < 1, "Owner block size must be positive")
    inputs = workflow.frozen(root)
    preflight = workflow.identity(root / "preflight" / "COMPLETE.json")
    global_bindings, global_identity = validated_cache_bindings(root, inputs)
    discoveries, frames, raw_markers = _discovery_owner_inputs(inputs=inputs, preflight=preflight, root=root)
    binding = {
        "preflight": preflight,
        "discoveries": discoveries,
        "raw_caches": raw_markers,
        "global_raw_cache_validation": global_identity,
        "block_size": block_size,
        "file_relations": workflow.identity(Path(relations.__file__)),
        "producer": workflow.identity(Path(__file__)),
    }
    stage = root / "screen" / "owners"
    if workflow.complete(stage, binding):
        return
    start_workspace(stage, root, binding, resume=resume)
    path = stage / "owners.parquet"
    with TemporaryDirectory(prefix="reinjection-owners-") as temporary:
        staged = Path(temporary) / "owners.parquet"
        count = relations.write_rows(
            staged,
            OWNER_INPUT_SCHEMA,
            _physical_owner_rows(inputs, frames, (raw_markers, preflight, global_bindings)),
            batch_size=512,
        )
        _require(_publish_owner_blocks(staged, path, block_size) == count, "Owner sorting lost physical records")
    projections = sum(frame["rows"] for frame in frames.values())
    _require(projections == 2 * count, "Physical owners do not have exactly two fold projections")
    coverage = {
        "binding": binding,
        "owners": count,
        "fold_projections": projections,
        "blocks": (count + block_size - 1) // block_size,
        "ordering": "native neutral precursor mass, run, prediction_row; no scientific filtering",
        "format": "native_screen_owners/parquet/v1",
    }
    for item in [*discoveries.values(), *raw_markers.values(), global_identity, binding["producer"]]:
        workflow.validate(item)
    _require(
        validated_cache_bindings(root, inputs)[1] == global_identity,
        "Native source validation changed during owner preparation",
    )
    before = physical_index_state(path)
    output = workflow.identity(path)
    _require(physical_index_state(path) == before, "Owner cohort changed during publication hashing")
    workflow.record(
        stage / "COMPLETE.json",
        {"binding": binding, "coverage": coverage, "physical_state": before, "outputs": {"owners": output}},
    )


def prepared_owners(root: Path, inputs: dict) -> tuple[dict, dict]:
    """Validate immutable materialized ownership without rereading all acquisition bytes."""
    marker = root / "screen" / "owners" / "COMPLETE.json"
    identity = workflow.identity(marker)
    prepared = workflow.load(marker)
    binding = prepared["binding"]
    _require(
        binding["preflight"] == workflow.identity(root / "preflight" / "COMPLETE.json"),
        "Owner cohort belongs to another input freeze",
    )
    workflow.validate(binding["producer"])
    workflow.validate(binding["file_relations"])
    for item in [*binding["discoveries"].values(), *binding["raw_caches"].values()]:
        workflow.validate(item)
    global_bindings, global_identity = validated_cache_bindings(root, inputs)
    _require(global_identity == binding["global_raw_cache_validation"], "Owner cohort native source validation changed")
    for owner in inputs["runs"]:
        run = owner["run"]
        cached = workflow.load(Path(binding["raw_caches"][run]["path"]))
        cache_identity = cached["outputs"]["cache"]
        metadata = raw_cache.cache_metadata(
            Path(cache_identity["path"]), cache_identity, validated_binding=global_bindings[run]
        )
        _require(
            metadata == cached["coverage"] and metadata["source"] == owner["mzml"],
            "Prepared owner raw cache or acquisition changed",
        )
    output = prepared["outputs"]["owners"]
    path = Path(output["path"])
    _require(
        output.get("sha256")
        and physical_index_state(path) == prepared["physical_state"]
        and (output["size"] == prepared["physical_state"]["size"])
        and (output["mtime_ns"] == prepared["physical_state"]["mtime_ns"]),
        "Prepared owner cohort physical identity changed",
    )
    with pq.ParquetFile(path) as reader:
        _require(
            reader.schema_arrow == OWNER_SCHEMA
            and reader.metadata.num_rows == prepared["coverage"]["owners"]
            and reader.num_row_groups == prepared["coverage"]["blocks"]
            and prepared["coverage"]["binding"] == binding
            and prepared["coverage"]["format"] == "native_screen_owners/parquet/v1",
            "Prepared owner cohort completion changed",
        )
    _require(
        physical_index_state(path) == prepared["physical_state"],
        "Prepared owner cohort changed while reading completion",
    )
    return prepared, identity


@app.command("screen-block")
def screen_block(
    *, root: Annotated[Path, typer.Option()], block: Annotated[int, typer.Option()], resume: bool = False
) -> None:
    """Screen one disjoint global mass block through union-window reference streaming."""
    inputs = workflow.frozen(root)
    scientific_settings = settings(inputs)
    proof = validate_screen_proof(root)
    prepared, prepared_identity = prepared_owners(root, inputs)
    _require(bool(0 <= block < prepared["coverage"]["blocks"]), "Invalid global owner block")
    preflight = workflow.identity(root / "preflight" / "COMPLETE.json")
    index_marker = root / "screen" / "index" / "COMPLETE.json"
    indexed = workflow.load(index_marker)
    _require(
        indexed["binding"]["preflight"] == preflight and indexed["binding"]["validation"] == proof,
        "Index settings or scientific validation changed",
    )
    workflow.validate(indexed["outputs"]["index"])
    reference_path = Path(indexed["outputs"]["index"]["path"])
    reference = workflow.load(reference_path)
    _require(
        reference.get("partitions")
        and (
            not any(
                not {"catalog", "catalog_completion", "catalog_state"}.issubset(part)
                for part in reference["partitions"]
            )
        ),
        "Production screening requires a covering catalog for every reference partition",
    )
    binding = {
        "preflight": preflight,
        "owners": prepared_identity,
        "block": block,
        "index": workflow.identity(index_marker),
        "validation": proof,
        "settings": asdict(scientific_settings),
        "producer": workflow.identity(Path(__file__)),
    }
    stage = root / "screen" / "blocks" / f"{block:06d}"
    if workflow.complete(stage, binding):
        return
    start_workspace(stage, root, binding, resume=resume)
    path = Path(prepared["outputs"]["owners"]["path"])
    observations, provenance = [], []
    with pq.ParquetFile(path) as reader:
        rows = reader.read_row_group(block).to_pylist()
    _require(rows and all(row["block"] == block for row in rows), "Physical screening block ownership differs")
    for row in rows:
        values = json.loads(row["observation"])
        observations.append(
            ScreenObservation(
                **values,
                peak_mz=np.frombuffer(row["peak_mz"], dtype="<f8"),
                peak_intensity=np.frombuffer(row["peak_intensity"], dtype="<f8"),
            )
        )
        provenance.append(
            {
                "prediction_row": row["prediction_row"],
                "candidate_id": row["candidate_id"],
                "fold_owners": json.loads(row["fold_owners"]),
            }
        )
    results, counters = screen_complete_cohort(observations, reference_path)
    _require(len(results) == len(observations), "Cohort screening changed physical owner coverage")
    for observation, result, owner in zip(observations, results, provenance, strict=True):
        _require(
            not any(result[key] != getattr(observation, key) for key in ("observation_id", "fold", "run", "scan")),
            "Cohort screening changed observation ownership",
        )
        result.update(owner)
    finalize_reference(reference_path)
    _require(prepared_owners(root, inputs)[1] == prepared_identity, "Owner cohort changed during screening")
    _require(validate_screen_proof(root) == proof, "Scientific validation changed during screening")
    workflow.validate(binding["producer"])
    table = pd.DataFrame(results)
    table.to_parquet(stage / "observations.parquet", index=False)
    payload = {
        "binding": binding,
        "outputs": {"observations": workflow.identity(stage / "observations.parquet")},
        "observations": len(table),
        "states": table["status"].value_counts().to_dict(),
        "resources": counters,
    }
    if not table["status"].isin(["complete_hit", "complete_no_hit", "invalid"]).all():
        workflow.record(stage / "PARTIAL.json", payload)
        raise ValueError("Resource-incomplete observations remain; no complete screen published")
    workflow.record(stage / "COMPLETE.json", payload)


def project_shared_results(observations: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Attach a reusable result only to its exact discovery observation and candidate."""
    keys = ["run", "prediction_row", "candidate_id"]
    _require(
        not results.duplicated(keys).any() and (not observations.duplicated(keys).any()),
        "Duplicate physical observation coverage",
    )
    projected = observations[[*keys, "observation_id", "fold", "spec_idx"]].merge(
        results.drop(columns=["observation_id", "fold"]), on=keys, how="outer", validate="one_to_one", indicator=True
    )
    _require(
        projected["_merge"].eq("both").all() and projected["spec_idx"].eq(projected["scan"]).all(),
        "Shared screening omitted or changed an observation owner",
    )
    return projected.drop(columns=["_merge", "spec_idx"])


@app.command("merge-shared")
def merge_shared(root: Annotated[Path, typer.Option()], fold: Annotated[str, typer.Option()]) -> None:
    """Project globally screened physical owners only to their exact discovery folds."""
    inputs = workflow.frozen(root)
    proof = validate_screen_proof(root)
    discovery_marker = root / "discovery" / fold / "COMPLETE.json"
    discovery_identity = workflow.identity(discovery_marker)
    discovery = workflow.load(discovery_marker)
    preflight = workflow.identity(root / "preflight" / "COMPLETE.json")
    expected_runs = set(inputs["folds"][fold]["discovery"])
    _require(
        discovery["binding"]["preflight"] == preflight and set(discovery["discovery_runs"]) == expected_runs,
        "Discovery provenance or held-out exclusion changed",
    )
    workflow.validate(discovery["outputs"]["observations"])
    observations = pd.read_parquet(
        discovery["outputs"]["observations"]["path"],
        columns=["observation_id", "fold", "run", "prediction_row", "candidate_id", "spec_idx", "normalized_sequence"],
    )
    _require(
        observations["fold"].eq(fold).all() and set(observations["run"]).issubset(expected_runs),
        "Foreign or held-out observation in discovery fold",
    )
    prepared, prepared_identity = prepared_owners(root, inputs)
    _require(
        prepared["binding"]["discoveries"].get(fold) == discovery_identity,
        "Prepared cohort belongs to another discovery selection",
    )
    index_marker = root / "screen" / "index" / "COMPLETE.json"
    index_identity = workflow.identity(index_marker)
    parts, partitions = [], []
    covered = 0
    for block in range(prepared["coverage"]["blocks"]):
        marker = root / "screen" / "blocks" / f"{block:06d}" / "COMPLETE.json"
        completed = workflow.load(marker)
        binding = completed["binding"]
        _require(
            binding["preflight"] == preflight
            and binding["validation"] == proof
            and (binding["owners"] == prepared_identity)
            and (binding["block"] == block)
            and (binding["settings"] == asdict(settings(inputs)))
            and (binding["index"] == index_identity),
            "Global block provenance or coverage changed",
        )
        workflow.validate(binding["producer"])
        workflow.validate(completed["outputs"]["observations"])
        part = pd.read_parquet(completed["outputs"]["observations"]["path"])
        expected_count = min(
            prepared["binding"]["block_size"],
            prepared["coverage"]["owners"] - block * prepared["binding"]["block_size"],
        )
        _require(
            len(part) == expected_count and part["status"].isin(["complete_hit", "complete_no_hit", "invalid"]).all(),
            "Global owner block is incomplete",
        )
        covered += len(part)
        part = part.loc[part["run"].isin(expected_runs)]
        for row in part[["run", "prediction_row", "fold_owners"]].to_dict("records"):
            own = [owner for owner in row["fold_owners"] if owner["fold"] == fold]
            _require(
                len(own) == 1 and own[0]["observation_id"] == f"{fold}:{row['run']}:{row['prediction_row']}",
                "Global owner block has foreign fold provenance",
            )
        parts.append(part.drop(columns=["fold_owners"]))
        partitions.append(workflow.identity(marker))
    _require(covered == prepared["coverage"]["owners"], "Global physical owner coverage differs")
    table = project_shared_results(observations, pd.concat(parts, ignore_index=True))
    workflow.retain_candidates(observations, table)
    _require(
        bool(table["status"].isin(["complete_hit", "complete_no_hit", "invalid"]).all()),
        "Incomplete scientific coverage",
    )
    stage = root / "screen" / fold
    binding = {"preflight": preflight, "discovery": discovery_identity, "validation": proof, "partitions": partitions}
    if workflow.complete(stage, binding):
        return
    stage.mkdir(parents=True, exist_ok=True)
    if (stage / "observations.parquet").exists():
        raise FileExistsError("Refuse to overwrite an unpublished fold projection")
    table.to_parquet(stage / "observations.parquet", index=False)
    _require(
        prepared_owners(root, inputs)[1] == prepared_identity and validate_screen_proof(root) == proof,
        "Prepared owner or scientific validation changed before fold publication",
    )
    workflow.validate(index_identity)
    for item in partitions:
        workflow.validate(item)
    workflow.record(
        stage / "COMPLETE.json",
        {
            "binding": binding,
            "preflight": preflight,
            "discovery": discovery_identity,
            "reference": inputs["basis"],
            "validation": proof,
            "partitions": partitions,
            "settings": asdict(settings(inputs)),
            "states": table["status"].value_counts().to_dict(),
            "outputs": {"observations": workflow.identity(stage / "observations.parquet")},
        },
    )


if __name__ == "__main__":
    app()
