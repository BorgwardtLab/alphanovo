"""Convert a reproducible MetaPTCM sample to InstaNovo's Parquet contract."""

import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import typer
import yaml
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.modification import MOD_DF
from alphanovo.constants import AMINO_ACIDS, METAPTCM_MODIFICATIONS, MODIFICATION_ALIASES
from experiments.instanovo_metaptcm.conversion_recovery import (
    RECEIPT_VERSION,
    ConversionInterrupted,
    SourceHashTask,
    check_stop,
    content_sha256,
    conversion_signals,
    execute_tasks,
    hash_source,
    read_receipt,
    source_stat,
    write_receipt,
)
from experiments.instanovo_metaptcm.recovery_io import (
    atomic_replace_file,
    atomic_write_json,
    exclusive_lock,
    file_sha256,
)
from loguru import logger
from pyarrow import ipc

app = typer.Typer()
PREPROCESSING_ID = "linear_max_normalized_v1"
SOURCE_COLUMNS = (
    "sequence",
    "mods",
    "mod_sites",
    "charge",
    "precursor_mz",
    "precursor_mz_observed",
    "mzs",
    "intensities",
    "spec_idx",
    "metadata_project_name",
    "metadata_raw_name",
)


def build_vocabulary() -> dict[str, Any]:
    """Resolve every known MetaPTCM label against AlphaBase's mass table.

    Returns
    -------
    dict
        Amino acid masses, original modification labels, token definitions,
        and the complete InstaNovo residue mass mapping.
    """
    mod_df = MOD_DF.set_index("mod_name", drop=False)
    amino_acids = {aa: float(AA_ASCII_MASS[ord(aa)]) for aa in AMINO_ACIDS}
    labels = {}
    residues = dict(amino_acids)
    tokens = {}
    for index, name in enumerate(sorted(METAPTCM_MODIFICATIONS)):
        entry = mod_df.loc[MODIFICATION_ALIASES.get(name, name)]
        label = {
            "id": f"{index:03d}",
            "delta_mass": float(entry["mass"]),
            "unimod_id": int(entry["unimod_id"]),
            "location": name.split("@", 1)[1],
        }
        labels[name] = label
        location = label["location"]
        base = location.split("^", 1)[0]
        bases = (
            list(amino_acids) if location == "Any_C-term" else [base if base in amino_acids else ""]
        )
        for aa in bases:
            token = f"{aa}[MP:{label['id']}]"
            mass = amino_acids.get(aa, 0.0) + label["delta_mass"]
            residues[token] = mass
            tokens[token] = {"amino_acid": aa, "labels": [name], "mass": mass}
    return {"amino_acids": amino_acids, "labels": labels, "residues": residues, "tokens": tokens}


def encode_sequence(
    sequence: str, mods: str, mod_sites: str, vocabulary: dict[str, Any]
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Preserve residue and terminal modifications as explicit mass-bearing tokens.

    Parameters
    ----------
    sequence
        Unmodified amino acid sequence.
    mods
        Semicolon-separated AlphaBase modification labels.
    mod_sites
        Matching sites: zero for N-term, negative for C-term, one-based residues.
    vocabulary
        Mass vocabulary returned by ``build_vocabulary``.

    Returns
    -------
    str
        InstaNovo sequence with stable compact modification identifiers.
    dict
        Token definitions, including combined labels at the same residue.
    """
    amino_acids = vocabulary["amino_acids"]
    if not sequence or set(sequence) - amino_acids.keys():
        raise ValueError(f"Unsupported amino acids in {sequence!r}.")
    names = mods.split(";") if mods else []
    sites = [int(value) for value in mod_sites.split(";")] if mod_sites else []
    if len(names) != len(sites):
        raise ValueError("Modification names and sites have different lengths.")
    grouped: dict[int, list[str]] = {}
    for name, site in zip(names, sites, strict=True):
        label = vocabulary["labels"][name]
        location = label["location"]
        if location in {"Any_N-term", "Protein_N-term"}:
            if site != 0:
                raise ValueError(f"N-terminal label {name!r} occurs at site {site}.")
        elif location == "Any_C-term":
            if site >= 0:
                raise ValueError(f"C-terminal label {name!r} occurs at site {site}.")
            site = len(sequence)
        else:
            base = location.split("^", 1)[0]
            if not 1 <= site <= len(sequence) or sequence[site - 1] != base:
                raise ValueError(
                    f"Label {name!r} does not match residue at site {site} in {sequence!r}."
                )
            # AlphaNovo and AlphaBase place residue labels at the recorded site;
            # terminal specificity is audited without relocating that annotation.
        grouped.setdefault(site, []).append(name)
    output = []
    tokens = {}
    for site in range(len(sequence) + 1):
        aa = "" if site == 0 else sequence[site - 1]
        modifications = sorted(grouped.get(site, []))
        if not modifications:
            if aa:
                output.append(aa)
            continue
        ids = "+".join(vocabulary["labels"][name]["id"] for name in modifications)
        token = f"{aa}[MP:{ids}]"
        mass = amino_acids.get(aa, 0.0) + sum(
            vocabulary["labels"][name]["delta_mass"] for name in modifications
        )
        tokens[token] = {"amino_acid": aa, "labels": modifications, "mass": mass}
        output.append(token)
    return "".join(output), tokens


def _terminal_specificity_mismatches(
    sequence: str, mods: str, mod_sites: str, vocabulary: dict[str, Any]
) -> list[str]:
    names = mods.split(";") if mods else []
    sites = [int(value) for value in mod_sites.split(";")] if mod_sites else []
    mismatches = []
    for name, site in zip(names, sites, strict=True):
        location = vocabulary["labels"][name]["location"]
        if ("^Any_N-term" in location and site != 1) or (
            "^Any_C-term" in location and site != len(sequence)
        ):
            mismatches.append(name)
    return mismatches


@dataclass(frozen=True)
class ConversionTask:
    """One source shard and its bounded output sampling contract."""

    source: Path
    output: Path
    split: str
    group: str
    rows: int
    seed: int
    vocabulary: dict[str, Any]
    receipt: Path | None = None
    contract_sha256: str | None = None
    source_sha256: str | None = None
    stop_file: Path | None = None


def _sample_source(task: ConversionTask) -> tuple[str, int, np.ndarray, list[dict]]:
    check_stop(task.stop_file)
    input_hash = file_sha256(task.source)
    if task.source_sha256 is not None and input_hash != task.source_sha256:
        raise ValueError(f"Source hash changed: {task.source}")
    selected_tables = []
    with pa.memory_map(str(task.source), "r") as mapped:
        reader = ipc.open_stream(mapped)
        missing = set(SOURCE_COLUMNS) - set(reader.schema.names)
        if missing:
            raise ValueError(f"Missing columns in {task.source}: {sorted(missing)}")
        audit_columns = [
            name
            for name in ("observed_noise_match_level", "peptdeep_backbone_status")
            if name in reader.schema.names
        ]
        source_rows = sum(batch.num_rows for batch in reader)
        count = min(task.rows, source_rows)
        if not count:
            raise ValueError(f"Source shard contains no spectra: {task.source}")
        positions = np.sort(
            np.random.default_rng(task.seed).choice(source_rows, size=count, replace=False)
        )
        mapped.seek(0)
        offset = 0
        for batch in ipc.open_stream(mapped):
            check_stop(task.stop_file)
            local = (
                positions[(positions >= offset) & (positions < offset + batch.num_rows)] - offset
            )
            if local.size:
                table = pa.Table.from_batches([batch]).select([*SOURCE_COLUMNS, *audit_columns])
                selected_tables.append(table.take(pa.array(local)))
            offset += batch.num_rows
        selected = pa.concat_tables(selected_tables).to_pylist()
    assert len(selected) == count
    assert positions.size == count
    return input_hash, source_rows, positions, selected


def _convert_row(task: ConversionTask, source_row: int, row: dict) -> tuple[dict, dict, list[str]]:
    identity = f"{task.source}:{source_row}"
    try:
        sequence, details = encode_sequence(
            row["sequence"], row["mods"], row["mod_sites"], task.vocabulary
        )
        intensities = np.asarray(row["intensities"], dtype=np.float32)
        mzs = np.asarray(row["mzs"], dtype=np.float32)
        if len(mzs) != len(intensities):
            raise ValueError("Spectrum arrays have different lengths.")
        if (
            not np.isfinite(mzs).all()
            or not np.isfinite(intensities).all()
            or (intensities < 0).any()
        ):
            raise ValueError("Spectrum arrays contain invalid values.")
        maximum = float(intensities.max()) if len(intensities) else None
        if maximum is not None and maximum <= 0:
            raise ValueError("Spectrum has no positive intensity.")
        observed = float(row["precursor_mz_observed"])
        charge = int(row["charge"])
        if not math.isfinite(observed) or observed <= 0 or charge <= 0:
            raise ValueError("Observed precursor m/z or charge is invalid.")
    except (ValueError, KeyError) as error:
        raise ValueError(f"Cannot convert {identity}: {error}") from error
    mismatches = _terminal_specificity_mismatches(
        row["sequence"], row["mods"], row["mod_sites"], task.vocabulary
    )
    output = {
        "mz_array": mzs.tolist(),
        "intensity_array": (intensities / maximum).tolist() if maximum is not None else [],
        "precursor_mz": observed,
        "precursor_charge": charge,
        "sequence": sequence,
        "spectrum_id": identity,
        "source_shard": str(task.source),
        "source_row": source_row,
        "source_spec_idx": int(row["spec_idx"]),
        "unmodified_sequence": row["sequence"],
        "mods": row["mods"],
        "mod_sites": row["mod_sites"],
        "terminal_specificity_site_mismatch_count": len(mismatches),
        "precursor_mz_theoretical": float(row["precursor_mz"]),
        "metadata_project_name": row["metadata_project_name"],
        "metadata_raw_name": row["metadata_raw_name"],
        "validation_group": task.group,
        "source_intensity_max": maximum,
        "source_empty_spectrum": len(mzs) == 0,
        "intensity_preprocessing": PREPROCESSING_ID,
        "observed_noise_match_level": row.get("observed_noise_match_level", ""),
        "peptdeep_backbone_status": row.get("peptdeep_backbone_status", ""),
    }
    assert output["precursor_mz"] == observed
    assert output["source_row"] == source_row
    return output, details, mismatches


def _convert_rows(
    task: ConversionTask, positions: np.ndarray, selected: list[dict]
) -> tuple[list[dict], dict]:
    output_rows, token_details = [], {}
    modification_counts: Counter[str] = Counter()
    terminal_mismatch_labels: Counter[str] = Counter()
    terminal_mismatch_rows = 0
    augmentation_counts: Counter[str] = Counter()
    source_empty_count = 0
    intensity_maxima, peak_counts = [], []
    for index, (source_row, row) in enumerate(zip(positions.tolist(), selected, strict=True)):
        if index % 256 == 0:
            check_stop(task.stop_file)
        output, details, mismatches = _convert_row(task, source_row, row)
        output_rows.append(output)
        token_details.update(details)
        modification_counts.update(row["mods"].split(";") if row["mods"] else [])
        terminal_mismatch_labels.update(mismatches)
        terminal_mismatch_rows += bool(mismatches)
        augmentation_counts.update(
            [row.get("peptdeep_backbone_status", "source_without_augmentation_audit")]
        )
        source_empty_count += output["source_empty_spectrum"]
        if output["source_intensity_max"] is not None:
            intensity_maxima.append(output["source_intensity_max"])
        peak_counts.append(len(output["mz_array"]))
    assert len(output_rows) == len(selected)
    assert output_rows
    return output_rows, {
        "tokens": token_details,
        "modification_occurrences": dict(modification_counts),
        "terminal_specificity_site_mismatch_count": sum(terminal_mismatch_labels.values()),
        "terminal_specificity_site_mismatch_rows": terminal_mismatch_rows,
        "terminal_specificity_site_mismatch_labels": dict(terminal_mismatch_labels),
        "augmentation_counts": dict(augmentation_counts),
        "source_empty_spectrum_count": source_empty_count,
        "source_intensity_max_range": [min(intensity_maxima), max(intensity_maxima)]
        if intensity_maxima
        else None,
        "peak_count_range": [min(peak_counts), max(peak_counts)],
    }


def _task_identity(task: ConversionTask) -> dict[str, Any]:
    return {
        "source_path": str(task.source),
        "output_path": str(task.output),
        "split": task.split,
        "group": task.group,
        "row_limit": task.rows,
        "sample_seed": task.seed,
    }


def _validate_token_details(tokens: dict, vocabulary: dict) -> None:
    for token, details in tokens.items():
        aa, labels = details["amino_acid"], details["labels"]
        if labels != sorted(labels) or not labels:
            raise ValueError(f"Invalid committed token labels: {token}")
        ids = "+".join(vocabulary["labels"][name]["id"] for name in labels)
        expected_mass = vocabulary["amino_acids"].get(aa, 0.0) + sum(
            vocabulary["labels"][name]["delta_mass"] for name in labels
        )
        if token != f"{aa}[MP:{ids}]" or details["mass"] != expected_mass:
            raise ValueError(f"Committed token definition changed: {token}")


def _reuse_shard(task: ConversionTask) -> dict[str, Any]:
    assert task.receipt is not None
    assert task.source_sha256 is not None
    payload = read_receipt(task.receipt)
    try:
        if (
            payload["version"] != RECEIPT_VERSION
            or payload["contract_sha256"] != task.contract_sha256
        ):
            raise ValueError("Frozen conversion contract changed")
        if payload["task"] != _task_identity(task):
            raise ValueError("Committed shard provenance changed")
        result = payload["result"]
        tokens = result["tokens"]
        order = payload["token_order"]
        if len(order) != len(set(order)) or set(order) != set(tokens):
            raise ValueError("Committed token ordering changed")
        result["tokens"] = {name: tokens[name] for name in order}
        _validate_token_details(result["tokens"], task.vocabulary)
        if (
            file_sha256(task.source) != task.source_sha256
            or result["source_sha256"] != task.source_sha256
        ):
            raise ValueError("Source hash changed")
        if result["output_sha256"] != file_sha256(task.output):
            raise ValueError("Committed Parquet output hash changed")
        if result["output_bytes"] != task.output.stat().st_size:
            raise ValueError("Committed output size changed")
        if result["rows"] != min(task.rows, result["source_rows"]):
            raise ValueError("Committed output row count changed")
        if pq.ParquetFile(task.output).metadata.num_rows != result["rows"]:
            raise ValueError("Committed Parquet row count changed")
        for key in ("source_path", "output_path", "split", "group", "sample_seed"):
            if result[key] != _task_identity(task)[key]:
                raise ValueError("Committed result provenance changed")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid committed shard receipt {task.receipt}: {error}") from error
    return result


def _write_parquet(task: ConversionTask, rows: list[dict], input_hash: str) -> tuple[str, int]:
    table = pa.Table.from_pylist(rows)
    for column, dtype in (
        ("mz_array", pa.list_(pa.float32())),
        ("intensity_array", pa.list_(pa.float32())),
        ("source_intensity_max", pa.float64()),
        ("source_empty_spectrum", pa.bool_()),
    ):
        index = table.schema.get_field_index(column)
        table = table.set_column(index, column, table[column].cast(dtype))
    task.output.parent.mkdir(parents=True, exist_ok=True)
    for orphan in task.output.parent.glob(f".{task.output.name}.*.tmp"):
        orphan.unlink()
    descriptor, name = tempfile.mkstemp(
        prefix=f".{task.output.name}.", suffix=".tmp", dir=task.output.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        check_stop(task.stop_file)
        pq.write_table(table, temporary, compression="zstd", row_group_size=1024)
        digest, size = file_sha256(temporary), temporary.stat().st_size
        if file_sha256(task.source) != input_hash:
            raise ValueError(f"Source changed while converting: {task.source}")
        atomic_replace_file(temporary, task.output)
    finally:
        temporary.unlink(missing_ok=True)
    assert task.output.is_file()
    assert task.output.stat().st_size == size
    return digest, size


def convert_shard(task: ConversionTask) -> dict[str, Any]:
    """Commit one deterministic Parquet shard and its independently durable receipt.

    Parameters
    ----------
    task
        Source, output, frozen sampling contract and optional recovery receipt.

    Returns
    -------
    dict
        File hashes, selected counts, ordered token definitions and conversion audits.
    """
    started = time.perf_counter()
    check_stop(task.stop_file)
    if task.receipt is not None and task.receipt.exists():
        return _reuse_shard(task)
    input_hash, source_rows, positions, selected = _sample_source(task)
    output_rows, audit = _convert_rows(task, positions, selected)
    output_hash, output_size = _write_parquet(task, output_rows, input_hash)
    result = {
        "source_path": str(task.source),
        "source_sha256": input_hash,
        "source_bytes": task.source.stat().st_size,
        "source_rows": source_rows,
        "output_path": str(task.output),
        "output_sha256": output_hash,
        "output_bytes": output_size,
        "rows": len(selected),
        "sample_seed": task.seed,
        "sample_index_sha256": hashlib.sha256(
            np.asarray(positions, dtype="<i8").tobytes()
        ).hexdigest(),
        "split": task.split,
        "group": task.group,
        "elapsed_seconds": time.perf_counter() - started,
        **audit,
    }
    if task.receipt is not None:
        write_receipt(
            task.receipt,
            {
                "version": RECEIPT_VERSION,
                "contract_sha256": task.contract_sha256,
                "task": _task_identity(task),
                "result": result,
                "token_order": list(result["tokens"]),
            },
        )
    assert result["rows"] == min(task.rows, source_rows)
    assert result["output_sha256"] == output_hash
    return result


def select_shards(paths: list[Path], count: int) -> list[Path]:
    """Select evenly spaced shards, including both ends of the source split.

    Parameters
    ----------
    paths
        Sorted source shard paths.
    count
        Maximum number of shards to select.

    Returns
    -------
    list of Path
        Deterministic subset of source shards.
    """
    if not paths or count < 1:
        raise ValueError("At least one source shard and a positive shard count are required.")
    indices = np.linspace(0, len(paths) - 1, min(count, len(paths)), dtype=int)
    return [paths[index] for index in indices]


def _make_tasks(
    source_root: Path, output_dir: Path, options: dict, vocabulary: dict
) -> list[ConversionTask]:
    train_paths = select_shards(
        sorted((source_root / options["source_split"]).glob("data-*.arrow")), options["shard_count"]
    )
    validation_paths = sorted(Path(options["validation_root"]).rglob("data-*.arrow"))
    if not validation_paths:
        raise FileNotFoundError(f"No validation shards in {options['validation_root']}")
    tasks = [
        ConversionTask(
            path,
            output_dir / "train" / f"{path.stem}.parquet",
            "train",
            "",
            options["rows_per_shard"],
            options["seed"] + index,
            vocabulary,
        )
        for index, path in enumerate(train_paths)
    ]
    tasks.extend(
        ConversionTask(
            path,
            output_dir / "validation" / f"{path.parent.name}__{path.stem}.parquet",
            "validation",
            path.parent.name,
            options["validation_rows_per_shard"],
            options["seed"] + 100000 + index,
            vocabulary,
        )
        for index, path in enumerate(validation_paths)
    )
    assert tasks
    assert len({task.output for task in tasks}) == len(tasks)
    return tasks


def _freeze_plan(
    source_root: Path,
    state_dir: Path,
    options: dict,
    tasks: list[ConversionTask],
    vocabulary: dict,
    resume: bool,
) -> dict:
    metadata = source_root / "dataset_dict.json"
    plan = {
        "version": RECEIPT_VERSION,
        "settings": options,
        "vocabulary": vocabulary,
        "vocabulary_sha256": content_sha256(vocabulary),
        "source_metadata": json.loads(metadata.read_text()) if metadata.exists() else None,
        "source_metadata_sha256": file_sha256(metadata) if metadata.exists() else None,
        "producers": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("convert_data.py", "conversion_recovery.py", "recovery_io.py")
        },
        "library_versions": {
            "pyarrow": pa.__version__,
            "numpy": np.__version__,
            "python": sys.version,
        },
        "tasks": [
            {"identity": _task_identity(task), "source_stat": source_stat(task.source)}
            for task in tasks
        ],
    }
    plan_path = state_dir / "plan.json"
    if plan_path.exists():
        if not resume:
            raise FileExistsError("Output directory must be empty unless --resume is selected.")
        if read_receipt(plan_path) != plan:
            raise ValueError(
                "Frozen conversion settings, source files, producers or vocabulary changed."
            )
    else:
        write_receipt(plan_path, plan)
    assert plan["vocabulary_sha256"] == content_sha256(vocabulary)
    assert len(plan["tasks"]) == len(tasks)
    return plan


def _reject_unknown_receipts(directory: Path, count: int) -> None:
    expected = {f"{index:06d}.json" for index in range(count)}
    unknown = {path.name for path in directory.glob("*.json")} - expected
    if unknown:
        raise ValueError(
            f"Unexpected committed conversion receipts in {directory}: {sorted(unknown)}"
        )


def _freeze_sources(
    tasks: list[ConversionTask], plan: dict, state_dir: Path, request: Any
) -> tuple[list, str]:
    plan_hash = content_sha256(plan)
    stop_file = state_dir / "stop.json"
    _reject_unknown_receipts(state_dir / "sources", len(tasks))
    hash_tasks = [
        SourceHashTask(
            task.source,
            state_dir / "sources" / f"{index:06d}.json",
            plan_hash,
            plan["tasks"][index]["source_stat"],
            stop_file,
        )
        for index, task in enumerate(tasks)
    ]
    hashes = execute_tasks(
        hash_source,
        hash_tasks,
        plan["settings"]["workers"],
        request,
        stop_file,
        state_dir / "progress.json",
        "source_snapshot",
    )
    snapshot = {
        "version": RECEIPT_VERSION,
        "plan_sha256": plan_hash,
        "source_hashes": [entry["source_sha256"] for entry in hashes],
    }
    snapshot_path = state_dir / "source_snapshot.json"
    if snapshot_path.exists():
        if read_receipt(snapshot_path) != snapshot:
            raise ValueError("Frozen source snapshot changed.")
    else:
        write_receipt(snapshot_path, snapshot)
    contract_hash = content_sha256(
        {"plan_sha256": plan_hash, "source_snapshot_sha256": content_sha256(snapshot)}
    )
    _reject_unknown_receipts(state_dir / "shards", len(tasks))
    bound_tasks = [
        replace(
            task,
            receipt=state_dir / "shards" / f"{index:06d}.json",
            contract_sha256=contract_hash,
            source_sha256=hashes[index]["source_sha256"],
            stop_file=stop_file,
        )
        for index, task in enumerate(tasks)
    ]
    assert len(bound_tasks) == len(tasks)
    assert all(task.source_sha256 for task in bound_tasks)
    return bound_tasks, contract_hash


def _validate_complete(
    output_dir: Path, tasks: list[ConversionTask], contract_hash: str
) -> dict | None:
    complete_path = output_dir / ".recovery" / "complete.json"
    if not complete_path.exists():
        return None
    payload = read_receipt(complete_path)
    try:
        if payload["contract_sha256"] != contract_hash or payload["version"] != RECEIPT_VERSION:
            raise ValueError("Completed conversion contract changed")
        expected_receipts = {str(task.receipt) for task in tasks}
        if set(payload["shard_receipts"]) != expected_receipts:
            raise ValueError("Completed shard receipt set changed")
        for name, digest in payload["shard_receipts"].items():
            if file_sha256(Path(name)) != digest:
                raise ValueError(f"Committed shard receipt changed: {name}")
        expected_files = {"residues.yaml", "vocabulary.json", "conversion_manifest.json"}
        if set(payload["files"]) != expected_files:
            raise ValueError("Completed scientific output set changed")
        for name, digest in payload["files"].items():
            if file_sha256(output_dir / name) != digest:
                raise ValueError(f"Committed conversion artifact changed: {name}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid completed conversion receipt: {error}") from error
    return json.loads((output_dir / "conversion_manifest.json").read_text())


def _atomic_text(path: Path, value: str) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(value)
        atomic_replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _union_vocabulary(vocabulary: dict, results: list[dict]) -> tuple[dict, Counter]:
    counts: Counter[str] = Counter()
    for result in results:
        counts[result["split"]] += result["rows"]
        _validate_token_details(result["tokens"], vocabulary)
        vocabulary["tokens"].update(result["tokens"])
    for token, details in vocabulary["tokens"].items():
        vocabulary["residues"][token] = details["mass"]
    assert sum(counts.values()) == sum(result["rows"] for result in results)
    assert len(vocabulary["residues"]) >= len(vocabulary["amino_acids"])
    return vocabulary, counts


def _terminal_specificity_summary(results: list[dict]) -> dict:
    labels: Counter[str] = Counter()
    for result in results:
        labels.update(result["terminal_specificity_site_mismatch_labels"])
    count = sum(result["terminal_specificity_site_mismatch_count"] for result in results)
    assert count == sum(labels.values())
    rows = sum(result["terminal_specificity_site_mismatch_rows"] for result in results)
    assert 0 <= rows <= count
    return {
        "terminal_specificity_site_mismatch_count": count,
        "terminal_specificity_site_mismatch_rows": rows,
        "terminal_specificity_site_mismatch_labels": dict(labels),
    }


def _source_spectrum_summary(results: list[dict]) -> dict:
    maxima = [
        value
        for result in results
        if result["source_intensity_max_range"] is not None
        for value in result["source_intensity_max_range"]
    ]
    empty_count = sum(result["source_empty_spectrum_count"] for result in results)
    assert 0 <= empty_count <= sum(result["rows"] for result in results)
    assert all(value > 0 for value in maxima)
    return {
        "source_empty_spectrum_count": empty_count,
        "source_intensity_max_range": [min(maxima), max(maxima)] if maxima else None,
    }


def _write_scientific_artifacts(
    source_root: Path,
    output_dir: Path,
    options: dict,
    vocabulary: dict,
    results: list[dict],
    metadata: dict | None,
    started: float,
) -> dict:
    vocabulary, counts = _union_vocabulary(vocabulary, results)
    residues_path = output_dir / "residues.yaml"
    _atomic_text(
        residues_path, yaml.safe_dump({"residues": vocabulary["residues"]}, sort_keys=False)
    )
    _atomic_text(output_dir / "vocabulary.json", json.dumps(vocabulary, indent=2, sort_keys=True))
    manifest = {
        **_terminal_specificity_summary(results),
        **_source_spectrum_summary(results),
        "source_root": str(source_root),
        "source_split": options["source_split"],
        "source_metadata": metadata,
        "validation_root": options["validation_root"],
        "shard_count": sum(result["split"] == "train" for result in results),
        "rows_per_shard": options["rows_per_shard"],
        "validation_rows_per_shard": options["validation_rows_per_shard"],
        "workers": options["workers"],
        "seed": options["seed"],
        "intensity_preprocessing": PREPROCESSING_ID,
        "intensity_operations": ["divide linear intensities by each spectrum's positive maximum"],
        "precursor_source": "precursor_mz_observed",
        "sampling": "evenly_spaced_shards_uniform_rows_without_replacement",
        "residues_path": str(residues_path),
        "residues_sha256": file_sha256(residues_path),
        "vocabulary_label_count": len(vocabulary["labels"]),
        "residue_token_count": len(vocabulary["residues"]),
        "rows": dict(counts),
        "files": [
            {key: value for key, value in result.items() if key != "tokens"} for result in results
        ],
        "elapsed_seconds": time.perf_counter() - started,
        "output_parquet_bytes": sum(result["output_bytes"] for result in results),
    }
    _atomic_text(
        output_dir / "conversion_manifest.json", json.dumps(manifest, indent=2, sort_keys=True)
    )
    assert manifest["rows"] == dict(counts)
    assert manifest["output_parquet_bytes"] > 0
    return manifest


def _commit_completion(output_dir: Path, tasks: list[ConversionTask], contract_hash: str) -> None:
    assert all(task.receipt is not None for task in tasks)
    receipt = {
        "version": RECEIPT_VERSION,
        "contract_sha256": contract_hash,
        "files": {
            name: file_sha256(output_dir / name)
            for name in ("residues.yaml", "vocabulary.json", "conversion_manifest.json")
        },
        "shard_receipts": {str(task.receipt): file_sha256(task.receipt) for task in tasks},
    }
    write_receipt(output_dir / ".recovery" / "complete.json", receipt)
    assert (output_dir / ".recovery" / "complete.json").is_file()


def _coordinate_conversion(
    source_root: Path, output_dir: Path, options: dict, resume: bool, started: float
) -> dict:
    existing = [path for path in output_dir.iterdir() if path.name != ".conversion.lock"]
    state_dir = output_dir / ".recovery"
    if existing and (not resume or not (state_dir / "plan.json").exists()):
        raise FileExistsError(
            "Output directory must be empty or have a valid frozen plan for --resume."
        )
    vocabulary = build_vocabulary()
    tasks = _make_tasks(source_root, output_dir, options, vocabulary)
    plan = _freeze_plan(source_root, state_dir, options, tasks, vocabulary, resume)
    stop_file = state_dir / "stop.json"
    stop_file.unlink(missing_ok=True)
    with conversion_signals() as request:
        bound_tasks, contract_hash = _freeze_sources(tasks, plan, state_dir, request)
        complete = _validate_complete(output_dir, bound_tasks, contract_hash)
        results = execute_tasks(
            convert_shard,
            bound_tasks,
            options["workers"],
            request,
            stop_file,
            state_dir / "progress.json",
            "conversion",
        )
        request.publish(stop_file)
        if complete is None:
            complete = _write_scientific_artifacts(
                source_root,
                output_dir,
                options,
                vocabulary,
                results,
                plan["source_metadata"],
                started,
            )
            _commit_completion(output_dir, bound_tasks, contract_hash)
        atomic_write_json(
            state_dir / "progress.json",
            {
                "phase": "complete",
                "completed_tasks": len(tasks),
                "total_tasks": len(tasks),
                "status": "complete",
                "attempt_elapsed_seconds": time.perf_counter() - started,
            },
        )
    assert len(complete["files"]) == len(tasks)
    assert sum(complete["rows"].values()) == sum(result["rows"] for result in results)
    return complete


def _validate_output_location(source_root: Path, validation_root: Path, output_dir: Path) -> None:
    output = output_dir.resolve()
    sources = (source_root.resolve(strict=True), validation_root.resolve(strict=True))
    for source in sources:
        if output == source or source in output.parents or output in source.parents:
            raise ValueError(f"Output directory overlaps read-only source tree: {source}")


def convert_dataset(
    source_root: Path,
    output_dir: Path,
    source_split: str = "train_peptdeep_bootstrap_5",
    validation_root: Path | None = None,
    shard_count: int = 32,
    rows_per_shard: int = 8192,
    validation_rows_per_shard: int = 1024,
    workers: int = 8,
    seed: int = 42,
    resume: bool = False,
) -> dict[str, Any]:
    """Write or resume deterministic training and validation Parquet files.

    Parameters
    ----------
    source_root, output_dir
        Read-only source dataset and exclusive writable conversion directory.
    source_split, validation_root
        Training split and species validation parent directory.
    shard_count, rows_per_shard, validation_rows_per_shard
        Frozen shard selection and row limits.
    workers, seed
        Bounded process count and deterministic sampling seed.
    resume
        Validate committed receipts before reusing completed shards. Empty outputs
        start a fresh run; changed source files, settings or outputs fail loudly.

    Returns
    -------
    dict
        Complete manifest; interrupted attempts raise ``ConversionInterrupted``.
    """
    started = time.perf_counter()
    if min(rows_per_shard, validation_rows_per_shard, workers) < 1:
        raise ValueError("Row limits and worker count must be positive.")
    validation_root = validation_root or source_root / "validation_deleaked_by_species"
    _validate_output_location(source_root, validation_root, output_dir)
    options = {
        "source_root": str(source_root),
        "source_split": source_split,
        "validation_root": str(validation_root),
        "shard_count": shard_count,
        "rows_per_shard": rows_per_shard,
        "validation_rows_per_shard": validation_rows_per_shard,
        "workers": workers,
        "seed": seed,
        "intensity_preprocessing": PREPROCESSING_ID,
        "compression": "zstd",
        "row_group_size": 1024,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output_dir / ".conversion.lock"):
        return _coordinate_conversion(source_root, output_dir, options, resume, started)


@app.command()
def main(
    source_root: Annotated[
        Path, typer.Option(help="MetaPTCM root; source files remain read-only.")
    ],
    output_dir: Annotated[Path, typer.Option(help="Empty scratch output directory.")],
    source_split: str = "train_peptdeep_bootstrap_5",
    validation_root: Path | None = None,
    shard_count: int = 32,
    rows_per_shard: int = 8192,
    validation_rows_per_shard: int = 1024,
    workers: int = 8,
    seed: int = 42,
    resume: Annotated[
        bool, typer.Option(help="Validate receipts and resume an existing conversion.")
    ] = False,
) -> None:
    """Materialize a bounded, reproducible trial sample and its mass vocabulary."""
    logger.remove()
    logger.add(sys.stdout)
    try:
        manifest = convert_dataset(
            source_root,
            output_dir,
            source_split,
            validation_root,
            shard_count,
            rows_per_shard,
            validation_rows_per_shard,
            workers,
            seed,
            resume,
        )
    except ConversionInterrupted as error:
        logger.info("{}", error)
        raise typer.Exit(code=75) from error
    logger.add(output_dir / "conversion.log")
    logger.info(
        "Converted {} in {:.1f}s; Parquet output {:.1f} MiB",
        manifest["rows"],
        manifest["elapsed_seconds"],
        manifest["output_parquet_bytes"] / 2**20,
    )


if __name__ == "__main__":
    app()
