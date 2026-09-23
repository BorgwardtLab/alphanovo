"""Scatter validated pooled RNoVA stage-five predictions to their source strata."""

import csv
import json
import math
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import typer

from experiments.benchmark.rnova_cache import _output_value, _pin_value, _product_status
from experiments.benchmark.rnova_discovery_pool import (
    IDENTITY_FIELDS,
    _hdf_rows,
    _header,
    _json_sha256,
    _mgf_blocks,
    _spectral_payload,
)

app = typer.Typer(add_completion=False, help=__doc__)
SCATTER_SCHEMA_VERSION = 1
MAPPING_HEADER = (
    "stratum",
    "row_index",
    "pool_index",
    *IDENTITY_FIELDS,
    "effective_pepmass",
    "effective_charge",
)


class _MappingRow(NamedTuple):
    row_index: int
    pool_index: int
    values: tuple[str, ...]


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"manifest must contain a JSON object: {path}")
    return value


def _source_path(root: Path, relative: str) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"unsafe source path in pool manifest: {relative!r}")
    path = root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"pool source input is missing: {path}")
    return path


def _check_pool_cohort(manifest: dict, curated_root: Path, strata: list[str]) -> None:
    metadata = _read_json(curated_root / "metadata.json")
    built = sorted(
        (record for record in metadata["manifest"] if record["built"]),
        key=lambda record: record["stratum"],
    )
    if [record["stratum"] for record in built] != strata:
        raise ValueError("pool strata differ from the current built cohort")
    per_stratum = manifest.get("per_stratum", {})
    if any(
        per_stratum.get(record["stratum"], {}).get("mapped_rows") != int(record["psms_emitted"]) for record in built
    ):
        raise ValueError("pool counts differ from the built cohort")


def _validate_pool_manifest(pool_dir: Path, curated_root: Path) -> dict:
    manifest_path = pool_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != 2:
        raise ValueError(f"unsupported discovery-pool schema: {manifest_path}")
    if Path(str(manifest.get("source_root"))).resolve() != curated_root.resolve():
        raise ValueError("curated root does not match the discovery-pool source root")

    strata = manifest.get("stratum_order")
    if not isinstance(strata, list) or not strata or any(not isinstance(item, str) or not item for item in strata):
        raise ValueError("pool manifest has no valid stratum order")
    if len(strata) != len(set(strata)):
        raise ValueError("pool manifest stratum order contains duplicates")
    expected_inputs = {
        "metadata.json",
        *(f"hdf/{item}.hdf" for item in strata),
        *(f"mgf/{item}.mgf" for item in strata),
    }
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != expected_inputs:
        raise ValueError("pool manifest source-input inventory is incomplete")
    for relative in inputs:
        _source_path(curated_root, relative)
    _check_pool_cohort(manifest, curated_root, strata)

    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != {"discovery_pool.mgf", "row_mapping.csv"}:
        raise ValueError("pool manifest output inventory is invalid")
    for relative in outputs:
        _source_path(pool_dir, relative)
    return manifest


def _check_prediction_products(  # noqa: PLR0913 - records use eight independent paths
    pool_mgf: Path,
    predictions: Path,
    prediction_manifest: Path,
    candidate: Path,
    pin_manifest: Path,
    runtime_manifest: Path,
    output_runner: Path,
    native_pin_runner: Path,
) -> dict:
    expected_pin = _pin_value(pool_mgf, pool_mgf, candidate, runtime_manifest, native_pin_runner)
    valid, detail = _product_status(expected_pin, pin_manifest)
    if not valid:
        raise ValueError(f"incomplete pooled discovery pin: {detail}")
    expected_output = _output_value(
        pool_mgf,
        predictions,
        runtime_manifest,
        output_runner,
        candidate,
        pin_manifest,
    )
    valid, detail = _product_status(expected_output, prediction_manifest)
    if not valid:
        raise ValueError(f"incomplete pooled prediction product: {detail}")
    return expected_output


def _pool_payload_hashes(path: Path) -> list[str]:
    payload_hashes: list[str] = []
    for index, block in enumerate(_mgf_blocks(path)):
        expected_title = f"Index={index},SourceFile=rnova_discovery_pool"
        if _header(block, "TITLE=", path, index) != expected_title:
            raise ValueError(f"{path} row {index}: pooled TITLE is not the dense exact identity")
        if _header(block, "SCANS=", path, index) != str(index):
            raise ValueError(f"{path} row {index}: pooled SCANS is not the dense exact identity")
        payload = [line for line in block if not line.startswith(("TITLE=", "SCANS="))]
        payload_hashes.append(_json_sha256(payload))
    if not payload_hashes:
        raise ValueError(f"pooled MGF contains no spectra: {path}")
    return payload_hashes


def _canonical_index(value: str, label: str) -> int:
    try:
        index = int(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a canonical non-negative integer: {value!r}") from error
    if index < 0 or str(index) != value:
        raise ValueError(f"{label} must be a canonical non-negative integer: {value!r}")
    return index


def _read_predictions(path: Path, pool_size: int) -> dict[int, tuple[str, str]]:
    rows: dict[int, tuple[str, str]] = {}
    try:
        with path.open(newline="") as handle:
            reader = csv.reader(handle, strict=True)
            if next(reader, None) != ["title", "sequence", "score"]:
                raise ValueError(f"pooled prediction CSV has non-native header: {path}")
            for line_number, row in enumerate(reader, start=2):
                if len(row) != 3:
                    raise ValueError(f"{path}:{line_number}: expected exactly three CSV fields")
                index = _canonical_index(row[0], f"{path}:{line_number} title")
                if index in rows:
                    raise ValueError(f"{path}:{line_number}: duplicate pooled title {index}")
                rows[index] = (row[1], row[2])
    except csv.Error as error:
        raise ValueError(f"malformed pooled prediction CSV {path}: {error}") from error
    if set(rows) != set(range(pool_size)):
        raise ValueError("pooled prediction titles must be complete and dense")
    return rows


def _parse_mapping_row(
    path: Path,
    line_number: int,
    row: list[str],
    known_strata: set[str],
    pool_size: int,
) -> tuple[str, _MappingRow]:
    if len(row) != len(MAPPING_HEADER):
        raise ValueError(f"{path}:{line_number}: malformed pool mapping row")
    stratum = row[0]
    if stratum not in known_strata:
        raise ValueError(f"{path}:{line_number}: unknown stratum {stratum!r}")
    row_index = _canonical_index(row[1], f"{path}:{line_number} row_index")
    pool_index = _canonical_index(row[2], f"{path}:{line_number} pool_index")
    if pool_index >= pool_size:
        raise ValueError(f"{path}:{line_number}: pool index {pool_index} is out of range")
    return stratum, _MappingRow(row_index, pool_index, tuple(row[3:]))


def _read_mapping(path: Path, strata: list[str], pool_size: int) -> dict[str, list[_MappingRow]]:
    grouped = {stratum: [] for stratum in strata}
    known_strata = set(grouped)
    seen: set[tuple[str, int]] = set()
    referenced: set[int] = set()
    try:
        with path.open(newline="") as handle:
            reader = csv.reader(handle, strict=True)
            if tuple(next(reader, [])) != MAPPING_HEADER:
                raise ValueError(f"unexpected pool mapping header: {path}")
            for line_number, row in enumerate(reader, start=2):
                stratum, mapping = _parse_mapping_row(path, line_number, row, known_strata, pool_size)
                key = (stratum, mapping.row_index)
                if key in seen:
                    raise ValueError(f"{path}:{line_number}: duplicate original row mapping {key!r}")
                seen.add(key)
                referenced.add(mapping.pool_index)
                grouped[stratum].append(mapping)
    except csv.Error as error:
        raise ValueError(f"malformed pool mapping CSV {path}: {error}") from error
    if referenced != set(range(pool_size)):
        raise ValueError("pool mapping must reference every pooled prediction")
    for stratum, rows in grouped.items():
        rows.sort(key=lambda item: item.row_index)
        if [item.row_index for item in rows] != list(range(len(rows))):
            raise ValueError(f"pool mapping rows are not complete and dense for {stratum}")
    return grouped


def _validate_pool_counts(manifest: dict, mappings: dict[str, list[_MappingRow]], pool_size: int) -> None:
    per_stratum = manifest.get("per_stratum")
    if not isinstance(per_stratum, dict) or set(per_stratum) != set(mappings):
        raise ValueError("pool manifest per-stratum counts are incomplete")
    mapped_rows = sum(len(rows) for rows in mappings.values())
    if manifest.get("mapped_rows") != mapped_rows or manifest.get("duplicate_rows") != (mapped_rows - pool_size):
        raise ValueError("pool manifest aggregate counts do not match the mapping")
    if any(per_stratum[stratum].get("mapped_rows") != len(rows) for stratum, rows in mappings.items()):
        raise ValueError("pool manifest per-stratum counts do not match the mapping")


def _same_number(raw: str, expected: float, label: str) -> None:
    try:
        observed = float(raw)
    except ValueError as error:
        raise ValueError(f"{label} is not numeric: {raw!r}") from error
    if not math.isfinite(observed) or observed != expected:
        raise ValueError(f"{label} does not match the original HDF row")


def _original_scans(
    curated_root: Path,
    stratum: str,
    mapping: list[_MappingRow],
    pool_payload_hashes: list[str],
    expected_pool_indices: dict[tuple[str | float | int, ...], int],
) -> list[str]:
    hdf_path = curated_root / "hdf" / f"{stratum}.hdf"
    mgf_path = curated_root / "mgf" / f"{stratum}.mgf"
    scans: list[str] = []
    pairs: Iterator = zip(_hdf_rows(hdf_path), _mgf_blocks(mgf_path), strict=True)
    for row_index, (hdf_row, block) in enumerate(pairs):
        if row_index >= len(mapping):
            raise ValueError(f"pool mapping is missing original rows for {stratum}")
        source_payload = _spectral_payload(block, mgf_path, row_index, hdf_row)
        row = mapping[row_index]
        identity, precursor_mz, charge, _rt = hdf_row
        if row.values[:3] != identity[:3]:
            raise ValueError(f"pool mapping source identity does not match {stratum} row {row_index}")
        for raw, expected, field in zip(row.values[3:5], identity[3:5], IDENTITY_FIELDS[3:5], strict=True):
            _same_number(raw, float(expected), f"pool mapping {field}")
        _same_number(row.values[5], precursor_mz, "pool mapping effective_pepmass")
        if _canonical_index(row.values[6], "pool mapping effective_charge") != charge:
            raise ValueError(f"pool mapping charge does not match {stratum} row {row_index}")
        effective_key = (*identity, precursor_mz, charge)
        expected_pool_index = expected_pool_indices.setdefault(effective_key, len(expected_pool_indices))
        if row.pool_index != expected_pool_index:
            raise ValueError(f"{stratum} row {row_index} does not match its first-occurrence effective key index")
        if _json_sha256(source_payload) != pool_payload_hashes[row.pool_index]:
            raise ValueError(f"{stratum} row {row_index} does not reference its exact pooled payload")
        scans.append(_header(block, "SCANS=", mgf_path, row_index))
    if len(scans) != len(mapping):
        raise ValueError(f"pool mapping has extra original rows for {stratum}")
    return scans


def _write_stratum(
    path: Path,
    scans: list[str],
    mapping: list[_MappingRow],
    predictions: dict[int, tuple[str, str]],
) -> dict[str, int]:
    blank = 0
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["title", "sequence", "score"])
        for scan, row in zip(scans, mapping, strict=True):
            sequence, score = predictions[row.pool_index]
            writer.writerow([scan, sequence, score])
            blank += sequence == ""
    return {"rows": len(mapping), "blank_predictions": blank}


def _check_scattered_rows(pool_dir: Path, predictions: Path, curated_root: Path, output_dir: Path) -> None:
    """Reconcile published rows with the actual pooled and original spectrum mapping."""
    pool = _validate_pool_manifest(pool_dir, curated_root)
    payloads = _pool_payload_hashes(pool_dir / "discovery_pool.mgf")
    pooled = _read_predictions(predictions, len(payloads))
    mappings = _read_mapping(pool_dir / "row_mapping.csv", pool["stratum_order"], len(payloads))
    _validate_pool_counts(pool, mappings, len(payloads))
    if pool["effective_inputs"] != len(payloads):
        raise ValueError("pooled MGF and manifest counts do not agree")
    effective_indices: dict[tuple[str | float | int, ...], int] = {}
    for stratum, mapping in mappings.items():
        scans = _original_scans(curated_root, stratum, mapping, payloads, effective_indices)
        path = _source_path(output_dir, f"{stratum}.csv")
        with path.open(newline="") as handle:
            reader = csv.reader(handle, strict=True)
            if next(reader, None) != ["title", "sequence", "score"]:
                raise ValueError(f"scattered prediction CSV has non-native header: {path}")
            expected = ([scan, *pooled[row.pool_index]] for scan, row in zip(scans, mapping, strict=True))
            if any(actual != wanted for actual, wanted in zip(reader, expected, strict=True)):
                raise ValueError(f"scattered predictions differ from pooled row mapping: {path}")
    if len(effective_indices) != len(payloads):
        raise ValueError("source effective keys do not cover every pooled input")


def scatter_pool(  # noqa: PLR0913 - each provenance artifact is an independent required input
    pool_dir: Path,
    predictions: Path,
    prediction_manifest: Path,
    candidate: Path,
    pin_manifest: Path,
    runtime_manifest: Path,
    output_runner: Path,
    native_pin_runner: Path,
    curated_root: Path,
    output_dir: Path,
) -> None:
    """Scatter complete pooled predictions to original per-stratum row order.

    Parameters
    ----------
    pool_dir : pathlib.Path
        Validated discovery-pool directory.
    predictions : pathlib.Path
        Complete raw stage-five RNoVA CSV for the pooled MGF.
    prediction_manifest : pathlib.Path
        Managed RNoVA output record for ``predictions``.
    candidate : pathlib.Path
        Pooled-discovery candidate vocabulary used by stage five.
    pin_manifest : pathlib.Path
        Discovery product record for the pooled candidate vocabulary.
    runtime_manifest : pathlib.Path
        RNoVA runtime manifest used for the pooled inference.
    output_runner : pathlib.Path
        Packed executor recorded in the complete prediction manifest.
    native_pin_runner : pathlib.Path
        Native runner recorded in the pooled discovery pin manifest.
    curated_root : pathlib.Path
        Original curated PTM cell referenced by the pool manifest.
    output_dir : pathlib.Path
        New directory for per-stratum CSVs and the scatter manifest.

    Raises
    ------
    FileExistsError
        If the destination or its staging directory already exists.
    ValueError
        If any input, provenance, row identity, or mapping is incomplete.
    """
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    staging = output_dir.with_name(output_dir.name + ".building")
    if staging.exists():
        raise FileExistsError(f"staging directory already exists: {staging}")

    pool_manifest = _validate_pool_manifest(pool_dir, curated_root)
    pool_mgf = pool_dir / "discovery_pool.mgf"
    prediction_cache = _check_prediction_products(
        pool_mgf,
        predictions,
        prediction_manifest,
        candidate,
        pin_manifest,
        runtime_manifest,
        output_runner,
        native_pin_runner,
    )
    pool_payload_hashes = _pool_payload_hashes(pool_mgf)
    pool_size = len(pool_payload_hashes)
    if prediction_cache["artifact"]["rows"] != pool_size or pool_manifest.get("effective_inputs") != pool_size:
        raise ValueError("pooled MGF, pool manifest, and prediction cache counts do not agree")
    pooled_predictions = _read_predictions(predictions, pool_size)
    strata = pool_manifest["stratum_order"]
    mappings = _read_mapping(pool_dir / "row_mapping.csv", strata, pool_size)
    scans: dict[str, list[str]] = {}
    expected_pool_indices: dict[tuple[str | float | int, ...], int] = {}
    for stratum in strata:
        scans[stratum] = _original_scans(
            curated_root,
            stratum,
            mappings[stratum],
            pool_payload_hashes,
            expected_pool_indices,
        )
    if len(expected_pool_indices) != pool_size:
        raise ValueError("source effective keys do not cover every pooled input")
    _validate_pool_counts(pool_manifest, mappings, pool_size)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    try:
        per_stratum: dict[str, dict[str, int]] = {}
        outputs: dict[str, str] = {}
        for stratum in strata:
            relative = f"{stratum}.csv"
            per_stratum[stratum] = _write_stratum(
                staging / relative,
                scans[stratum],
                mappings[stratum],
                pooled_predictions,
            )
            outputs[relative] = str((output_dir / relative).resolve())
        blank_pool = sum(sequence == "" for sequence, _score in pooled_predictions.values())
        mapped_rows = sum(item["rows"] for item in per_stratum.values())
        manifest = {
            "schema_version": SCATTER_SCHEMA_VERSION,
            "producer": {
                "path": "experiments/benchmark/rnova_pool_scatter.py",
            },
            "policy": {
                "candidate_scope": "pooled_discovery_transfer",
                "prediction_rows": "complete_raw_stage_five",
                "fdr_filter": "none",
            },
            "sources": {
                "pool_manifest": str((pool_dir / "manifest.json").resolve()),
                "pooled_prediction": str(predictions.resolve()),
                "prediction_manifest": str(prediction_manifest.resolve()),
                "candidate": str(candidate.resolve()),
                "pin_manifest": str(pin_manifest.resolve()),
                "runtime_manifest": str(runtime_manifest.resolve()),
                "output_runner": str(output_runner.resolve()),
                "native_pin_runner": str(native_pin_runner.resolve()),
                "curated_root": str(curated_root.resolve()),
            },
            "counts": {
                "strata": len(strata),
                "effective_pool_rows": pool_size,
                "mapped_output_rows": mapped_rows,
                "nonblank_prediction_pool_rows": pool_size - blank_pool,
                "blank_prediction_pool_rows": blank_pool,
            },
            "per_stratum": per_stratum,
            "outputs": outputs,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.replace(output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


@app.command("scatter")
def scatter_command(  # noqa: PLR0913 - CLI requires each provenance path explicitly
    pool_dir: Path,
    predictions: Path,
    prediction_manifest: Path,
    candidate: Path,
    pin_manifest: Path,
    runtime_manifest: Path,
    output_runner: Path,
    native_pin_runner: Path,
    curated_root: Path,
    output_dir: Path,
) -> None:
    """Validate and scatter one complete pooled RNoVA stage-five CSV.

    Parameters
    ----------
    pool_dir : pathlib.Path
        Validated discovery-pool directory.
    predictions : pathlib.Path
        Complete raw pooled stage-five CSV.
    prediction_manifest : pathlib.Path
        Cache output manifest for ``predictions``.
    candidate : pathlib.Path
        Pooled-discovery candidate vocabulary.
    pin_manifest : pathlib.Path
        Native discovery pin manifest.
    runtime_manifest : pathlib.Path
        Runtime manifest shared by pinning and prediction.
    output_runner : pathlib.Path
        Packed executor recorded for the complete prediction.
    native_pin_runner : pathlib.Path
        Native runner recorded for discovery pinning.
    curated_root : pathlib.Path
        Original curated PTM cell root.
    output_dir : pathlib.Path
        New destination directory.
    """
    scatter_pool(
        pool_dir,
        predictions,
        prediction_manifest,
        candidate,
        pin_manifest,
        runtime_manifest,
        output_runner,
        native_pin_runner,
        curated_root,
        output_dir,
    )


if __name__ == "__main__":
    app()
