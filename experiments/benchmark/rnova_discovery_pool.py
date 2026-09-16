"""Build a sequence-annotation-blind, deduplicated RNoVA discovery pool from PTM strata."""

import csv
import hashlib
import json
import math
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple, Protocol, TextIO

import h5py
import typer

app = typer.Typer(add_completion=False, help=__doc__)

IDENTITY_FIELDS = (
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
    "rt",
    "precursor_mz_observed",
)
_TEXT_IDENTITY_FIELDS = frozenset(IDENTITY_FIELDS[:3])
_ALIGNMENT_FIELDS = ("spec_idx", "_spec_idx", "precursor_mz", "charge", "rt")
_ALLOWED_HEADERS = ("PEPMASS=", "CHARGE=", "RTINSECONDS=")


class _Digest(Protocol):
    def update(self, data: bytes) -> None: ...

    def hexdigest(self) -> str: ...


class _HdfRow(NamedTuple):
    identity: tuple[str | float, ...]
    precursor_mz: float
    charge: int
    rt: float


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _mgf_blocks(path: Path) -> Iterator[list[str]]:
    block: list[str] | None = None
    with path.open() as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if line == "BEGIN IONS":
                if block is not None:
                    raise ValueError(f"{path}:{line_number}: nested BEGIN IONS")
                block = []
            elif line == "END IONS":
                if block is None:
                    raise ValueError(f"{path}:{line_number}: END IONS without BEGIN IONS")
                yield block
                block = None
            elif block is not None:
                if line:
                    block.append(line)
            elif line:
                raise ValueError(f"{path}:{line_number}: content outside an MGF block")
    if block is not None:
        raise ValueError(f"{path}: unterminated MGF block")


def _header(block: list[str], prefix: str, path: Path, row_index: int) -> str:
    matches = [line.removeprefix(prefix) for line in block if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"{path} row {row_index}: expected one {prefix}, found {len(matches)}")
    return matches[0]


def _validate_mgf_alignment(block: list[str], path: Path, row_index: int, hdf_row: _HdfRow) -> None:
    title = _header(block, "TITLE=", path, row_index)
    match = re.fullmatch(r"Index=(\d+)(?:,.*)?", title)
    if match is None or int(match.group(1)) != row_index:
        raise ValueError(f"{path} row {row_index}: TITLE index is not the aligned row index: {title!r}")
    scans = _header(block, "SCANS=", path, row_index)
    if scans != str(row_index):
        raise ValueError(f"{path} row {row_index}: SCANS is not the aligned row index: {scans!r}")

    expected_headers = {
        "PEPMASS=": f"{hdf_row.precursor_mz!r}",
        "CHARGE=": f"{hdf_row.charge}+",
    }
    if hdf_row.rt > 0:
        expected_headers["RTINSECONDS="] = f"{hdf_row.rt!r}"
    for prefix, expected in expected_headers.items():
        actual = _header(block, prefix, path, row_index)
        if actual != expected:
            raise ValueError(f"{path} row {row_index}: {prefix} expected {expected!r}, found {actual!r}")


def _validate_peak(line: str, path: Path, row_index: int) -> None:
    fields = line.split()
    if len(fields) != 2:
        raise ValueError(f"{path} row {row_index}: unsupported label-blind MGF field {line!r}")
    try:
        float(fields[0])
        float(fields[1])
    except ValueError as error:
        raise ValueError(f"{path} row {row_index}: malformed peak {line!r}") from error


def _spectral_payload(block: list[str], path: Path, row_index: int, hdf_row: _HdfRow) -> list[str]:
    _validate_mgf_alignment(block, path, row_index, hdf_row)

    payload: list[str] = []
    header_counts = dict.fromkeys(_ALLOWED_HEADERS, 0)
    peaks = 0
    for line in block:
        if line.startswith(("TITLE=", "SCANS=", "SEQ=")):
            continue
        prefix = next((candidate for candidate in _ALLOWED_HEADERS if line.startswith(candidate)), None)
        if prefix is not None:
            header_counts[prefix] += 1
            payload.append(line)
            continue
        _validate_peak(line, path, row_index)
        peaks += 1
        payload.append(line)

    for required in ("PEPMASS=", "CHARGE="):
        if header_counts[required] != 1:
            raise ValueError(f"{path} row {row_index}: expected one {required}, found {header_counts[required]}")
    if header_counts["RTINSECONDS="] > 1:
        raise ValueError(f"{path} row {row_index}: repeated RTINSECONDS")
    if peaks == 0:
        raise ValueError(f"{path} row {row_index}: spectrum has no peaks")
    if hdf_row.rt <= 0 and header_counts["RTINSECONDS="]:
        raise ValueError(f"{path} row {row_index}: RTINSECONDS must be absent for non-positive HDF rt")
    return payload


def _decode_identity_value(field: str, value: object, path: Path, row_index: int) -> str | float:
    if hasattr(value, "item"):
        value = value.item()
    if field in _TEXT_IDENTITY_FIELDS:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not isinstance(value, str) or not value:
            raise ValueError(f"{path} row {row_index}: empty source identity field {field}")
        return value
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{path} row {row_index}: non-finite source identity field {field}")
    return number


def _hdf_rows(path: Path) -> Iterator[_HdfRow]:
    with h5py.File(path, "r") as handle:
        group_path = "library/precursor_df"
        if group_path not in handle:
            raise ValueError(f"{path}: missing HDF group {group_path}")
        group = handle[group_path]
        required_fields = (*IDENTITY_FIELDS, *_ALIGNMENT_FIELDS)
        missing = [field for field in required_fields if field not in group]
        if missing:
            raise ValueError(f"{path}: missing source identity fields: {', '.join(missing)}")
        lengths = {field: len(group[field]) for field in required_fields}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{path}: source identity columns have unequal lengths: {lengths}")
        for row_index, values in enumerate(zip(*(group[field] for field in required_fields), strict=True)):
            identity_values = values[: len(IDENTITY_FIELDS)]
            identity = tuple(
                _decode_identity_value(field, value, path, row_index)
                for field, value in zip(IDENTITY_FIELDS, identity_values, strict=True)
            )
            spec_idx, original_spec_idx, precursor_mz, charge, rt = (
                value.item() if hasattr(value, "item") else value for value in values[len(IDENTITY_FIELDS) :]
            )
            if int(spec_idx) != row_index or int(original_spec_idx) != row_index:
                raise ValueError(
                    f"{path} row {row_index}: spec_idx/_spec_idx must both equal the aligned row index, "
                    f"found {spec_idx!r}/{original_spec_idx!r}"
                )
            yield _HdfRow(identity, float(precursor_mz), int(charge), float(rt))


def _write_pool_block(handle: TextIO, pool_index: int, payload: list[str]) -> None:
    handle.write("BEGIN IONS\n")
    handle.write(f"TITLE=Index={pool_index},SourceFile=rnova_discovery_pool\n")
    handle.write(f"SCANS={pool_index}\n")
    handle.writelines(f"{line}\n" for line in payload)
    handle.write("END IONS\n\n")


def _pool_index(  # noqa: PLR0913 - conflict diagnostics need both source coordinates
    effective_key: tuple[str | float | int, ...],
    payload: list[str],
    seen: dict[tuple[str | float | int, ...], tuple[int, str]],
    pool_handle: TextIO,
    stratum: str,
    row_index: int,
) -> int:
    payload_sha256 = _json_sha256(payload)
    existing = seen.get(effective_key)
    if existing is None:
        pool_index = len(seen)
        seen[effective_key] = (pool_index, payload_sha256)
        _write_pool_block(pool_handle, pool_index, payload)
        return pool_index
    pool_index, expected_sha256 = existing
    if payload_sha256 != expected_sha256:
        raise ValueError(
            f"conflicting spectral payload for effective input {effective_key!r}: {stratum} row {row_index}"
        )
    return pool_index


def _validate_physical_peaks(
    identity: tuple[str | float, ...],
    payload: list[str],
    physical_peak_hashes: dict[tuple[str | float, ...], str],
    stratum: str,
    row_index: int,
) -> None:
    peaks = [line for line in payload if not line.startswith(_ALLOWED_HEADERS)]
    peak_sha256 = _json_sha256(peaks)
    expected_sha256 = physical_peak_hashes.setdefault(identity, peak_sha256)
    if peak_sha256 != expected_sha256:
        raise ValueError(
            f"conflicting spectral payload: conflicting peaks for physical identity {identity!r}: "
            f"{stratum} row {row_index}"
        )


def _validate_pool_references(
    seen: dict[tuple[str | float | int, ...], tuple[int, str]], referenced_indices: set[int]
) -> None:
    expected_indices = set(range(len(seen)))
    actual_indices = {pool_index for pool_index, _payload_hash in seen.values()}
    if actual_indices != expected_indices or referenced_indices != expected_indices:
        raise RuntimeError("pool indices must be contiguous and every pool entry must be referenced")


def _process_stratum(  # noqa: PLR0913 - all arguments are explicit streaming state
    record: dict,
    cell_root: Path,
    pool_handle: TextIO,
    mapping_handle: TextIO,
    seen: dict[tuple[str | float | int, ...], tuple[int, str]],
    physical_hypotheses: dict[tuple[str | float, ...], set[tuple[float, int]]],
    physical_peak_hashes: dict[tuple[str | float, ...], str],
    referenced_indices: set[int],
    identity_order_digest: _Digest,
    effective_input_order_digest: _Digest,
    inputs: dict[str, str],
) -> dict[str, int]:
    stratum = record["stratum"]
    hdf_path = cell_root / "hdf" / f"{stratum}.hdf"
    mgf_path = cell_root / "mgf" / f"{stratum}.mgf"
    inputs[f"hdf/{stratum}.hdf"] = _sha256(hdf_path)
    inputs[f"mgf/{stratum}.mgf"] = _sha256(mgf_path)
    mapping_writer = csv.writer(mapping_handle)
    row_count = 0
    stratum_physical: set[tuple[str | float, ...]] = set()
    stratum_effective: set[tuple[str | float | int, ...]] = set()
    for row_index, (hdf_row, block) in enumerate(zip(_hdf_rows(hdf_path), _mgf_blocks(mgf_path), strict=True)):
        identity, precursor_mz, charge, _rt = hdf_row
        identity_order_digest.update(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode())
        identity_order_digest.update(b"\n")
        payload = _spectral_payload(block, mgf_path, row_index, hdf_row)
        _validate_physical_peaks(identity, payload, physical_peak_hashes, stratum, row_index)
        hypothesis = (precursor_mz, charge)
        effective_key = (*identity, *hypothesis)
        effective_input_order_digest.update(
            json.dumps(effective_key, ensure_ascii=False, separators=(",", ":")).encode()
        )
        effective_input_order_digest.update(b"\n")
        pool_index = _pool_index(effective_key, payload, seen, pool_handle, stratum, row_index)
        mapping_writer.writerow([stratum, row_index, pool_index, *identity, precursor_mz, charge])
        physical_hypotheses.setdefault(identity, set()).add(hypothesis)
        referenced_indices.add(pool_index)
        stratum_physical.add(identity)
        stratum_effective.add(effective_key)
        row_count += 1
    expected_rows = int(record["psms_emitted"])
    if row_count != expected_rows:
        raise ValueError(f"{stratum}: aligned rows {row_count} != metadata {expected_rows}")
    return {
        "mapped_rows": row_count,
        "physical_identities": len(stratum_physical),
        "effective_inputs": len(stratum_effective),
    }


def build_pool(cell_root: Path, output_dir: Path) -> None:
    """Build one deduplicated, sequence-annotation-blind MGF and a scatter mapping.

    Physical spectra are identified by their source project, partition, raw file,
    retention time, and observed precursor m/z from the row-aligned HDF. The emitted
    theoretical precursor m/z and charge remain part of the effective inference input,
    so alternative precursor hypotheses for one physical spectrum are preserved.

    Parameters
    ----------
    cell_root : pathlib.Path
        PTM holdout root containing ``metadata.json``, ``hdf/``, and ``mgf/``.
    output_dir : pathlib.Path
        New directory that will receive the pool, mapping, and manifest.

    Raises
    ------
    FileExistsError
        If the output or its staging directory already exists.
    ValueError
        If identity, row alignment, or duplicate-payload validation fails.
    """
    metadata_path = cell_root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    records = sorted((record for record in metadata["manifest"] if record["built"]), key=lambda row: row["stratum"])
    strata = [record["stratum"] for record in records]
    if len(strata) != len(set(strata)):
        raise ValueError("metadata manifest contains duplicate built strata")
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    staging = output_dir.with_name(output_dir.name + ".building")
    if staging.exists():
        raise FileExistsError(f"staging directory already exists: {staging}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    pool_path = staging / "discovery_pool.mgf"
    mapping_path = staging / "row_mapping.csv"
    inputs = {"metadata.json": _sha256(metadata_path)}
    seen: dict[tuple[str | float | int, ...], tuple[int, str]] = {}
    physical_hypotheses: dict[tuple[str | float, ...], set[tuple[float, int]]] = {}
    physical_peak_hashes: dict[tuple[str | float, ...], str] = {}
    referenced_indices: set[int] = set()
    identity_order_digest = hashlib.sha256()
    effective_input_order_digest = hashlib.sha256()
    mapped_rows = 0
    per_stratum: dict[str, dict[str, int]] = {}

    try:
        with pool_path.open("w") as pool_handle, mapping_path.open("w", newline="") as mapping_handle:
            mapping_writer = csv.writer(mapping_handle)
            mapping_writer.writerow(
                ["stratum", "row_index", "pool_index", *IDENTITY_FIELDS, "effective_pepmass", "effective_charge"]
            )
            for record in records:
                stratum_counts = _process_stratum(
                    record,
                    cell_root,
                    pool_handle,
                    mapping_handle,
                    seen,
                    physical_hypotheses,
                    physical_peak_hashes,
                    referenced_indices,
                    identity_order_digest,
                    effective_input_order_digest,
                    inputs,
                )
                per_stratum[record["stratum"]] = stratum_counts
                mapped_rows += stratum_counts["mapped_rows"]

        _validate_pool_references(seen, referenced_indices)

        manifest = {
            "schema_version": 2,
            "producer": {
                "path": "experiments/benchmark/rnova_discovery_pool.py",
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "source_root": str(cell_root.resolve()),
            "identity_fields": list(IDENTITY_FIELDS),
            "policy": {
                "annotation_blindness": "sequence_annotation_blind",
                "omitted_source_mgf_fields": ["SEQ"],
                "reindexed_source_mgf_fields": ["TITLE", "SCANS"],
                "precursor": "preserve_source_mgf_theoretical_pepmass_and_charge_as_effective_input",
                "deduplication": "physical_identity_plus_effective_pepmass_plus_effective_charge",
                "physical_identity_validation": "exact_peak_payload_across_all_precursor_hypotheses",
                "effective_input_validation": "exact_complete_payload_for_duplicate_effective_inputs",
            },
            "stratum_order": strata,
            "stratum_order_sha256": _json_sha256(strata),
            "source_identity_order_sha256": identity_order_digest.hexdigest(),
            "effective_input_order_sha256": effective_input_order_digest.hexdigest(),
            "mapped_rows": mapped_rows,
            "physical_identities": len(physical_hypotheses),
            "effective_inputs": len(seen),
            "multi_hypothesis_physical_identities": sum(
                len(hypotheses) > 1 for hypotheses in physical_hypotheses.values()
            ),
            "duplicate_rows": mapped_rows - len(seen),
            "per_stratum": per_stratum,
            "inputs": dict(sorted(inputs.items())),
            "outputs": {
                "discovery_pool.mgf": _sha256(pool_path),
                "row_mapping.csv": _sha256(mapping_path),
            },
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.replace(output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


@app.command("build")
def build_command(
    cell_root: Path = typer.Argument(..., help="PTM holdout root containing metadata, HDFs, and MGFs"),
    output_dir: Path = typer.Argument(..., help="New output directory to create"),
) -> None:
    """Build the pooled discovery MGF and its row-scatter mapping."""
    build_pool(cell_root, output_dir)


if __name__ == "__main__":
    app()
