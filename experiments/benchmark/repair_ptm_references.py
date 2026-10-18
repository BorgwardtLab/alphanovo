"""Stage and apply evidence-backed repairs to derived PTM reference annotations."""

import json
import shutil
import tarfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import h5py
import numpy as np
import pyarrow as pa
import typer
from alphabase.peptide.precursor import get_mod_seq_charge_hash, get_mod_seq_hash
from datasets import Dataset

from alphanovo.utils.arrow_splits import write_arrow_stream
from experiments.benchmark.scoring_validation import annotation_masses

_Q_PYRO = "Gln->pyro-Glu@Q^Any_N-term"
_E_PYRO = "Glu->pyro-Glu@E^Any_N-term"
_HSE = "Met->Hse@M^Any_C-term"
_INTERNAL_M_SHIFT = "MassShift:-29.992806@M"
_RESTORE_E_PYRO = "restore_e_pyro"
_RETAIN_INTERNAL_M = "retain_internal_m_mass_shift"
RepairReason = Literal["restore_e_pyro", "retain_internal_m_mass_shift"]
_ANNOTATION_COLUMNS = (
    "sequence",
    "mods",
    "mod_sites",
    "charge",
    "mod_seq_hash",
    "mod_seq_charge_hash",
)
_IDENTITY_COLUMNS = (
    "metadata_project_name",
    "metadata_partition_name",
    "metadata_raw_name",
    "sequence",
    "charge",
    "precursor_mz",
    "rt",
)
_SOURCE_COLUMNS = (*_IDENTITY_COLUMNS, "mods", "mod_sites", "mod_seq_hash", "mod_seq_charge_hash")
_SCAN_COLUMNS = tuple(dict.fromkeys((*_ANNOTATION_COLUMNS, *_IDENTITY_COLUMNS)))
_MUTABLE_ANNOTATION_COLUMNS = ("mods", "mod_seq_hash", "mod_seq_charge_hash")
_HDF_MUTABLE_DATASETS = frozenset(f"library/precursor_df/{column}" for column in _MUTABLE_ANNOTATION_COLUMNS)

app = typer.Typer(add_completion=False, help=__doc__)


@dataclass(frozen=True)
class RowPatch:
    """One derived reference row whose annotation was repaired."""

    stratum: str
    row: int
    sequence: str
    charge: int
    old_mods: str
    new_mods: str
    mod_sites: str
    old_mod_seq_hash: int
    new_mod_seq_hash: int
    old_mod_seq_charge_hash: int
    new_mod_seq_charge_hash: int
    reason: RepairReason


@dataclass(frozen=True)
class _PendingEvidence:
    patch: RowPatch
    identity: tuple[str, str, str, str, int, float, float]


@dataclass
class _StageArtifacts:
    pending: list[_PendingEvidence]
    inputs: list[str]
    mgf_paths: dict[str, str]
    affected_files: list[str]
    counts: Counter[str]


@dataclass
class _StageContext:
    cell_root: Path
    source_root: Path
    metadata: dict[str, Any]
    merges: dict[str, str]
    active_manifest: dict[str, dict[str, Any]]


def _require_columns(table: pa.Table, required: tuple[str, ...]) -> None:
    missing = sorted(set(required) - set(table.column_names))
    if missing:
        raise ValueError(f"Arrow table is missing required columns: {missing}")


def _read_arrow(path: Path) -> pa.Table:
    with pa.memory_map(str(path), "r") as handle:
        return pa.ipc.open_stream(handle).read_all()


def _write_arrow(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_arrow_stream(path, table)


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode()
    return value


def _identity(values: dict[str, list[Any]], row: int) -> tuple[str, str, str, str, int, float, float]:
    return (
        str(values["metadata_project_name"][row]),
        str(values["metadata_partition_name"][row]),
        str(values["metadata_raw_name"][row]),
        str(values["sequence"][row]),
        int(values["charge"][row]),
        float(values["precursor_mz"][row]),
        float(values["rt"][row]),
    )


def _mapped_mods(mods: str, merges: dict[str, str]) -> str:
    return ";".join(merges.get(token, token) for token in mods.split(";")) if mods else ""


def _require_arrow_hdf_annotations(table: pa.Table, hdf_path: Path) -> None:
    with h5py.File(hdf_path, "r") as handle:
        precursor = handle["library/precursor_df"]
        if len(precursor["sequence"]) != table.num_rows:
            raise ValueError(f"Arrow/HDF row count mismatch: {hdf_path}")
        for name in _ANNOTATION_COLUMNS:
            if name not in precursor:
                raise ValueError(f"HDF is missing annotation column {name!r}: {hdf_path}")
            arrow_values = table.column(name).to_pylist()
            hdf_values = [_decode(value) for value in precursor[name][:]]
            if arrow_values != hdf_values:
                raise ValueError(f"Arrow/HDF annotation mismatch in {name!r}: {hdf_path}")


def _write_hdf_annotations(path: Path, table: pa.Table) -> None:
    with h5py.File(path, "r+") as handle:
        precursor = handle["library/precursor_df"]
        precursor["mods"][:] = np.asarray(table.column("mods").to_pylist(), dtype=object)
        precursor["mod_seq_hash"][:] = np.asarray(table.column("mod_seq_hash").to_pylist(), dtype=np.uint64)
        precursor["mod_seq_charge_hash"][:] = np.asarray(
            table.column("mod_seq_charge_hash").to_pylist(), dtype=np.uint64
        )


def _dataset_paths(handle: h5py.File) -> list[str]:
    paths: list[str] = []

    def collect(name: str, value: h5py.Group | h5py.Dataset) -> None:
        if isinstance(value, h5py.Dataset):
            paths.append(name)

    handle.visititems(collect)
    return sorted(paths)


def _require_dataset_equal(left: h5py.Dataset, right: h5py.Dataset, name: str) -> None:
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError(f"HDF dataset structure changed: {name}")
    if not left.shape:
        if left[()] != right[()]:
            raise ValueError(f"HDF dataset changed: {name}")
        return
    step = 1_000_000
    for start in range(0, left.shape[0], step):
        left_values = left[start : start + step]
        right_values = right[start : start + step]
        equal = (
            np.array_equal(left_values, right_values, equal_nan=True)
            if left_values.dtype.kind in "fc"
            else np.array_equal(left_values, right_values)
        )
        if not equal:
            raise ValueError(f"HDF dataset changed: {name}")


def _require_staged_hdf(original: Path, staged: Path, repaired: pa.Table) -> None:
    with h5py.File(original, "r") as left, h5py.File(staged, "r") as right:
        left_paths = _dataset_paths(left)
        if left_paths != _dataset_paths(right):
            raise ValueError(f"HDF dataset roster changed: {original}")
        for name in left_paths:
            if name in _HDF_MUTABLE_DATASETS:
                column = name.rsplit("/", 1)[1]
                expected = repaired.column(column).to_pylist()
                observed = [_decode(value) for value in right[name][:]]
                if observed != expected:
                    raise ValueError(f"staged HDF annotation mismatch in {column!r}: {staged}")
            else:
                _require_dataset_equal(left[name], right[name], name)


def _require_staged_arrow(original: pa.Table, repaired: pa.Table, staged_path: Path) -> None:
    staged = _read_arrow(staged_path)
    if staged.schema != original.schema or staged.num_rows != original.num_rows:
        raise ValueError(f"staged Arrow structure changed: {staged_path}")
    for name in original.column_names:
        expected = repaired.column(name) if name in _MUTABLE_ANNOTATION_COLUMNS else original.column(name)
        if not staged.column(name).equals(expected):
            raise ValueError(f"staged Arrow column changed unexpectedly: {name}")


def _single_arrow_shard(directory: Path) -> Path:
    shards = sorted(directory.glob("data-*.arrow"))
    if len(shards) != 1:
        raise ValueError(f"expected exactly one Arrow shard in {directory}, found {len(shards)}")
    return shards[0]


def _validate_source_match(
    item: _PendingEvidence,
    batch: dict[str, list[Any]],
    row: int,
    location: tuple[Path, int],
    merges: dict[str, str],
) -> dict[str, Any]:
    shard_path, source_row = location
    source_mods = str(batch["mods"][row] or "")
    source_sites = str(batch["mod_sites"][row] or "")
    source_hash = int(batch["mod_seq_hash"][row])
    source_charge_hash = int(batch["mod_seq_charge_hash"][row])
    expected_hash = int(get_mod_seq_hash(item.identity[3], source_mods, source_sites))
    expected_charge_hash = int(get_mod_seq_charge_hash(item.identity[3], source_mods, source_sites, item.identity[4]))
    if source_hash != expected_hash or source_charge_hash != expected_charge_hash:
        raise ValueError(f"source annotation-derived hash mismatch: {shard_path}:{source_row}")
    patch = item.patch
    if source_sites != patch.mod_sites or _mapped_mods(source_mods, merges) != patch.old_mods:
        raise ValueError(f"source annotation does not explain curated row: {patch.stratum}:{patch.row}")
    if source_hash != patch.old_mod_seq_hash or source_charge_hash != patch.old_mod_seq_charge_hash:
        raise ValueError(f"curated hashes do not match source row: {patch.stratum}:{patch.row}")
    return {
        "shard": shard_path.name,
        "row": source_row,
        "mods": source_mods,
        "mod_sites": source_sites,
        "mod_seq_hash": source_hash,
        "mod_seq_charge_hash": source_charge_hash,
    }


def _scan_source_shard(
    shard_path: Path,
    pending: list[_PendingEvidence],
    by_identity: dict[tuple[str, str, str, str, int, float, float], list[int]],
    matches: list[list[dict[str, Any]]],
    merges: dict[str, str],
) -> None:
    dataset = Dataset.from_file(str(shard_path)).select_columns(list(_SOURCE_COLUMNS))
    offset = 0
    for batch in dataset.iter(batch_size=10_000):
        for row in range(len(batch["sequence"])):
            target_indices = by_identity.get(_identity(batch, row), [])
            for target_index in target_indices:
                matches[target_index].append(
                    _validate_source_match(pending[target_index], batch, row, (shard_path, offset + row), merges)
                )
        offset += len(batch["sequence"])


def _unique_source_rows(
    pending: list[_PendingEvidence],
    matches: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for item, candidates in zip(pending, matches, strict=True):
        if len(candidates) != 1:
            raise ValueError(
                f"expected one source row for {item.patch.stratum}:{item.patch.row}, found {len(candidates)}"
            )
        evidence.append(candidates[0])
    return evidence


def _source_evidence(
    source_root: Path,
    pending: list[_PendingEvidence],
    merges: dict[str, str],
) -> tuple[list[dict[str, Any]], list[str]]:
    by_identity: dict[tuple[str, str, str, str, int, float, float], list[int]] = {}
    for index, item in enumerate(pending):
        by_identity.setdefault(item.identity, []).append(index)
    matches: list[list[dict[str, Any]]] = [[] for _ in pending]
    shard_paths = sorted(source_root.glob("data-*.arrow"))
    if not shard_paths:
        raise FileNotFoundError(f"no source Arrow shards in {source_root}")
    for shard_path in shard_paths:
        _scan_source_shard(shard_path, pending, by_identity, matches, merges)

    evidence = _unique_source_rows(pending, matches)
    matched_shards = sorted({source["shard"] for source in evidence})
    return evidence, matched_shards


def repair_table_annotations(table: pa.Table, stratum: str) -> tuple[pa.Table, list[RowPatch]]:
    """Repair the two approved annotation defects in one stratum table.

    Parameters
    ----------
    table : pyarrow.Table
        Curated stratum table retaining upstream annotation-derived hashes.
    stratum : str
        Stable stratum identifier recorded in each patch.

    Returns
    -------
    tuple[pyarrow.Table, list[RowPatch]]
        Table with repaired annotations and recalculated Alphabase hashes, plus its row patches.

    Raises
    ------
    ValueError
        If an annotation remains chemically invalid or a row requires more than one approved
        repair. Annotation-derived keys are checked against source rows during staging.
    """
    _require_columns(table, _ANNOTATION_COLUMNS)
    columns = table.select(_ANNOTATION_COLUMNS).to_pydict()
    repaired_mods: list[str] = []
    repaired_hashes: list[int] = []
    repaired_charge_hashes: list[int] = []
    patches: list[RowPatch] = []

    for row in range(table.num_rows):
        sequence = str(columns["sequence"][row])
        old_mods = str(columns["mods"][row] or "")
        mod_sites = str(columns["mod_sites"][row] or "")
        charge = int(columns["charge"][row])
        old_hash = int(columns["mod_seq_hash"][row])
        old_charge_hash = int(columns["mod_seq_charge_hash"][row])

        tokens = old_mods.split(";") if old_mods else []
        sites = mod_sites.split(";") if mod_sites else []
        if len(tokens) != len(sites):
            raise ValueError(f"{stratum} row {row}: modification/site cardinality mismatch")
        reasons: list[str] = []
        for index, (token, site_text) in enumerate(zip(tokens, sites, strict=True)):
            site = int(site_text)
            if token == _Q_PYRO and sequence.startswith("E") and site == 1:
                tokens[index] = _E_PYRO
                reasons.append(_RESTORE_E_PYRO)
            elif token == _HSE and 1 <= site < len(sequence) and sequence[site - 1] == "M":
                tokens[index] = _INTERNAL_M_SHIFT
                reasons.append(_RETAIN_INTERNAL_M)
        if len(reasons) > 1:
            raise ValueError(f"{stratum} row {row}: multiple approved repairs on one row")

        new_mods = ";".join(tokens)
        annotation_masses(sequence, new_mods, mod_sites)
        if reasons:
            new_hash = int(get_mod_seq_hash(sequence, new_mods, mod_sites))
            new_charge_hash = int(get_mod_seq_charge_hash(sequence, new_mods, mod_sites, charge))
        else:
            new_hash = old_hash
            new_charge_hash = old_charge_hash
        repaired_mods.append(new_mods)
        repaired_hashes.append(new_hash)
        repaired_charge_hashes.append(new_charge_hash)
        if reasons:
            patches.append(
                RowPatch(
                    stratum=stratum,
                    row=row,
                    sequence=sequence,
                    charge=charge,
                    old_mods=old_mods,
                    new_mods=new_mods,
                    mod_sites=mod_sites,
                    old_mod_seq_hash=old_hash,
                    new_mod_seq_hash=new_hash,
                    old_mod_seq_charge_hash=old_charge_hash,
                    new_mod_seq_charge_hash=new_charge_hash,
                    reason=reasons[0],
                )
            )

    repaired = table
    for name, values in (
        ("mods", repaired_mods),
        ("mod_seq_hash", repaired_hashes),
        ("mod_seq_charge_hash", repaired_charge_hashes),
    ):
        index = repaired.schema.get_field_index(name)
        repaired = repaired.set_column(index, name, pa.array(values, type=repaired.schema.field(index).type))
    return repaired, patches


def _active_manifest(metadata: dict[str, Any], cell_root: Path) -> dict[str, dict[str, Any]]:
    manifest_rows = metadata.get("manifest")
    if not isinstance(manifest_rows, list):
        raise TypeError("metadata manifest is missing or invalid")
    active_rows = [row for row in manifest_rows if row.get("built") is True]
    active = {str(row["stratum"]): row for row in active_rows}
    if len(active) != len(active_rows):
        raise ValueError("metadata manifest contains duplicate active strata")
    expected = set(active)
    declared = {str(row["stratum"]) for row in manifest_rows}
    arrow_roster = {path.name for path in (cell_root / "arrow").iterdir() if path.is_dir()}
    exact_rosters = {
        "HDF": {path.stem for path in (cell_root / "hdf").glob("*.hdf")},
        "MGF": {path.stem for path in (cell_root / "mgf").glob("*.mgf")},
    }
    differences = {name: sorted(roster ^ expected) for name, roster in exact_rosters.items() if roster != expected}
    arrow_difference = (expected - arrow_roster) | (arrow_roster - declared)
    if arrow_difference:
        differences["Arrow"] = sorted(arrow_difference)
    if differences:
        raise ValueError(f"active manifest artifact roster mismatch: {differences}")
    return active


def _stage_context(cell_root: Path) -> _StageContext:
    metadata_path = cell_root / "metadata.json"
    manifest_path = cell_root / "manifest.csv"
    if not metadata_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"cell metadata or manifest is missing: {cell_root}")
    metadata = json.loads(metadata_path.read_text())
    source_root = Path(metadata["source"])
    if not source_root.is_absolute():
        source_root = cell_root / source_root
    merges = metadata.get("isobaric_merges")
    if not isinstance(merges, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in merges.items()
    ):
        raise ValueError("metadata isobaric_merges is missing or invalid")
    return _StageContext(
        cell_root=cell_root,
        source_root=source_root.resolve(),
        metadata=metadata,
        merges=merges,
        active_manifest=_active_manifest(metadata, cell_root),
    )


def _project_arrow(path: Path) -> pa.Table:
    return Dataset.from_file(str(path)).select_columns(list(_SCAN_COLUMNS)).data.table


def _apply_repaired_columns(table: pa.Table, repaired_annotations: pa.Table) -> pa.Table:
    if table.num_rows != repaired_annotations.num_rows:
        raise ValueError("full and projected Arrow row counts differ")
    for name in _MUTABLE_ANNOTATION_COLUMNS:
        index = table.schema.get_field_index(name)
        table = table.set_column(index, name, repaired_annotations.column(name))
    return table


def _stage_stratum(context: _StageContext, building: Path, stratum: str, artifacts: _StageArtifacts) -> None:
    arrow_path = _single_arrow_shard(context.cell_root / "arrow" / stratum)
    projected = _project_arrow(arrow_path)
    repaired_projection, patches = repair_table_annotations(projected, stratum)
    if not patches:
        return
    hdf_path = context.cell_root / "hdf" / f"{stratum}.hdf"
    mgf_path = context.cell_root / "mgf" / f"{stratum}.mgf"
    _require_arrow_hdf_annotations(projected, hdf_path)

    original = _read_arrow(arrow_path)
    repaired = _apply_repaired_columns(original, repaired_projection)
    relative_arrow = arrow_path.relative_to(context.cell_root).as_posix()
    relative_hdf = hdf_path.relative_to(context.cell_root).as_posix()
    relative_mgf = mgf_path.relative_to(context.cell_root).as_posix()
    artifacts.inputs.extend((relative_arrow, relative_hdf, relative_mgf))
    artifacts.mgf_paths[stratum] = relative_mgf

    staged_arrow = building / relative_arrow
    staged_hdf = building / relative_hdf
    _write_arrow(staged_arrow, repaired)
    staged_hdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(hdf_path, staged_hdf)
    _write_hdf_annotations(staged_hdf, repaired)
    _require_staged_arrow(original, repaired, staged_arrow)
    _require_staged_hdf(hdf_path, staged_hdf, repaired)
    artifacts.affected_files.extend((relative_arrow, relative_hdf))

    identities = projected.select(_IDENTITY_COLUMNS).to_pydict()
    for patch in patches:
        artifacts.pending.append(_PendingEvidence(patch=patch, identity=_identity(identities, patch.row)))
        artifacts.counts[patch.reason] += 1


def _require_repair_counts(
    artifacts: _StageArtifacts,
    expected_pyro: int,
    expected_internal_m: int,
) -> tuple[dict[str, int], dict[str, int]]:
    observed = {
        _RESTORE_E_PYRO: artifacts.counts[_RESTORE_E_PYRO],
        _RETAIN_INTERNAL_M: artifacts.counts[_RETAIN_INTERNAL_M],
    }
    expected = {_RESTORE_E_PYRO: expected_pyro, _RETAIN_INTERNAL_M: expected_internal_m}
    if observed != expected:
        raise ValueError(f"repair counts differ from expectation: observed={observed}, expected={expected}")
    return observed, expected


def _patch_payload(
    pending: list[_PendingEvidence],
    source_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for item, source in zip(pending, source_rows, strict=True):
        payload = asdict(item.patch)
        payload["source"] = source
        payloads.append(payload)
    return payloads


def _write_stage_records(
    context: _StageContext,
    building: Path,
    artifacts: _StageArtifacts,
    observed: dict[str, int],
    expected: dict[str, int],
) -> None:
    source_rows, source_shards = _source_evidence(context.source_root, artifacts.pending, context.merges)
    for row in context.metadata["manifest"]:
        row.pop("hdf_sha256", None)
        row.pop("mgf_sha256", None)
    context.metadata["reference_repair"] = {
        "schema_version": 2,
        "record": "reference_repair.json",
        "counts": observed,
    }
    (building / "metadata.json").write_text(json.dumps(context.metadata, indent=1))
    output_names = sorted([*artifacts.affected_files, "metadata.json"])
    report = {
        "schema_version": 2,
        "cell_root": str(context.cell_root),
        "source_root": str(context.source_root),
        "producer": {
            "path": str(Path(__file__).resolve()),
        },
        "expected_counts": expected,
        "counts": observed,
        "allowed_changes": {
            "arrow_columns": list(_MUTABLE_ANNOTATION_COLUMNS),
            "hdf_datasets": sorted(_HDF_MUTABLE_DATASETS),
        },
        "inputs": sorted(artifacts.inputs),
        "source_shards": source_shards,
        "outputs": output_names,
        "unchanged": {
            "manifest.csv": "manifest.csv",
            "mgf": dict(sorted(artifacts.mgf_paths.items())),
        },
        "output_files": sorted([*output_names, "reference_repair.json"]),
        "patches": _patch_payload(artifacts.pending, source_rows),
    }
    (building / "reference_repair.json").write_text(json.dumps(report, indent=1))


def stage_repair(
    cell_root: Path,
    output_root: Path,
    *,
    expected_pyro: int,
    expected_internal_m: int,
) -> Path:
    """Build a private, verified patch set without modifying the curated cell.

    The expected counts are required per invocation so a different cohort cannot silently inherit
    these cell-specific cardinalities.
    """
    cell_root = cell_root.resolve()
    output_root = output_root.resolve()
    if expected_pyro < 0 or expected_internal_m < 0:
        raise ValueError("expected repair counts must be nonnegative")
    if output_root.exists():
        raise FileExistsError(f"staged output already exists: {output_root}")
    building = output_root.with_name(output_root.name + ".building")
    if building.exists():
        raise FileExistsError(f"staging transaction already exists: {building}")
    context = _stage_context(cell_root)
    artifacts = _StageArtifacts(
        pending=[],
        inputs=["metadata.json", "manifest.csv"],
        mgf_paths={},
        affected_files=[],
        counts=Counter(),
    )

    building.mkdir(parents=True)
    try:
        for stratum in sorted(context.active_manifest):
            _stage_stratum(context, building, stratum, artifacts)
        observed, expected = _require_repair_counts(artifacts, expected_pyro, expected_internal_m)
        _write_stage_records(context, building, artifacts, observed, expected)
        building.replace(output_root)
    except Exception:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return output_root / "reference_repair.json"


def _safe_relative_path(text: str) -> Path:
    value = PurePosixPath(text)
    if value.is_absolute() or not value.parts or ".." in value.parts:
        raise ValueError(f"unsafe attested path: {text!r}")
    return Path(*value.parts)


def _require_repair_semantics(cell_root: Path, staged_root: Path, report: dict[str, Any]) -> None:
    context = _stage_context(cell_root)
    observed: list[dict[str, Any]] = []
    output_names = {"metadata.json"}
    for stratum in sorted(context.active_manifest):
        arrow_path = _single_arrow_shard(cell_root / "arrow" / stratum)
        original = _project_arrow(arrow_path)
        repaired, patches = repair_table_annotations(original, stratum)
        if not patches:
            continue
        relative_arrow = arrow_path.relative_to(cell_root).as_posix()
        relative_hdf = f"hdf/{stratum}.hdf"
        output_names.update((relative_arrow, relative_hdf))
        staged = _project_arrow(staged_root / relative_arrow)
        if not staged.equals(repaired):
            raise ValueError(f"staged Arrow repair differs from approved corrections: {stratum}")
        _require_arrow_hdf_annotations(original, cell_root / relative_hdf)
        _require_arrow_hdf_annotations(repaired, staged_root / relative_hdf)
        observed.extend(asdict(patch) for patch in patches)
    declared = [{key: value for key, value in patch.items() if key != "source"} for patch in report["patches"]]
    if observed != declared or output_names != set(report["outputs"]):
        raise ValueError("staged repair does not match current reference corrections")
    counts = {
        reason: sum(patch["reason"] == reason for patch in observed) for reason in (_RESTORE_E_PYRO, _RETAIN_INTERNAL_M)
    }
    if counts != report["counts"] or counts != report["expected_counts"]:
        raise ValueError("repair counts disagree with current reference corrections")
    metadata = json.loads((staged_root / "metadata.json").read_text())
    expected_metadata = context.metadata
    for row in expected_metadata["manifest"]:
        row.pop("hdf_sha256", None)
        row.pop("mgf_sha256", None)
    expected_metadata["reference_repair"] = {
        "schema_version": 2,
        "record": "reference_repair.json",
        "counts": report["counts"],
    }
    if metadata != expected_metadata:
        raise ValueError("staged metadata changes fields outside the repair record")


def _require_staged_outputs(staged_root: Path, report: dict[str, Any]) -> list[str]:
    output_files = report.get("output_files")
    if not isinstance(output_files, list) or not all(isinstance(value, str) for value in output_files):
        raise ValueError("repair record has an invalid output file list")
    expected_files = set(output_files)
    actual_files = {path.relative_to(staged_root).as_posix() for path in staged_root.rglob("*") if path.is_file()}
    if actual_files != expected_files:
        raise ValueError(f"staged file roster differs from repair record: {sorted(actual_files ^ expected_files)}")
    for text in output_files:
        _safe_relative_path(text)
    if expected_files != {*report["outputs"], "reference_repair.json"}:
        raise ValueError("output file list differs from recorded outputs")
    return output_files


def _require_backup(backup_archive: Path, expected: list[str]) -> None:
    if not backup_archive.is_file():
        raise FileNotFoundError(f"backup archive does not exist: {backup_archive}")
    matches: dict[str, list[tarfile.TarInfo]] = {name: [] for name in expected}
    with tarfile.open(backup_archive, "r:*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            normalized = PurePosixPath(member.name).as_posix().lstrip("./")
            for name, members in matches.items():
                if normalized == name or normalized.endswith(f"/{name}"):
                    members.append(member)
        for name, members in matches.items():
            if len(members) != 1:
                raise ValueError(f"backup must contain exactly one original {name!r}, found {len(members)}")


def _copy_publication_files(staged_root: Path, new_root: Path, output_files: list[str]) -> None:
    for text in output_files:
        relative = _safe_relative_path(text)
        copied = new_root / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(staged_root / relative, copied)


def _install_publication_file(
    cell_root: Path,
    new_root: Path,
    rollback_root: Path,
    text: str,
    installed: list[tuple[Path, Path | None]],
) -> None:
    relative = _safe_relative_path(text)
    target = cell_root / relative
    incoming = new_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not target.is_file():
        raise ValueError(f"publication target is not a file: {target}")
    rollback = rollback_root / relative if target.exists() else None
    if rollback is not None:
        rollback.parent.mkdir(parents=True, exist_ok=True)
        target.replace(rollback)
    installed.append((target, rollback))
    try:
        incoming.replace(target)
    except Exception:
        if rollback is not None:
            rollback.replace(target)
        installed.pop()
        raise


def _restore_publication(cell_root: Path, transaction: Path, installed: list[tuple[Path, Path | None]]) -> None:
    for target, rollback in reversed(installed):
        if target.exists():
            failed = transaction / "failed" / target.relative_to(cell_root)
            failed.parent.mkdir(parents=True, exist_ok=True)
            target.replace(failed)
        if rollback is not None and rollback.exists():
            rollback.replace(target)


def _install_transaction(cell_root: Path, staged_root: Path, output_files: list[str]) -> None:
    assert len(output_files) == len(set(output_files)), "a repair may install each output only once"
    transaction = cell_root / ".reference-repair-transaction"
    if transaction.exists():
        raise FileExistsError(f"publication transaction already exists: {transaction}")
    new_root = transaction / "new"
    rollback_root = transaction / "rollback"
    installed: list[tuple[Path, Path | None]] = []
    try:
        _copy_publication_files(staged_root, new_root, output_files)
        for text in output_files:
            _install_publication_file(cell_root, new_root, rollback_root, text, installed)
    except Exception:
        _restore_publication(cell_root, transaction, installed)
        raise
    shutil.rmtree(transaction)


def apply_repair(cell_root: Path, staged_root: Path, backup_archive: Path) -> Path:
    """Apply a staged repair after checking reference semantics and backup coverage.

    Parameters
    ----------
    cell_root : pathlib.Path
        Curated PTM cell named by the stage record.
    staged_root : pathlib.Path
        Completed output of :func:`stage_repair`.
    backup_archive : pathlib.Path
        Tar archive containing an original member for every replaced file.

    Returns
    -------
    pathlib.Path
        Installed ``reference_repair.json`` path.

    Raises
    ------
    ValueError
        If the repair semantics, output roster, or backup member coverage is invalid.
    """
    cell_root = cell_root.resolve()
    staged_root = staged_root.resolve()
    if staged_root == cell_root or cell_root in staged_root.parents:
        raise ValueError("staged repair must be outside the curated cell")
    report_path = staged_root / "reference_repair.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"repair record does not exist: {report_path}")
    report = json.loads(report_path.read_text())
    if report.get("schema_version") != 2 or report.get("cell_root") != str(cell_root):
        raise ValueError("repair record does not name this curated cell")
    if (cell_root / "reference_repair.json").exists():
        raise FileExistsError("reference repair is already applied")

    output_files = _require_staged_outputs(staged_root, report)
    _require_repair_semantics(cell_root, staged_root, report)
    replaced_inputs = [text for text in output_files if text != "reference_repair.json"]
    _require_backup(backup_archive.resolve(), replaced_inputs)
    _install_transaction(cell_root, staged_root, output_files)

    assert all((cell_root / text).is_file() for text in output_files), "repair output installation is incomplete"
    return cell_root / "reference_repair.json"


@app.command("stage")
def stage_command(
    cell_root: Path = typer.Argument(..., exists=True, file_okay=False),
    output_root: Path = typer.Argument(...),
    expected_pyro: int = typer.Option(..., "--expected-pyro"),
    expected_internal_m: int = typer.Option(..., "--expected-internal-m"),
) -> None:
    """Stage repaired Arrow/HDF references and their evidence manifest."""
    typer.echo(
        stage_repair(
            cell_root,
            output_root,
            expected_pyro=expected_pyro,
            expected_internal_m=expected_internal_m,
        )
    )


@app.command("apply")
def apply_command(
    cell_root: Path = typer.Argument(..., exists=True, file_okay=False),
    staged_root: Path = typer.Argument(..., exists=True, file_okay=False),
    backup_archive: Path = typer.Argument(..., exists=True, dir_okay=False),
) -> None:
    """Apply a staged repair after scientific checks and backup coverage checks."""
    typer.echo(apply_repair(cell_root, staged_root, backup_archive))


if __name__ == "__main__":
    app()
