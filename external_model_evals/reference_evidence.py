"""Explicit scientific records for previously approved reference repairs.

The caller selects the record; it is not discovered from data directories.
Dependencies are recorded by path. Each prepared pair checks declared target
rows; the scoring layer retains mass, localization, and alignment checks.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import h5py


def _relative(value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("reference repair contains an invalid relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"unsafe reference repair path: {value}")
    return path


def _validate_patch_source(report: dict[str, Any], patch: dict[str, Any]) -> None:
    source = patch["source"]
    if type(source["row"]) is not int or source["row"] < 0:
        raise ValueError("reference repair source row is invalid")
    if source["shard"] not in report["source_shards"]:
        raise ValueError("reference repair source shard is not recorded")
    if source["mod_sites"] != patch["mod_sites"]:
        raise ValueError("reference repair changes source localization")
    for field in ("mod_seq_hash", "mod_seq_charge_hash"):
        if source[field] != patch[f"old_{field}"]:
            raise ValueError("reference repair source hash disagrees with original target")
    stratum = patch["stratum"]
    mgf_key = f"mgf/{stratum}.mgf"
    hdf_key = f"hdf/{stratum}.hdf"
    if mgf_key not in report["inputs"] or report["unchanged"]["mgf"][stratum] != mgf_key:
        raise ValueError("reference repair does not record the unchanged MGF")
    if hdf_key not in report["inputs"] or hdf_key not in report["outputs"]:
        raise ValueError("reference repair does not record the repaired HDF")


def _validate_patch(report: dict[str, Any], patch: dict[str, Any]) -> tuple[str, int]:
    stratum = patch["stratum"]
    if _relative(stratum).name != stratum:
        raise ValueError("reference repair stratum must be a single name")
    row = patch["row"]
    if type(row) is not int or row < 0:
        raise ValueError("reference repair row is invalid")
    for field in ("sequence", "old_mods", "new_mods", "mod_sites", "reason"):
        if not isinstance(patch[field], str):
            raise TypeError(f"invalid reference repair patch field: {field}")
    for field in (
        "charge",
        "old_mod_seq_hash",
        "new_mod_seq_hash",
        "old_mod_seq_charge_hash",
        "new_mod_seq_charge_hash",
    ):
        if type(patch[field]) is not int:
            raise TypeError(f"invalid reference repair patch field: {field}")
    _validate_patch_source(report, patch)
    return stratum, row


def _validate_patch_claims(report: dict[str, Any]) -> None:
    patches = report["patches"]
    if not isinstance(patches, list) or not patches:
        raise ValueError("reference repair has no row patches")
    seen = set()
    for patch in patches:
        identity = _validate_patch(report, patch)
        if identity in seen:
            raise ValueError("reference repair row is duplicated")
        seen.add(identity)
    counts = dict(Counter(patch["reason"] for patch in patches))
    if counts != report["counts"] or counts != report["expected_counts"]:
        raise ValueError("reference repair patch counts disagree")
    strata = {stratum for stratum, _ in seen}
    if set(report["unchanged"]["mgf"]) != strata:
        raise ValueError("reference repair unchanged MGF claims differ from patched pairs")
    if {name for name in report["outputs"] if name.startswith("hdf/")} != {f"hdf/{stratum}.hdf" for stratum in strata}:
        raise ValueError("reference repair HDF claims differ from patched pairs")


def _load_manifest(manifest: Path) -> dict[str, Any]:
    report = json.loads(Path(manifest).read_text())
    try:
        if type(report["schema_version"]) is not int or report["schema_version"] != 2:
            raise ValueError("unsupported reference repair schema")
        if not Path(report["cell_root"]).is_absolute() or not Path(report["source_root"]).is_absolute():
            raise ValueError("reference repair roots must be absolute")
        if not Path(report["producer"]["path"]).is_absolute():
            raise ValueError("reference repair producer path must be absolute")
        for paths in (report["inputs"], report["outputs"], report["source_shards"]):
            if not isinstance(paths, list) or not paths or len(paths) != len(set(paths)):
                raise ValueError("reference repair requires unique input and output paths")
            for name in paths:
                _relative(name)
        _validate_patch_claims(report)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"incomplete reference repair record: {manifest}") from error
    return report


def reference_repair_dependencies(manifest: Path) -> list[Path]:
    """Load a repair record and enumerate its producer and source paths.

    Parameters
    ----------
    manifest : pathlib.Path
        Explicitly selected, approved reference-repair record.

    Returns
    -------
    list[pathlib.Path]
        Manifest, original repair producer, and original source shards.

    Raises
    ------
    ValueError
        If the record schema or scientific patch claims are inconsistent.
    """
    manifest = Path(manifest).resolve()
    report = _load_manifest(manifest)
    producer = Path(report["producer"]["path"])
    dependencies = [manifest, producer]
    source_root = Path(report["source_root"])
    dependencies.extend(source_root / _relative(name) for name in sorted(report["source_shards"]))
    return dependencies


def reference_repair_rows(manifest: Path, mgf_path: Path, target_hdf: Path) -> set[int] | None:
    """Verify a named repaired pair and its patch assertions, or return unclaimed.

    Named staged copies are supported. Any target-row mismatch for a claimed
    pair is fatal; no file-content authentication is performed.

    Parameters
    ----------
    manifest : pathlib.Path
        Explicitly selected, approved reference-repair record.
    mgf_path : pathlib.Path
        Original MGF or its staged copy.
    target_hdf : pathlib.Path
        Repaired target HDF or its staged copy.

    Returns
    -------
    set[int] or None
        Zero-based repair rows, or ``None`` for an unclaimed pair.

    Raises
    ------
    ValueError
        If a claimed pair or target-row assertion differs.
    """
    report = _load_manifest(manifest)
    strata = {patch["stratum"] for patch in report["patches"]}
    if mgf_path.stem not in strata and target_hdf.stem not in strata:
        return None
    stratum = mgf_path.stem
    if stratum != target_hdf.stem or mgf_path.name != f"{stratum}.mgf" or target_hdf.name != f"{stratum}.hdf":
        raise ValueError("reference repair names a different MGF/HDF pair")
    patches = [patch for patch in report["patches"] if patch["stratum"] == stratum]
    with h5py.File(target_hdf, "r") as handle:
        try:
            group = handle["library/precursor_df"]
            for patch in patches:
                row = patch["row"]
                for field, expected in (
                    ("sequence", patch["sequence"]),
                    ("mods", patch["new_mods"]),
                    ("mod_sites", patch["mod_sites"]),
                    ("charge", patch["charge"]),
                    ("mod_seq_hash", patch["new_mod_seq_hash"]),
                    ("mod_seq_charge_hash", patch["new_mod_seq_charge_hash"]),
                ):
                    observed = group[field][row]
                    if isinstance(observed, bytes):
                        observed = observed.decode()
                    if observed != expected:
                        raise ValueError(f"reference repair target assertion failed: {stratum}:{row}:{field}")
        except (KeyError, IndexError) as error:
            raise ValueError(f"reference repair target row/column is absent: {target_hdf}") from error
    return {patch["row"] for patch in patches}
