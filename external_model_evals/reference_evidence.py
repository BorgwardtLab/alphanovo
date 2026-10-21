"""Configured annotation repairs with target chemistry and alignment checks.

A repair record selects the spectra allowed to differ from their original MGF
annotations. Paths and producer history are trusted; the scored HDF still has
to contain the declared repaired sequence, modifications, sites and charge.
"""

import json
from pathlib import Path
from typing import Any

import h5py


def _load_manifest(manifest: Path) -> dict[str, Any]:
    report = json.loads(Path(manifest).read_text())
    patches = report["patches"]
    if not isinstance(patches, list) or not patches:
        raise ValueError("reference repair has no spectrum patches")
    seen = set()
    for patch in patches:
        stratum = patch["stratum"]
        if not isinstance(stratum, str) or not stratum or Path(stratum).name != stratum:
            raise ValueError("reference repair stratum must be a single name")
        row = patch["row"]
        if type(row) is not int or row < 0:
            raise ValueError("reference repair spectrum index is invalid")
        for field in ("sequence", "new_mods", "mod_sites"):
            if not isinstance(patch[field], str):
                raise TypeError(f"invalid reference repair patch field: {field}")
        if type(patch["charge"]) is not int:
            raise TypeError("invalid reference repair charge")
        if (stratum, row) in seen:
            raise ValueError("reference repair spectrum is duplicated")
        seen.add((stratum, row))
    return report


def reference_repair_dependencies(manifest: Path) -> list[Path]:
    """Return the explicitly configured annotation-repair record.

    Parameters
    ----------
    manifest : pathlib.Path
        Repair record containing the selected spectrum annotations.

    Returns
    -------
    list[pathlib.Path]
        The selected record, without requiring its historical producer tree.
    """
    manifest = Path(manifest).resolve()
    _load_manifest(manifest)
    return [manifest]


def reference_repair_rows(manifest: Path, mgf_path: Path, target_hdf: Path) -> set[int] | None:
    """Check configured repaired annotations against the target spectrum order.

    Parameters
    ----------
    manifest : pathlib.Path
        Configured annotation-repair record.
    mgf_path : pathlib.Path
        Original MGF or a staged copy.
    target_hdf : pathlib.Path
        Repaired target HDF or a staged copy.

    Returns
    -------
    set[int] or None
        Zero-based repaired spectrum indices, or ``None`` for another pair.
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
                ):
                    observed = group[field][row]
                    if isinstance(observed, bytes):
                        observed = observed.decode()
                    if observed != expected:
                        raise ValueError(f"reference repair target assertion failed: {stratum}:{row}:{field}")
        except (KeyError, IndexError) as error:
            raise ValueError(f"reference repair target spectrum/column is absent: {target_hdf}") from error
    return {patch["row"] for patch in patches}
