"""Build a de-leaked nine-species-v2 benchmark subset."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path

import h5py
import pandas as pd
import typer
from pyteomics import mgf

from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.modification_parser import ModificationParser
from experiments.benchmark.preprocess import mgf_to_hdf
from experiments.benchmark.registry import load_models
from experiments.benchmark.subset_v2_predictions import subset_prediction_cell

_MODIFICATION = re.compile(r"\[[^]]*\]|\([^)]*\)|[+-]?\d+(?:\.\d+)?")
CAPPED20_EXCLUSION_FILE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training_sequences_capped20.txt")
MASSIVEKB_EXCLUSION_FILE = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/exclusions/training_sequences_massive.txt"
)
CAPPED20_SHA256 = "78e0d5e2c2806217d1081a99abee6762bdaa45bb3188482ec4e8f2537b5b65f0"
MASSIVEKB_SHA256 = "455e2710eccbdc222e4b079ca5db12c3175f3297195d72ea686a13aba2016840"
_PROHIBITED_MASSIVE_SUFFIX = "massive/wout/training_sequences_massive_wout.txt"
MAXIMAL_EXCLUSION_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/exclusions/maximal")
MAXIMAL_MANIFEST_FILE = MAXIMAL_EXCLUSION_DIR / "manifest.json"
MANIFEST_COLUMNS = [
    "species",
    "mgf_row",
    "hdf_row",
    "hdf_spec_idx",
    "title",
    "scan",
    "sequence",
    "bare_sequence",
    "charge",
    "precursor_mz",
    "retention_time",
    "retained",
]
app = typer.Typer(add_completion=False, help="Build the de-leaked nine-species-v2 benchmark cell.")


@app.callback()
def _main() -> None:
    """Build the de-leaked nine-species-v2 benchmark cell."""


def bare_sequence(sequence: str) -> str:
    """Remove modification syntax while preserving amino-acid identity.

    Parameters
    ----------
    sequence : str
        Peptide sequence, optionally containing numeric mass shifts or bracketed
        modification annotations.

    Returns
    -------
    str
        Uppercase residue sequence. Isoleucine and leucine remain distinct.

    Raises
    ------
    ValueError
        If characters remain outside the residue alphabet after recognized
        numeric, bracketed, and parenthesized modifications are removed.
    """
    unmodified = _MODIFICATION.sub("", sequence)
    if re.fullmatch(r"[A-Za-z]*", unmodified) is None:
        raise ValueError(f"unsupported peptide syntax: {sequence!r}")
    return unmodified.upper()


def _canonical_path(path: Path) -> Path:
    return Path(path).absolute()


def _load_exclusion_union(
    exclusion_files: Sequence[Path],
    *,
    expected_sources: Sequence[Path],
    expected_hashes: Mapping[Path, str],
) -> set[str]:
    supplied = [_canonical_path(path) for path in exclusion_files]
    expected = [_canonical_path(path) for path in expected_sources]
    if any(path.as_posix().endswith(_PROHIBITED_MASSIVE_SUFFIX) for path in supplied):
        raise ValueError("prohibited MassiveKB substitute: massive/wout/training_sequences_massive_wout.txt")
    if len(supplied) != len(set(supplied)) or set(supplied) != set(expected):
        raise ValueError(f"exclusion files must be exactly the canonical sources: {expected}")

    exclusions: set[str] = set()
    for source in supplied:
        try:
            source_hash = _sha256(source)
            expected_hash = expected_hashes.get(source)
            if expected_hash is not None and source_hash != expected_hash:
                raise ValueError(f"{source.name} SHA-256 mismatch: expected {expected_hash}, got {source_hash}")
            with source.open() as handle:
                exclusions.update(normalized for line in handle if (normalized := bare_sequence(line.strip())))
        except OSError as error:
            raise PermissionError(f"required exclusion source is unreadable: {source}") from error
    return exclusions


def load_exclusion_union(exclusion_files: Sequence[Path]) -> set[str]:
    """Load and normalize every required peptide-exclusion source.

    Parameters
    ----------
    exclusion_files : Sequence[Path]
        Exactly the canonical capped20 and MassiveKB text files.

    Returns
    -------
    set[str]
        Union of normalized bare peptide sequences.

    Raises
    ------
    ValueError
        If the paths are not exactly the canonical pair, the capped20 SHA-256
        differs, or the prohibited MassiveKB ``wout`` substitute is supplied.
    PermissionError
        If any required source cannot be read.
    """
    return _load_exclusion_union(
        exclusion_files,
        expected_sources=(CAPPED20_EXCLUSION_FILE, MASSIVEKB_EXCLUSION_FILE),
        expected_hashes={
            _canonical_path(CAPPED20_EXCLUSION_FILE): CAPPED20_SHA256,
            _canonical_path(MASSIVEKB_EXCLUSION_FILE): MASSIVEKB_SHA256,
        },
    )


def maximal_exclusion_sources(model_names: Collection[str] | None = None) -> dict[Path, str]:
    """Return the maximal-de-leak sources relevant to selected models.

    The union always includes the canonical capped20 and MassiveKB caches.
    Per-model caches from :data:`MAXIMAL_MANIFEST_FILE` are included when at
    least one model named by that cache is selected. Omitting ``model_names``
    includes every cache.

    Parameters
    ----------
    model_names : Collection[str], optional
        Models intended to be evaluated on the curated cell.

    Returns
    -------
    dict[Path, str]
        Canonical absolute path to expected SHA-256 for each exclusion source.

    Raises
    ------
    FileNotFoundError
        If the maximal manifest has not been built.
    """
    if not MAXIMAL_MANIFEST_FILE.exists():
        raise FileNotFoundError(
            f"maximal exclusion manifest missing: {MAXIMAL_MANIFEST_FILE}; "
            "run `python -m experiments.benchmark.build_maximal_exclusions build` first"
        )
    sources = {
        _canonical_path(CAPPED20_EXCLUSION_FILE): CAPPED20_SHA256,
        _canonical_path(MASSIVEKB_EXCLUSION_FILE): MASSIVEKB_SHA256,
    }
    selected = None if model_names is None else set(model_names)
    manifest = json.loads(MAXIMAL_MANIFEST_FILE.read_text())
    for entry in manifest:
        if selected is not None and selected.isdisjoint(entry["models"]):
            continue
        sources[_canonical_path(Path(entry["output"]))] = entry["sha256"]
    return sources


def load_maximal_exclusion_union(
    exclusion_files: Sequence[Path],
    *,
    model_names: Collection[str] | None = None,
) -> set[str]:
    """Load the union of relevant enumerable model-training corpora.

    Parameters
    ----------
    exclusion_files : Sequence[Path]
        Exactly the sources returned by
        :func:`maximal_exclusion_sources` for ``model_names``.
    model_names : Collection[str], optional
        Models intended to be evaluated on the curated cell.

    Returns
    -------
    set[str]
        Union of normalized bare peptide sequences across all corpora.

    Raises
    ------
    ValueError
        If the paths are not exactly the manifest sources, a SHA-256 differs, or
        the prohibited MassiveKB ``wout`` substitute is supplied.
    PermissionError
        If any required source cannot be read.
    """
    expected = maximal_exclusion_sources(model_names)
    return _load_exclusion_union(
        exclusion_files,
        expected_sources=tuple(expected),
        expected_hashes=expected,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _generation_marker_path(output_path: Path) -> Path:
    return output_path.with_suffix(output_path.suffix + ".complete.json")


def _artifact_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _is_complete_generation(output_path: Path, metadata_path: Path, marker_path: Path) -> bool:
    if not all(path.is_file() for path in (output_path, metadata_path, marker_path)):
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
        marker = json.loads(marker_path.read_text())
        output_sha256 = _sha256(output_path)
        metadata_sha256 = _sha256(metadata_path)
    except (OSError, TypeError, ValueError):
        return False
    expected_marker = {
        "schema_version": 1,
        "output_path": str(output_path),
        "output_sha256": output_sha256,
        "metadata_path": str(metadata_path),
        "metadata_sha256": metadata_sha256,
    }
    return (
        marker == expected_marker
        and isinstance(metadata, dict)
        and metadata.get("output_path") == str(output_path)
        and metadata.get("output_sha256") == output_sha256
    )


def _quarantine_torn_generation(paths: Sequence[Path], output_path: Path) -> Path:
    for index in range(1000):
        quarantine_dir = output_path.parent / f".{output_path.name}.torn-{os.getpid()}-{index}"
        try:
            quarantine_dir.mkdir()
        except FileExistsError:
            continue
        break
    else:
        raise RuntimeError(f"could not allocate torn-generation quarantine for {output_path}")

    for path in paths:
        if _artifact_exists(path):
            os.replace(path, quarantine_dir / path.name)
    return quarantine_dir


def extract_massivekb_sequences(source_dir: Path, output_path: Path) -> dict:
    """Extract a deterministic unique-sequence cache from MassiveKB HDF shards.

    Parameters
    ----------
    source_dir : Path
        Directory containing the canonical MassiveKB training HDF shards.
    output_path : Path
        Destination text file, with one sorted bare peptide sequence per line.

    Returns
    -------
    dict
        Provenance and content hashes for the generated sequence cache.

    Raises
    ------
    FileExistsError
        If a valid complete output generation already exists. Torn generations
        are quarantined and rebuilt.
    ValueError
        If no HDF shards are found or a shard lacks the sequence dataset.
    """
    source_dir = _canonical_path(source_dir)
    output_path = _canonical_path(output_path)
    metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
    marker_path = _generation_marker_path(output_path)
    generation_paths = (output_path, metadata_path, marker_path)
    if any(_artifact_exists(path) for path in generation_paths):
        if _is_complete_generation(output_path, metadata_path, marker_path):
            raise FileExistsError(f"complete output generation already exists: {output_path}")
        _quarantine_torn_generation(generation_paths, output_path)

    hdf_paths = sorted(source_dir.glob("*.hdf"))
    if not hdf_paths:
        raise ValueError(f"no HDF shards found in {source_dir}")

    inventory = hashlib.sha256()
    sequences: set[str] = set()
    source_precursor_rows = 0
    for path in hdf_paths:
        inventory.update(f"{path.name}\0{path.stat().st_size}\n".encode())
        with h5py.File(path, "r") as handle:
            dataset_path = "library/precursor_df/sequence"
            if dataset_path not in handle:
                raise ValueError(f"missing {dataset_path} in {path}")
            values = handle[dataset_path][:]
        source_precursor_rows += len(values)
        for value in values:
            sequence = value.decode() if isinstance(value, bytes) else str(value)
            normalized = bare_sequence(sequence)
            if normalized:
                sequences.add(normalized)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_temp = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    metadata_temp = metadata_path.with_name(f".{metadata_path.name}.{os.getpid()}.tmp")
    marker_temp = marker_path.with_name(f".{marker_path.name}.{os.getpid()}.tmp")
    try:
        with output_temp.open("x") as handle:
            for sequence in sorted(sequences):
                handle.write(f"{sequence}\n")
        metadata = {
            "source_dir": str(source_dir),
            "source_hdf_count": len(hdf_paths),
            "source_precursor_rows": source_precursor_rows,
            "source_inventory_sha256": inventory.hexdigest(),
            "unique_sequences": len(sequences),
            "output_path": str(output_path),
            "output_sha256": _sha256(output_temp),
        }
        metadata_temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        marker = {
            "schema_version": 1,
            "output_path": str(output_path),
            "output_sha256": metadata["output_sha256"],
            "metadata_path": str(metadata_path),
            "metadata_sha256": _sha256(metadata_temp),
        }
        marker_temp.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
        os.replace(output_temp, output_path)
        os.replace(metadata_temp, metadata_path)
        os.replace(marker_temp, marker_path)
    finally:
        output_temp.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
        marker_temp.unlink(missing_ok=True)
    return metadata


def _iter_mgf_blocks(path: Path) -> Iterator[list[str]]:
    block: list[str] | None = None
    with path.open() as handle:
        for line in handle:
            if line.strip() == "BEGIN IONS":
                if block is not None:
                    raise ValueError(f"nested BEGIN IONS in {path}")
                block = [line]
            elif block is not None:
                block.append(line)
                if line.strip() == "END IONS":
                    yield block
                    block = None
    if block is not None:
        raise ValueError(f"unterminated MGF block in {path}")


def _parse_mgf_block(lines: list[str], mgf_row: int, *, accept_malformed_pyroglu: bool = False) -> dict:
    fields = {
        "title": "",
        "scan": mgf_row,
        "sequence": "",
        "bare_sequence": "",
        "charge": None,
        "precursor_mz": None,
        "retention_time": None,
        "accepted": False,
    }
    try:
        spectrum = next(iter(mgf.read(io.StringIO("".join(lines)), use_index=False)))
        params = spectrum.get("params", {})
        fields["title"] = str(params.get("title", ""))
        fields["sequence"] = str(params.get("seq", ""))
        fields["bare_sequence"] = bare_sequence(fields["sequence"])
        scan_value = str(params.get("scans", fields["title"]))
        fields["scan"] = MGFParser._parse_scan_number(scan_value, mgf_row)
        fields["charge"] = MGFParser._extract_charge(params)
        fields["precursor_mz"] = float(params["pepmass"][0])
        fields["retention_time"] = MGFParser._extract_retention_time(params)

        if fields["sequence"]:
            aa_sequence, _mods, _mod_sites, n_aa = ModificationParser.parse_modifications(
                fields["sequence"],
                accept_malformed_pyroglu=accept_malformed_pyroglu,
            )
        else:
            aa_sequence = ""
            n_aa = 0
        mz_array = spectrum.get("m/z array", [])
        intensity_array = spectrum.get("intensity array", [])
        MGFParser.validate_spectrum_arrays(mz_array, intensity_array)
        MGFParser.validate_precursor_data(
            {
                "charge": fields["charge"],
                "precursor_mz": fields["precursor_mz"],
                "rt": fields["retention_time"],
                "nAA": n_aa,
                "spec_idx": MGFParser._parse_scan_number(fields["title"], 0),
            }
        )
        fields["parsed_sequence"] = aa_sequence
        fields["accepted"] = True
    except Exception:  # noqa: BLE001
        return fields
    return fields


def _decode_sequence(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _validate_hdf_row(species: str, source_row: int, mgf_fields: dict, hdf_fields: dict) -> None:
    mismatch = (
        bare_sequence(mgf_fields["parsed_sequence"]) != bare_sequence(hdf_fields["sequence"])
        or mgf_fields["charge"] != hdf_fields["charge"]
        or not abs(mgf_fields["precursor_mz"] - hdf_fields["precursor_mz"]) <= 1e-5
        or not abs(mgf_fields["retention_time"] - hdf_fields["rt"]) <= 1e-3
    )
    if mismatch:
        raise ValueError(f"HDF precursor mismatch for {species} at source row {source_row}")


def build_keep_manifest(  # noqa: PLR0915 - one pass validates and records the aligned source stream
    mgf_dir: Path,
    hdf_dir: Path,
    exclusion_files: Sequence[Path],
    exclusion_loader: Callable[[Sequence[Path]], set[str]] = load_exclusion_union,
    *,
    accept_malformed_pyroglu: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Build the canonical source-row manifest for the de-leaked cell.

    Parameters
    ----------
    mgf_dir : Path
        Directory containing one source MGF per species.
    hdf_dir : Path
        Directory containing the corresponding source HDF files.
    exclusion_files : Sequence[Path]
        Exactly the canonical capped20 and MassiveKB training-sequence files.
    exclusion_loader : Callable
        Validated loader for ``exclusion_files``.
    accept_malformed_pyroglu : bool, optional
        Parse the legacy terminal ``-145.085``/``-147.053`` encodings when the
        source HDF retained those rows.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        Full MGF-row manifest and source provenance metadata.

    Raises
    ------
    ValueError
        If exclusion provenance is invalid, source species differ, or an
        accepted MGF row does not match the order-preserving source-HDF row.
    PermissionError
        If any exclusion source is unreadable.
    """
    mgf_dir = Path(mgf_dir)
    hdf_dir = Path(hdf_dir)
    exclusion_paths = [Path(path) for path in exclusion_files]
    exclusions = exclusion_loader(exclusion_paths)
    exclusion_hashes = {str(path): _sha256(path) for path in exclusion_paths}

    mgf_paths = {path.stem: path for path in sorted(mgf_dir.glob("*.mgf"))}
    hdf_paths = {path.stem: path for path in sorted(hdf_dir.glob("*.hdf"))}
    if not mgf_paths:
        raise ValueError(f"no .mgf files found in {mgf_dir}")
    if mgf_paths.keys() != hdf_paths.keys():
        raise ValueError(f"source species mismatch: MGF={sorted(mgf_paths)}, HDF={sorted(hdf_paths)}")

    rows: list[dict] = []
    sources: dict[str, dict] = {}
    total_accepted = 0
    total_retained = 0
    for species, mgf_path in mgf_paths.items():
        hdf_path = hdf_paths[species]
        with h5py.File(hdf_path, "r") as handle:
            precursor = handle["library/precursor_df"]
            raw_hdf_spec_idx = (
                [int(value) for value in precursor["spec_idx"][:]]
                if "spec_idx" in precursor
                else list(range(len(precursor["sequence"])))
            )
            if len(set(raw_hdf_spec_idx)) == len(raw_hdf_spec_idx):
                hdf_spec_idx = raw_hdf_spec_idx
                hdf_spec_idx_mode = "source"
            elif set(raw_hdf_spec_idx) == {0}:
                hdf_spec_idx = list(range(len(raw_hdf_spec_idx)))
                hdf_spec_idx_mode = "row_ordinal_zero_placeholder"
            else:
                raise ValueError(f"ambiguous HDF spec_idx values for {species}")
            hdf_rows = [
                {
                    "sequence": _decode_sequence(sequence),
                    "charge": int(charge),
                    "precursor_mz": float(precursor_mz),
                    "rt": float(rt),
                    "spec_idx": int(spec_idx),
                }
                for sequence, charge, precursor_mz, rt, spec_idx in zip(
                    precursor["sequence"][:],
                    precursor["charge"][:],
                    precursor["precursor_mz"][:],
                    precursor["rt"][:],
                    hdf_spec_idx,
                    strict=True,
                )
            ]

        accepted = 0
        retained = 0
        species_total = 0
        for mgf_row, block in enumerate(_iter_mgf_blocks(mgf_path)):
            fields = _parse_mgf_block(block, mgf_row, accept_malformed_pyroglu=accept_malformed_pyroglu)
            hdf_row = None
            hdf_spec_idx = None
            keep = False
            if fields["accepted"]:
                if accepted >= len(hdf_rows):
                    raise ValueError(f"HDF precursor mismatch for {species} at source row {mgf_row}")
                _validate_hdf_row(species, mgf_row, fields, hdf_rows[accepted])
                hdf_row = accepted
                hdf_spec_idx = hdf_rows[accepted]["spec_idx"]
                accepted += 1
                keep = fields["bare_sequence"] not in exclusions
                retained += int(keep)
            rows.append(
                {
                    "species": species,
                    "mgf_row": mgf_row,
                    "hdf_row": hdf_row,
                    "hdf_spec_idx": hdf_spec_idx,
                    "title": fields["title"],
                    "scan": fields["scan"],
                    "sequence": fields["sequence"],
                    "bare_sequence": fields["bare_sequence"],
                    "charge": fields["charge"],
                    "precursor_mz": fields["precursor_mz"],
                    "retention_time": fields["retention_time"],
                    "retained": keep,
                }
            )
            species_total += 1
        if accepted != len(hdf_rows):
            raise ValueError(f"HDF precursor mismatch for {species} at source row {species_total}")
        sources[species] = {
            "mgf_path": str(mgf_path),
            "mgf_sha256": _sha256(mgf_path),
            "hdf_path": str(hdf_path),
            "hdf_sha256": _sha256(hdf_path),
            "total": species_total,
            "accepted": accepted,
            "retained": retained,
            "hdf_spec_idx_mode": hdf_spec_idx_mode,
        }
        total_accepted += accepted
        total_retained += retained

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    metadata = {
        "schema_version": 1,
        "exclusion_hashes": exclusion_hashes,
        "sources": sources,
        "total": len(manifest),
        "accepted": total_accepted,
        "retained": total_retained,
    }
    manifest.attrs["metadata"] = metadata
    return manifest, metadata


def _replace_scan(lines: list[str], scan: int) -> list[str]:
    scan_lines = [index for index, line in enumerate(lines) if line.upper().startswith("SCANS=")]
    if len(scan_lines) > 1:
        raise ValueError(f"MGF block must contain at most one SCANS field, found {len(scan_lines)}")
    if not scan_lines:
        return [lines[0], f"SCANS={scan}\n", *lines[1:]]
    output: list[str] = []
    for line in lines:
        if line.upper().startswith("SCANS="):
            newline = "\n" if line.endswith("\n") else ""
            output.append(f"SCANS={scan}{newline}")
            continue
        output.append(line)
    return output


def _metadata_directory(out_mgf_dir: Path, out_hdf_dir: Path) -> Path:
    common = Path(os.path.commonpath([out_mgf_dir.resolve(), out_hdf_dir.resolve()]))
    if common.parent.name == "curated":
        return common.parent.parent / "manifests" / common.name
    return common / "manifests" / "nine_v2_deleaked"


def _validate_materialization_inputs(
    manifest: pd.DataFrame,
    source_mgf_dir: Path,
) -> list[str]:
    if list(manifest.columns) != MANIFEST_COLUMNS:
        raise ValueError(f"manifest columns must be exactly {MANIFEST_COLUMNS}")
    if manifest.empty:
        raise ValueError("manifest is empty")
    rejected_retained = manifest["retained"] & manifest["hdf_row"].isna()
    if rejected_retained.any():
        first = manifest.loc[rejected_retained].iloc[0]
        raise ValueError(f"retained rejected parser row for {first['species']} at source row {first['mgf_row']}")

    species_names = manifest["species"].drop_duplicates().tolist()
    for species in species_names:
        species_rows = manifest.loc[manifest["species"] == species, "mgf_row"]
        if species_rows.tolist() != list(range(len(species_rows))):
            raise ValueError(f"manifest MGF rows are not dense for {species}")
        if not (source_mgf_dir / f"{species}.mgf").is_file():
            raise ValueError(f"source MGF is missing for {species}")
    return species_names


def _require_manifest_provenance(
    manifest: pd.DataFrame,
    source_mgf_dir: Path,
    species_names: list[str],
    exclusion_files: Sequence[Path],
) -> dict:
    metadata = manifest.attrs.get("metadata")
    required_metadata = {"schema_version", "exclusion_hashes", "sources", "total", "accepted", "retained"}
    if not isinstance(metadata, dict) or not required_metadata.issubset(metadata):
        raise ValueError("manifest provenance is missing required metadata")
    if metadata["schema_version"] != 1 or not isinstance(metadata["exclusion_hashes"], dict):
        raise ValueError("manifest provenance has an invalid schema or exclusion hashes")
    recorded = {_canonical_path(Path(path)) for path in metadata["exclusion_hashes"]}
    expected = {_canonical_path(path) for path in exclusion_files}
    if recorded != expected:
        raise ValueError(
            "manifest provenance exclusion hashes must be exactly the build's exclusion sources: "
            f"expected {sorted(str(path) for path in expected)}, got {sorted(str(path) for path in recorded)}"
        )
    _validate_provenance_counts(metadata, manifest)

    sources = metadata["sources"]
    if not isinstance(sources, dict) or set(sources) != set(species_names):
        raise ValueError("manifest provenance sources do not match manifest species")
    required_source = {
        "mgf_path",
        "mgf_sha256",
        "hdf_path",
        "hdf_sha256",
        "total",
        "accepted",
        "retained",
    }
    for species in species_names:
        source = sources[species]
        expected_mgf = (source_mgf_dir / f"{species}.mgf").resolve()
        if not isinstance(source, dict) or not required_source.issubset(source):
            raise ValueError(f"manifest provenance is incomplete for {species}")
        if Path(source["mgf_path"]).resolve() != expected_mgf:
            raise ValueError(f"manifest provenance MGF path mismatch for {species}")
    return metadata


def _validate_provenance_counts(metadata: dict, manifest: pd.DataFrame) -> None:
    if metadata["total"] != len(manifest):
        raise ValueError("manifest provenance total does not match the manifest")
    if metadata["accepted"] != int(manifest["hdf_row"].notna().sum()):
        raise ValueError("manifest provenance accepted count does not match the manifest")
    if metadata["retained"] != int(manifest["retained"].sum()):
        raise ValueError("manifest provenance retained count does not match the manifest")


def _reject_source_output_overlap(
    metadata: dict,
    source_mgf_dir: Path,
    out_mgf_dir: Path,
    out_hdf_dir: Path,
) -> None:
    source_directories = {source_mgf_dir.resolve()}
    source_directories.update(Path(source["hdf_path"]).resolve().parent for source in metadata["sources"].values())
    for output in (out_mgf_dir.resolve(), out_hdf_dir.resolve()):
        for source in source_directories:
            if output == source or output.is_relative_to(source):
                raise ValueError(f"output directory overlaps source directory: output={output}, source={source}")


def _reject_source_artifact_aliases(
    metadata: dict,
    out_mgf_dir: Path,
    out_hdf_dir: Path,
    species_names: list[str],
) -> None:
    source_artifacts = {
        Path(path) for source in metadata["sources"].values() for path in (source["mgf_path"], source["hdf_path"])
    }
    destinations = {
        destination
        for species in species_names
        for destination in (out_mgf_dir / f"{species}.mgf", out_hdf_dir / f"{species}.hdf")
    }
    for destination in destinations:
        if not destination.exists():
            continue
        for source in source_artifacts:
            if os.path.samefile(destination, source):
                raise ValueError(
                    f"destination artifact aliases source artifact: destination={destination}, source={source}"
                )


def _validate_source_mgf_hashes(metadata: dict, source_mgf_dir: Path, species_names: list[str]) -> None:
    for species in species_names:
        source_path = source_mgf_dir / f"{species}.mgf"
        observed = _sha256(source_path)
        expected = metadata["sources"][species]["mgf_sha256"]
        if observed != expected:
            raise ValueError(f"source MGF SHA-256 mismatch for {species}: expected {expected}, got {observed}")


def _validate_source_scans(manifest: pd.DataFrame, source_mgf_dir: Path, species_names: list[str]) -> None:
    for species in species_names:
        species_manifest = manifest[manifest["species"] == species]
        blocks = 0
        for source_row, block in enumerate(_iter_mgf_blocks(source_mgf_dir / f"{species}.mgf")):
            scans = sum(line.upper().startswith("SCANS=") for line in block)
            if scans > 1:
                raise ValueError(
                    f"source MGF block for {species} at source row {source_row} contains multiple SCANS fields"
                )
            blocks += 1
        if blocks != len(species_manifest):
            raise ValueError(
                f"source MGF row coverage mismatch for {species}: expected {len(species_manifest)}, found {blocks}"
            )


def _materialize_species(  # noqa: PLR0913 - materialization keeps source and both destinations explicit
    species: str,
    manifest: pd.DataFrame,
    source_mgf_dir: Path,
    out_mgf_dir: Path,
    out_hdf_dir: Path,
    *,
    accept_malformed_pyroglu: bool,
) -> dict:
    species_manifest = manifest[manifest["species"] == species]
    retained_rows = species_manifest.loc[species_manifest["retained"], "mgf_row"].astype(int).tolist()
    retained_to_scan = {source_row: dense_scan for dense_scan, source_row in enumerate(retained_rows)}
    source_path = source_mgf_dir / f"{species}.mgf"
    output_mgf = out_mgf_dir / f"{species}.mgf"
    written = 0
    with output_mgf.open("w") as output_handle:
        for source_row, block in enumerate(_iter_mgf_blocks(source_path)):
            if source_row in retained_to_scan:
                output_handle.writelines(_replace_scan(block, retained_to_scan[source_row]))
                written += 1
    if written != len(retained_rows):
        raise ValueError(
            f"source MGF row coverage mismatch for {species}: expected {len(retained_rows)}, wrote {written}"
        )

    output_hdf = out_hdf_dir / f"{species}.hdf"
    mgf_to_hdf(
        output_mgf,
        output_hdf,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    with h5py.File(output_hdf, "r") as handle:
        hdf_rows = len(handle["library/precursor_df"]["sequence"])
    if hdf_rows != written:
        raise ValueError(f"curated HDF row mismatch for {species}: wrote {written} MGF rows but {hdf_rows} HDF rows")
    return {
        "mgf_path": str(output_mgf),
        "mgf_sha256": _sha256(output_mgf),
        "hdf_path": str(output_hdf),
        "hdf_sha256": _sha256(output_hdf),
        "retained": written,
    }


def materialize_curated_cell(  # noqa: PLR0913 - provenance keeps source and both destinations explicit
    manifest: pd.DataFrame,
    source_mgf_dir: Path,
    out_mgf_dir: Path,
    out_hdf_dir: Path,
    *,
    exclusion_files: Sequence[Path],
    accept_malformed_pyroglu: bool = False,
) -> dict:
    """Write retained MGF blocks and their converted HDF files.

    Parameters
    ----------
    manifest : pandas.DataFrame
        Full source-row manifest returned by :func:`build_keep_manifest`.
    source_mgf_dir : Path
        Directory containing the unchanged source MGF files.
    out_mgf_dir : Path
        Destination for curated per-species MGF files.
    out_hdf_dir : Path
        Destination for HDF files converted from the curated MGFs.
    exclusion_files : Sequence[Path]
        Exactly the exclusion sources the manifest was built from; the
        manifest's recorded ``exclusion_hashes`` must name this same set.
    accept_malformed_pyroglu : bool, optional
        Parse legacy terminal pyro-Glu encodings while converting the curated
        MGF to HDF.

    Returns
    -------
    dict
        Schema-versioned provenance summary, including source/output hashes and
        total, accepted, and retained counts.

    Raises
    ------
    ValueError
        If provenance, recorded exclusion sources, source hashes, source/output
        separation, duplicate SCANS fields, manifest schema, or source-row
        coverage is invalid.
    """
    source_mgf_dir = Path(source_mgf_dir)
    out_mgf_dir = Path(out_mgf_dir)
    out_hdf_dir = Path(out_hdf_dir)
    species_names = _validate_materialization_inputs(manifest, source_mgf_dir)
    empty_species = [
        species for species in species_names if not manifest.loc[manifest["species"] == species, "retained"].any()
    ]
    if empty_species:
        raise ValueError(f"maximal de-leak leaves no retained spectra for: {', '.join(empty_species)}")
    source_metadata = _require_manifest_provenance(manifest, source_mgf_dir, species_names, exclusion_files)
    _reject_source_output_overlap(source_metadata, source_mgf_dir, out_mgf_dir, out_hdf_dir)
    _reject_source_artifact_aliases(source_metadata, out_mgf_dir, out_hdf_dir, species_names)
    _validate_source_mgf_hashes(source_metadata, source_mgf_dir, species_names)
    _validate_source_scans(manifest, source_mgf_dir, species_names)

    out_mgf_dir.mkdir(parents=True, exist_ok=True)
    out_hdf_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        species: _materialize_species(
            species,
            manifest,
            source_mgf_dir,
            out_mgf_dir,
            out_hdf_dir,
            accept_malformed_pyroglu=accept_malformed_pyroglu,
        )
        for species in species_names
    }

    metadata = dict(source_metadata)
    metadata.update(
        {
            "schema_version": 1,
            "total": len(manifest),
            "accepted": int(manifest["hdf_row"].notna().sum()),
            "retained": int(manifest["retained"].sum()),
            "outputs": outputs,
        }
    )
    metadata_dir = _metadata_directory(out_mgf_dir, out_hdf_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    manifest[MANIFEST_COLUMNS].to_csv(metadata_dir / "manifest.csv", index=False)
    for species in species_names:
        manifest.loc[manifest["species"] == species, MANIFEST_COLUMNS].to_csv(
            metadata_dir / f"{species}.csv", index=False
        )
    (metadata_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


@app.command("extract-massivekb")
def extract_massivekb(
    source_dir: Path = typer.Argument(..., help="Canonical MassiveKB training HDF directory."),
    output_path: Path = typer.Argument(..., help="Destination unique-sequence text cache."),
) -> None:
    """Extract the canonical MassiveKB exclusion cache from training shards."""
    metadata = extract_massivekb_sequences(source_dir, output_path)
    typer.echo(
        f"wrote {metadata['unique_sequences']} unique sequences from "
        f"{metadata['source_precursor_rows']} precursor rows to {output_path}"
    )


@app.command("build")
def build(
    mgf_dir: Path = typer.Argument(..., help="Directory of source per-species MGF files."),
    hdf_dir: Path = typer.Argument(..., help="Directory of source per-species HDF files."),
    out_mgf_dir: Path = typer.Option(..., "--out-mgf-dir", help="Destination curated MGF directory."),
    out_hdf_dir: Path = typer.Option(..., "--out-hdf-dir", help="Destination curated HDF directory."),
    accept_malformed_pyroglu: bool = typer.Option(  # noqa: FBT001
        False,  # noqa: FBT003
        "--accept-malformed-pyroglu",
        help="Source HDF retained legacy terminal pyro-Glu encodings.",
    ),
) -> None:
    """Build the curated cell using the canonical capped20 and MassiveKB exclusions."""
    exclusion_files = [CAPPED20_EXCLUSION_FILE, MASSIVEKB_EXCLUSION_FILE]
    manifest, _metadata = build_keep_manifest(
        mgf_dir,
        hdf_dir,
        exclusion_files,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    summary = materialize_curated_cell(
        manifest,
        mgf_dir,
        out_mgf_dir,
        out_hdf_dir,
        exclusion_files=exclusion_files,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    typer.echo(
        f"materialized {summary['retained']} retained spectra "
        f"from {summary['accepted']} accepted / {summary['total']} total"
    )


@app.command("build-maximal")
def build_maximal(  # noqa: PLR0913 - Typer exposes curation inputs explicitly
    mgf_dir: Path = typer.Argument(..., help="Directory of source per-species MGF files."),
    hdf_dir: Path = typer.Argument(..., help="Directory of source per-species HDF files."),
    out_mgf_dir: Path = typer.Option(..., "--out-mgf-dir", help="Destination curated MGF directory."),
    out_hdf_dir: Path = typer.Option(..., "--out-hdf-dir", help="Destination curated HDF directory."),
    model: list[str] = typer.Option(None, "--model", help="Models intended for this cell (repeatable)."),
    accept_malformed_pyroglu: bool = typer.Option(  # noqa: FBT001
        False,  # noqa: FBT003
        "--accept-malformed-pyroglu",
        help="Source HDF retained legacy terminal pyro-Glu encodings.",
    ),
) -> None:
    """Build a maximally de-leaked cell for the selected model field."""
    if model:
        registered = load_models(Path("experiments/benchmark/config/models.yaml"))
        unknown = sorted(set(model).difference(registered))
        if unknown:
            raise typer.BadParameter(f"unknown model(s): {unknown}")
    model_names = model or None
    exclusion_files = list(maximal_exclusion_sources(model_names))
    manifest, _metadata = build_keep_manifest(
        mgf_dir,
        hdf_dir,
        exclusion_files,
        exclusion_loader=partial(load_maximal_exclusion_union, model_names=model_names),
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    summary = materialize_curated_cell(
        manifest,
        mgf_dir,
        out_mgf_dir,
        out_hdf_dir,
        exclusion_files=exclusion_files,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    typer.echo(
        f"materialized {summary['retained']} retained spectra "
        f"from {summary['accepted']} accepted / {summary['total']} total"
    )


@app.command("subset-predictions")
def subset_predictions(  # noqa: PLR0913 # Typer exposes each required path explicitly.
    model_name: str = typer.Argument(..., help="Registered benchmark model name."),
    source_dir: Path = typer.Argument(..., help="Existing nine_v2_balanced prediction directory."),
    destination_dir: Path = typer.Argument(..., help="Derived nine_v2_deleaked prediction directory."),
    manifest_path: Path = typer.Option(..., "--manifest", help="Combined source-row manifest CSV."),
    audit_path: Path = typer.Option(..., "--audit", help="Destination coverage-audit CSV."),
    models_path: Path = typer.Option(
        Path("experiments/benchmark/config/models.yaml"),
        "--models",
        help="Benchmark model registry.",
    ),
) -> None:
    """Subset one model's existing predictions without running inference."""
    models = load_models(models_path)
    if model_name not in models:
        raise typer.BadParameter(f"unknown model: {model_name}")
    manifest = pd.read_csv(manifest_path)
    audit = subset_prediction_cell(models[model_name], source_dir, destination_dir, manifest)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path, index=False)
    typer.echo(f"wrote {len(audit)} audit rows to {audit_path}")


if __name__ == "__main__":
    app()
