"""Build aligned benchmark inputs from authoritative per-species Arrow splits.

The Arrow input already defines the cohort and its reference annotations; this
builder does not filter training peptides. It matches spectra to historical MGFs
to preserve their order and record source-to-output identities, then appends every
Arrow spectrum absent from those MGFs. These mappings support audits and alignment
of saved predictions. Predictions require fresh inference when model inputs change.

MGF spectra are written from Arrow peaks and annotations, using acquisition-observed
precursor m/z and charge. Reordered Arrow inputs are converted to HDF with the
existing ``arrow_to_hdf`` converter. All three formats retain the same spectra.
Separate missing-spectrum MGFs support inference on the Arrow-only acquisitions.

Species, expected spectrum counts and processing bounds belong in the explicit
``--cohort-config`` YAML profile; the builder is independent of dataset releases.
"""

import hashlib
import json
import re
import shutil
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd
import pyarrow as pa
import typer
import yaml
from pyarrow import ipc
from pyteomics import mgf

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.converters.speclib_to_mgf import format_sequence_with_mods
from experiments.benchmark.deleak_v2 import bare_sequence
from experiments.benchmark.preprocess import hdf_rows
from scripts.preprocessing.convert_hdf_arrow import arrow_to_hdf

_REQUIRED_ARROW_COLUMNS = frozenset(
    {
        "spec_idx",
        "sequence",
        "mods",
        "mod_sites",
        "charge",
        "charge_observed",
        "precursor_mz",
        "precursor_mz_observed",
        "rt",
        "mzs",
        "intensities",
    }
)
_MANIFEST_COLUMNS = (
    "species",
    "mgf_row",
    "source_mgf_row",
    "target_mgf_row",
    "hdf_row",
    "hdf_spec_idx",
    "target_arrow_row",
    "title",
    "scan",
    "sequence",
    "charge",
    "charge_observed",
    "precursor_mz",
    "precursor_mz_observed",
    "retention_time",
    "retained",
)
_TITLE_INDEX = re.compile(r"Index=(\d+)")
_MODIFICATION_MASSES = Alphabet().masses
app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class SpeciesBenchmarkConfig:
    """Processing bounds and expected spectrum populations for a cohort."""

    max_source_spectra: int
    max_target_spectra: int
    max_peaks_per_spectrum: int
    species_counts: dict[str, tuple[int, int, int]]


def load_cohort_config(path: Path) -> SpeciesBenchmarkConfig:
    """Read cohort bounds and per-species counts from a YAML profile.

    Parameters
    ----------
    path : Path
        Profile declaring ``limits`` and ``species``. Each species specifies
        ``spectra``, ``matched_spectra`` and ``arrow_only_spectra``.

    Returns
    -------
    SpeciesBenchmarkConfig
        Validated bounds and expected counts in the declared species order.
    """
    profile = yaml.safe_load(path.read_text())
    limits = profile["limits"]
    bounds = tuple(limits[key] for key in ("source_spectra", "target_spectra", "peaks_per_spectrum"))
    if any(type(value) is not int or value <= 0 for value in bounds):
        raise ValueError("cohort limits must be positive integers")
    species_counts = {}
    for species, counts in profile["species"].items():
        if not isinstance(species, str) or not species or Path(species).name != species or species in {".", ".."}:
            raise ValueError(f"invalid cohort species filename: {species!r}")
        expected = tuple(counts[key] for key in ("spectra", "matched_spectra", "arrow_only_spectra"))
        if any(type(value) is not int or value < 0 for value in expected):
            raise ValueError(f"{species}: expected spectrum counts must be nonnegative integers")
        total, matched, arrow_only = expected
        if total < 1 or matched + arrow_only != total:
            raise ValueError(f"{species}: matched and Arrow-only spectra must sum to the positive total")
        if total > bounds[1] or matched > bounds[0]:
            raise ValueError(f"{species}: expected spectrum counts exceed cohort limits")
        species_counts[species] = expected
    if not species_counts:
        raise ValueError("cohort must declare at least one species")
    return SpeciesBenchmarkConfig(*bounds, species_counts)


@dataclass(frozen=True)
class SpeciesBuildResult:
    """Cardinality and artifact paths for one curated species."""

    species: str
    source_rows: int
    retained_rows: int
    source_matched_rows: int
    arrow_only_rows: int
    output_mgf: str
    output_arrow: str
    manifest_path: str
    missing_mgf: str
    missing_manifest_path: str


@dataclass(frozen=True)
class SpeciesBenchmarkPaths:
    """Source and destination paths for one species build."""

    source_mgf: Path
    source_arrow: Path
    output_mgf: Path
    output_arrow: Path
    manifest_path: Path
    missing_mgf: Path
    missing_manifest_path: Path


@dataclass(frozen=True)
class _SpeciesScanResult:
    """In-memory match result used to write one species transactionally."""

    source_rows: int
    target_rows: list[int]
    manifest_rows: list[dict]
    missing_manifest_rows: list[dict]
    source_matched_rows: int


def _read_arrow_table(path: Path, max_spectra: int) -> pa.Table:
    assert max_spectra > 0, "Arrow spectrum limit must be positive"
    if not path.is_file():
        raise FileNotFoundError(f"Arrow shard does not exist: {path}")
    with path.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    missing = sorted(_REQUIRED_ARROW_COLUMNS - set(table.column_names))
    if missing:
        raise ValueError(f"Arrow shard is missing required columns: {missing}")
    if table.num_rows < 1 or table.num_rows > max_spectra:
        raise ValueError(f"Arrow spectrum count outside supported range 1..{max_spectra}: {table.num_rows}")
    return table


def _spectrum_fingerprint(
    charge: int,
    precursor_mz: float,
    mzs: list[float] | np.ndarray,
    intensities: list[float] | np.ndarray,
    max_peaks: int,
) -> bytes:
    """Match historical MGF rows using their saved precursor hypothesis and peaks."""
    assert max_peaks > 0, "spectrum peak limit must be positive"
    mz_array = np.asarray(mzs, dtype="<f4")
    intensity_array = np.asarray(intensities, dtype="<f4")
    if mz_array.ndim != 1 or intensity_array.ndim != 1:
        raise ValueError("spectrum peak arrays must be one-dimensional")
    if len(mz_array) != len(intensity_array):
        raise ValueError("spectrum m/z and intensity arrays have different lengths")
    if len(mz_array) < 1 or len(mz_array) > max_peaks:
        raise ValueError(f"spectrum peak count outside supported range 1..{max_peaks}: {len(mz_array)}")
    digest = hashlib.blake2b(digest_size=20)
    digest.update(struct.pack("<qdI", int(charge), float(precursor_mz), len(mz_array)))
    digest.update(mz_array.tobytes())
    digest.update(intensity_array.tobytes())
    return digest.digest()


def _arrow_targets(table: pa.Table, config: SpeciesBenchmarkConfig) -> tuple[dict[bytes, list[int]], list[dict]]:
    assert 0 < table.num_rows <= config.max_target_spectra, "target cohort exceeds configured bounds"
    columns = table.select(
        [
            "spec_idx",
            "sequence",
            "mods",
            "mod_sites",
            "charge",
            "charge_observed",
            "precursor_mz",
            "precursor_mz_observed",
            "rt",
            "mzs",
            "intensities",
        ]
    ).to_pylist()
    targets: dict[bytes, list[int]] = {}
    for row_index, row in enumerate(columns):
        charge = row["charge_observed"]
        if charge is None or not np.isfinite(charge) or charge < 0 or charge != int(charge):
            raise ValueError(f"Arrow row {row_index}: charge_observed must be a nonnegative integer")
        observed_mz = row["precursor_mz_observed"]
        if observed_mz is None or not np.isfinite(observed_mz) or observed_mz <= 0:
            raise ValueError(f"Arrow row {row_index}: precursor_mz_observed must be finite and positive")
        # Only historical row matching uses the search-derived precursor; inference uses the observed value.
        fingerprint = _spectrum_fingerprint(
            row["charge"], row["precursor_mz"], row["mzs"], row["intensities"], config.max_peaks_per_spectrum
        )
        targets.setdefault(fingerprint, []).append(row_index)
    if sum(len(rows) for rows in targets.values()) != table.num_rows:
        raise AssertionError("target fingerprint cardinality changed unexpectedly")
    return targets, columns


def _source_values(spectrum: dict) -> tuple[str, int, float, np.ndarray, np.ndarray]:
    params = spectrum["params"]
    sequence = str(params.get("seq", ""))
    if not sequence:
        raise ValueError(f"source MGF spectrum lacks SEQ: {params.get('title', '')!r}")
    charge_values = params.get("charge", [])
    if len(charge_values) != 1:
        raise ValueError(f"source MGF spectrum must have exactly one charge: {params.get('title', '')!r}")
    precursor = params.get("pepmass", [])
    if not precursor:
        raise ValueError(f"source MGF spectrum lacks PEPMASS: {params.get('title', '')!r}")
    return (
        bare_sequence(sequence),
        int(charge_values[0]),
        float(precursor[0]),
        np.asarray(spectrum["m/z array"], dtype="<f4"),
        np.asarray(spectrum["intensity array"], dtype="<f4"),
    )


def _source_scan(params: dict, source_row: int) -> int:
    scans = params.get("scans")
    if scans is not None:
        return int(scans)
    match = _TITLE_INDEX.search(str(params.get("title", "")))
    return int(match.group(1)) if match else source_row


def _format_arrow_sequence(row: dict) -> str:
    sequence = str(row["sequence"])
    modifications = str(row["mods"] or "")
    modification_sites = str(row["mod_sites"] or "")
    if not modifications:
        if modification_sites:
            raise ValueError("Arrow modification sites are present without modifications")
        return sequence
    mods = modifications.split(";")
    sites = modification_sites.split(";")
    if len(mods) != len(sites):
        raise ValueError("Arrow modifications and modification sites have different lengths")
    seen_sites: set[int] = set()
    for modification, site_text in zip(mods, sites, strict=True):
        if f"[{modification}]" not in _MODIFICATION_MASSES:
            raise ValueError(f"unknown Arrow modification: {modification!r}")
        site = int(site_text)
        if site < -1 or site > len(sequence):
            raise ValueError(f"Arrow modification site outside -1..{len(sequence)}: {site}")
        if site in seen_sites:
            raise ValueError(f"multiple Arrow modifications share site {site}")
        seen_sites.add(site)
    return format_sequence_with_mods(sequence, modifications, modification_sites)


def _write_mgf_spectrum(handle: TextIO, row: dict, species: str, output_row: int, max_peaks: int) -> None:
    assert output_row >= 0, "output spectrum indices must be nonnegative"
    mzs = np.asarray(row["mzs"], dtype="<f4")
    intensities = np.asarray(row["intensities"], dtype="<f4")
    _spectrum_fingerprint(row["charge_observed"], row["precursor_mz_observed"], mzs, intensities, max_peaks)
    handle.write("BEGIN IONS\n")
    handle.write(f"TITLE=Index={output_row},SourceFile={species}\n")
    handle.write(f"SCANS={output_row}\n")
    handle.write(f"PEPMASS={float(row['precursor_mz_observed'])!r}\n")
    handle.write(f"CHARGE={int(row['charge_observed'])}+\n")
    retention_time = float(row["rt"])
    if retention_time > 0:
        handle.write(f"RTINSECONDS={retention_time * 60!r}\n")
    handle.write(f"SEQ={_format_arrow_sequence(row)}\n")
    handle.writelines(f"{float(mz)!r} {float(intensity)!r}\n" for mz, intensity in zip(mzs, intensities, strict=True))
    handle.write("END IONS\n\n")


def _manifest_row(
    species: str,
    source: tuple[int, dict] | None,
    target_match: tuple[int, int, dict] | None,
) -> dict:
    retained = target_match is not None
    if source is None:
        if target_match is None:
            raise AssertionError("manifest row has neither source nor target")
        source_row = None
        source_title = f"Index={target_match[1]},SourceFile={species}"
        source_scan = pd.NA
        spectrum = None
    else:
        source_row, spectrum = source
        source_title = str(spectrum["params"].get("title", ""))
        source_scan = _source_scan(spectrum["params"], source_row)
    if target_match is not None:
        target_row, target_mgf_row, target = target_match
        sequence = str(target["sequence"])
        charge = int(target["charge"])
        charge_observed = int(target["charge_observed"])
        precursor_mz = float(target["precursor_mz"])
        precursor_mz_observed = float(target["precursor_mz_observed"])
        retention_time = float(target["rt"])
        hdf_spec_idx = int(target["spec_idx"])
    else:
        if spectrum is None:
            raise AssertionError("unmatched manifest row lacks a source spectrum")
        target_row = None
        target_mgf_row = None
        sequence, charge, precursor_mz, _mzs, _intensities = _source_values(spectrum)
        precursor_mz_observed = pd.NA
        charge_observed = pd.NA
        retention_time = float(spectrum["params"].get("rtinseconds", 0.0))
        hdf_spec_idx = pd.NA
    return {
        "species": species,
        "mgf_row": source_row if source_row is not None else pd.NA,
        "source_mgf_row": source_row if source_row is not None else pd.NA,
        "target_mgf_row": target_mgf_row if retained else pd.NA,
        "hdf_row": target_row if retained else pd.NA,
        "hdf_spec_idx": hdf_spec_idx,
        "target_arrow_row": target_row if retained else pd.NA,
        "title": source_title,
        "scan": source_scan,
        "sequence": sequence,
        "charge": charge,
        "charge_observed": charge_observed,
        "precursor_mz": precursor_mz,
        "precursor_mz_observed": precursor_mz_observed,
        "retention_time": retention_time,
        "retained": retained,
    }


def _write_arrow(path: Path, table: pa.Table, target_rows: list[int]) -> None:
    reordered = table.take(pa.array(target_rows, type=pa.int64()))
    reordered = reordered.set_column(
        reordered.schema.get_field_index("charge"), "charge", reordered.column("charge_observed").cast(pa.int64())
    )
    with path.open("wb") as handle, ipc.new_stream(handle, reordered.schema) as writer:
        writer.write_table(reordered)


def _write_manifest(path: Path, rows: list[dict]) -> None:
    pd.DataFrame.from_records(rows, columns=_MANIFEST_COLUMNS).to_csv(path, index=False)


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp")


def _next_target_row(
    fingerprint: bytes,
    targets: dict[bytes, list[int]],
    target_offsets: dict[bytes, int],
    source_row: int,
) -> int | None:
    target_rows = targets.get(fingerprint)
    if target_rows is None:
        return None
    target_offset = target_offsets.get(fingerprint, 0)
    if target_offset >= len(target_rows):
        raise ValueError(f"target spectrum matched more than once in source MGF at row {source_row}")
    target_offsets[fingerprint] = target_offset + 1
    return target_rows[target_offset]


def _scan_source_mgf(
    species: str,
    paths: SpeciesBenchmarkPaths,
    arrow_targets: tuple[dict[bytes, list[int]], list[dict]],
    temporary_mgfs: tuple[Path, Path],
    config: SpeciesBenchmarkConfig,
) -> _SpeciesScanResult:
    targets, target_records = arrow_targets
    assert len(target_records) <= config.max_target_spectra, "target cohort exceeds configured bounds"
    matched_target_rows: set[int] = set()
    target_offsets: dict[bytes, int] = {}
    retained_target_rows: list[int] = []
    manifest_rows: list[dict] = []
    missing_manifest_rows: list[dict] = []
    with temporary_mgfs[0].open("w") as output_handle, temporary_mgfs[1].open("w") as missing_handle:
        for source_row, spectrum in enumerate(mgf.read(str(paths.source_mgf), use_index=False)):
            if source_row >= config.max_source_spectra:
                raise ValueError(f"source MGF exceeds {config.max_source_spectra} spectra: {paths.source_mgf}")
            _sequence, charge, precursor_mz, mzs, intensities = _source_values(spectrum)
            fingerprint = _spectrum_fingerprint(charge, precursor_mz, mzs, intensities, config.max_peaks_per_spectrum)
            target_row = _next_target_row(fingerprint, targets, target_offsets, source_row)
            target_match = None
            if target_row is not None:
                matched_target_rows.add(target_row)
                retained_target_rows.append(target_row)
                target_mgf_row = len(retained_target_rows) - 1
                target = target_records[target_row]
                target_match = (target_row, target_mgf_row, target)
                _write_mgf_spectrum(output_handle, target, species, target_mgf_row, config.max_peaks_per_spectrum)
            manifest_rows.append(_manifest_row(species, (source_row, spectrum), target_match))
        source_rows = len(manifest_rows)
        # The authoritative cohort can contain acquisitions absent from the historical MGF.
        for target_row, target in enumerate(target_records):
            if target_row not in matched_target_rows:
                target_mgf_row = len(retained_target_rows)
                retained_target_rows.append(target_row)
                _write_mgf_spectrum(output_handle, target, species, target_mgf_row, config.max_peaks_per_spectrum)
                missing_mgf_row = len(missing_manifest_rows)
                _write_mgf_spectrum(missing_handle, target, species, missing_mgf_row, config.max_peaks_per_spectrum)
                manifest_row = _manifest_row(species, None, (target_row, target_mgf_row, target))
                missing_manifest_row = {
                    **manifest_row,
                    "mgf_row": missing_mgf_row,
                    "title": f"Index={missing_mgf_row},SourceFile={species}",
                    "scan": missing_mgf_row,
                }
                manifest_rows.append(manifest_row)
                missing_manifest_rows.append(missing_manifest_row)
    target_rows = len(target_records)
    if len(retained_target_rows) != target_rows:
        raise AssertionError("retained Arrow row count does not match the target table")
    if len(set(retained_target_rows)) != target_rows:
        raise AssertionError("retained Arrow rows are not one-to-one")
    if len(manifest_rows) != source_rows + len(missing_manifest_rows):
        raise AssertionError("manifest cardinality does not cover source and Arrow-only rows")
    return _SpeciesScanResult(
        source_rows=source_rows,
        target_rows=retained_target_rows,
        manifest_rows=manifest_rows,
        missing_manifest_rows=missing_manifest_rows,
        source_matched_rows=len(matched_target_rows),
    )


def build_species_benchmark(
    species: str, paths: SpeciesBenchmarkPaths, config: SpeciesBenchmarkConfig
) -> SpeciesBuildResult:
    """Match historical spectra and write the authoritative species cohort.

    Parameters
    ----------
    species : str
        Species name used in output titles and the identity manifest.
    paths : SpeciesBenchmarkPaths
        Input Arrow/MGF files and destinations for the aligned outputs.
    config : SpeciesBenchmarkConfig
        Cohort profile containing processing bounds and expected populations.

    Returns
    -------
    SpeciesBuildResult
        Spectrum counts and written artifact paths.
    """
    assert species in config.species_counts, "species must be declared in the cohort profile"
    table = _read_arrow_table(paths.source_arrow, config.max_target_spectra)
    targets = _arrow_targets(table, config)
    final_paths = (
        paths.output_mgf,
        paths.output_arrow,
        paths.manifest_path,
        paths.missing_mgf,
        paths.missing_manifest_path,
    )
    temporary_paths = tuple(_temporary_path(path) for path in final_paths)
    for path in (*final_paths, *temporary_paths):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite benchmark artifact: {path}")
    for path in final_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    try:
        scan = _scan_source_mgf(
            species,
            paths,
            targets,
            (temporary_paths[0], temporary_paths[3]),
            config,
        )
        _write_arrow(temporary_paths[1], table, scan.target_rows)
        _write_manifest(temporary_paths[2], scan.manifest_rows)
        _write_manifest(temporary_paths[4], scan.missing_manifest_rows)
        for temporary, final in zip(temporary_paths, final_paths, strict=True):
            temporary.replace(final)
    except BaseException:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
        raise
    arrow_only_rows = len(scan.missing_manifest_rows)
    assert scan.source_matched_rows + arrow_only_rows == len(scan.target_rows), "output cohort lost spectra"
    return SpeciesBuildResult(
        species=species,
        source_rows=scan.source_rows,
        retained_rows=len(scan.target_rows),
        source_matched_rows=scan.source_matched_rows,
        arrow_only_rows=arrow_only_rows,
        output_mgf=str(paths.output_mgf),
        output_arrow=str(paths.output_arrow),
        manifest_path=str(paths.manifest_path),
        missing_mgf=str(paths.missing_mgf),
        missing_manifest_path=str(paths.missing_manifest_path),
    )


def _single_arrow_shard(species_dir: Path) -> Path:
    shards = sorted(species_dir.glob("data-*-of-*.arrow"))
    if len(shards) != 1:
        raise ValueError(f"expected exactly one Arrow shard in {species_dir}, found {len(shards)}")
    return shards[0]


def _validate_results(results: list[SpeciesBuildResult], config: SpeciesBenchmarkConfig) -> None:
    assert config.species_counts, "cohort profile must declare species"
    species = tuple(result.species for result in results)
    expected_species = tuple(config.species_counts)
    if species != expected_species:
        raise ValueError(f"curated species order must be {expected_species}, found {species}")
    for result in results:
        expected = config.species_counts[result.species]
        observed = (result.retained_rows, result.source_matched_rows, result.arrow_only_rows)
        if observed != expected:
            raise ValueError(
                f"{result.species} cardinalities (full, matched, missing) must be {expected}, found {observed}"
            )
    total_retained = sum(result.retained_rows for result in results)
    total_matched = sum(result.source_matched_rows for result in results)
    total_missing = sum(result.arrow_only_rows for result in results)
    assert total_matched + total_missing == total_retained, "matched and Arrow-only counts do not cover the cohort"


def _materialize_hdfs(output_root: Path, results: list[SpeciesBuildResult]) -> None:
    """Convert each authoritative output Arrow shard to the suite's HDF format."""
    for result in results:
        output_hdf = output_root / "hdf" / f"{result.species}.hdf"
        arrow_to_hdf(Path(result.output_arrow).parent, output_hdf)
        actual_rows = hdf_rows(output_hdf)
        if actual_rows != result.retained_rows:
            raise ValueError(f"{result.species} output HDF has {actual_rows:,} rows; expected {result.retained_rows:,}")


def _write_dataset_metadata(source_root: Path, output_root: Path, results: list[SpeciesBuildResult]) -> None:
    assert results, "cohort metadata requires at least one species"
    assert len({result.species for result in results}) == len(results), "cohort species must be unique"
    source_info = json.loads((source_root / "dataset_info.json").read_text())
    source_info["splits"] = {result.species: source_info["splits"][result.species] for result in results}
    for result in results:
        split = source_info["splits"][result.species]
        split["num_examples"] = result.retained_rows
        split["num_bytes"] = Path(result.output_arrow).stat().st_size
    (output_root / "dataset_info.json").write_text(json.dumps(source_info, indent=2) + "\n")
    source_dict = source_root / "dataset_dict.json"
    if source_dict.is_file():
        dataset_dict = json.loads(source_dict.read_text())
        dataset_dict["splits"] = [result.species for result in results]
        (output_root / "dataset_dict.json").write_text(json.dumps(dataset_dict, indent=2) + "\n")


def _write_benchmark_metadata(
    source_arrow_root: Path, source_mgf_dir: Path, output_root: Path, results: list[SpeciesBuildResult]
) -> None:
    records = []
    for result in results:
        record = asdict(result)
        record["matched_rows"] = result.source_matched_rows
        record["missing_rows"] = result.arrow_only_rows
        record["source_mgf"] = str(source_mgf_dir / f"{result.species}.mgf")
        record["source_arrow"] = str(_single_arrow_shard(source_arrow_root / result.species))
        output_hdf = output_root / "hdf" / f"{result.species}.hdf"
        record["output_hdf"] = str(output_hdf)
        records.append(record)
    total_retained = sum(row.retained_rows for row in results)
    total_matched = sum(row.source_matched_rows for row in results)
    total_missing = sum(row.arrow_only_rows for row in results)
    metadata = {
        "total_retained_rows": total_retained,
        "total_source_matched_rows": total_matched,
        "total_arrow_only_rows": total_missing,
        "total_matched_rows": total_matched,
        "total_missing_rows": total_missing,
        "species": records,
    }
    (output_root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


@app.command()
def build(
    source_arrow_root: Path = typer.Argument(..., exists=True, file_okay=False),
    source_mgf_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    output_root: Path = typer.Argument(...),
    cohort_config: Path = typer.Option(..., "--cohort-config", exists=True, dir_okay=False),
) -> None:
    """Build aligned model inputs and historical spectrum mappings for a cohort.

    Parameters
    ----------
    source_arrow_root : Path
        Authoritative Arrow dataset with one shard per species directory.
    source_mgf_dir : Path
        Historical labelled MGFs used to establish matching and spectrum order.
    output_root : Path
        Fresh destination for aligned inputs, manifests and Arrow-only MGFs.
    cohort_config : Path
        YAML profile declaring species, expected spectrum counts and bounds.
    """
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    config = load_cohort_config(cohort_config)
    output_root.mkdir(parents=True)
    results: list[SpeciesBuildResult] = []
    try:
        for species in config.species_counts:
            result = build_species_benchmark(
                species,
                SpeciesBenchmarkPaths(
                    source_mgf=source_mgf_dir / f"{species}.mgf",
                    source_arrow=_single_arrow_shard(source_arrow_root / species),
                    output_mgf=output_root / "mgf" / f"{species}.mgf",
                    output_arrow=output_root / "arrow" / species / "data-00000-of-00001.arrow",
                    manifest_path=output_root / "manifests" / f"{species}.csv",
                    missing_mgf=output_root / "missing_mgf" / f"{species}.mgf",
                    missing_manifest_path=output_root / "missing_manifests" / f"{species}.csv",
                ),
                config,
            )
            results.append(result)
        _validate_results(results, config)
        _materialize_hdfs(output_root, results)
        _write_dataset_metadata(source_arrow_root, output_root / "arrow", results)
        manifests = [pd.read_csv(result.manifest_path) for result in results]
        pd.concat(manifests, ignore_index=True).to_csv(output_root / "manifest.csv", index=False)
        _write_benchmark_metadata(source_arrow_root, source_mgf_dir, output_root, results)
    except BaseException as original_error:
        try:
            shutil.rmtree(output_root)
        except OSError as cleanup_error:
            original_error.add_note(f"failed to remove fresh output root {output_root}: {cleanup_error}")
        raise
    assert tuple(result.species for result in results) == tuple(config.species_counts), "cohort species changed"
    typer.echo(f"built {sum(result.retained_rows for result in results):,} spectra in {output_root}")


if __name__ == "__main__":
    app()
