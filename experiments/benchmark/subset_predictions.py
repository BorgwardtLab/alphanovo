"""Subset existing Nine Species predictions through a validated spectrum manifest."""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from experiments.benchmark.helixnovo2_to_csv import convert_helixnovo2
from experiments.benchmark.helixnovo_to_csv import convert_helixnovo
from experiments.benchmark.registry import ModelSpec
from experiments.benchmark.staging import normalize_species

AUDIT_COLUMNS = [
    "model",
    "species",
    "source_rows",
    "retained_rows",
    "written_rows",
    "missing_rows",
    "status",
    "source_path",
    "output_path",
]
CANONICAL_NINE_SPECIES = frozenset(
    {
        "apis_mellifera",
        "bacillus_subtilis",
        "candidatus_endoloripes",
        "h._sapiens",
        "methanosarcina_mazei",
        "mus_musculus",
        "saccharomyces_cerevisiae",
        "solanum_lycopersicum",
        "vigna_mungo",
    }
)
_INDEX = re.compile(r"index=(\d+)", re.IGNORECASE)
_TITLE_INDEX = re.compile(r"Index=(\d+)")
_SCAN = re.compile(r"scan(?:=|:)\s*(\d+)", re.IGNORECASE)
_INSTANOVO_SPECTRUM_ID = re.compile(r":(\d+)$")


@dataclass(frozen=True)
class _AdapterResult:
    source_rows: int
    written_rows: int
    output_path: Path


def _path_species(path: Path) -> str:
    name = path.name
    for suffix in ("_rnova_denovo_seq.csv", "_predictions.csv", "_denovo.txt", ".txt"):
        name = name.removesuffix(suffix)
    return normalize_species(name)


def _manifest_by_species(manifest: pd.DataFrame) -> dict[str, tuple[str, pd.DataFrame]]:
    required = {"species", "mgf_row", "hdf_row", "hdf_spec_idx", "title", "scan", "retained"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    result: dict[str, tuple[str, pd.DataFrame]] = {}
    for species, frame in manifest.groupby("species", sort=False):
        key = normalize_species(str(species))
        if key in result:
            raise ValueError(f"ambiguous manifest species key: {key}")
        ordered = frame.sort_values("mgf_row", kind="stable").copy()
        if ordered["mgf_row"].astype(int).tolist() != list(range(len(ordered))):
            raise ValueError(f"manifest MGF rows are not dense for {species}")
        result[key] = (str(species), ordered)
    return result


def _candidate_paths(model_name: str, source_dir: Path) -> list[Path]:
    if model_name == "AlphaNovo":
        return sorted(path for path in source_dir.rglob("*_predictions.csv") if path.is_file())
    if model_name in {"AdaNovo", "Casanovo", "ModaNovo"}:
        return sorted(path for path in source_dir.rglob("*.mztab") if path.is_file())
    if model_name in {"PiHelixNovo", "PiHelixNovo2"}:
        native = sorted(path for path in source_dir.rglob("*_denovo.txt") if path.is_file())
        native_species = {_path_species(path) for path in native}
        converted = sorted(
            path for path in source_dir.rglob("*.csv") if path.is_file() and _path_species(path) not in native_species
        )
        return [*native, *converted]
    extension = "*.tsv" if model_name == "PiPrimeNovo" else "*.csv"
    return sorted(path for path in source_dir.rglob(extension) if path.is_file())


def _index_sources(model_name: str, source_dir: Path) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in _candidate_paths(model_name, source_dir):
        if model_name == "RNoVA":
            _reject_rnova_backup_path(path)
        key = _path_species(path)
        if key in indexed:
            raise ValueError(f"ambiguous prediction files for species {key}: {indexed[key]} and {path}")
        indexed[key] = path
    return indexed


def _reject_rnova_backup_path(path: Path) -> None:
    resolved = path.resolve()
    if any(part.casefold() == "rnova_b128_backup".casefold() for part in resolved.parts):
        raise ValueError(f"RNoVA_b128_backup is prohibited: {path} resolves to {resolved}")


def _reject_directory_overlap(source_dir: Path, destination_dir: Path) -> None:
    source = source_dir.resolve()
    destination = destination_dir.resolve()
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError(f"source and destination directories overlap: source={source}, destination={destination}")


def _require_clean_destination(source_dir: Path, destination_dir: Path) -> None:
    if not destination_dir.exists() and not destination_dir.is_symlink():
        return
    if not destination_dir.is_dir() or destination_dir.is_symlink():
        raise ValueError(f"prediction subsetting requires a clean destination directory: {destination_dir}")

    source_inodes = {
        (source.stat().st_dev, source.stat().st_ino) for source in source_dir.rglob("*") if source.is_file()
    }
    artifacts = [path for path in destination_dir.rglob("*") if path.is_file() or path.is_symlink()]
    for artifact in artifacts:
        try:
            inode = (artifact.stat().st_dev, artifact.stat().st_ino)
        except OSError:
            continue
        if inode in source_inodes:
            raise ValueError(f"destination artifact aliases source file: {artifact}")
    if artifacts:
        raise ValueError(
            f"prediction subsetting requires a clean destination directory; found existing artifact: {artifacts[0]}"
        )


def _dense_maps(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, int]]:
    retained = frame.loc[frame["retained"].astype(bool)].copy()
    retained["mgf_row"] = retained["mgf_row"].astype(int)
    return retained, {int(row): dense for dense, row in enumerate(retained["mgf_row"])}


def _competitor_native_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Match ``stage_mgf`` availability, source identities and target title semantics."""
    if "charge" not in manifest:
        raise ValueError("competitor manifest is missing acquisition charge")
    charges = pd.to_numeric(manifest["charge"], errors="coerce")
    if not (charges.notna() & charges.ge(0) & charges.mod(1).eq(0)).all():
        raise ValueError("competitor manifest requires explicit nonnegative integral acquisition charges")
    if not charges.eq(0).any():
        return manifest
    native = manifest.loc[charges.gt(0)].copy()
    native["_reference_title"] = native["title"]
    native["mgf_row"] = range(len(native))
    native["scan"] = range(len(native))
    native["title"] = [f"Index={index}" for index in range(len(native))]
    native["_target_native_title"] = native["_reference_title"]
    if (charges.eq(0) & manifest["retained"].astype(bool)).any():
        retained = native["retained"].astype(bool)
        native.loc[retained, "_target_native_title"] = [f"Index={index}" for index in range(int(retained.sum()))]
    assert native["title"].is_unique
    assert native["scan"].is_unique
    return native


def _require_unique(values: pd.Series, label: str) -> None:
    duplicates = values[values.duplicated(keep=False)]
    if not duplicates.empty:
        raise ValueError(f"ambiguous {label}: {duplicates.iloc[0]!r}")


def _rewrite_title(value: str, dense: int) -> str:
    if _TITLE_INDEX.search(value):
        return _TITLE_INDEX.sub(f"Index={dense}", value, count=1)
    if _INDEX.search(value):
        return _INDEX.sub(f"index={dense}", value, count=1)
    if _SCAN.search(value):
        return _SCAN.sub(f"scan={dense}", value, count=1)
    return value


def _alphanovo_native_spectra(manifest: pd.DataFrame) -> pd.DataFrame:
    """Match the conditional native indexing used by ``precursor_inputs.stage_hdf``."""
    if "charge" not in manifest:
        raise ValueError("AlphaNovo manifest is missing acquisition charge")
    hdf = manifest.loc[manifest["hdf_row"].notna()].sort_values("hdf_row", kind="stable").copy()
    hdf_rows = pd.to_numeric(hdf["hdf_row"], errors="raise")
    if hdf_rows.tolist() != list(range(len(hdf))):
        raise ValueError("AlphaNovo manifest HDF rows must be dense zero-based spectrum positions")
    hdf_spec_idx = hdf["hdf_spec_idx"].astype(int)
    _require_unique(hdf_spec_idx, "manifest hdf_spec_idx")
    charges = pd.to_numeric(hdf["charge"], errors="coerce")
    if not (charges.notna() & charges.ge(0) & charges.mod(1).eq(0)).all():
        raise ValueError("AlphaNovo manifest requires explicit nonnegative integral acquisition charges")
    available = charges.gt(0)
    native = hdf.loc[available].copy()
    native["_native_spec_idx"] = range(len(native)) if charges.eq(0).any() else hdf_spec_idx
    assert native["_native_spec_idx"].is_unique
    return native


def subset_alphanovo(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset AlphaNovo beams with native acquisition-charge availability mapping.

    Parameters
    ----------
    source_path : Path
        Native prediction CSV. When the source HDF has unknown acquisition
        charges, spectrum indices address only its charge-known spectra densely.
    output_path : Path
        Destination for retained beams with dense charge-known spectrum indices.
    manifest : pandas.DataFrame
        Full source spectrum manifest, including HDF positions and acquisition
        charges. Unknown-charge spectra remain in the reference denominator.

    Returns
    -------
    _AdapterResult
        Prediction coverage and the written CSV path.
    """
    frame = pd.read_csv(source_path)
    required = {"spec_idx", "beam_rank"}
    if not required.issubset(frame.columns):
        raise ValueError(f"AlphaNovo prediction is missing columns: {sorted(required - set(frame.columns))}")
    composite = frame[["spec_idx", "beam_rank"]].apply(tuple, axis=1)
    _require_unique(composite, "AlphaNovo (spec_idx, beam_rank)")
    native = _alphanovo_native_spectra(manifest)
    unknown = set(frame["spec_idx"].astype(int)) - set(native["_native_spec_idx"])
    if unknown:
        raise ValueError(
            f"AlphaNovo spec_idx values are absent from manifest native HDF indices: {sorted(unknown)[:5]}"
        )
    retained = native.loc[native["retained"].astype(bool)].sort_values("mgf_row", kind="stable")
    retained_hdf_to_dense = {
        int(source_index): dense for dense, source_index in enumerate(retained["_native_spec_idx"])
    }
    selected = frame.loc[frame["spec_idx"].astype(int).isin(retained_hdf_to_dense)].copy()
    selected["spec_idx"] = selected["spec_idx"].astype(int).map(retained_hdf_to_dense)
    selected = selected.sort_values(["spec_idx", "beam_rank"], kind="stable")
    assert set(selected["spec_idx"]).issubset(range(len(retained)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)
    return _AdapterResult(frame["spec_idx"].nunique(), selected["spec_idx"].nunique(), output_path)


def _read_mztab(path: Path) -> tuple[list[str], list[str], list[list[str]]]:
    metadata: list[str] = []
    header: list[str] | None = None
    rows: list[list[str]] = []
    for line in path.read_text().splitlines(keepends=True):
        fields = line.rstrip("\r\n").split("\t")
        if fields[0] == "PSH":
            if header is not None:
                raise ValueError(f"ambiguous multiple PSH rows in {path}")
            header = fields
        elif fields[0] == "PSM":
            if header is None or len(fields) != len(header):
                raise ValueError(f"malformed PSM row in {path}")
            rows.append(fields)
        else:
            metadata.append(line)
    if header is None or "spectra_ref" not in header:
        raise ValueError(f"mzTab has no PSH spectra_ref column: {path}")
    return metadata, header, rows


def subset_mztab_index(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset an mzTab through ``spectra_ref=index=N`` and rewrite dense indices."""
    metadata, header, rows = _read_mztab(source_path)
    ref_column = header.index("spectra_ref")
    indices: list[int] = []
    for row in rows:
        match = _INDEX.search(row[ref_column])
        if match is None:
            raise ValueError(f"mzTab spectra_ref has no index: {row[ref_column]!r}")
        indices.append(int(match.group(1)))
    _require_unique(pd.Series(indices, dtype=int), "mzTab spectra_ref index")
    manifest_rows = set(manifest["mgf_row"].astype(int))
    unknown = set(indices) - manifest_rows
    if unknown:
        raise ValueError(f"mzTab indices are absent from manifest: {sorted(unknown)[:5]}")
    retained, dense_by_mgf = _dense_maps(manifest)
    retained_rows = set(retained["mgf_row"].astype(int))
    selected: list[list[str]] = []
    for index, row in zip(indices, rows, strict=True):
        if index not in retained_rows:
            continue
        rewritten = list(row)
        rewritten[ref_column] = _INDEX.sub(f"index={dense_by_mgf[index]}", rewritten[ref_column], count=1)
        selected.append(rewritten)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        handle.writelines(metadata)
        handle.write("\t".join(header) + "\n")
        handle.writelines("\t".join(row) + "\n" for row in selected)
    return _AdapterResult(len(rows), len(selected), output_path)


def subset_modanovo(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset ModaNovo by an order-preserving title/precursor identity."""
    metadata, header, rows = _read_mztab(source_path)
    required = {"idx", "opt_title", "charge", "exp_mass_to_charge"}
    if not required.issubset(header):
        raise ValueError(f"ModaNovo mzTab is missing columns: {sorted(required - set(header))}")
    index_column = header.index("idx")
    title_column = header.index("opt_title")
    charge_column = header.index("charge")
    mz_column = header.index("exp_mass_to_charge")
    try:
        indices = [int(row[index_column]) for row in rows]
        charges = [int(float(row[charge_column])) for row in rows]
        precursor_mz = [float(row[mz_column]) for row in rows]
    except ValueError as error:
        raise ValueError(f"ModaNovo mzTab contains a malformed numeric identity field: {source_path}") from error
    if indices != list(range(len(rows))):
        raise ValueError("ModaNovo mzTab idx must equal dense zero-based prediction row order")

    ordered_manifest = list(manifest.sort_values("mgf_row", kind="stable").itertuples())
    source_rows: list[int] = []
    cursor = 0
    for output_row, (row, charge, mz) in enumerate(zip(rows, charges, precursor_mz, strict=True)):
        title = row[title_column]
        matched = None
        while cursor < len(ordered_manifest):
            candidate = ordered_manifest[cursor]
            cursor += 1
            if (
                str(candidate.title) == title
                and not pd.isna(candidate.charge)
                and int(candidate.charge) == charge
                and not pd.isna(candidate.precursor_mz)
                and abs(float(candidate.precursor_mz) - mz) <= 1e-3
            ):
                matched = int(candidate.mgf_row)
                break
        if matched is None:
            raise ValueError(
                f"ModaNovo row {output_row} cannot be resynchronized to the manifest by title, charge and m/z"
            )
        source_rows.append(matched)

    retained, dense_by_mgf = _dense_maps(manifest)
    retained_rows = set(retained["mgf_row"].astype(int))
    title_field = "_target_native_title" if "_target_native_title" in manifest else "title"
    target_titles = manifest.set_index("mgf_row")[title_field]
    selected: list[list[str]] = []
    for mgf_row, row in zip(source_rows, rows, strict=True):
        if mgf_row not in retained_rows:
            continue
        rewritten = list(row)
        rewritten[index_column] = str(dense_by_mgf[mgf_row])
        rewritten[title_column] = str(target_titles.loc[mgf_row])
        selected.append(rewritten)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        handle.writelines(metadata)
        handle.write("\t".join(header) + "\n")
        handle.writelines("\t".join(row) + "\n" for row in selected)
    return _AdapterResult(len(rows), len(selected), output_path)


def _subset_identifier_csv(
    source_path: Path,
    output_path: Path,
    manifest: pd.DataFrame,
    *,
    column: str,
    source_ids: pd.Series,
) -> _AdapterResult:
    frame = pd.read_csv(source_path)
    _require_unique(source_ids, f"{column} prediction identifier")
    manifest_ids = manifest["scan"].astype(int)
    _require_unique(manifest_ids, "manifest scan")
    mapping = dict(zip(manifest_ids, manifest["mgf_row"].astype(int), strict=True))
    unknown = set(source_ids.astype(int)) - set(mapping)
    if unknown:
        raise ValueError(f"{column} identifiers are absent from manifest: {sorted(unknown)[:5]}")
    retained, dense_by_mgf = _dense_maps(manifest)
    retained_rows = set(retained["mgf_row"].astype(int))
    mgf_rows = source_ids.astype(int).map(mapping)
    mask = mgf_rows.isin(retained_rows)
    selected = frame.loc[mask].copy()
    selected_mgf = mgf_rows.loc[mask]
    if column == "scan_number":
        selected[column] = selected_mgf.map(dense_by_mgf).to_numpy()
    else:
        selected[column] = [
            _rewrite_title(str(value), dense_by_mgf[int(mgf_row)])
            for value, mgf_row in zip(selected[column], selected_mgf, strict=True)
        ]
    selected = selected.assign(_dense=selected_mgf.map(dense_by_mgf).to_numpy()).sort_values("_dense", kind="stable")
    selected = selected.drop(columns="_dense")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)
    return _AdapterResult(len(frame), len(selected), output_path)


def subset_instanovo(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset InstaNovo using zero-based source-MGF row identifiers."""
    frame = pd.read_csv(source_path)
    required = {"scan_number", "spectrum_id", "prediction_id"}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"InstaNovo CSV is missing identifier columns: {sorted(missing)}")
    source_rows = frame["scan_number"].astype(int)
    _require_unique(source_rows, "InstaNovo scan_number")
    spectrum_rows = frame["spectrum_id"].astype(str).str.extract(_INSTANOVO_SPECTRUM_ID, expand=False)
    if spectrum_rows.isna().any() or spectrum_rows.astype("Int64").tolist() != source_rows.astype("Int64").tolist():
        raise ValueError("InstaNovo spectrum_id terminal row does not match scan_number")
    prediction_ids = pd.to_numeric(frame["prediction_id"], errors="raise")
    if prediction_ids.tolist() != list(range(len(frame))):
        raise ValueError("InstaNovo prediction_id must equal zero-based prediction row order")
    manifest_rows = set(manifest["mgf_row"].astype(int))
    unknown = set(source_rows) - manifest_rows
    if unknown:
        raise ValueError(f"InstaNovo scan_number values are absent from manifest MGF rows: {sorted(unknown)[:5]}")
    retained, dense_by_mgf = _dense_maps(manifest)
    retained_rows = set(retained["mgf_row"].astype(int))
    selected = frame.loc[source_rows.isin(retained_rows)].copy()
    selected["_dense"] = source_rows.loc[selected.index].map(dense_by_mgf)
    selected = selected.sort_values("_dense", kind="stable")
    selected["scan_number"] = selected["_dense"].astype(int)
    selected["spectrum_id"] = [
        f"{str(value).rsplit(':', maxsplit=1)[0]}:{int(dense)}"
        for value, dense in zip(selected["spectrum_id"], selected["_dense"], strict=True)
    ]
    selected["prediction_id"] = range(len(selected))
    selected = selected.drop(columns="_dense")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)
    return _AdapterResult(len(frame), len(selected), output_path)


def subset_mgf_order_csv(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset a title-bearing CSV using exact row order or an unambiguous identifier."""
    frame = pd.read_csv(source_path)
    columns = [column for column in ("spectrum_id", "title", "label") if column in frame]
    if len(columns) != 1:
        raise ValueError(f"scan-bearing CSV requires exactly one title column, found {columns}")
    column = columns[0]
    prediction_titles = frame[column].astype(str)
    manifest_titles = manifest["title"].astype(str)
    if prediction_titles.tolist() == manifest_titles.tolist():
        retained, _ = _dense_maps(manifest)
        selected = frame.iloc[retained["mgf_row"].astype(int).tolist()].copy()
        selected[column] = [_rewrite_title(str(value), dense) for dense, value in enumerate(selected[column])]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        selected.to_csv(output_path, index=False)
        return _AdapterResult(len(frame), len(selected), output_path)
    _require_unique(prediction_titles, f"{column} prediction identifier")
    _require_unique(manifest_titles, "manifest title")
    title_to_mgf = dict(zip(manifest_titles, manifest["mgf_row"].astype(int), strict=True))
    if set(prediction_titles).issubset(title_to_mgf):
        retained, dense_by_mgf = _dense_maps(manifest)
        retained_rows = set(retained["mgf_row"].astype(int))
        mgf_rows = prediction_titles.map(title_to_mgf)
        mask = mgf_rows.isin(retained_rows)
        selected = frame.loc[mask].copy()
        selected_mgf = mgf_rows.loc[mask]
        selected[column] = [
            _rewrite_title(str(value), dense_by_mgf[int(mgf_row)])
            for value, mgf_row in zip(selected[column], selected_mgf, strict=True)
        ]
        selected = (
            selected.assign(_dense=selected_mgf.map(dense_by_mgf).to_numpy())
            .sort_values("_dense", kind="stable")
            .drop(columns="_dense")
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        selected.to_csv(output_path, index=False)
        return _AdapterResult(len(frame), len(selected), output_path)
    extracted = frame[column].astype(str).str.extract(_SCAN, expand=False)
    if extracted.isna().any():
        raise ValueError(f"scan-bearing CSV contains an unparsable {column}")
    return _subset_identifier_csv(
        source_path,
        output_path,
        manifest,
        column=column,
        source_ids=extracted.astype(int),
    )


def _subset_file_order(
    source_path: Path,
    output_path: Path,
    manifest: pd.DataFrame,
    *,
    separator: str,
) -> _AdapterResult:
    frame = pd.read_csv(source_path, sep=separator, keep_default_na=False)
    if len(frame) != len(manifest):
        raise ValueError(
            f"unsafe positional prediction count for {source_path.name}: {len(frame)} rows vs {len(manifest)} spectra"
        )
    retained, _ = _dense_maps(manifest)
    selected = frame.iloc[retained["mgf_row"].astype(int).tolist()].copy()
    for column in ("label", "title", "spectrum_id"):
        if column in selected:
            selected[column] = [_rewrite_title(str(value), dense) for dense, value in enumerate(selected[column])]
    if "scan_number" in selected:
        selected["scan_number"] = range(len(selected))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, sep=separator, index=False)
    return _AdapterResult(len(frame), len(selected), output_path)


def subset_file_order_tsv(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset a TSV whose rows are exactly in source MGF order."""
    return _subset_file_order(source_path, output_path, manifest, separator="\t")


def subset_file_order_csv(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset a CSV whose rows are exactly in source MGF order."""
    return _subset_file_order(source_path, output_path, manifest, separator=",")


def _subset_helix_native(
    source_path: Path,
    output_path: Path,
    manifest: pd.DataFrame,
    *,
    fields: int,
) -> _AdapterResult:
    lines = source_path.read_text().splitlines()
    if len(lines) != len(manifest):
        raise ValueError(
            f"unsafe positional native count for {source_path.name}: {len(lines)} rows vs {len(manifest)} spectra"
        )
    retained, _ = _dense_maps(manifest)
    selected_lines: list[str] = []
    for dense, source_row in enumerate(retained["mgf_row"].astype(int)):
        row = lines[source_row].split("\t")
        if len(row) != fields:
            raise ValueError(f"native row {source_row + 1}: expected {fields} tab-separated fields, got {len(row)}")
        row[0] = _rewrite_title(row[0], dense)
        selected_lines.append("\t".join(row))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".native.tmp")
    temporary.write_text("".join(line + "\n" for line in selected_lines))
    try:
        if fields == 3:
            convert_helixnovo(temporary, output_path)
        else:
            convert_helixnovo2(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return _AdapterResult(len(lines), len(selected_lines), output_path)


def subset_helixnovo_native(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset pi-HelixNovo from native text when retained, otherwise from CSV."""
    if source_path.suffix == ".csv":
        return subset_mgf_order_csv(source_path, output_path, manifest)
    return _subset_helix_native(source_path, output_path, manifest, fields=3)


def subset_helixnovo2_native(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Subset pi-HelixNovo2 from native text when retained, otherwise from CSV."""
    if source_path.suffix == ".csv":
        return subset_mgf_order_csv(source_path, output_path, manifest)
    return _subset_helix_native(source_path, output_path, manifest, fields=11)


def subset_rnova_if_complete(source_path: Path, output_path: Path, manifest: pd.DataFrame) -> _AdapterResult:
    """Positionally subset RNoVA only when the species source is complete."""
    return _subset_file_order(source_path, output_path, manifest, separator=",")


ADAPTERS = {
    "AlphaNovo": subset_alphanovo,
    "AdaNovo": subset_mztab_index,
    "Casanovo": subset_mztab_index,
    "ContraNovo": subset_mgf_order_csv,
    "InstaNovo": subset_instanovo,
    "InstaNovo+": subset_instanovo,
    "ModaNovo": subset_modanovo,
    "PiHelixNovo": subset_helixnovo_native,
    "PiHelixNovo2": subset_helixnovo2_native,
    "PiPrimeNovo": subset_file_order_tsv,
    "RefineNovo": subset_file_order_csv,
    "RNoVA": subset_rnova_if_complete,
}


def _output_path(model_name: str, destination_dir: Path, species: str, source_path: Path) -> Path:
    if model_name == "AlphaNovo":
        return destination_dir / species / f"{species}_predictions.csv"
    if model_name in {"PiHelixNovo", "PiHelixNovo2"}:
        return destination_dir / f"{species}.csv"
    return destination_dir / source_path.name


def _audit_row(  # noqa: PLR0913 # Audit schema fields remain explicit at call sites.
    model: str,
    species: str,
    retained_rows: int,
    *,
    source_path: Path | None,
    output_path: Path | None,
    source_rows: int,
    written_rows: int,
    status: str | None = None,
) -> dict:
    missing_rows = retained_rows - written_rows
    if status is None:
        status = "complete" if missing_rows == 0 else "partial"
    return {
        "model": model,
        "species": species,
        "source_rows": source_rows,
        "retained_rows": retained_rows,
        "written_rows": written_rows,
        "missing_rows": missing_rows,
        "status": status,
        "source_path": str(source_path) if source_path is not None else None,
        "output_path": str(output_path) if output_path is not None else None,
    }


def subset_prediction_cell(
    model: ModelSpec,
    source_dir: Path,
    destination_dir: Path,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    """Subset every species prediction for one model and return a coverage audit.

    Parameters
    ----------
    model : ModelSpec
        Registered model whose name selects an explicit format adapter.
    source_dir : Path
        Read-only directory containing the existing balanced-cell predictions.
    destination_dir : Path
        Directory for derived de-leaked predictions.
    manifest : pandas.DataFrame
        Full source spectrum manifest returned by ``build_keep_manifest``, with
        explicit acquisition charges. Charge-zero spectra remain in the audit
        denominator; competitor adapters receive only the staged charge-known view.

    Returns
    -------
    pandas.DataFrame
        One audit row per manifest species with coverage, status, and paths.
    """
    if model.name not in ADAPTERS:
        raise ValueError(f"no prediction subset adapter for model {model.name}")
    source_dir = Path(source_dir)
    destination_dir = Path(destination_dir)
    _reject_directory_overlap(source_dir, destination_dir)
    manifests = _manifest_by_species(manifest)
    native_manifests = {
        key: frame if model.name == "AlphaNovo" else _competitor_native_manifest(frame)
        for key, (_species, frame) in manifests.items()
    }
    if model.name == "RNoVA":
        _reject_rnova_backup_path(source_dir)
    sources = _index_sources(model.name, source_dir)
    _require_clean_destination(source_dir, destination_dir)
    rows: list[dict] = []
    for key, (species, species_manifest) in manifests.items():
        native_manifest = native_manifests[key]
        retained_rows = int(species_manifest["retained"].astype(bool).sum())
        source_path = sources.get(key)
        if source_path is None:
            rows.append(
                _audit_row(
                    model.name,
                    species,
                    retained_rows,
                    source_path=None,
                    output_path=None,
                    source_rows=0,
                    written_rows=0,
                    status="unavailable",
                )
            )
            continue
        output_path = _output_path(model.name, destination_dir, species, source_path)
        if model.name == "RNoVA":
            source_rows = len(pd.read_csv(source_path, keep_default_na=False))
            if source_rows != len(native_manifest):
                rows.append(
                    _audit_row(
                        model.name,
                        species,
                        retained_rows,
                        source_path=source_path,
                        output_path=None,
                        source_rows=source_rows,
                        written_rows=0,
                        status="unavailable",
                    )
                )
                continue
        result = ADAPTERS[model.name](source_path, output_path, native_manifest)
        assert result.written_rows <= retained_rows
        rows.append(
            _audit_row(
                model.name,
                species,
                retained_rows,
                source_path=source_path,
                output_path=result.output_path,
                source_rows=result.source_rows,
                written_rows=result.written_rows,
            )
        )
    return pd.DataFrame(rows, columns=AUDIT_COLUMNS)
