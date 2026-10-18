"""Merge matched and augmentation predictions for canonical five_deleaked."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import typer

from experiments.benchmark.derive_five_v083_predictions import (
    DEFAULT_CURATED_ROOT,
    DEFAULT_MODELS_PATH,
    DEFAULT_PREDICTIONS_ROOT,
    EXPECTED_FULL_ROWS,
    EXPECTED_SPECIES_COUNTS,
    MATCHED_ROOT_NAME,
    TARGET_CELL,
    applicable_competitors,
)
from experiments.benchmark.registry import ModelSpec, load_models
from experiments.benchmark.staging import normalize_species

MISSING_ROOT_NAME = f".{TARGET_CELL}_missing"
_EXTENSION = {"csv": "csv", "tsv": "tsv", "mztab": "mztab"}
_TITLE_INDEX = re.compile(r"Index=(\d+)")
_INDEX = re.compile(r"index=(\d+)")
_SCAN = re.compile(r"scan(?:=|:)\s*(\d+)", re.IGNORECASE)
_TERMINAL_INDEX = re.compile(r":(\d+)$")
_MAX_MZTAB_METADATA_ROWS = 10_000

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class _SpeciesMerge:
    model: ModelSpec
    species: str
    matched_path: Path
    missing_path: Path | None
    output_path: Path
    matched_rows: int
    missing_rows: int


def _integer_values(values: pd.Series, label: str) -> list[int]:
    numeric = pd.to_numeric(values, errors="raise")
    integers = numeric.astype("int64")
    if not numeric.eq(integers).all():
        raise ValueError(f"{label} must contain exact integers")
    return integers.tolist()


def _validate_target_manifest(manifest: pd.DataFrame) -> None:
    required = {"species", "retained", "source_mgf_row", "target_mgf_row"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest missing required columns: {sorted(missing)}")
    if not pd.api.types.is_bool_dtype(manifest["retained"]):
        raise ValueError("manifest retained column must contain booleans")
    retained = manifest["retained"]
    if manifest.loc[~retained, "target_mgf_row"].notna().any():
        raise ValueError("discarded manifest rows must not declare target_mgf_row")
    species = frozenset(manifest.loc[retained, "species"].astype(str))
    if species != frozenset(EXPECTED_SPECIES_COUNTS):
        raise ValueError(f"manifest species differ from the five-species contract: {sorted(species)}")
    for species_name, (full_rows, matched_rows) in EXPECTED_SPECIES_COUNTS.items():
        rows = manifest.loc[retained & manifest["species"].eq(species_name)]
        target_rows = _integer_values(rows["target_mgf_row"], f"{species_name} target_mgf_row")
        if target_rows != list(range(full_rows)):
            raise ValueError(f"{species_name} target_mgf_row does not define the expected {full_rows:,}-row order")
        source_present = rows["source_mgf_row"].notna().tolist()
        expected_presence = [True] * matched_rows + [False] * (full_rows - matched_rows)
        if source_present != expected_presence:
            raise ValueError(f"{species_name} manifest does not preserve matched-then-augmentation target order")


def _index_prediction_files(directory: Path, extension: str, expected_species: set[str], label: str) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"missing {label} prediction directory: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(directory.glob(f"*.{extension}")):
        if path.name.startswith(".") or not path.is_file():
            continue
        species_key = normalize_species(path.name)
        if species_key in indexed:
            raise ValueError(f"duplicate {label} prediction species {species_key}: {indexed[species_key]}, {path}")
        indexed[species_key] = path
    unknown = set(indexed) - expected_species
    missing = expected_species - set(indexed)
    if unknown:
        raise ValueError(f"unexpected {label} prediction species: {sorted(unknown)}")
    if missing:
        raise FileNotFoundError(f"missing {label} prediction species: {sorted(missing)}")
    return indexed


def _raw_header(path: Path, separator: str) -> list[str]:
    with path.open(newline="") as handle:
        try:
            header = next(csv.reader(handle, delimiter=separator))
        except StopIteration as error:
            raise ValueError(f"prediction file is empty: {path}") from error
    if not header or any(not column for column in header):
        raise ValueError(f"prediction file has an empty header field: {path}")
    if len(header) != len(set(header)):
        raise ValueError(f"prediction file has duplicate header fields: {path}")
    return header


def _read_table(path: Path, separator: str, expected_rows: int) -> pd.DataFrame:
    header = _raw_header(path, separator)
    frame = pd.read_csv(path, sep=separator, keep_default_na=False)
    if frame.columns.tolist() != header:
        raise ValueError(f"prediction header was not preserved while parsing: {path}")
    if len(frame) != expected_rows:
        raise ValueError(f"{path.name} has {len(frame):,} prediction rows; expected {expected_rows:,}")
    return frame


def _identifier_value(value: object) -> int:
    text = str(value)
    matches = [pattern.search(text) for pattern in (_TITLE_INDEX, _INDEX, _SCAN, _TERMINAL_INDEX)]
    values = [int(match.group(1)) for match in matches if match is not None]
    if len(values) != 1:
        raise ValueError(f"prediction identifier must contain exactly one row index: {text!r}")
    return values[0]


def _rewrite_identifier(value: object, row_index: int) -> str:
    text = str(value)
    for pattern, replacement in (
        (_TITLE_INDEX, f"Index={row_index}"),
        (_INDEX, f"index={row_index}"),
        (_SCAN, f"scan={row_index}"),
        (_TERMINAL_INDEX, f":{row_index}"),
    ):
        if pattern.search(text):
            return pattern.sub(replacement, text, count=1)
    raise ValueError(f"prediction identifier has no row index: {text!r}")


def _require_dense_identifiers(values: pd.Series, expected_rows: int, label: str) -> None:
    observed = [_identifier_value(value) for value in values]
    if observed != list(range(expected_rows)):
        raise ValueError(f"{label} identifiers are not dense, unique, and in target order")


def _merge_instanovo_tables(matched: pd.DataFrame, missing: pd.DataFrame, matched_rows: int) -> pd.DataFrame:
    required = {"scan_number", "spectrum_id", "prediction_id"}
    absent = required - set(matched.columns)
    if absent:
        raise ValueError(f"InstaNovo CSV is missing identifier columns: {sorted(absent)}")
    for label, frame in (("matched", matched), ("missing", missing)):
        expected = len(frame)
        scan_numbers = _integer_values(frame["scan_number"], f"InstaNovo {label} scan_number")
        prediction_ids = _integer_values(frame["prediction_id"], f"InstaNovo {label} prediction_id")
        spectrum_rows = [_identifier_value(value) for value in frame["spectrum_id"]]
        if scan_numbers != list(range(expected)) or prediction_ids != list(range(expected)):
            raise ValueError(f"InstaNovo {label} numeric identifiers are not dense and zero-based")
        if spectrum_rows != scan_numbers:
            raise ValueError(f"InstaNovo {label} spectrum_id does not match scan_number")
    rewritten = missing.copy()
    rewritten["scan_number"] = range(matched_rows, matched_rows + len(rewritten))
    rewritten["prediction_id"] = range(matched_rows, matched_rows + len(rewritten))
    rewritten["spectrum_id"] = [
        _rewrite_identifier(value, matched_rows + row_index) for row_index, value in enumerate(rewritten["spectrum_id"])
    ]
    combined = pd.concat([matched, rewritten], ignore_index=True, sort=False)
    if combined["scan_number"].astype(int).tolist() != list(range(len(combined))):
        raise AssertionError("merged InstaNovo scan_number is not dense and in target order")
    return combined


def _merge_ordered_tables(matched: pd.DataFrame, missing: pd.DataFrame, matched_rows: int) -> pd.DataFrame:
    identifier_columns = [column for column in ("label", "title", "spectrum_id") if column in matched.columns]
    if len(identifier_columns) != 1:
        raise ValueError(f"ordered prediction table requires exactly one identifier column, found {identifier_columns}")
    identifier = identifier_columns[0]
    _require_dense_identifiers(matched[identifier], len(matched), "matched")
    _require_dense_identifiers(missing[identifier], len(missing), "missing")
    rewritten = missing.copy()
    rewritten[identifier] = [
        _rewrite_identifier(value, matched_rows + row_index) for row_index, value in enumerate(rewritten[identifier])
    ]
    combined = pd.concat([matched, rewritten], ignore_index=True, sort=False)
    _require_dense_identifiers(combined[identifier], len(combined), "merged")
    return combined


def _merge_delimited(job: _SpeciesMerge) -> None:
    separator = "\t" if job.model.output_format == "tsv" else ","
    matched = _read_table(job.matched_path, separator, job.matched_rows)
    if job.model.prediction_column is not None and job.model.prediction_column not in matched.columns:
        raise ValueError(
            f"{job.model.name} prediction header lacks registered column "
            f"{job.model.prediction_column!r}: {job.matched_path}"
        )
    if job.missing_path is None:
        missing = matched.iloc[0:0].copy()
    else:
        missing = _read_table(job.missing_path, separator, job.missing_rows)
        if missing.columns.tolist() != matched.columns.tolist():
            raise ValueError(f"matched and missing prediction headers differ for {job.matched_path.name}")
    if job.model.name in {"InstaNovo", "InstaNovo+"}:
        combined = _merge_instanovo_tables(matched, missing, job.matched_rows)
    else:
        combined = _merge_ordered_tables(matched, missing, job.matched_rows)
    if len(combined) != job.matched_rows + job.missing_rows:
        raise AssertionError("merged delimited prediction count does not match validated inputs")
    combined.to_csv(job.output_path, sep=separator, index=False)


def _parse_mztab_header(path: Path, fields: list[str], header: list[str] | None) -> list[str]:
    if header is not None:
        raise ValueError(f"ambiguous multiple PSH rows in {path}")
    if len(fields) != len(set(fields)):
        raise ValueError(f"mzTab PSH contains duplicate columns: {path}")
    return fields


def _read_mztab(path: Path, expected_rows: int) -> tuple[list[str], list[str], list[list[str]]]:
    metadata: list[str] = []
    header: list[str] | None = None
    rows: list[list[str]] = []
    for line_number, line in enumerate(path.read_text().splitlines(keepends=True), start=1):
        if line_number > expected_rows + _MAX_MZTAB_METADATA_ROWS + 1:
            raise ValueError(f"mzTab exceeds bounded row count: {path}")
        fields = line.rstrip("\r\n").split("\t")
        if fields[0] == "PSH":
            header = _parse_mztab_header(path, fields, header)
        elif fields[0] == "PSM":
            if header is None or len(fields) != len(header):
                raise ValueError(f"malformed PSM row in {path}")
            rows.append(fields)
        else:
            metadata.append(line)
    if header is None or "spectra_ref" not in header:
        raise ValueError(f"mzTab has no PSH spectra_ref column: {path}")
    if any(not column for column in header):
        raise ValueError(f"mzTab PSH contains an empty column: {path}")
    if len(rows) > expected_rows:
        raise ValueError(f"{path.name} has {len(rows):,} PSM rows; expected at most {expected_rows:,}")
    return metadata, header, rows


def _align_mztab_rows(
    canonical_header: list[str],
    supplemental_header: list[str],
    rows: list[list[str]],
    path: Path,
) -> list[list[str]]:
    canonical_columns = set(canonical_header)
    supplemental_columns = set(supplemental_header)
    differences = canonical_columns ^ supplemental_columns
    incompatible = sorted(column for column in differences if not column.startswith("opt_"))
    if incompatible:
        raise ValueError(
            f"matched and missing mzTab headers differ in required columns for {path.name}: {incompatible}"
        )
    if not differences:
        return rows
    supplemental_indices = {column: index for index, column in enumerate(supplemental_header)}
    projection = [supplemental_indices.get(column) for column in canonical_header]
    return [["null" if index is None else row[index] for index in projection] for row in rows]


def _bounded_indexed_rows(
    indices: list[int],
    rows: list[list[str]],
    label: str,
    expected_rows: int,
) -> list[tuple[int, list[str]]]:
    if len(indices) != len(rows):
        raise AssertionError(f"{label} indices and rows differ in length")
    indexed: dict[int, list[str]] = {}
    for index, row in zip(indices, rows, strict=True):
        if not 0 <= index < expected_rows:
            raise ValueError(f"{label} prediction index {index} is outside 0..{expected_rows - 1}")
        if index in indexed:
            raise ValueError(f"duplicate {label} prediction index: {index}")
        indexed[index] = row
    return sorted(indexed.items())


def _spectra_ref_rows(
    header: list[str],
    rows: list[list[str]],
    label: str,
    expected_rows: int,
) -> list[tuple[int, list[str]]]:
    ref_column = header.index("spectra_ref")
    indices: list[int] = []
    for row in rows:
        match = _INDEX.search(row[ref_column])
        if match is None:
            raise ValueError(f"{label} mzTab spectra_ref has no index: {row[ref_column]!r}")
        indices.append(int(match.group(1)))
    return _bounded_indexed_rows(indices, rows, f"{label} mzTab spectra_ref", expected_rows)


def _rewrite_spectra_ref(row: list[str], ref_column: int, target_index: int) -> list[str]:
    rewritten = list(row)
    rewritten[ref_column] = _INDEX.sub(f"index={target_index}", rewritten[ref_column], count=1)
    return rewritten


def _merge_indexed_mztab(
    header: list[str],
    matched: list[list[str]],
    missing: list[list[str]],
    matched_rows: int,
    missing_rows: int,
) -> list[list[str]]:
    matched_indexed = _spectra_ref_rows(header, matched, "matched", matched_rows)
    missing_indexed = _spectra_ref_rows(header, missing, "missing", missing_rows)
    ref_column = header.index("spectra_ref")
    combined = [row for _index, row in matched_indexed]
    combined.extend(
        _rewrite_spectra_ref(row, ref_column, matched_rows + local_index) for local_index, row in missing_indexed
    )
    combined_indexed = _spectra_ref_rows(
        header,
        combined,
        "merged",
        matched_rows + missing_rows,
    )
    if [row for _index, row in combined_indexed] != combined:
        raise AssertionError("merged indexed mzTab rows are not in target-spectrum order")
    return combined


def _merge_modanovo_mztab(
    job: _SpeciesMerge,
    header: list[str],
    matched: list[list[str]],
    missing: list[list[str]],
) -> list[list[str]]:
    required = {"idx", "opt_title"}
    absent = required - set(header)
    if absent:
        raise ValueError(f"ModaNovo mzTab is missing identifier columns: {sorted(absent)}")
    index_column = header.index("idx")
    title_column = header.index("opt_title")
    try:
        matched_indices = [int(row[index_column]) for row in matched]
        missing_output_indices = [int(row[index_column]) for row in missing]
    except ValueError as error:
        raise ValueError("ModaNovo idx contains a non-integer value") from error
    if missing_output_indices != list(range(len(missing))):
        raise ValueError("ModaNovo missing idx is not a dense zero-based output-row counter")
    missing_indices = [_identifier_value(row[title_column]) for row in missing]
    matched_indexed = _bounded_indexed_rows(
        matched_indices,
        matched,
        "ModaNovo matched idx",
        job.matched_rows,
    )
    missing_indexed = _bounded_indexed_rows(
        missing_indices,
        missing,
        "ModaNovo missing opt_title",
        job.missing_rows,
    )
    target_rows = [*matched_indexed]
    target_rows.extend((job.matched_rows + index, row) for index, row in missing_indexed)
    return [
        _rewrite_modanovo_row(row, index_column, title_column, target_index, job.species)
        for target_index, row in sorted(target_rows)
    ]


def _rewrite_modanovo_row(
    row: list[str], index_column: int, title_column: int, target_index: int, species: str
) -> list[str]:
    rewritten = list(row)
    rewritten[index_column] = str(target_index)
    rewritten[title_column] = f"Index={target_index},SourceFile={species}"
    return rewritten


def _validate_psm_ids(header: list[str], rows: list[list[str]], label: str) -> None:
    if "PSM_ID" not in header:
        return
    column = header.index("PSM_ID")
    try:
        identifiers = [int(row[column]) for row in rows]
    except ValueError as error:
        raise ValueError(f"{label} mzTab PSM_ID contains a non-integer value") from error
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"{label} mzTab contains duplicate PSM_ID values")


def _rewrite_psm_ids(header: list[str], rows: list[list[str]]) -> list[list[str]]:
    if "PSM_ID" not in header:
        return rows
    column = header.index("PSM_ID")
    rewritten = [list(row) for row in rows]
    for identifier, row in enumerate(rewritten):
        row[column] = str(identifier)
    return rewritten


def _merge_mztab(job: _SpeciesMerge) -> None:
    metadata, header, matched = _read_mztab(job.matched_path, job.matched_rows)
    if job.missing_path is None:
        missing: list[list[str]] = []
    else:
        _missing_metadata, missing_header, missing = _read_mztab(job.missing_path, job.missing_rows)
        missing = _align_mztab_rows(header, missing_header, missing, job.missing_path)
    required = {"sequence", "spectra_ref", "search_engine_score[1]"}
    absent = required - set(header)
    if absent:
        raise ValueError(f"{job.model.name} mzTab is missing scoring columns: {sorted(absent)}")
    if job.model.name != "ModaNovo":
        _validate_psm_ids(header, matched, "matched")
        _validate_psm_ids(header, missing, "missing")
    if job.model.name == "ModaNovo":
        combined = _merge_modanovo_mztab(job, header, matched, missing)
    elif job.model.name in {"AdaNovo", "Casanovo"}:
        combined = _merge_indexed_mztab(header, matched, missing, job.matched_rows, job.missing_rows)
    else:
        raise ValueError(f"no mzTab merge adapter for model {job.model.name}")
    combined = _rewrite_psm_ids(header, combined)
    if len(combined) != len(matched) + len(missing):
        raise AssertionError("merged mzTab prediction count differs from the validated native rows")
    with job.output_path.open("w") as handle:
        handle.writelines(metadata)
        handle.write("\t".join(header) + "\n")
        handle.writelines("\t".join(row) + "\n" for row in combined)


def _merge_model(model: ModelSpec, predictions_root: Path, destination: Path) -> list[dict[str, object]]:
    if model.output_format not in _EXTENSION:
        raise ValueError(f"unsupported native prediction format for {model.name}: {model.output_format}")
    extension = _EXTENSION[model.output_format]
    expected_keys = {normalize_species(species) for species in EXPECTED_SPECIES_COUNTS}
    missing_keys = {
        normalize_species(species)
        for species, (full_rows, matched_rows) in EXPECTED_SPECIES_COUNTS.items()
        if full_rows > matched_rows
    }
    matched_files = _index_prediction_files(
        predictions_root / MATCHED_ROOT_NAME / model.name, extension, expected_keys, "matched"
    )
    missing_files = _index_prediction_files(
        predictions_root / MISSING_ROOT_NAME / model.name, extension, missing_keys, "missing"
    )
    destination.mkdir(parents=True, exist_ok=False)
    audit: list[dict[str, object]] = []
    for species, (full_rows, matched_rows) in EXPECTED_SPECIES_COUNTS.items():
        key = normalize_species(species)
        matched_path = matched_files[key]
        missing_rows = full_rows - matched_rows
        missing_path = missing_files.get(key)
        output_path = destination / matched_path.name
        job = _SpeciesMerge(
            model=model,
            species=species,
            matched_path=matched_path,
            missing_path=missing_path,
            output_path=output_path,
            matched_rows=matched_rows,
            missing_rows=missing_rows,
        )
        if model.output_format == "mztab":
            _merge_mztab(job)
        else:
            _merge_delimited(job)
        audit.append({"model": model.name, "species": species, "rows": full_rows, "output": str(output_path)})
    return audit


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _require_destination_absent(destination: Path) -> None:
    if _path_exists(destination):
        raise FileExistsError(f"canonical prediction directory appeared during merge: {destination}")


def _install_models(
    models: tuple[ModelSpec, ...],
    destinations: list[Path],
    staging_root: Path,
) -> None:
    assert len({model.name for model in models}) == len(models), "staged model directories must be distinct"
    assert len(models) == len(destinations) == len(set(destinations)), "models need distinct matching destinations"
    created: list[tuple[Path, Path]] = []
    try:
        for model, destination in zip(models, destinations, strict=True):
            _require_destination_absent(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = staging_root / model.name
            staged.replace(destination)
            created.append((destination, staged))
    except BaseException:
        for destination, staged in reversed(created):
            destination.replace(staged)
        raise
    assert all(destination.is_dir() and not staged.exists() for destination, staged in created)


def merge_predictions(curated_root: Path, predictions_root: Path, models_path: Path) -> pd.DataFrame:
    """Merge all applicable staged competitors into canonical prediction cells.

    Parameters
    ----------
    curated_root : Path
        Curated target root containing the authoritative ``manifest.csv``.
    predictions_root : Path
        Suite prediction root containing matched and missing staging roots.
    models_path : Path
        Benchmark model registry YAML.

    Returns
    -------
    pandas.DataFrame
        One validated publication record per model and species.
    """
    curated_root = Path(curated_root)
    predictions_root = Path(predictions_root)
    manifest = pd.read_csv(curated_root / "manifest.csv")
    _validate_target_manifest(manifest)
    models = applicable_competitors(load_models(Path(models_path)))
    destinations = [predictions_root / model.name / TARGET_CELL for model in models]
    existing = [destination for destination in destinations if _path_exists(destination)]
    if existing:
        raise FileExistsError(f"refusing to replace canonical prediction directories: {existing}")
    predictions_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{TARGET_CELL}-merge-", dir=predictions_root) as temporary_directory:
        staging_root = Path(temporary_directory)
        staged_records = [
            record for model in models for record in _merge_model(model, predictions_root, staging_root / model.name)
        ]
        records = [
            {
                **record,
                "output": str(predictions_root / str(record["model"]) / TARGET_CELL / Path(str(record["output"])).name),
            }
            for record in staged_records
        ]
        if sum(int(record["rows"]) for record in records) != EXPECTED_FULL_ROWS * len(models):
            raise AssertionError("merged prediction audit does not match the full target denominator")
        appeared = [destination for destination in destinations if _path_exists(destination)]
        if appeared:
            raise FileExistsError(f"canonical prediction directories appeared during merge: {appeared}")
        _install_models(models, destinations, staging_root)
    return pd.DataFrame(records, columns=["model", "species", "rows", "output"])


@app.command()
def main(
    curated_root: Path = typer.Option(DEFAULT_CURATED_ROOT, "--curated-root", help="Curated target cell root."),
    predictions_root: Path = typer.Option(
        DEFAULT_PREDICTIONS_ROOT, "--predictions-root", help="Suite predictions root."
    ),
    models_path: Path = typer.Option(DEFAULT_MODELS_PATH, "--models", help="Benchmark model registry YAML."),
) -> None:
    """Install complete native predictions for canonical five_deleaked.

    Parameters
    ----------
    curated_root : Path
        Curated target root containing ``manifest.csv``.
    predictions_root : Path
        Suite prediction root containing matched and missing staging roots.
    models_path : Path
        Benchmark model registry YAML.
    """
    audit = merge_predictions(curated_root, predictions_root, models_path)
    typer.echo(
        f"installed predictions for {audit['model'].nunique()} models; "
        f"target denominator: {int(audit['rows'].sum()):,} model-spectrum pairs"
    )


if __name__ == "__main__":
    app()
