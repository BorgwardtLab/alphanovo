"""Derive canonical five_deleaked competitor predictions from the v0.8.3 source."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import typer

from experiments.benchmark.registry import CFG, ModelSpec, load_models
from experiments.benchmark.subset_v2_predictions import AUDIT_COLUMNS, subset_prediction_cell

SOURCE_CELL = "five_leaked"
TARGET_CELL = "five_deleaked"
MATCHED_ROOT_NAME = f".{TARGET_CELL}_matched"
EXPECTED_SPECIES_COUNTS = {
    "Chromera_Velia": (11_920, 11_684),
    "Monodelphis_domestica": (9_109, 8_934),
    "N_crassa": (15_507, 15_507),
    "Oryzias_latipes": (26_786, 26_574),
    "Phaeodactylum_tricornutum": (19_671, 19_671),
}
EXPECTED_SPECIES = frozenset(EXPECTED_SPECIES_COUNTS)
EXPECTED_FULL_ROWS = sum(full_rows for full_rows, _matched_rows in EXPECTED_SPECIES_COUNTS.values())
EXPECTED_MATCHED_ROWS = sum(matched_rows for _full_rows, matched_rows in EXPECTED_SPECIES_COUNTS.values())
EXPECTED_AUGMENTATION_ROWS = EXPECTED_FULL_ROWS - EXPECTED_MATCHED_ROWS
ADDRESSABLE_SPARSE_MODELS = frozenset({"AdaNovo", "Casanovo", "ModaNovo"})
EXPECTED_DERIVED_MODELS = (
    "Casanovo",
    "InstaNovo",
    "InstaNovo+",
    "AdaNovo",
    "PiHelixNovo",
    "PiHelixNovo2",
    "ContraNovo",
    "ModaNovo",
)
NATIVE_CTC_MODELS = frozenset({"PiPrimeNovo", "RefineNovo"})
SUITE_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628")
DEFAULT_CURATED_ROOT = SUITE_ROOT / "curated" / "five_v083_deleaked"
DEFAULT_PREDICTIONS_ROOT = SUITE_ROOT / "predictions"
DEFAULT_MODELS_PATH = CFG / "models.yaml"
AUDIT_FILENAME = "prediction_subset_audit.csv"
AUDIT_COLUMNS_WITH_AUGMENTATION = [
    *AUDIT_COLUMNS,
    "expected_augmentation_rows",
    "full_target_rows",
]

app = typer.Typer(add_completion=False)


def applicable_competitors(models: Mapping[str, ModelSpec]) -> tuple[ModelSpec, ...]:
    """Return models whose existing predictions may be derived for the target cell.

    Parameters
    ----------
    models : Mapping[str, ModelSpec]
        Registered benchmark models.

    Returns
    -------
    tuple[ModelSpec, ...]
        Applicable competitors in registry order, excluding models with native full-cell outputs.
    """
    selected = tuple(
        model
        for model in models.values()
        if model.kind == "competitor"
        and not model.name.startswith("AlphaNovo")
        and model.name != "RNoVA"
        and model.name not in NATIVE_CTC_MODELS
        and model.applies_to(SOURCE_CELL)
        and model.applies_to(TARGET_CELL)
    )
    if not selected:
        raise ValueError(f"no applicable competitor predictions registered for {SOURCE_CELL} -> {TARGET_CELL}")
    return selected


def _integer_values(values: pd.Series, label: str) -> list[int]:
    numeric = pd.to_numeric(values, errors="raise")
    integers = numeric.astype("int64")
    if not numeric.eq(integers).all():
        raise ValueError(f"{label} must contain exact integers")
    return integers.tolist()


def _validate_manifest(manifest: pd.DataFrame) -> None:
    required = {
        "species",
        "retained",
        "source_mgf_row",
        "target_mgf_row",
        "hdf_row",
        "hdf_spec_idx",
        "title",
        "scan",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest missing required columns: {sorted(missing)}")
    species = frozenset(manifest["species"].astype(str).unique())
    if species != EXPECTED_SPECIES:
        raise ValueError(f"manifest species differ from the five-species contract: {sorted(species)}")
    if not pd.api.types.is_bool_dtype(manifest["retained"]):
        raise ValueError("manifest retained column must contain booleans")
    retained = manifest["retained"]
    if manifest.loc[retained, "target_mgf_row"].isna().any():
        raise ValueError("retained manifest rows must declare target_mgf_row")
    if manifest.loc[~retained, "target_mgf_row"].notna().any():
        raise ValueError("discarded source rows must not declare target_mgf_row")
    for species_name, (full_rows, matched_rows) in EXPECTED_SPECIES_COUNTS.items():
        species_rows = manifest.loc[retained & manifest["species"].eq(species_name)]
        target_rows = _integer_values(species_rows["target_mgf_row"], f"{species_name} target_mgf_row")
        if target_rows != list(range(full_rows)):
            raise ValueError(f"{species_name} target_mgf_row does not define the expected {full_rows:,}-row order")
        matched_mask = species_rows["source_mgf_row"].notna()
        if int(matched_mask.sum()) != matched_rows:
            raise ValueError(
                f"{species_name} has {int(matched_mask.sum()):,} matched source rows; expected {matched_rows:,}"
            )
        if matched_mask.tolist() != [True] * matched_rows + [False] * (full_rows - matched_rows):
            raise ValueError(f"{species_name} target order must place matched rows before Arrow-only rows")


def _source_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    source = manifest.loc[manifest["source_mgf_row"].notna()].copy()
    source["mgf_row"] = _integer_values(source["source_mgf_row"], "source_mgf_row")
    for species, species_manifest in source.groupby("species", sort=False):
        source_rows = species_manifest["mgf_row"].tolist()
        if source_rows != list(range(len(source_rows))):
            raise ValueError(f"{species} source_mgf_row is not dense and zero-based")
    return source


def _add_augmentation_audit(audit: pd.DataFrame) -> pd.DataFrame:
    expected = pd.DataFrame(
        [
            {
                "species": species,
                "expected_augmentation_rows": full_rows - matched_rows,
                "full_target_rows": full_rows,
            }
            for species, (full_rows, matched_rows) in EXPECTED_SPECIES_COUNTS.items()
        ]
    )
    adjusted = audit.merge(expected, on="species", how="left", validate="one_to_one")
    return adjusted.loc[:, AUDIT_COLUMNS_WITH_AUGMENTATION]


def _coverage_failure(model_name: str, row: Mapping[str, object]) -> str | None:
    species = str(row["species"])
    full_rows, matched_rows = EXPECTED_SPECIES_COUNTS[species]
    observed = (
        int(row["retained_rows"]),
        int(row["written_rows"]),
        int(row["missing_rows"]),
        int(row["expected_augmentation_rows"]),
        int(row["full_target_rows"]),
    )
    expected = (matched_rows, matched_rows, 0, full_rows - matched_rows, full_rows)
    if model_name in ADDRESSABLE_SPARSE_MODELS:
        sparse_valid = (
            observed[0] == matched_rows
            and 0 <= observed[1] <= matched_rows
            and observed[2] == matched_rows - observed[1]
            and observed[3:] == expected[3:]
        )
        if sparse_valid:
            return None
        return (
            f"{model_name}/{species}: coverage={observed}, expected retained={matched_rows}, "
            f"written=0..{matched_rows}, missing=retained-written, augmentation/full={expected[3:]}"
        )
    if observed == expected:
        return None
    return f"{model_name}/{species}: coverage={observed}, expected={expected}"


def _model_audit_failures(model: ModelSpec, audit: pd.DataFrame) -> list[str]:
    missing_columns = set(AUDIT_COLUMNS_WITH_AUGMENTATION) - set(audit.columns)
    if missing_columns:
        return [f"{model.name}: audit missing columns {sorted(missing_columns)}"]
    failures: list[str] = []
    audited_models = frozenset(audit["model"].astype(str))
    if audited_models != {model.name}:
        failures.append(f"{model.name}: audit model identities are {sorted(audited_models)}")
    species = frozenset(audit["species"].astype(str))
    if len(audit) != len(EXPECTED_SPECIES) or species != EXPECTED_SPECIES:
        failures.append(f"{model.name}: audit does not cover exactly the five target species")
    allowed_statuses = {"complete", "partial"} if model.name in ADDRESSABLE_SPARSE_MODELS else {"complete"}
    incomplete = audit.loc[
        ~audit["status"].isin(allowed_statuses),
        ["species", "status", "retained_rows", "written_rows", "missing_rows"],
    ]
    failures.extend(
        f"{model.name}/{row.species}: status={row.status}, retained_rows={row.retained_rows}, "
        f"written_rows={row.written_rows}, missing_rows={row.missing_rows}"
        for row in incomplete.itertuples(index=False)
    )
    known_species = audit["species"].astype(str).isin(EXPECTED_SPECIES)
    failures.extend(
        failure
        for row in audit.loc[known_species].to_dict(orient="records")
        if (failure := _coverage_failure(model.name, row)) is not None
    )
    totals = (
        int(audit["retained_rows"].sum()),
        int(audit["written_rows"].sum()),
        int(audit["expected_augmentation_rows"].sum()),
        int(audit["full_target_rows"].sum()),
    )
    expected_totals = (
        EXPECTED_MATCHED_ROWS,
        EXPECTED_MATCHED_ROWS,
        EXPECTED_AUGMENTATION_ROWS,
        EXPECTED_FULL_ROWS,
    )
    totals_valid = totals[0] == EXPECTED_MATCHED_ROWS and totals[2:] == expected_totals[2:]
    if model.name in ADDRESSABLE_SPARSE_MODELS:
        totals_valid = totals_valid and 0 <= totals[1] <= EXPECTED_MATCHED_ROWS
    else:
        totals_valid = totals_valid and totals[1] == EXPECTED_MATCHED_ROWS
    if not totals_valid:
        failures.append(f"{model.name}: coverage totals={totals}, expected={expected_totals}")
    return failures


def _require_destination_absent(matched_root: Path) -> None:
    if matched_root.exists() or matched_root.is_symlink():
        raise FileExistsError(f"refusing to replace existing matched prediction root: {matched_root}")


def _install_staged_predictions(
    models: tuple[ModelSpec, ...],
    staging_matched_root: Path,
    matched_root: Path,
) -> None:
    expected = {model.name for model in models}
    assert len(expected) == len(models), "each staged model must have a unique destination"
    staged = {path.name for path in staging_matched_root.iterdir() if path.is_dir()}
    if staged != expected:
        raise FileNotFoundError(
            f"staged matched models differ from registry: staged={sorted(staged)}, expected={sorted(expected)}"
        )
    if matched_root.exists() or matched_root.is_symlink():
        raise FileExistsError(f"matched prediction root appeared during derivation: {matched_root}")
    staging_matched_root.replace(matched_root)
    assert not staging_matched_root.exists(), "installed predictions remain in staging"
    assert matched_root.is_dir(), "matched predictions were not installed"


def derive_predictions(
    curated_root: Path,
    predictions_root: Path,
    models_path: Path,
) -> pd.DataFrame:
    """Derive matched competitor predictions and write one combined audit.

    Parameters
    ----------
    curated_root : Path
        Curated target root containing ``manifest.csv``.
    predictions_root : Path
        Suite prediction root containing ``<model>/five_leaked`` inputs.
    models_path : Path
        Benchmark model registry YAML.

    Returns
    -------
    pandas.DataFrame
        Per-model, per-species matched coverage and expected augmentation audit.
    """
    curated_root = Path(curated_root)
    predictions_root = Path(predictions_root)
    manifest = pd.read_csv(curated_root / "manifest.csv")
    _validate_manifest(manifest)
    source_manifest = _source_manifest(manifest)
    models = applicable_competitors(load_models(Path(models_path)))
    predictions_root.mkdir(parents=True, exist_ok=True)
    matched_root = predictions_root / MATCHED_ROOT_NAME
    _require_destination_absent(matched_root)

    with TemporaryDirectory(prefix=f".{TARGET_CELL}-matched-", dir=predictions_root) as temporary_directory:
        staging_root = Path(temporary_directory)
        staging_matched_root = staging_root / MATCHED_ROOT_NAME
        audits = [
            _add_augmentation_audit(
                subset_prediction_cell(
                    model,
                    predictions_root / model.name / SOURCE_CELL,
                    staging_matched_root / model.name,
                    source_manifest,
                )
            )
            for model in models
        ]
        combined = pd.concat(audits, ignore_index=True, sort=False)
        combined.to_csv(curated_root / AUDIT_FILENAME, index=False)
        failures = [
            failure
            for model, audit in zip(models, audits, strict=True)
            for failure in _model_audit_failures(model, audit)
        ]
        if failures:
            raise ValueError("prediction coverage audit failed:\n" + "\n".join(failures))
        _install_staged_predictions(models, staging_matched_root, matched_root)
    return combined


@app.command()
def main(
    curated_root: Path = typer.Option(DEFAULT_CURATED_ROOT, "--curated-root", help="Curated target cell root."),
    predictions_root: Path = typer.Option(
        DEFAULT_PREDICTIONS_ROOT, "--predictions-root", help="Suite predictions root."
    ),
    models_path: Path = typer.Option(DEFAULT_MODELS_PATH, "--models", help="Benchmark model registry YAML."),
) -> None:
    """Stage validated v0.8.3 subsets for later five_deleaked augmentation.

    Parameters
    ----------
    curated_root : Path
        Curated target cell root containing ``manifest.csv``.
    predictions_root : Path
        Suite prediction root containing source and matched staging roots.
    models_path : Path
        Benchmark model registry YAML.
    """
    audit = derive_predictions(curated_root, predictions_root, models_path)
    typer.echo(f"wrote {len(audit)} audit rows to {curated_root / AUDIT_FILENAME}")


if __name__ == "__main__":
    app()
