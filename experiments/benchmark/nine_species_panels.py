"""Render the nine-species leaked-control and model-aware de-leaked panels."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from matplotlib.figure import Figure

from experiments.benchmark.export_psm import PSM_PROVENANCE_SCHEMA_VERSION
from experiments.benchmark.gallery_data import BootstrapEvidence, load_bootstrap_evidence
from experiments.benchmark.gallery_figures import plot_bar_legend, plot_model_bar_atlas
from experiments.benchmark.plotting import (
    MAIN_FIGURE_EXCLUDED_MODEL_KEYS,
    export_figure_bundle,
    ordered_models,
)
from experiments.benchmark.pr_reporting import (
    UNSWEEPABLE_PR_MODELS,
    PrBootstrapConfig,
    PrCurveCatalog,
    PrCurveRequirements,
    PrCurveSettings,
    load_mgf_spectrum_counts,
    load_species_pr_curves,
)
from experiments.benchmark.publication_figures import plot_species_precision_recall_panel
from experiments.benchmark.registry import DEFAULT_RUNTAG, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import SCORING_SCHEMA_VERSION
from experiments.benchmark.staging import bench_root

CFG = Path("experiments/benchmark/config")
SOURCE_CELL = "nine_species"
DELEAKED_CELL = "nine_v2_maximal_deleaked"
COMPARISON_CELLS = (DELEAKED_CELL, SOURCE_CELL)
BAR_METRICS = ("pep_recall", "pep_precision")
DEFAULT_OUTPUT = Path("outputs/benchmark_report/figures/nine_species_leakage")
_OUTPUT_STEMS = {
    SOURCE_CELL: "nine_species_leaked",
    DELEAKED_CELL: "nine_species_maximal_deleaked",
}
_FROZEN_DELEAKED_STATUS_SHA256 = {
    "AdaNovo": "ceb1c358d68122af49cc8f2b839978091a28d70f632258cfc8e1ee959acb5037",
    "AlphaNovo": "68f380fd75e016dc2be869bb2be26f25efad208f98fde664ebb2fa011131a5bf",
    "Casanovo": "ef0d13078b26e755db99f25cafcb180246a6ec3bf2d5b48b77cce6233e67920c",
    "ContraNovo": "5f6a2c2d758a967fd3d7f039a7f3e9ee4ef4a9b259b2784684013ab44d66c38e",
    "InstaNovo+": "50f0402fcc8c9d80655f71b79ed0ae5cc297512328780e4d7bf8f032ba12a5b9",
    "ModaNovo": "9e7eec8a9f4ae0f5ac1817bb0e12984e41bd5f4ef4675eeb93f5f3f6d9f61b38",
    "PiHelixNovo2": "151ef8cb9045b7d31b771651d990748115fab64052eb86f733f633ab3899927d",
    "PiPrimeNovo": "cbc2d8ef421c01399493b5e5cf0669fc172016a35eb3caab4318db765d161568",
    "RefineNovo": "bea0c0fd988238fe1efe1ff0d23a7ddf441e00b65643716d12ae49b74b6d217f",
}
_FROZEN_DELEAKED_CELL = {
    "execution": "derived",
    "key": DELEAKED_CELL,
    "source_cell": "nine_v2_balanced",
    "species_set": "nine_v2",
    "variant": "maximal_deleaked",
}


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _identity_fields(recorded: object, context: str) -> tuple[str, int, str]:
    if not isinstance(recorded, dict):
        raise TypeError(f"{context}: expected a file identity object")
    path = recorded.get("path")
    size = recorded.get("size")
    digest = recorded.get("sha256")
    if not isinstance(path, str) or not isinstance(size, int) or isinstance(size, bool) or not isinstance(digest, str):
        raise TypeError(f"{context}: malformed file identity")
    return path, size, digest


def _validate_file_identity(
    path: Path,
    recorded: object,
    context: str,
    digest_cache: dict[Path, str],
) -> None:
    _, expected_size, expected_digest = _identity_fields(recorded, context)
    if not path.is_file():
        raise ValueError(f"{context}: missing source artifact: {path}")
    if path.stat().st_size != expected_size:
        raise ValueError(f"{context}: stale source artifact size: {path}")
    resolved = path.resolve()
    if resolved not in digest_cache:
        digest_cache[resolved] = _sha256(path)
    if digest_cache[resolved] != expected_digest:
        raise ValueError(f"{context}: stale source artifact digest: {path}")


def _validate_recorded_manifest(
    source_root: Path,
    recorded: object,
    context: str,
    digest_cache: dict[Path, str],
) -> None:
    if not isinstance(recorded, list) or not recorded:
        raise ValueError(f"{context}: source manifest is empty or malformed")
    seen: set[Path] = set()
    for item in recorded:
        relative_name, _, _ = _identity_fields(item, context)
        relative = Path(relative_name)
        if relative.is_absolute() or ".." in relative.parts or relative in seen:
            raise ValueError(f"{context}: invalid source path: {relative_name}")
        seen.add(relative)
        _validate_file_identity(source_root / relative, item, context, digest_cache)


def _validate_retired_cell(root: Path, recorded: object, context: str) -> None:
    if not isinstance(recorded, dict):
        raise TypeError(f"{context}: missing frozen cell identity")
    scalar = {key: recorded.get(key) for key in _FROZEN_DELEAKED_CELL}
    if scalar != _FROZEN_DELEAKED_CELL:
        raise ValueError(f"{context}: frozen cell identity changed: {scalar}")
    curated = root / "curated" / DELEAKED_CELL
    for key, expected in (("hdf_dir", curated / "hdf"), ("mgf_dir", curated / "mgf")):
        value = recorded.get(key)
        if not isinstance(value, str) or Path(value).resolve() != expected.resolve():
            raise ValueError(f"{context}: frozen {key} changed: {value!r}")


def _validate_retired_sidecar(
    root: Path,
    model: str,
    expected_sidecar_digest: str,
    digest_cache: dict[Path, str],
) -> None:
    context = f"{model}/{DELEAKED_CELL}"
    sidecar = root / "psm" / f"{model}_{DELEAKED_CELL}.status.json"
    if not sidecar.is_file() or _sha256(sidecar) != expected_sidecar_digest:
        raise ValueError(f"{context}: frozen provenance sidecar digest changed: {sidecar}")
    payload = json.loads(sidecar.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"{context}: provenance sidecar is not an object")
    identity = (payload.get("schema_version"), payload.get("status"), payload.get("model"), payload.get("cell"))
    if identity != (PSM_PROVENANCE_SCHEMA_VERSION, "observed", model, DELEAKED_CELL):
        raise ValueError(f"{context}: invalid frozen provenance identity: {identity}")
    inputs = payload.get("inputs")
    scoring = inputs.get("scoring_inputs") if isinstance(inputs, dict) else None
    if not isinstance(scoring, dict):
        raise TypeError(f"{context}: missing scoring input provenance")
    if scoring.get("scoring_schema_version") != SCORING_SCHEMA_VERSION:
        raise ValueError(
            f"{context}: frozen scoring schema {scoring.get('scoring_schema_version')!r} "
            f"!= current {SCORING_SCHEMA_VERSION!r}"
        )
    _validate_retired_cell(root, scoring.get("cell"), context)

    prediction_root = root / "predictions" / model / DELEAKED_CELL
    mgf_root = root / "curated" / DELEAKED_CELL / "mgf"
    recorded_prediction_root = scoring.get("prediction_root")
    recorded_mgf_root = scoring.get("target_mgf_root")
    if (
        not isinstance(recorded_prediction_root, str)
        or Path(recorded_prediction_root).resolve() != prediction_root.resolve()
    ):
        raise ValueError(f"{context}: frozen prediction root changed")
    if not isinstance(recorded_mgf_root, str) or Path(recorded_mgf_root).resolve() != mgf_root.resolve():
        raise ValueError(f"{context}: frozen MGF root changed")

    psm_path = root / "psm" / f"{model}_{DELEAKED_CELL}.csv"
    artifact_path, _, _ = _identity_fields(payload.get("artifact"), context)
    if Path(artifact_path).resolve() != psm_path.resolve():
        raise ValueError(f"{context}: frozen PSM artifact path changed")
    _validate_file_identity(psm_path, payload.get("artifact"), context, digest_cache)
    _validate_recorded_manifest(prediction_root, scoring.get("prediction_files"), context, digest_cache)
    _validate_recorded_manifest(mgf_root, scoring.get("target_mgfs"), context, digest_cache)


def _validate_retired_psm_provenance(
    root: Path,
    model_names: Sequence[str],
    expected_sidecars: Mapping[str, str],
) -> None:
    names = list(model_names)
    if len(names) != len(set(names)) or set(names) != set(expected_sidecars):
        raise ValueError(
            f"{DELEAKED_CELL}: frozen model set changed: observed={sorted(names)}, expected={sorted(expected_sidecars)}"
        )
    digest_cache: dict[Path, str] = {}
    for model in names:
        _validate_retired_sidecar(root, model, expected_sidecars[model], digest_cache)


def _cell_counts(root: Path) -> dict[str, dict[str, int]]:
    datasets = load_datasets(CFG / "datasets.yaml")
    mgf_dirs = {
        SOURCE_CELL: datasets[SOURCE_CELL].mgf_dir,
        DELEAKED_CELL: root / "curated" / DELEAKED_CELL / "mgf",
    }
    counts = {cell: load_mgf_spectrum_counts(mgf_dir) for cell, mgf_dir in mgf_dirs.items()}
    source_species = set(counts[SOURCE_CELL])
    deleaked_species = set(counts[DELEAKED_CELL])
    if len(source_species) != 9:
        raise ValueError(f"{SOURCE_CELL}: expected nine species, found {len(source_species)}")
    if deleaked_species != source_species:
        raise ValueError(
            f"paired nine-species cells disagree: source={sorted(source_species)}, deleaked={sorted(deleaked_species)}"
        )
    return counts


def _curve_models(models: dict[str, ModelSpec]) -> dict[str, list[str]]:
    eligible = [
        name
        for name in models
        if name.casefold() not in MAIN_FIGURE_EXCLUDED_MODEL_KEYS and name not in UNSWEEPABLE_PR_MODELS
    ]
    source = [name for name in eligible if models[name].applies_to(SOURCE_CELL)]
    return {SOURCE_CELL: source, DELEAKED_CELL: eligible}


def _load_curve_catalog(
    root: Path,
    counts: dict[str, dict[str, int]],
    models: dict[str, ModelSpec],
    n_points: int,
    workers: int,
) -> PrCurveCatalog:
    species_order = list(counts[SOURCE_CELL])
    expected_species = dict.fromkeys(COMPARISON_CELLS, species_order)
    requirements = PrCurveRequirements(
        expected_species=expected_species,
        require_complete=True,
        expected_models=_curve_models(models),
        expected_counts=counts,
    )
    settings = PrCurveSettings(
        n_points=n_points,
        bootstrap=PrBootstrapConfig(),
        workers=workers,
    )
    return load_species_pr_curves(
        root,
        expected_species,
        models=[],
        settings=settings,
        requirements=requirements,
    )


def _bootstrap_prefixes(root: Path, cell: str, species_order: list[str]) -> list[Path]:
    results = root / "bootstrap" / "results"
    if cell == DELEAKED_CELL:
        results /= "retired"
    return [results / "spectrum" / cell / species / "bootstrap" for species in species_order]


def _load_bar_evidence(root: Path, species_order: list[str]) -> BootstrapEvidence:
    prefixes = [prefix for cell in COMPARISON_CELLS for prefix in _bootstrap_prefixes(root, cell, species_order)]
    return load_bootstrap_evidence(prefixes)


def _bar_status_table(
    direct: pd.DataFrame,
    models: dict[str, ModelSpec],
    species_order: list[str],
) -> pd.DataFrame:
    curve_models = _curve_models(models)
    observed = {
        (str(row.dataset), str(row.species), str(row.model), str(row.metric))
        for row in direct[["dataset", "species", "model", "metric"]].itertuples(index=False)
    }
    rows: list[dict[str, object]] = []
    for cell in COMPARISON_CELLS:
        for species in species_order:
            for model_name in ordered_models(curve_models[cell]):
                row: dict[str, object] = {"dataset": cell, "species": species, "model": model_name}
                for metric in BAR_METRICS:
                    key = (cell, species, model_name, metric)
                    status = "observed" if key in observed else "missing"
                    row[f"status_{metric}"] = status
                rows.append(row)
    return pd.DataFrame(rows)


def _export(figure: Figure, stem: str, output_dir: Path) -> None:
    try:
        export_figure_bundle(figure, stem, output_dir)
    finally:
        plt.close(figure)


def _export_curves(
    catalog: PrCurveCatalog,
    species_order: list[str],
    output_dir: Path,
) -> int:
    exported = 0
    for cell in COMPARISON_CELLS:
        figures = plot_species_precision_recall_panel(catalog.curves[cell], cell, species_order)
        if len(figures) != 1:
            raise ValueError(f"{cell}: expected one three-by-three precision-recall atlas, found {len(figures)}")
        _export(figures[0], f"{_OUTPUT_STEMS[cell]}_by_species_precision_recall", output_dir)
        exported += 1
    return exported


def _export_bars(
    evidence: BootstrapEvidence,
    table: pd.DataFrame,
    species_order: list[str],
    output_dir: Path,
) -> int:
    exported = 0
    for cell in COMPARISON_CELLS:
        cell_table = table[table["dataset"].eq(cell)]
        cell_models = set(cell_table["model"])
        cell_direct = evidence.direct[evidence.direct["dataset"].eq(cell) & evidence.direct["model"].isin(cell_models)]
        for metric in BAR_METRICS:
            figure = plot_model_bar_atlas(cell_direct, cell_table, cell, species_order, metric)
            _export(figure, f"{_OUTPUT_STEMS[cell]}_by_species_{metric}_bars", output_dir)
            exported += 1

    statuses = {
        str(status)
        for column in (f"status_{metric}" for metric in BAR_METRICS)
        for status in table[column]
        if status != "observed"
    }
    _export(
        plot_bar_legend(ordered_models(table["model"].dropna()), statuses),
        "nine_species_model_legend",
        output_dir,
    )
    return exported + 1


def main(
    runtag: str = DEFAULT_RUNTAG,
    output_dir: Path = DEFAULT_OUTPUT,
    n_points: int = 400,
    workers: int = 8,
) -> None:
    """Render paired all-species curves and peptide recall/precision bar atlases.

    The maximal de-leak excludes every enumerable training corpus in the benchmark
    field. Its small retained denominator is shown in every species panel. The
    current nine-species release is rendered separately as the leaked control so
    neither condition obscures the other.

    Parameters
    ----------
    runtag : str, default=DEFAULT_RUNTAG
        Suite run tag selecting the frozen benchmark artifacts.
    output_dir : pathlib.Path, default=DEFAULT_OUTPUT
        Destination for PDF and 300 dpi PNG bundles.
    n_points : int, default=400
        Maximum tied confidence thresholds retained per curve.
    workers : int, default=8
        Processes used to build deterministic precision-curve bands.
    """
    root = bench_root(runtag)
    counts = _cell_counts(root)
    species_order = list(counts[SOURCE_CELL])
    models = load_models(CFG / "models.yaml")
    _validate_retired_psm_provenance(
        root,
        _curve_models(models)[DELEAKED_CELL],
        _FROZEN_DELEAKED_STATUS_SHA256,
    )
    catalog = _load_curve_catalog(root, counts, models, n_points, workers)
    evidence = _load_bar_evidence(root, species_order)
    table = _bar_status_table(evidence.direct, models, species_order)

    exported = _export_curves(catalog, species_order, output_dir)
    exported += _export_bars(evidence, table, species_order, output_dir)
    typer.echo(f"Wrote {exported} figure bundles to {output_dir}")


if __name__ == "__main__":
    typer.run(main)
