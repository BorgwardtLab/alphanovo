"""Generate strict pooled and species-level precision curve bundles."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from matplotlib.figure import Figure

from experiments.benchmark.gallery_figures import regime_of
from experiments.benchmark.plotting import PR_COMPARISON_CELLS, export_figure_bundle
from experiments.benchmark.pr_reporting import (
    UNSWEEPABLE_PR_MODELS,
    PrBootstrapConfig,
    PrCurveCatalog,
    PrCurveRequirements,
    PrCurveSettings,
    load_complete_regime_pr_curves,
    load_mgf_spectrum_counts,
    load_species_pr_curves,
)
from experiments.benchmark.publication_figures import (
    plot_regime_precision_coverage_panel,
    plot_regime_precision_recall_panel,
    plot_species_precision_coverage_panel,
    plot_species_precision_recall_panel,
)
from experiments.benchmark.registry import DEFAULT_RUNTAG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.report import load_digest_profile
from experiments.benchmark.staging import bench_root

CFG = Path("experiments/benchmark/config")
DEFAULT_OUTPUT = Path("outputs/benchmark-report/figures/precision-curves/by-species")
_REGIME_LABELS = {
    "non-tryptic": "Non-tryptic",
    "phospho": "Phospho-rich",
    "tryptic": "Tryptic",
}
_REGIME_ORDER = tuple(_REGIME_LABELS)


def _expected_models(models: dict[str, ModelSpec], cell: str) -> list[str]:
    return [name for name, model in models.items() if model.applies_to(cell) and name not in UNSWEEPABLE_PR_MODELS]


def _cell_root(source_root: Path, maximal_root: Path | None, cell: str) -> Path:
    if maximal_root is not None and cell.endswith("maximal_deleaked"):
        return maximal_root
    return source_root


def _strict_requirements(
    counts: dict[str, dict[str, int]],
    models: dict[str, ModelSpec],
    cell: str,
) -> PrCurveRequirements:
    cell_models = _expected_models(models, cell)
    return PrCurveRequirements(
        expected_species={cell: set(counts[cell])},
        require_complete=True,
        expected_models={cell: cell_models},
        expected_counts={cell: counts[cell]},
    )


def _load_complete_catalog(
    source_root: Path,
    maximal_root: Path | None,
    counts: dict[str, dict[str, int]],
    models: dict[str, ModelSpec],
    settings: PrCurveSettings,
) -> PrCurveCatalog:
    curves: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    availability = []
    for cell in PR_COMPARISON_CELLS:
        root = _cell_root(source_root, maximal_root, cell)
        requirements = _strict_requirements(counts, models, cell)
        cell_models = list(requirements.expected_models[cell])
        catalog = load_species_pr_curves(
            root,
            {cell: list(counts[cell])},
            cell_models,
            settings=settings,
            requirements=requirements,
        )
        curves.update(catalog.curves)
        availability.append(catalog.availability)
    return PrCurveCatalog(curves=curves, availability=pd.concat(availability, ignore_index=True))


def _five_species_groups(
    digest: pd.DataFrame,
    species_order: list[str],
) -> list[tuple[str, list[str]]]:
    grouped = {
        regime: [species for species in species_order if regime_of(digest, species) == regime]
        for regime in _REGIME_ORDER
    }
    return [(_REGIME_LABELS[regime], grouped[regime]) for regime in _REGIME_ORDER if grouped[regime]]


def _load_complete_regime_curves(
    source_root: Path,
    maximal_root: Path | None,
    regime_groups: list[tuple[str, list[str]]],
    requirements: dict[str, PrCurveRequirements],
    settings: PrCurveSettings,
) -> dict[str, dict[str, dict[str, pd.DataFrame]]]:
    curves = {}
    for cell, cell_requirements in requirements.items():
        curves[cell] = load_complete_regime_pr_curves(
            _cell_root(source_root, maximal_root, cell),
            cell,
            regime_groups,
            cell_requirements,
            settings=settings,
        )
    return curves


def _export_stacks(figures: list[Figure], name: str, output_dir: Path) -> int:
    """Export each stack, numbering the names only when a builder produced several."""
    for index, figure in enumerate(figures, start=1):
        try:
            export_figure_bundle(figure, name if len(figures) == 1 else f"{name}_stack{index}", output_dir)
        finally:
            plt.close(figure)
    return len(figures)


def main(
    source_root: Path = bench_root(DEFAULT_RUNTAG),
    maximal_root: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT,
    n_points: int = 400,
    workers: int = 8,
) -> None:
    """Generate pooled and species-specific precision curves.

    Every curve includes a 95% pointwise band from 5,000 spectrum-bootstrap
    replicates drawn within species.

    Parameters
    ----------
    source_root : pathlib.Path
        Benchmark root supplying source-cell per-PSM exports.
    maximal_root : pathlib.Path, optional
        Alternate root supplying both maximal-de-leaked cells. When omitted,
        ``source_root`` supplies every cell.
    output_dir : pathlib.Path
        Destination for PDF and 300 dpi PNG bundles.
    n_points : int, default=400
        Maximum tied confidence thresholds retained per curve.
    workers : int, default=8
        Processes building per-model curves. Measured: 96% of this command's wall
        time is the per-model bootstrap, which is independent per model, so this
        divides almost all of it. Bootstrap seeds derive from each curve's own
        ``cell/species/model`` key, so the count cannot change a published number.
    """
    settings = PrCurveSettings(
        n_points=n_points,
        bootstrap=PrBootstrapConfig(),
        workers=workers,
    )
    datasets: dict[str, DatasetCell] = load_datasets(CFG / "datasets.yaml")
    models = load_models(CFG / "models.yaml")
    counts = {cell: load_mgf_spectrum_counts(datasets[cell].mgf_dir) for cell in PR_COMPARISON_CELLS}
    catalog = _load_complete_catalog(source_root, maximal_root, counts, models, settings)

    digest = load_digest_profile(
        source_root,
        "five_deleaked",
        expected_mgf_dir=datasets["five_deleaked"].mgf_dir,
    )
    if digest is None:
        raise ValueError("a provenance-validated five_deleaked digest profile is required")
    # The five-species species list is identical across the leaked and deleaked cells, so
    # read it from whichever of them is in scope; ALPHANOVO_PR_CELLS may exclude one.
    five_cells = tuple(cell for cell in ("five_leaked", "five_deleaked") if cell in counts)
    if not five_cells:
        raise ValueError("no five-species cell is in scope; check ALPHANOVO_PR_CELLS")
    five_groups = _five_species_groups(digest, list(counts[five_cells[0]]))
    five_requirements = {cell: _strict_requirements(counts, models, cell) for cell in five_cells}
    regime_curves = _load_complete_regime_curves(
        source_root,
        maximal_root,
        five_groups,
        five_requirements,
        settings,
    )

    builders = (
        ("precision-coverage", plot_species_precision_coverage_panel, plot_regime_precision_coverage_panel),
        ("precision-recall", plot_species_precision_recall_panel, plot_regime_precision_recall_panel),
    )
    bundle_count = 0
    for cell in PR_COMPARISON_CELLS:
        species_order = list(counts[cell])
        groups = five_groups if cell in five_cells else None
        for metric, species_builder, regime_builder in builders:
            # <cell>_<scope>_<metric>: the scope is what the panels actually split on, so a
            # regime atlas is not called "species", and nothing carries a main/supp prefix --
            # which figure ships where is an editorial decision, not a filename.
            stem = f"{cell}_by_{{scope}}_{metric.replace('-', '_')}"
            if groups is None:
                bundle_count += _export_stacks(
                    species_builder(catalog.curves[cell], cell, species_order),
                    stem.format(scope="species"),
                    output_dir,
                )
                continue

            bundle_count += _export_stacks(
                regime_builder(regime_curves[cell], cell, groups), stem.format(scope="regime"), output_dir
            )
            bundle_count += _export_stacks(
                species_builder(catalog.curves[cell], cell, species_order, groups),
                stem.format(scope="species"),
                output_dir,
            )

    typer.echo(f"Wrote {bundle_count} figure bundles to {output_dir}")


if __name__ == "__main__":
    typer.run(main)
