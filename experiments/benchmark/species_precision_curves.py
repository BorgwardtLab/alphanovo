"""Render saved pooled and species-level precision curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from matplotlib.figure import Figure

from experiments.benchmark.curve_products import load_pr_catalog, load_psm_counts
from experiments.benchmark.gallery_figures import regime_of
from experiments.benchmark.plotting import PR_COMPARISON_CELLS, export_figure_bundle
from experiments.benchmark.pr_reporting import (
    PrCurveCatalog,
    PrCurveRequirements,
)
from experiments.benchmark.publication_figures import (
    plot_regime_precision_coverage_panel,
    plot_regime_precision_recall_panel,
    plot_species_precision_coverage_panel,
    plot_species_precision_recall_panel,
)
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, ModelSpec, load_models
from experiments.benchmark.report import load_digest_profile
from experiments.benchmark.staging import bench_root

DEFAULT_OUTPUT = Path("outputs/benchmark-report/figures/precision-curves/by-species")
_REGIME_LABELS = {
    "non-tryptic": "Non-tryptic",
    "phospho": "Phospho-rich",
    "tryptic": "Tryptic",
}
_REGIME_ORDER = tuple(_REGIME_LABELS)


def _expected_models(models: dict[str, ModelSpec], cell: str) -> list[str]:
    return [name for name, model in models.items() if model.applies_to(cell)]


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
) -> PrCurveCatalog:
    curves: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}
    availability = []
    for cell in PR_COMPARISON_CELLS:
        root = _cell_root(source_root, maximal_root, cell)
        catalog = load_pr_catalog(
            root,
            {cell: list(counts[cell])},
            {cell: _expected_models(models, cell)},
            {cell: counts[cell]},
        )
        _require_observed(catalog)
        curves.update(catalog.curves)
        availability.append(catalog.availability)
    return PrCurveCatalog(curves=curves, availability=pd.concat(availability, ignore_index=True))


def _require_observed(catalog: PrCurveCatalog) -> None:
    unavailable = catalog.availability.loc[~catalog.availability["status"].eq("observed")]
    if not unavailable.empty:
        raise ValueError(f"Required saved precision curves are unavailable: {unavailable.to_dict('records')}")


def load_saved_regime_curves(
    root: Path,
    dataset: str,
    groups: list[tuple[str, list[str]]],
    models: list[str],
    counts: dict[str, int],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Read saved curves for the declared digest groups without recalculation.

    Parameters
    ----------
    root : pathlib.Path
        Standard analysis output directory.
    dataset : str
        Dataset identity shared by the saved products and reference counts.
    groups : list[tuple[str, list[str]]]
        Display labels and their member species. Pooled configuration keys use
        lowercase labels with spaces and hyphens replaced by underscores.
    models : list[str]
        Required model identities.
    counts : dict[str, int]
        Full reference PSM counts by species.

    Returns
    -------
    dict[str, dict[str, pandas.DataFrame]]
        Saved curves keyed by display label and model.
    """
    labels = [label for label, _ in groups]
    if not groups or len(labels) != len(set(labels)) or any(not label or not species for label, species in groups):
        raise ValueError("Digest groups require unique labels and nonempty species membership")
    members = [species for _, species_group in groups for species in species_group]
    if len(members) != len(set(members)) or set(members) != set(counts):
        raise ValueError("Digest groups must partition the reference species exactly once")
    curves = {}
    for label, species_group in groups:
        pooled = len(species_group) > 1
        key = label.lower().replace("-", "_").replace(" ", "_") if pooled else species_group[0]
        catalog = load_pr_catalog(
            root,
            {dataset: [key]},
            {dataset: models},
            {dataset: {key: sum(counts[species] for species in species_group)}},
            kind="regimes" if pooled else "species",
        )
        _require_observed(catalog)
        selected = catalog.curves[dataset][key]
        if pooled and any(set(frame.attrs["species_members"]) != set(species_group) for frame in selected.values()):
            raise ValueError(f"Saved curve members disagree with digest group {label!r}")
        curves[label] = selected
    return curves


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
) -> dict[str, dict[str, dict[str, pd.DataFrame]]]:
    curves = {}
    for cell, cell_requirements in requirements.items():
        assert cell_requirements.expected_models is not None
        assert cell_requirements.expected_counts is not None
        curves[cell] = load_saved_regime_curves(
            _cell_root(source_root, maximal_root, cell),
            cell,
            regime_groups,
            list(cell_requirements.expected_models[cell]),
            dict(cell_requirements.expected_counts[cell]),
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
) -> None:
    """Render pooled and species-specific curves from saved analysis products.

    Curve resolution and uncertainty are determined by the analysis configuration.

    Parameters
    ----------
    source_root : pathlib.Path
        Benchmark root supplying saved precision curves.
    maximal_root : pathlib.Path, optional
        Alternate root supplying both maximal-de-leaked benchmarks. When omitted,
        ``source_root`` supplies every benchmark.
    output_dir : pathlib.Path
        Destination for PDF and 300 dpi PNG bundles.
    """
    models = load_models(CFG / "models.yaml")
    counts = {cell: load_psm_counts(_cell_root(source_root, maximal_root, cell), cell) for cell in PR_COMPARISON_CELLS}
    catalog = _load_complete_catalog(source_root, maximal_root, counts, models)

    digest = load_digest_profile(
        source_root,
        "five_deleaked",
    )
    if digest is None:
        raise ValueError("a configured five_deleaked digest profile is required")
    # The test-species list is identical across the leaked and deleaked cells, so
    # read it from whichever is in scope; ALPHANOVO_PR_CELLS may exclude one.
    five_cells = tuple(cell for cell in ("five_leaked", "five_deleaked") if cell in counts)
    if not five_cells:
        raise ValueError("no cross-species test cell is in scope; check ALPHANOVO_PR_CELLS")
    five_groups = _five_species_groups(digest, list(counts[five_cells[0]]))
    five_requirements = {cell: _strict_requirements(counts, models, cell) for cell in five_cells}
    regime_curves = _load_complete_regime_curves(
        source_root,
        maximal_root,
        five_groups,
        five_requirements,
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
