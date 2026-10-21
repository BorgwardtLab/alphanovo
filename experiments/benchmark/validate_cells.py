"""Per-cell HDF/MGF correspondence guard for the benchmark suite."""

import json
from pathlib import Path

import typer

from experiments.benchmark.registry import CFG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import _prediction_files, metrics_artifact_status
from experiments.benchmark.staging import bench_root, count_mgf_spectra, normalize_species, prediction_dir


def _mgf_spectrum_counts(mgf_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for mgf_path in mgf_dir.glob("*.mgf"):
        species = normalize_species(mgf_path.name)
        with mgf_path.open() as fh:
            n = sum(1 for line in fh if line.strip() == "BEGIN IONS")
        counts[species] = counts.get(species, 0) + n
    return counts


def check_cell(cell: DatasetCell) -> dict:
    """Report species coverage and MGF spectrum counts for a benchmark cell.

    Compares the normalized species present in ``cell.hdf_dir`` (``*.hdf``
    stems) against those in ``cell.mgf_dir`` (``*.mgf`` stems), and counts
    the number of spectra per species in the MGF files by scanning for
    ``BEGIN IONS`` lines.

    When ``cell.hdf_dir`` is ``None`` (preprocessing-pending cell), the HDF
    side of the report is marked as unavailable: ``species_hdf``, ``common``,
    ``only_hdf``, and ``only_mgf`` are all ``None``.

    Parameters
    ----------
    cell : DatasetCell
        Benchmark cell to inspect.

    Returns
    -------
    dict
        Dictionary with the following keys:

        - ``species_hdf`` : set[str] or None — normalized species in hdf_dir,
          or None when hdf_dir is None.
        - ``species_mgf`` : set[str] — normalized species in mgf_dir.
        - ``common`` : set[str] or None — intersection of both sets, or None
          when hdf_dir is None.
        - ``only_hdf`` : set[str] or None — species only in hdf_dir, or None
          when hdf_dir is None.
        - ``only_mgf`` : set[str] or None — species only in mgf_dir, or None
          when hdf_dir is None.
        - ``mgf_counts`` : dict[str, int] — per-species spectrum count (number
          of ``BEGIN IONS`` occurrences) in the MGF files.
    """
    species_mgf = {normalize_species(p.name) for p in cell.mgf_dir.glob("*.mgf")}
    mgf_counts = _mgf_spectrum_counts(cell.mgf_dir)

    if cell.hdf_dir is None:
        return {
            "species_hdf": None,
            "species_mgf": species_mgf,
            "common": None,
            "only_hdf": None,
            "only_mgf": None,
            "mgf_counts": mgf_counts,
        }

    species_hdf = {normalize_species(p.name) for p in cell.hdf_dir.glob("*.hdf")}
    return {
        "species_hdf": species_hdf,
        "species_mgf": species_mgf,
        "common": species_hdf & species_mgf,
        "only_hdf": species_hdf - species_mgf,
        "only_mgf": species_mgf - species_hdf,
        "mgf_counts": mgf_counts,
    }


def assert_aligned(cell: DatasetCell) -> None:
    """Raise if the HDF and MGF species sets for a cell do not match.

    A fairness guard: AlphaNovo scores a cell's HDFs while competitors score
    the matching MGFs, so both sides must cover exactly the same species.
    Cells whose ``hdf_dir`` is ``None`` (preprocessing-pending) are skipped.

    Parameters
    ----------
    cell : DatasetCell
        Benchmark cell to validate.

    Raises
    ------
    ValueError
        If ``cell.hdf_dir`` is not ``None`` and the normalized species sets
        differ (i.e. the symmetric difference is non-empty).
    """
    if cell.hdf_dir is None:
        return

    report = check_cell(cell)
    sym_diff = report["only_hdf"] | report["only_mgf"]
    if sym_diff:
        raise ValueError(
            f"Cell '{cell.key}' species mismatch — only_hdf={report['only_hdf']!r}, only_mgf={report['only_mgf']!r}"
        )


def validate_prediction_coverage(  # noqa: C901, PLR0912 - check complete species coverage
    model: ModelSpec,
    cell: DatasetCell,
    pred_dir: Path,
    metrics_csv: Path | None = None,
) -> dict:
    """Check scoring configuration and complete reference-input associations.

    Parameters
    ----------
    model : ModelSpec
        Model and native decoding configuration to validate.
    cell : DatasetCell
        Evaluation cell and its complete reference inputs.
    pred_dir : Path
        Native prediction directory.
    metrics_csv : Path or None, optional
        Scored metrics artifact to validate against the predictions and references.
    """

    if not model.applies_to(cell.key):
        raise ValueError(f"{model.name} is not applicable to {cell.key}")
    assert_aligned(cell)
    mgfs = sorted(Path(cell.mgf_dir).glob("*.mgf"))
    if not mgfs:
        raise ValueError(f"no reference spectrum inputs for {cell.key}")
    excluded_inputs = []
    if model.min_spectra is not None:
        eligible_mgfs = []
        for path in mgfs:
            count = count_mgf_spectra(path)
            if model.accepts_spectra(count):
                eligible_mgfs.append(path)
            else:
                excluded_inputs.append(
                    {
                        "path": str(path),
                        "n_spectra": count,
                        "minimum_spectra": model.min_spectra,
                        "reason": "registered_minimum_spectra",
                    }
                )
        mgfs = eligible_mgfs
        if not mgfs:
            raise ValueError(f"no inputs meet the registered capabilities of {model.name}/{cell.key}")
    predictions = [
        path
        for path in _prediction_files(model, pred_dir)
        if model.kind != "alphanovo" or path.name.endswith("_predictions.csv")
    ]
    if not predictions:
        raise ValueError(f"no predictions for {model.name}/{cell.key}")
    supplied = set()
    for prediction in predictions:
        species = normalize_species(prediction.parent.name if model.kind == "alphanovo" else prediction.stem)
        reference_root = Path(cell.hdf_dir) if model.kind == "alphanovo" and cell.hdf_dir else Path(cell.mgf_dir)
        pattern = "*.hdf" if model.kind == "alphanovo" else "*.mgf"
        matching_inputs = [item for item in reference_root.glob(pattern) if normalize_species(item.stem) == species]
        if len(matching_inputs) != 1:
            raise ValueError(f"prediction does not identify one evaluated species input: {prediction}")
        supplied.add(str(matching_inputs[0].resolve()))
    required_inputs = mgfs
    if model.kind == "alphanovo":
        if cell.hdf_dir is None:
            raise ValueError("AlphaNovo scoring requires HDF reference inputs")
        eligible_species = {normalize_species(path.stem) for path in mgfs}
        required_inputs = [
            path
            for path in sorted(Path(cell.hdf_dir).glob("*.hdf"))
            if normalize_species(path.stem) in eligible_species
        ]
        if not required_inputs:
            raise ValueError("AlphaNovo scoring has no HDF reference inputs")
    for path in required_inputs:
        if str(path.resolve()) not in supplied:
            raise ValueError(f"evaluated reference input was not supplied to {model.name}: {path}")
    if metrics_csv is not None:
        valid, detail = metrics_artifact_status(metrics_csv)
        if not valid:
            raise ValueError(detail)
    return {
        "model": model.name,
        "cell": cell.key,
        "n_reference_inputs": len(required_inputs),
        "n_prediction_files": len(predictions),
        "capability_excluded_inputs": excluded_inputs,
    }


def main(
    *,
    model_name: str = typer.Option(..., "--model"),
    cell_key: str = typer.Option(..., "--cell"),
    runtag: str = typer.Option("20260628"),
    pred_dir: Path | None = typer.Option(None, "--prediction-dir"),
    metrics_csv: Path | None = typer.Option(None, "--metrics-csv"),
) -> None:
    """Check species coverage in the configured prediction and reference paths."""
    model = load_models(CFG / "models.yaml")[model_name]
    cell = load_datasets(CFG / "datasets.yaml")[cell_key]
    pred_dir = pred_dir or prediction_dir(bench_root(runtag), model.name, cell.key)
    typer.echo(
        json.dumps(
            validate_prediction_coverage(
                model,
                cell,
                pred_dir,
                metrics_csv,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    typer.run(main)
