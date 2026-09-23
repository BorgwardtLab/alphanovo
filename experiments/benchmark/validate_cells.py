"""Per-cell HDF/MGF correspondence guard for the benchmark suite."""

from __future__ import annotations

import json
import re
from pathlib import Path

import typer

from experiments.benchmark.artifacts import file_identity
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


_METHOD_LIMITATION_DISPOSITION = "native_method_limitation"
_METHOD_LIMITATION_REASON = "rnova_insufficient_empirical_ngram_support"


def validate_native_method_limitation(  # noqa: C901, PLR0912 - check scientific failure observations
    limitation: dict,
) -> dict:
    """Check a scientific native-method limitation against its task and observations.

    Records identify the selected input and failed command by path and metadata;
    current or historical file contents are not authenticated.
    """
    required = {
        "cell",
        "disposition",
        "explanation",
        "failed_stage",
        "input",
        "model",
        "native_stderr",
        "native_stdout",
        "observed",
        "plan",
        "reason_code",
        "run",
        "task_index",
        "task_status",
    }
    if set(limitation) != required:
        raise ValueError("native method limitation has an unsupported schema")
    if (
        limitation["disposition"] != _METHOD_LIMITATION_DISPOSITION
        or limitation["reason_code"] != _METHOD_LIMITATION_REASON
        or limitation["failed_stage"] != "ptm_discovery"
        or limitation["model"] != "RNoVA"
        or limitation["cell"] != "ptm_holdout"
        or not limitation["explanation"]
    ):
        raise ValueError("unsupported native method limitation")
    for field in ("plan", "task_status", "input", "native_stdout", "native_stderr"):
        if not isinstance(limitation[field].get("path"), str):
            raise TypeError(f"native method limitation lacks a {field} path")
    plan_path = Path(limitation["plan"]["path"])
    plan = json.loads(plan_path.read_text())
    task_index = limitation["task_index"]
    if not isinstance(task_index, int) or task_index < 0 or task_index >= len(plan["tasks"]):
        raise ValueError("native method limitation names an invalid task")
    task = plan["tasks"][task_index]
    expected_status = (plan_path.parent / "task_status" / f"{task_index}.json").resolve()
    if Path(limitation["task_status"]["path"]) != expected_status:
        raise ValueError("native method limitation names a foreign task status")
    outcome = json.loads(expected_status.read_text())
    if outcome.get("state") != "unavailable":
        raise ValueError("native method limitation requires an unavailable terminal outcome")
    if (
        task["index"] != task_index
        or task["group"] != "benchmark"
        or task["model"] != limitation["model"]
        or task["cell"] != limitation["cell"]
        or task["run"] != limitation["run"]
    ):
        raise ValueError("native method limitation task metadata changed")
    mgf_inputs = [item for item in task["inputs"] if Path(item["path"]).suffix.lower() == ".mgf"]
    if len(mgf_inputs) != 1 or limitation["input"]["path"] != mgf_inputs[0]["path"]:
        raise ValueError("native method limitation is not bound to its evaluated spectrum input")
    for output in {Path(task["output"]), Path(task["native_output"])}:
        if output.exists():
            raise ValueError("native method limitation cannot coexist with prediction output")
    outcome_error = outcome.get("error", "")
    if "CalledProcessError" not in outcome_error or str(task["native_output"]) not in outcome_error:
        raise ValueError("native method limitation lacks its failed native command outcome")
    stdout = Path(limitation["native_stdout"]["path"]).read_text()
    stderr = Path(limitation["native_stderr"]["path"]).read_text()
    match = re.search(
        r"Native discovery has no empirical n-grams in \[(\d+), (\d+)\]: "
        r"maximum mass-tag length is (\d+); no fallback evidence is permitted",
        stderr,
    )
    if match is None:
        raise ValueError("native task did not report the declared empirical n-gram limitation")
    minimum, requested_maximum, observed_maximum = map(int, match.groups())
    retained = re.findall(r"path-level fdr .* retained (\d+)", stdout)
    observed = limitation["observed"]
    expected_observed = {
        "maximum_observed_mass_tag_length": observed_maximum,
        "maximum_requested_ngram_length": requested_maximum,
        "minimum_ngram_length": minimum,
        "n_spectra": count_mgf_spectra(Path(limitation["input"]["path"])),
        "retained_path_count": int(retained[-1]) if retained else None,
    }
    if (
        observed != expected_observed
        or expected_observed["n_spectra"] <= 0
        or expected_observed["retained_path_count"] is None
        or expected_observed["retained_path_count"] <= 0
        or observed_maximum >= minimum
        or "pin step 4/4: clustering + top-k PTM vocabulary" not in stdout
        or "FATAL: stage 4 (workflow.py) failed" not in stderr
    ):
        raise ValueError("native method limitation observations do not match its execution evidence")
    return limitation


def validate_publication_cell(  # noqa: C901, PLR0912, PLR0913, PLR0915 - reconcile one complete publication evidence chain
    model: ModelSpec,
    cell: DatasetCell,
    pred_dir: Path,
    metrics_csv: Path | None = None,
    *,
    require_held_out: bool = False,
    method_limitations: list[dict] | None = None,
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
    require_held_out : bool, optional
        Fail because independent checkpoint lineage is not established.
    method_limitations : list of dict or None, optional
        Scientific native-method limitations for exact reference inputs.
    """

    if not model.applies_to(cell.key):
        raise ValueError(f"{model.name} is not applicable to {cell.key}")
    assert_aligned(cell)
    mgfs = sorted(Path(cell.mgf_dir).glob("*.mgf"))
    if not mgfs:
        raise ValueError(f"no reference spectrum inputs for {cell.key}")
    validated_limitations = [validate_native_method_limitation(limitation) for limitation in method_limitations or []]
    limited_inputs = {}
    for limitation in validated_limitations:
        if limitation["model"] != model.name or limitation["cell"] != cell.key:
            raise ValueError("native method limitation belongs to a different model or cell")
        path = Path(limitation["input"]["path"])
        if path not in mgfs or path in limited_inputs:
            raise ValueError("native method limitation does not name one unique cell input")
        limited_inputs[path] = limitation
    mgfs = [path for path in mgfs if path not in limited_inputs]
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
                        **file_identity(path),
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
        if matching_inputs[0] in limited_inputs:
            raise ValueError(f"prediction exists for method-limited input: {prediction}")
        supplied.add(str(matching_inputs[0].resolve()))
    required_inputs = mgfs
    if model.kind == "alphanovo":
        if cell.hdf_dir is None:
            raise ValueError("AlphaNovo publication requires HDF reference inputs")
        eligible_species = {normalize_species(path.stem) for path in mgfs}
        required_inputs = [
            path
            for path in sorted(Path(cell.hdf_dir).glob("*.hdf"))
            if normalize_species(path.stem) in eligible_species
        ]
        if not required_inputs:
            raise ValueError("AlphaNovo publication has no HDF reference inputs")
    for path in required_inputs:
        if str(path.resolve()) not in supplied:
            raise ValueError(f"evaluated reference input was not supplied to {model.name}: {path}")
    if metrics_csv is not None:
        valid, detail = metrics_artifact_status(metrics_csv, model, cell, pred_dir)
        if not valid:
            raise ValueError(detail)
    result = {
        "model": model.name,
        "cell": cell.key,
        "association_checks": "passed",
        "scoring_checks": "passed" if metrics_csv is not None else "not_checked",
        "capability_excluded_inputs": excluded_inputs,
        "native_method_limitations": validated_limitations,
        "training_independence": "unverified",
        "calibration_selection": "unverified",
        "biological_validation": "unverified",
        "missing_lineage_prerequisites": [
            "checkpoint-linked training spectrum/peptide manifest",
            "validation and checkpoint-selection exposure manifest",
            "initialization/pretraining checkpoint lineage",
            "augmentation source spectrum/peptide manifest",
            "independent overlap audit against the complete evaluated cohort",
        ],
    }
    if require_held_out:
        raise ValueError(
            "held-out independence is unverified: checkpoint-linked training, validation, "
            "initialization, augmentation and selection evidence requires an independent audit"
        )
    return result


def main(  # noqa: PLR0913 - explicit CLI options
    *,
    model_name: str = typer.Option(..., "--model"),
    cell_key: str = typer.Option(..., "--cell"),
    runtag: str = typer.Option("20260628"),
    pred_dir: Path | None = typer.Option(None, "--prediction-dir"),
    metrics_csv: Path | None = typer.Option(None, "--metrics-csv"),
    require_held_out: bool = typer.Option(False, "--require-held-out"),  # noqa: FBT003 - Typer's declared option defaults are positional
) -> None:
    """Strict publication evidence gate; read-only."""
    model = load_models(CFG / "models.yaml")[model_name]
    cell = load_datasets(CFG / "datasets.yaml")[cell_key]
    pred_dir = pred_dir or prediction_dir(bench_root(runtag), model.name, cell.key)
    typer.echo(
        json.dumps(
            validate_publication_cell(
                model,
                cell,
                pred_dir,
                metrics_csv,
                require_held_out=require_held_out,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    typer.run(main)
